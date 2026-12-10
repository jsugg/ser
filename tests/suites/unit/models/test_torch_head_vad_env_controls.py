"""Opt-in env controls for the continuous VAD head: loss kind and artifact retention."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ser._internal.config.schema import default_profile_model_id
from ser._internal.data import Utterance
from ser._internal.heads.torch_trainer import TorchHeadConfigError, TorchHeadTrainConfig
from ser._internal.models import medium_training_preparation as medium_prep
from ser._internal.models.artifact_safe import verify_artifact
from ser._internal.models.medium_training_preparation import persist_encoder_model
from ser._internal.models.training_execution import (
    RETAINED_VAD_HEAD_ATTR,
    _build_torch_head_config,
    _torch_head_report_controls,
    _torch_wave2_provenance,
    execute_default_profile_training,
    resolve_torch_head_vad_loss,
    retain_torch_vad_head_enabled,
    retained_vad_head,
)
from ser._internal.models.training_types import TrainingEvaluation
from ser._internal.runtime.commands import classify_training_exception
from ser.config import AppConfig, reload_settings

_VAD_LOSS_ENV = "SER_TORCH_HEAD_VAD_LOSS"
_RETAIN_ENV = "SER_TORCH_HEAD_RETAIN_VAD"
_LABELS = ("angry", "happy", "neutral", "sad")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        _VAD_LOSS_ENV,
        _RETAIN_ENV,
        "SER_TORCH_HEAD_LOGIT_ADJUST_TAU",
        "SER_TORCH_HEAD_ENSEMBLE_SEEDS",
        "SER_TORCH_HEAD_EMA_DECAY",
        "SER_TORCH_HEAD_WARMUP_EPOCHS",
        "SER_TORCH_HEAD_MAX_EPOCHS",
        "SER_MODEL_FILE_NAME",
        "SER_TRAINING_INVENTORY_FILE",
        "SER_CALIBRATE_CLASS_BIAS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SER_MODEL_CREATED_AT", "2026-12-09T00:00:00Z")


def _controls(cfg: Any) -> dict[str, object]:
    return _torch_head_report_controls(
        cfg, effective_weighting="unweighted", fit_windows=50, holdout_windows=10
    )


def test_vad_loss_defaults_to_mse_and_stays_out_of_reports() -> None:
    cfg = _build_torch_head_config(SimpleNamespace())

    assert resolve_torch_head_vad_loss() == "mse"
    assert cfg.vad_loss_kind == "mse"
    assert _torch_wave2_provenance(cfg) == {}
    assert "vad_loss_kind" not in _controls(cfg)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("mse", "mse"), ("ccc", "ccc"), ("mse_ccc", "mse_ccc"), ("  MSE_CCC ", "mse_ccc")],
)
def test_vad_loss_env_accepts_known_kinds_case_insensitively(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: str
) -> None:
    monkeypatch.setenv(_VAD_LOSS_ENV, raw)

    assert _build_torch_head_config(SimpleNamespace()).vad_loss_kind == expected


def test_explicit_mse_is_omitted_and_non_default_kind_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_VAD_LOSS_ENV, "mse")
    mse_cfg = _build_torch_head_config(SimpleNamespace())
    assert _torch_wave2_provenance(mse_cfg) == {}
    assert "vad_loss_kind" not in _controls(mse_cfg)

    monkeypatch.setenv(_VAD_LOSS_ENV, "mse_ccc")
    ccc_cfg = _build_torch_head_config(SimpleNamespace())
    assert _torch_wave2_provenance(ccc_cfg) == {"torch_head_training": {"vad_loss_kind": "mse_ccc"}}
    assert _controls(ccc_cfg)["vad_loss_kind"] == "mse_ccc"


@pytest.mark.parametrize("bad", ["", "   ", "mae", "ccc,mse", "mse-ccc"])
def test_vad_loss_env_rejects_unknown_values_with_exit_code_2(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    monkeypatch.setenv(_VAD_LOSS_ENV, bad)

    with pytest.raises(TorchHeadConfigError) as exc_info:
        _build_torch_head_config(SimpleNamespace())
    disp = classify_training_exception(exc_info.value)
    assert disp.exit_code == 2 and disp.include_traceback is False
    assert _VAD_LOSS_ENV in disp.message


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("No", False),
        ("1", True),
        ("true", True),
        (" YES ", True),
    ],
)
def test_retain_vad_env_parsing(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: bool
) -> None:
    if raw is not None:
        monkeypatch.setenv(_RETAIN_ENV, raw)

    assert retain_torch_vad_head_enabled() is expected


@pytest.mark.parametrize("bad", ["2", "on", "y", "enable"])
def test_retain_vad_env_rejects_unknown_values(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv(_RETAIN_ENV, bad)

    with pytest.raises(TorchHeadConfigError) as exc_info:
        retain_torch_vad_head_enabled()
    assert _RETAIN_ENV in classify_training_exception(exc_info.value).message


def _dataset() -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(23)
    n_samples = 64
    y = [_LABELS[i % len(_LABELS)] for i in range(n_samples)]
    x = np.vstack(
        [rng.normal(loc=float(i % len(_LABELS)) * 2.0, scale=0.4, size=8) for i in range(n_samples)]
    ).astype(np.float32)
    vad = rng.uniform(-1.0, 1.0, size=(n_samples, 3)).astype(np.float32)
    mask = np.asarray([i % 2 == 0 for i in range(n_samples)], dtype=np.bool_)
    return x, y, vad, mask


def _torch_fit(monkeypatch: pytest.MonkeyPatch, *, retain: bool) -> Pipeline:
    """Fits through the production Torch path and returns the model handed to persistence."""
    monkeypatch.setenv("SER_HEAD_TRAINER", "torch")
    x, y, vad, mask = _dataset()
    persisted: list[Pipeline] = []

    def _persist(model: Pipeline, _artifact: dict[str, object]) -> Path:
        persisted.append(model)
        return Path("unused.ser")

    execute_default_profile_training(
        create_classifier=lambda: make_pipeline(StandardScaler(), MLPClassifier()),
        x_train=x,
        y_train=y,
        x_test=x[:8],
        y_test=y[:8],
        test_meta=[],
        min_support=1,
        evaluate_predictions=lambda **_: TrainingEvaluation(0.0, 0.0, 0.0, {}),
        attach_grouped_metrics=lambda **kwargs: dict(kwargs["ser_metrics"]),
        build_model_artifact=lambda _model: {},
        extract_artifact_metadata=lambda _artifact: {},
        persist_model_artifacts=_persist,
        torch_head_config=TorchHeadTrainConfig(
            hidden_dims=(16,), dropout=0.1, max_epochs=4, batch_size=16, seed=42
        ),
        auxiliary_targets={"vad": vad},
        auxiliary_masks={"vad": mask},
        retain_vad_head=retain,
    )
    return persisted[0]


def test_fit_tags_vad_head_only_when_retention_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept = _torch_fit(monkeypatch, retain=True)
    dropped = _torch_fit(monkeypatch, retain=False)

    head = retained_vad_head(kept)
    assert head is not None
    assert head[0].shape == (16, 3) and head[1].shape == (3,)
    assert retained_vad_head(dropped) is None
    assert RETAINED_VAD_HEAD_ATTR not in vars(dropped)


def _settings(folder: Path) -> AppConfig:
    folder.mkdir()
    settings = reload_settings()
    return replace(settings, models=replace(settings.models, folder=folder))


def _persist_through_medium_entry(
    monkeypatch: pytest.MonkeyPatch, model: Pipeline, folder: Path
) -> bytes:
    """Drives the medium ``persist_safe`` hook the production trainer uses to publish."""
    x, y, _, _ = _dataset()
    sample_ids = [f"train_{i}" for i in range(len(y))]
    utterances = [
        Utterance(i + 1, sid, "crema-d", folder / f"{sid}.wav", label)
        for i, (sid, label) in enumerate(zip(sample_ids, y, strict=True))
    ]
    prepared: Any = SimpleNamespace(
        model_id=default_profile_model_id("medium"),
        train_meta=[{"sample_id": sid} for sid in sample_ids],
        test_meta=[],
        x_train=x,
        y_train=y,
        train_utterances=utterances,
    )
    published: list[Path] = []

    def _run(**kwargs: Any) -> dict[str, object]:
        published.append(kwargs["persist_model_artifacts"](model, {}))
        return {}

    monkeypatch.setattr(medium_prep, "run_medium_profile_training", _run)
    monkeypatch.setattr(
        medium_prep, "current_training_state", lambda: SimpleNamespace(checked_backend=None)
    )
    monkeypatch.setattr(medium_prep, "current_split_digest", lambda _settings: "a" * 64)
    noop: Any = None
    medium_prep.run_medium_profile_training_from_prepared(
        prepared=prepared,
        utterances=utterances,
        settings=_settings(folder),
        logger=logging.getLogger(__name__),
        profile_label="Medium",
        backend_id="hf_xlsr",
        profile_id="medium",
        pooling_strategy="mean_std",
        create_classifier=noop,
        min_support=1,
        evaluate_predictions=noop,
        attach_grouped_metrics=noop,
        build_model_artifact=noop,
        extract_artifact_metadata=noop,
        persist_model_artifacts=None,
        build_provenance_metadata=noop,
        build_dataset_controls=noop,
        build_medium_noise_controls=noop,
        build_grouped_evaluation_controls=noop,
        build_training_report=noop,
        persist_training_report=noop,
    )
    return published[0].read_bytes()


def test_medium_persistence_retains_vad_head_only_when_opted_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = _torch_fit(monkeypatch, retain=True)
    probe = np.random.default_rng(5).normal(size=(6, 8)).astype(np.float32)

    unset_bytes = _persist_through_medium_entry(monkeypatch, model, tmp_path / "unset")
    monkeypatch.setenv(_RETAIN_ENV, "false")
    false_bytes = _persist_through_medium_entry(monkeypatch, model, tmp_path / "false")
    monkeypatch.setenv(_RETAIN_ENV, "true")
    kept_bytes = _persist_through_medium_entry(monkeypatch, model, tmp_path / "kept")

    # Unset/false publish exactly what main published: no VAD head at all.
    assert unset_bytes == false_bytes
    assert verify_artifact(unset_bytes).classifier.predict_vad(probe) is None
    kept = verify_artifact(kept_bytes).classifier
    predicted = kept.predict_vad(probe)
    assert predicted is not None and predicted.shape == (6, 3)
    np.testing.assert_array_equal(
        kept.predict(probe), verify_artifact(unset_bytes).classifier.predict(probe)
    )


def test_retained_vad_head_survives_declared_calibration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = _torch_fit(monkeypatch, retain=True)
    x, y, _, _ = _dataset()
    head = retained_vad_head(model)
    assert head is not None
    train = Utterance(1, "train_0", "crema-d", tmp_path / "train.wav", y[0])
    examples: Sequence[tuple[Utterance, tuple[tuple[float, float], ...], np.ndarray]] = [
        (
            Utterance(i + 2, f"dev_{i}", "crema-d", tmp_path / f"dev_{i}.wav", y[i]),
            ((0.0, 1.0),),
            x[i : i + 1],
        )
        for i in range(16)
    ]
    probe = x[:5]

    def _persist(folder: str, vad_head: Any) -> bytes:
        path, calibration = persist_encoder_model(
            model,
            settings=_settings(tmp_path / folder),
            encoder_model_id=default_profile_model_id("medium"),
            train_windows=["train_0"],
            fitted_count=1,
            train_utterances=[train],
            split_digest="a" * 64,
            profile="medium",
            calibration_examples=examples,
            vad_head=vad_head,
        )
        assert calibration is not None
        return path.read_bytes()

    calibrated = verify_artifact(_persist("kept", head))
    plain = verify_artifact(_persist("plain", None))

    assert calibrated.manifest.get("calibration") is not None
    predicted = calibrated.classifier.predict_vad(probe)
    assert predicted is not None
    scaled = model.steps[0][1].transform(probe)
    clf = model.steps[-1][1]
    hidden = np.maximum(scaled @ clf.coefs_[0] + clf.intercepts_[0], 0.0)
    np.testing.assert_allclose(predicted, hidden @ head[0] + head[1], atol=1e-5)
    assert plain.classifier.predict_vad(probe) is None
