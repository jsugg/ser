"""Opt-in auxiliary multi-task supervision wired into the production torch head trainer."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import ser._internal.heads.torch_trainer as trainer_mod
from ser._internal.data.manifest import Utterance, VadTarget
from ser._internal.heads.torch_trainer import (
    TorchHeadConfigError,
    TorchHeadTrainConfig,
    train_torch_mlp_head,
)
from ser._internal.models.artifact_safe import encode_model, verify_artifact
from ser._internal.models.training_execution import (
    TORCH_HEAD_AUX_TASKS_ENV,
    _carve_grouped_early_stop_holdout,
    build_torch_aux_targets,
    resolve_torch_head_aux_tasks,
    run_accurate_profile_training,
    run_medium_profile_training,
)
from ser._internal.models.training_support import WindowMeta
from ser._internal.models.training_types import (
    AccurateTrainingPreparation,
    MediumTrainingPreparation,
    TrainingEvaluation,
)
from ser._internal.runtime.commands import classify_training_exception

_EMOTIONS = ("angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised")
_MAIN_MEDIUM_TORCH_KEYS = {
    "trainer",
    "hidden_layer_sizes",
    "dropout",
    "learning_rate",
    "weight_decay",
    "label_smoothing",
    "noise_std",
    "mixup_alpha",
    "max_epochs",
    "patience",
    "sample_weighting",
    "fit_dtype",
}
_MAIN_ACCURATE_TORCH_KEYS = {
    "trainer",
    "sample_weighting",
    "fit_windows",
    "early_stop_holdout_windows",
}
_ENCODE_KWARGS: dict[str, Any] = {
    "model_id": "aux-head",
    "profile": "fast",
    "feature_version": 3,
    "enabled_features": None,
    "datasets": (),
    "split_ledger_digest": "0" * 64,
    "ser_version": "1.5.0",
    "created_at": "2026-12-06T00:00:00Z",
}


@pytest.fixture(autouse=True)
def _clean_torch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        TORCH_HEAD_AUX_TASKS_ENV,
        "SER_HEAD_TRAINER",
        "SER_SAMPLE_WEIGHTING",
        "SER_TORCH_HEAD_LOGIT_ADJUST_TAU",
        "SER_TORCH_HEAD_ENSEMBLE_SEEDS",
        "SER_TORCH_HEAD_DISTILL_TEMP",
        "SER_TORCH_HEAD_DISTILL_ALPHA",
        "SER_TORCH_HEAD_MAX_EPOCHS",
        "SER_TORCH_HEAD_PATIENCE",
    ):
        monkeypatch.delenv(name, raising=False)


def _utterance(
    index: int,
    *,
    label: str,
    vad: VadTarget | None = None,
    binary_affect: str | None = None,
) -> Utterance:
    return Utterance(
        schema_version=2,
        sample_id=f"utt-{index:03d}",
        corpus="escorpus-pe" if vad is not None else "coraa-ser",
        audio_path=Path(f"/data/utt-{index:03d}.wav"),
        label=label,
        vad=vad,
        binary_affect=binary_affect,
        speaker_id=f"spk-{index:03d}",
        language="es",
    )


@dataclass(frozen=True)
class _Corpus:
    utterances: list[Utterance]
    x_train: np.ndarray
    y_train: list[str]
    train_meta: list[WindowMeta]


def _build_corpus(*, n_utterances: int = 32, windows_per_utterance: int = 3) -> _Corpus:
    """Builds a separable 8-class corpus; column 0 encodes the global window row index."""
    rng = np.random.default_rng(17)
    utterances: list[Utterance] = []
    rows: list[np.ndarray] = []
    labels: list[str] = []
    meta: list[WindowMeta] = []
    for index in range(n_utterances):
        label = _EMOTIONS[index % len(_EMOTIONS)]
        vad: VadTarget | None = None
        affect: str | None = None
        if index % 3 == 0:
            vad = VadTarget(
                valence=round(-0.9 + 0.05 * index, 4),
                arousal=round(0.8 - 0.04 * index, 4),
                dominance=round(-0.5 + 0.03 * index, 4),
            )
        elif index % 3 == 1:
            affect = "neutral" if label == "neutral" else "non_neutral_female"
        utterance = _utterance(index, label=label, vad=vad, binary_affect=affect)
        utterances.append(utterance)
        centre = float(_EMOTIONS.index(label)) * 3.0
        for _ in range(windows_per_utterance):
            row = rng.normal(centre, 0.3, size=6).astype(np.float32)
            row[0] = float(len(rows))
            rows.append(row)
            labels.append(label)
            meta.append(
                WindowMeta(sample_id=utterance.sample_id, corpus=utterance.corpus, language="es")
            )
    return _Corpus(
        utterances=utterances,
        x_train=np.vstack(rows).astype(np.float32),
        y_train=labels,
        train_meta=meta,
    )


def _make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", MLPClassifier(hidden_layer_sizes=(16,), max_iter=5, random_state=42)),
        ]
    )


def _spy_trainer(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    original = trainer_mod.train_torch_mlp_head

    def _spy(**kwargs: Any) -> trainer_mod.TorchHeadTrainResult:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(trainer_mod, "train_torch_mlp_head", _spy)
    return calls


@dataclass(frozen=True)
class _NnSettings:
    hidden_layer_sizes: tuple[int, ...] = (16,)
    random_state: int = 42
    batch_size: int = 32


@dataclass(frozen=True)
class _MediumRuntimeSettings:
    pool_window_size_seconds: float = 1.0
    pool_window_stride_seconds: float = 1.0


@dataclass(frozen=True)
class _MediumTrainingSettings:
    min_window_std: float = 0.0
    max_windows_per_clip: int = 10


@dataclass(frozen=True)
class _ModelsSettings:
    training_report_file: Path


class _Settings:
    def __init__(self, report_file: Path) -> None:
        self.nn = _NnSettings()
        self.medium_runtime = _MediumRuntimeSettings()
        self.medium_training = _MediumTrainingSettings()
        self.models = _ModelsSettings(training_report_file=report_file)


class _SplitMeta:
    split_strategy = "speaker_grouped"


def _run_medium(
    corpus: _Corpus,
    tmp_path: Path,
    *,
    create_classifier: Callable[[], Pipeline] = _make_pipeline,
) -> tuple[dict[str, Any], dict[str, Any], list[Pipeline]]:
    prepared = MediumTrainingPreparation[Utterance, _SplitMeta, WindowMeta, dict[str, int]](
        train_utterances=corpus.utterances,
        test_utterances=[],
        split_metadata=_SplitMeta(),
        model_id="unit-test/xlsr",
        runtime_device="cpu",
        runtime_dtype="float32",
        x_train=corpus.x_train,
        y_train=corpus.y_train,
        train_meta=corpus.train_meta,
        x_test=corpus.x_train[:8],
        y_test=corpus.y_train[:8],
        test_meta=corpus.train_meta[:8],
        train_noise_stats={},
        test_noise_stats={},
    )
    report_kwargs: dict[str, Any] = {}
    artifact_kwargs: dict[str, Any] = {}
    models: list[Pipeline] = []

    def _capture_artifact(**kwargs: Any) -> dict[str, object]:
        artifact_kwargs.update(kwargs)
        return {}

    def _capture_report(**kwargs: Any) -> dict[str, object]:
        report_kwargs.update(kwargs)
        return {}

    def _persist(model: Pipeline, _artifact: dict[str, object]) -> Path:
        models.append(model)
        return tmp_path / "medium.ser"

    run_medium_profile_training(
        prepared=prepared,
        utterances=list(corpus.utterances),
        settings=_Settings(tmp_path / "report.json"),
        logger=logging.getLogger(__name__),
        profile_label="Medium",
        backend_id="hf_xlsr",
        profile_id="medium",
        pooling_strategy="mean_std",
        create_classifier=create_classifier,
        min_support=1,
        evaluate_predictions=lambda **_kwargs: TrainingEvaluation(1.0, 1.0, 1.0, {}),
        attach_grouped_metrics=lambda **_kwargs: {},
        build_model_artifact=_capture_artifact,
        extract_artifact_metadata=lambda _artifact: {},
        persist_model_artifacts=_persist,
        build_provenance_metadata=lambda **_kwargs: {},
        build_dataset_controls=lambda _utterances: {},
        build_medium_noise_controls=lambda **_kwargs: {},
        build_grouped_evaluation_controls=lambda _split: {},
        build_training_report=_capture_report,
        persist_training_report=lambda _report, _path: None,
    )
    return report_kwargs, artifact_kwargs, models


def _run_accurate(corpus: _Corpus, tmp_path: Path) -> tuple[dict[str, Any], list[Pipeline]]:
    prepared = AccurateTrainingPreparation[Utterance, _SplitMeta, WindowMeta](
        train_utterances=corpus.utterances,
        test_utterances=[],
        split_metadata=_SplitMeta(),
        model_id="unit-test/whisper",
        runtime_device="cpu",
        runtime_dtype="float32",
        x_train=corpus.x_train,
        y_train=corpus.y_train,
        train_meta=corpus.train_meta,
        x_test=corpus.x_train[:8],
        y_test=corpus.y_train[:8],
        test_meta=corpus.train_meta[:8],
    )
    report_kwargs: dict[str, Any] = {}
    models: list[Pipeline] = []

    def _capture_report(**kwargs: Any) -> dict[str, object]:
        report_kwargs.update(kwargs)
        return {}

    def _persist(model: Pipeline, _artifact: dict[str, object]) -> Path:
        models.append(model)
        return tmp_path / "accurate.ser"

    run_accurate_profile_training(
        prepared=prepared,
        utterances=list(corpus.utterances),
        settings=_Settings(tmp_path / "report.json"),
        logger=logging.getLogger(__name__),
        profile_label="Accurate",
        backend_id="hf_whisper",
        profile_id="accurate",
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        create_classifier=_make_pipeline,
        min_support=1,
        evaluate_predictions=lambda **_kwargs: TrainingEvaluation(1.0, 1.0, 1.0, {}),
        attach_grouped_metrics=lambda **_kwargs: {},
        build_model_artifact=lambda **_kwargs: {},
        extract_artifact_metadata=lambda _artifact: {},
        persist_model_artifacts=_persist,
        build_provenance_metadata=lambda **_kwargs: {},
        build_dataset_controls=lambda _utterances: {},
        build_grouped_evaluation_controls=lambda _split: {},
        build_training_report=_capture_report,
        persist_training_report=lambda _report, _path: None,
        report_destination=tmp_path / "report.json",
    )
    return report_kwargs, models


def test_resolve_aux_tasks_unset_disables_and_parses_canonical_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert resolve_torch_head_aux_tasks() == ()
    for raw, expected in (
        ("vad", ("vad",)),
        ("binary_affect", ("binary_affect",)),
        ("binary_affect,vad", ("vad", "binary_affect")),
        (" VAD , Binary_Affect ", ("vad", "binary_affect")),
        ("vad,vad", ("vad",)),
    ):
        monkeypatch.setenv(TORCH_HEAD_AUX_TASKS_ENV, raw)
        assert resolve_torch_head_aux_tasks() == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", ",", "vad,", ",binary_affect", "vad,,binary_affect", "valence", "vad,attitude"],
)
def test_resolve_aux_tasks_blank_or_unknown_raises_exit_code_2(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv(TORCH_HEAD_AUX_TASKS_ENV, raw)
    with pytest.raises(TorchHeadConfigError) as exc_info:
        resolve_torch_head_aux_tasks()
    disposition = classify_training_exception(exc_info.value)
    assert disposition.exit_code == 2
    assert disposition.include_traceback is False
    assert TORCH_HEAD_AUX_TASKS_ENV in disposition.message


def test_invalid_aux_env_fails_medium_torch_training_before_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _spy_trainer(monkeypatch)
    monkeypatch.setenv("SER_HEAD_TRAINER", "torch")
    monkeypatch.setenv(TORCH_HEAD_AUX_TASKS_ENV, "vad,unknown")
    with pytest.raises(TorchHeadConfigError, match=TORCH_HEAD_AUX_TASKS_ENV):
        _run_medium(_build_corpus(), tmp_path)
    assert calls == []


def test_aux_targets_align_to_fit_meta_after_holdout_carve() -> None:
    corpus = _build_corpus()
    by_sample = {utt.sample_id: utt for utt in corpus.utterances}
    x_fit, _y_fit, fit_meta, x_val, _y_val, val_ids = _carve_grouped_early_stop_holdout(
        x_train=corpus.x_train,
        y_train=corpus.y_train,
        train_meta=corpus.train_meta,
        train_utterances=corpus.utterances,
    )
    assert x_val is not None and val_ids is not None and fit_meta is not None
    targets, masks = build_torch_aux_targets(
        fit_meta=fit_meta,
        train_utterances=corpus.utterances,
        aux_tasks=("vad", "binary_affect"),
    )
    assert set(targets) == set(masks) == {"vad", "binary_affect"}
    vad, vad_mask = targets["vad"], masks["vad"]
    affect, affect_mask = targets["binary_affect"], masks["binary_affect"]
    assert vad.dtype == np.float32 and vad.shape == (x_fit.shape[0], 3)
    assert affect.dtype == np.float32 and affect.shape == (x_fit.shape[0],)
    assert vad_mask.dtype == np.bool_ and affect_mask.dtype == np.bool_
    assert len(fit_meta) == x_fit.shape[0]

    fit_windows = [meta for meta in fit_meta if isinstance(meta, WindowMeta)]
    assert len(fit_windows) == len(fit_meta)
    held_out = set(val_ids)
    fit_ids = {meta.sample_id for meta in fit_windows}
    assert held_out and not (held_out & fit_ids)
    for row, meta in enumerate(fit_windows):
        sample_id = meta.sample_id
        utterance = by_sample[sample_id]
        assert corpus.train_meta[int(x_fit[row, 0])].sample_id == sample_id
        if utterance.vad is not None:
            assert vad_mask[row]
            assert np.allclose(
                vad[row],
                [utterance.vad.valence, utterance.vad.arousal, utterance.vad.dominance],
            )
        else:
            assert not vad_mask[row] and np.all(vad[row] == 0.0)
        if utterance.binary_affect is not None:
            assert affect_mask[row]
            assert affect[row] == (0.0 if utterance.binary_affect == "neutral" else 1.0)
        else:
            assert not affect_mask[row] and affect[row] == 0.0
    assert int(vad_mask.sum()) > 0 and int(affect_mask.sum()) > 0
    assert set(np.unique(affect[affect_mask]).tolist()) == {0.0, 1.0}


def test_binary_affect_mapping_is_deterministic_and_requested_subset_only() -> None:
    utterances = [
        _utterance(0, label="neutral", binary_affect="neutral"),
        _utterance(1, label="neutral", binary_affect=" NEUTRAL "),
        _utterance(2, label="happy", binary_affect="non_neutral_male"),
        _utterance(3, label="happy", binary_affect="   "),
        _utterance(4, label="sad", vad=VadTarget(0.1, -0.2, 0.3)),
    ]
    meta = [WindowMeta(sample_id=u.sample_id, corpus=u.corpus, language="pt") for u in utterances]
    meta.append(WindowMeta(sample_id="not-in-train", corpus="coraa-ser", language="pt"))
    targets, masks = build_torch_aux_targets(
        fit_meta=meta, train_utterances=utterances, aux_tasks=("binary_affect",)
    )
    assert set(targets) == {"binary_affect"}
    assert targets["binary_affect"].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert masks["binary_affect"].tolist() == [True, True, True, False, False, False]
    assert build_torch_aux_targets(fit_meta=meta, train_utterances=utterances, aux_tasks=()) == (
        {},
        {},
    )


def test_invalid_vad_target_names_offending_utterance() -> None:
    bad = _utterance(0, label="sad", vad=VadTarget(1.5, 0.0, 0.0))
    meta = [WindowMeta(sample_id=bad.sample_id, corpus=bad.corpus, language="es")]
    with pytest.raises(ValueError, match="utt-000"):
        build_torch_aux_targets(fit_meta=meta, train_utterances=[bad], aux_tasks=("vad",))


def test_disabled_default_keeps_main_report_keys_and_model_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SER_HEAD_TRAINER", "torch")
    monkeypatch.setenv("SER_TORCH_HEAD_MAX_EPOCHS", "3")
    corpus = _build_corpus()
    calls = _spy_trainer(monkeypatch)
    report_kwargs, artifact_kwargs, models = _run_medium(corpus, tmp_path)

    assert len(calls) == 1
    assert calls[0]["auxiliary_targets"] is None and calls[0]["auxiliary_masks"] is None
    classifier_controls = report_kwargs["data_controls"]["classifier"]
    assert set(classifier_controls) == _MAIN_MEDIUM_TORCH_KEYS
    assert "torch_head_training" not in report_kwargs["provenance"]
    assert "torch_head_training" not in artifact_kwargs["provenance"]

    # Byte parity with a direct trainer call that never received auxiliary arguments.
    reference_kwargs = {
        key: value
        for key, value in calls[0].items()
        if key not in {"auxiliary_targets", "auxiliary_masks"}
    }
    direct = train_torch_mlp_head(**reference_kwargs)
    assert encode_model(models[0], **_ENCODE_KWARGS) == encode_model(
        direct.pipeline, **_ENCODE_KWARGS
    )

    accurate_report, _ = _run_accurate(corpus, tmp_path)
    assert set(accurate_report["data_controls"]["classifier"]) == _MAIN_ACCURATE_TORCH_KEYS
    assert "torch_head_training" not in accurate_report["provenance"]


def test_aux_env_is_ignored_by_sklearn_trainer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(TORCH_HEAD_AUX_TASKS_ENV, "vad")
    calls = _spy_trainer(monkeypatch)
    report_kwargs, _, _ = _run_medium(_build_corpus(), tmp_path)
    assert calls == []
    assert "aux_tasks" not in report_kwargs["data_controls"]["classifier"]
    assert "torch_head_training" not in report_kwargs["provenance"]


def test_medium_opt_in_passes_fit_aligned_aux_targets_and_records_controls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SER_HEAD_TRAINER", "torch")
    monkeypatch.setenv("SER_TORCH_HEAD_MAX_EPOCHS", "4")
    monkeypatch.setenv(TORCH_HEAD_AUX_TASKS_ENV, "binary_affect,vad")
    corpus = _build_corpus()
    by_sample = {utt.sample_id: utt for utt in corpus.utterances}
    calls = _spy_trainer(monkeypatch)
    report_kwargs, artifact_kwargs, models = _run_medium(corpus, tmp_path)

    assert len(calls) == 1
    call = calls[0]
    x_fit = np.asarray(call["x_train"])
    targets = call["auxiliary_targets"]
    masks = call["auxiliary_masks"]
    assert set(targets) == set(masks) == {"vad", "binary_affect"}
    held_out = set(call["dev_sample_ids"])
    assert held_out
    for row in range(x_fit.shape[0]):
        sample_id = corpus.train_meta[int(x_fit[row, 0])].sample_id
        assert sample_id not in held_out
        utterance = by_sample[sample_id]
        assert bool(masks["vad"][row]) is (utterance.vad is not None)
        assert bool(masks["binary_affect"][row]) is (utterance.binary_affect is not None)
        if utterance.vad is not None:
            assert np.allclose(
                targets["vad"][row],
                [utterance.vad.valence, utterance.vad.arousal, utterance.vad.dominance],
            )

    expected_aux = {
        "aux_tasks": ["vad", "binary_affect"],
        "aux_target_windows": {
            "vad": int(np.count_nonzero(masks["vad"])),
            "binary_affect": int(np.count_nonzero(masks["binary_affect"])),
        },
    }
    classifier_controls = report_kwargs["data_controls"]["classifier"]
    assert set(classifier_controls) == _MAIN_MEDIUM_TORCH_KEYS | set(expected_aux)
    assert {key: classifier_controls[key] for key in expected_aux} == expected_aux
    assert report_kwargs["provenance"]["torch_head_training"] == expected_aux
    assert artifact_kwargs["provenance"]["torch_head_training"] == expected_aux

    # Only the primary 8-class head is exported; aux block travels as .ser provenance metadata.
    fitted = models[0]
    classifier = fitted.named_steps["classifier"]
    assert isinstance(classifier, MLPClassifier)
    assert classifier.coefs_[-1].shape[1] == len(_EMOTIONS)
    raw_ser = encode_model(
        fitted,
        torch_head_training=dict(expected_aux),
        **_ENCODE_KWARGS,
    )
    verified = verify_artifact(raw_ser)
    provenance = verified.manifest["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["torch_head_training"] == expected_aux
    sample = corpus.x_train[:5]
    assert np.allclose(
        verified.classifier.predict_proba(sample), fitted.predict_proba(sample), atol=1e-6
    )


def test_accurate_opt_in_records_compact_aux_controls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SER_HEAD_TRAINER", "torch")
    monkeypatch.setenv("SER_TORCH_HEAD_MAX_EPOCHS", "3")
    monkeypatch.setenv(TORCH_HEAD_AUX_TASKS_ENV, "vad")
    calls = _spy_trainer(monkeypatch)
    report_kwargs, models = _run_accurate(_build_corpus(), tmp_path)

    assert len(calls) == 1 and set(calls[0]["auxiliary_targets"]) == {"vad"}
    vad_windows = int(np.count_nonzero(calls[0]["auxiliary_masks"]["vad"]))
    assert vad_windows > 0
    expected_aux = {"aux_tasks": ["vad"], "aux_target_windows": {"vad": vad_windows}}
    controls = report_kwargs["data_controls"]["classifier"]
    assert set(controls) == _MAIN_ACCURATE_TORCH_KEYS | set(expected_aux)
    assert report_kwargs["provenance"]["torch_head_training"] == expected_aux
    assert models[0].named_steps["classifier"].coefs_[-1].shape[1] == len(_EMOTIONS)


def test_train_torch_mlp_head_uses_aux_heads_and_exports_primary_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ser._internal.heads.multitask_loss as multitask_mod

    corpus = _build_corpus()
    targets, masks = build_torch_aux_targets(
        fit_meta=corpus.train_meta,
        train_utterances=corpus.utterances,
        aux_tasks=("vad", "binary_affect"),
    )
    constructed: list[tuple[str, ...]] = []
    original_loss = multitask_mod.MaskedUncertaintyWeightedLoss

    class _SpyLoss(original_loss):  # type: ignore[misc, valid-type]
        def __init__(self, tasks: Sequence[str], **kwargs: Any) -> None:
            constructed.append(tuple(tasks))
            super().__init__(tasks, **kwargs)

    monkeypatch.setattr(multitask_mod, "MaskedUncertaintyWeightedLoss", _SpyLoss)
    config = TorchHeadTrainConfig(hidden_dims=(16,), max_epochs=4, batch_size=32, seed=3)
    with_aux = train_torch_mlp_head(
        x_train=corpus.x_train,
        y_train=corpus.y_train,
        config=config,
        auxiliary_targets=targets,
        auxiliary_masks=masks,
    )
    without_aux = train_torch_mlp_head(
        x_train=corpus.x_train, y_train=corpus.y_train, config=config
    )
    assert constructed == [("primary_emotion", "vad", "binary_affect")]
    clf_aux = with_aux.pipeline.named_steps["classifier"]
    clf_base = without_aux.pipeline.named_steps["classifier"]
    assert [w.shape for w in clf_aux.coefs_] == [w.shape for w in clf_base.coefs_]
    assert clf_aux.coefs_[-1].shape[1] == len(_EMOTIONS)
    assert not np.allclose(clf_aux.coefs_[0], clf_base.coefs_[0])
    verified = verify_artifact(encode_model(with_aux.pipeline, **_ENCODE_KWARGS))
    assert tuple(str(c) for c in verified.classifier.classes_) == _EMOTIONS


def _one_hot_soft_labels(labels: Sequence[str]) -> np.ndarray:
    classes = sorted(set(labels))
    soft = np.zeros((len(labels), len(classes)), dtype=np.float32)
    for row, label in enumerate(labels):
        soft[row, classes.index(label)] = 1.0
    return soft


def _first_layer(result: trainer_mod.TorchHeadTrainResult) -> np.ndarray:
    return np.asarray(result.pipeline.named_steps["classifier"].coefs_[0])


@pytest.mark.parametrize(
    ("mixup_alpha", "label_smoothing"),
    [(0.0, 0.0), (0.0, 0.1), (0.4, 0.0), (0.4, 0.1)],
)
def test_one_hot_soft_labels_match_hard_label_training(
    mixup_alpha: float, label_smoothing: float
) -> None:
    """One-hot soft targets reproduce hard-label CE, with or without Mixup and smoothing."""
    corpus = _build_corpus()
    config = TorchHeadTrainConfig(
        hidden_dims=(16,),
        max_epochs=4,
        batch_size=32,
        seed=5,
        mixup_alpha=mixup_alpha,
        label_smoothing=label_smoothing,
    )

    hard = train_torch_mlp_head(x_train=corpus.x_train, y_train=corpus.y_train, config=config)
    soft = train_torch_mlp_head(
        x_train=corpus.x_train,
        y_train=corpus.y_train,
        config=config,
        y_soft_train=_one_hot_soft_labels(corpus.y_train),
    )

    assert soft.classes == hard.classes
    np.testing.assert_allclose(_first_layer(soft), _first_layer(hard), atol=1e-4)


def test_genuinely_soft_labels_change_training() -> None:
    """Blended targets train successfully and diverge from one-hot training."""
    corpus = _build_corpus()
    config = TorchHeadTrainConfig(hidden_dims=(16,), max_epochs=4, batch_size=32, seed=5)
    one_hot = _one_hot_soft_labels(corpus.y_train)
    blended = 0.7 * one_hot + 0.3 / one_hot.shape[1]

    soft = train_torch_mlp_head(
        x_train=corpus.x_train, y_train=corpus.y_train, config=config, y_soft_train=blended
    )
    hard = train_torch_mlp_head(x_train=corpus.x_train, y_train=corpus.y_train, config=config)

    assert soft.classes == _EMOTIONS
    assert np.all(np.isfinite(_first_layer(soft)))
    assert not np.allclose(_first_layer(soft), _first_layer(hard))


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda soft: soft[:, :-1], "shape"),
        (lambda soft: soft[:-1], "shape"),
        (lambda soft: soft[:, 0], "shape"),
        (
            lambda soft: np.where(np.arange(soft.size).reshape(soft.shape) == 0, -0.1, soft),
            "non-negative",
        ),
        (lambda soft: soft * 1.5, "sum to 1.0"),
        (lambda soft: np.where(soft == 1.0, np.nan, soft), "finite"),
    ],
)
def test_soft_labels_reject_invalid_arrays(
    mutate: Callable[[np.ndarray], np.ndarray], match: str
) -> None:
    """Malformed soft targets fail before any fitting."""
    corpus = _build_corpus(n_utterances=16, windows_per_utterance=1)

    with pytest.raises(ValueError, match=match):
        train_torch_mlp_head(
            x_train=corpus.x_train,
            y_train=corpus.y_train,
            config=TorchHeadTrainConfig(hidden_dims=(8,), max_epochs=1),
            y_soft_train=mutate(_one_hot_soft_labels(corpus.y_train)),
        )


def test_soft_labels_reject_binary_heads() -> None:
    """Binary heads keep the hard-label sigmoid objective."""
    x = np.random.default_rng(0).normal(size=(8, 4)).astype(np.float32)
    y = ["a", "b"] * 4

    with pytest.raises(ValueError, match="multiclass"):
        train_torch_mlp_head(
            x_train=x,
            y_train=y,
            config=TorchHeadTrainConfig(hidden_dims=(8,), max_epochs=1),
            y_soft_train=_one_hot_soft_labels(y),
        )


def test_soft_labels_tolerate_small_row_sum_drift() -> None:
    """Rows within tolerance are renormalized instead of rejected."""
    corpus = _build_corpus(n_utterances=16, windows_per_utterance=1)
    soft = _one_hot_soft_labels(corpus.y_train) * (1.0 + 5e-4)

    result = train_torch_mlp_head(
        x_train=corpus.x_train,
        y_train=corpus.y_train,
        config=TorchHeadTrainConfig(hidden_dims=(8,), max_epochs=2, batch_size=8),
        y_soft_train=soft,
    )

    assert result.classes == _EMOTIONS


@pytest.mark.parametrize("kind", ["ccc", "mse_ccc"])
def test_vad_ccc_loss_kinds_train_and_change_vad_head(kind: str) -> None:
    """CCC-based VAD objectives train with masked aux rows and alter the retained VAD head."""
    corpus = _build_corpus()
    targets, masks = build_torch_aux_targets(
        fit_meta=corpus.train_meta,
        train_utterances=corpus.utterances,
        aux_tasks=("vad",),
    )

    def _fit(vad_loss_kind: str) -> trainer_mod.TorchHeadTrainResult:
        return train_torch_mlp_head(
            x_train=corpus.x_train,
            y_train=corpus.y_train,
            config=TorchHeadTrainConfig(
                hidden_dims=(16,),
                max_epochs=4,
                batch_size=7,
                seed=3,
                vad_loss_kind=vad_loss_kind,  # type: ignore[arg-type]
            ),
            auxiliary_targets=targets,
            auxiliary_masks=masks,
        )

    result = _fit(kind)
    baseline = _fit("mse")

    assert result.vad_head is not None and baseline.vad_head is not None
    assert np.all(np.isfinite(result.vad_head[0]))
    assert np.all(np.isfinite(_first_layer(result)))
    assert not np.allclose(result.vad_head[0], baseline.vad_head[0])


@pytest.mark.parametrize("soft_labels", [False, True])
def test_multitask_vad_trains_with_primary_mixup(soft_labels: bool) -> None:
    corpus = _build_corpus()
    targets, masks = build_torch_aux_targets(
        fit_meta=corpus.train_meta,
        train_utterances=corpus.utterances,
        aux_tasks=("vad",),
    )
    one_hot = _one_hot_soft_labels(corpus.y_train)
    soft = 0.7 * one_hot + 0.3 / one_hot.shape[1] if soft_labels else None

    def fit(mixup_alpha: float) -> trainer_mod.TorchHeadTrainResult:
        return train_torch_mlp_head(
            x_train=corpus.x_train,
            y_train=corpus.y_train,
            config=TorchHeadTrainConfig(
                hidden_dims=(16,),
                max_epochs=4,
                batch_size=7,
                seed=3,
                mixup_alpha=mixup_alpha,
                vad_loss_kind="mse_ccc",
            ),
            auxiliary_targets=targets,
            auxiliary_masks=masks,
            y_soft_train=soft,
        )

    result = fit(0.2)
    baseline = fit(0.0)

    assert result.vad_head is not None and baseline.vad_head is not None
    for weights in (*result.pipeline.named_steps["classifier"].coefs_, *result.vad_head):
        assert np.isfinite(weights).all()
    assert not np.allclose(_first_layer(result), _first_layer(baseline))
    assert not np.allclose(result.vad_head[0], baseline.vad_head[0])


def test_multitask_mixup_excludes_auxiliary_only_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    trunk_inputs: list[np.ndarray] = []
    original_forward = torch.nn.Sequential.forward

    def capture_inputs(trunk: torch.nn.Sequential, inputs: torch.Tensor) -> torch.Tensor:
        if trunk.training:
            trunk_inputs.append(inputs.detach().numpy().copy())
        return original_forward(trunk, inputs)

    monkeypatch.setattr(torch.nn.Sequential, "forward", capture_inputs)
    x = np.array([[0, 3], [1, 1], [3, 0], [1e4, 1e4], [-1e4, -1e4], [1e4, -1e4]], np.float32)
    primary_mask = np.array([True, True, True, False, False, False])
    vad_targets = np.random.default_rng(5).random((len(x), 3)).astype(np.float32)
    seed = 8
    alpha = 0.2

    def fit(mixup_alpha: float) -> None:
        train_torch_mlp_head(
            x_train=x,
            y_train=["a", "b", "c", "placeholder", "placeholder", "placeholder"],
            config=TorchHeadTrainConfig(
                hidden_dims=(8,),
                max_epochs=1,
                batch_size=len(x),
                seed=seed,
                noise_std=0.1,
                mixup_alpha=mixup_alpha,
                vad_loss_kind="mse_ccc",
            ),
            auxiliary_targets={"vad": vad_targets},
            auxiliary_masks={"vad": np.array([True, False, True, True, True, True])},
            primary_mask=primary_mask,
        )

    fit(0.0)
    (clean,) = trunk_inputs
    trunk_inputs.clear()
    fit(alpha)
    assert len(trunk_inputs) == 2
    mixed, auxiliary = trunk_inputs

    rng = np.random.default_rng(seed)
    batch_order = rng.permutation(len(x))
    primary = np.flatnonzero(primary_mask[batch_order])
    lam = float(rng.beta(alpha, alpha))
    partners = primary[rng.permutation(len(primary))]
    assert np.any(partners != primary)
    np.testing.assert_array_equal(auxiliary, clean)
    np.testing.assert_allclose(mixed[primary], lam * clean[primary] + (1.0 - lam) * clean[partners])


def test_default_vad_loss_kind_is_mse() -> None:
    """The default keeps the pre-existing MSE VAD objective."""
    assert TorchHeadTrainConfig().vad_loss_kind == "mse"


def test_invalid_vad_loss_kind_raises_config_error() -> None:
    """Unknown VAD objectives surface as configuration errors."""
    corpus = _build_corpus(n_utterances=16, windows_per_utterance=1)

    with pytest.raises(TorchHeadConfigError, match="vad_loss_kind"):
        train_torch_mlp_head(
            x_train=corpus.x_train,
            y_train=corpus.y_train,
            config=TorchHeadTrainConfig(vad_loss_kind="invalid"),  # type: ignore[arg-type]
        )
