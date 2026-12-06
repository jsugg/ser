"""End-to-end: manifest with auxiliary-only rows -> masked torch trainer -> primary-only `.ser`."""

from __future__ import annotations

import dataclasses
import json
import logging
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import ser._internal.data.data_loader as dl
import ser._internal.heads.multitask_loss as multitask_mod
import ser._internal.heads.torch_trainer as trainer_mod
import ser._internal.models.training_execution as execution_mod
import ser._internal.models.training_reporting as reporting_mod
import ser.config as config
from ser._internal.config.schema import default_profile_model_id
from ser._internal.data.manifest import Utterance, VadTarget, partition_auxiliary_only_utterances
from ser._internal.heads.torch_trainer import TorchHeadTrainConfig, train_torch_mlp_head
from ser._internal.models.artifact_persistence import persist_training_report
from ser._internal.models.artifact_safe import encode_model, verify_artifact
from ser._internal.models.auxiliary_only_preparation import prepare_auxiliary_only_features
from ser._internal.models.training_execution import (
    TORCH_HEAD_AUX_TASKS_ENV,
    run_medium_profile_training,
    torch_aux_training_active,
)
from ser._internal.models.training_orchestration import training_operation_scope
from ser._internal.models.training_readiness import TrainingOperation
from ser._internal.models.training_support import WindowMeta
from ser._internal.models.training_types import (
    AuxiliaryOnlyFeatures,
    MediumTrainingPreparation,
    TrainingEvaluation,
)
from ser.config import AppConfig
from ser.runtime.schema import ARTIFACT_SCHEMA_VERSION

_EMOTIONS = ("angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised")
_RAVDESS_CODES = dict(zip(("01", "02", "03", "04", "05", "06", "07", "08"), _EMOTIONS, strict=True))
_TRAIN_SPEAKERS = ("s0", "s1", "s2", "s3")
_TEST_SPEAKER = "s4"
_WINDOWS = 2
_DIM = 6
_N_ESCORPUS = 6
_N_CORAA = 6
_CREATED_AT = "2026-12-06T00:00:00Z"
_ENCODE_KWARGS: dict[str, Any] = {
    "model_id": "aux-only-e2e",
    "profile": "medium",
    "encoder_model_id": default_profile_model_id("medium"),
    "pooling_strategy": "mean_std",
    "feature_version": 3,
    "enabled_features": None,
    "datasets": (),
    "split_ledger_digest": "0" * 64,
    "ser_version": "1.5.0",
    "created_at": _CREATED_AT,
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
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
        "SER_ALLOWED_LABELS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SER_HEAD_TRAINER", "torch")
    monkeypatch.setenv("SER_TORCH_HEAD_MAX_EPOCHS", "4")


# --- fixture manifest -------------------------------------------------------------------------


def _manifest_rows(*, include_auxiliary: bool) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for speaker in (*_TRAIN_SPEAKERS, _TEST_SPEAKER):
        for emotion in _EMOTIONS:
            rows.append(
                {
                    "sample_id": f"ravdess:{speaker}-{emotion}",
                    "corpus": "ravdess",
                    "audio_path": f"{speaker}-{emotion}.wav",
                    "label": emotion,
                    "speaker_id": f"ravdess:{speaker}",
                    "language": "en",
                }
            )
    # A labelled CORAA test row whose speaker also has an auxiliary-only train row.
    rows.append(
        {
            "schema_version": 2,
            "sample_id": "coraa-ser:shared-test",
            "corpus": "coraa-ser",
            "audio_path": "shared-test.wav",
            "label": "neutral",
            "binary_affect": "neutral",
            "speaker_id": "coraa-ser:shared",
            "language": "pt",
        }
    )
    if not include_auxiliary:
        return rows
    for index in range(_N_ESCORPUS):
        rows.append(
            {
                "schema_version": 2,
                "sample_id": f"escorpus-pe:e{index}",
                "corpus": "escorpus-pe",
                "audio_path": f"e{index}.wav",
                "vad": {
                    "valence": round(-1.0 + 0.4 * index, 2),
                    "arousal": round(1.0 - 0.3 * index, 2),
                    "dominance": 0.5 if index % 2 else -0.5,
                },
                "speaker_id": f"escorpus-pe:e{index}",
                "language": "es",
            }
        )
    for index in range(_N_CORAA):
        rows.append(
            {
                "schema_version": 2,
                "sample_id": f"coraa-ser:c{index}",
                "corpus": "coraa-ser",
                "audio_path": f"c{index}.wav",
                "binary_affect": "neutral" if index % 2 == 0 else "non_neutral",
                "speaker_id": f"coraa-ser:c{index}",
                "language": "pt",
            }
        )
    rows.extend(
        [
            {
                "schema_version": 2,
                "sample_id": "coraa-ser:shared-train",
                "corpus": "coraa-ser",
                "audio_path": "shared-train.wav",
                "binary_affect": "non_neutral",
                "speaker_id": "coraa-ser:shared",
                "language": "pt",
            },
            {
                "schema_version": 2,
                "sample_id": "escorpus-pe:declared-test",
                "corpus": "escorpus-pe",
                "audio_path": "declared-test.wav",
                "vad": {"valence": 0.0, "arousal": 0.0, "dominance": 0.0},
                "split": "test",
                "language": "es",
            },
        ]
    )
    return rows


def _load_fixture(
    tmp_path: Path, *, include_auxiliary: bool
) -> tuple[list[Utterance], list[Utterance]]:
    manifest = tmp_path / f"manifest-{include_auxiliary}.jsonl"
    manifest.write_text(
        "".join(
            json.dumps(row) + "\n" for row in _manifest_rows(include_auxiliary=include_auxiliary)
        ),
        encoding="utf-8",
    )
    settings = SimpleNamespace(
        emotions=_RAVDESS_CODES,
        feature_flags=config.FeatureFlags(),
        audio_read=config.AudioReadConfig(),
        dataset=SimpleNamespace(
            glob_pattern="unused", folder=Path("unused"), manifest_paths=(manifest,)
        ),
        models=SimpleNamespace(num_cores=1, folder=Path("unused/models")),
        data_loader=SimpleNamespace(max_workers=1, max_failed_file_ratio=0.5),
        training=SimpleNamespace(test_size=0.5, random_state=42, stratify_split=True),
        default_language="en",
    )
    loaded = dl.load_utterances(
        settings=cast(AppConfig, settings),
        allow_prepare=False,
        include_auxiliary_only=torch_aux_training_active(),
    )
    assert loaded is not None
    return partition_auxiliary_only_utterances(loaded)


def _features(utterance: Utterance) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(utterance.sample_id.encode()))
    if utterance.label in _EMOTIONS and utterance.corpus == "ravdess":
        centre = float(_EMOTIONS.index(utterance.label)) * 3.0
        return rng.normal(centre, 0.4, size=(_WINDOWS, _DIM))
    return rng.normal(4.0, 2.5, size=(_WINDOWS, _DIM))


def _build_matrix(rows: Sequence[Utterance]) -> tuple[np.ndarray, list[str], list[WindowMeta]]:
    blocks: list[np.ndarray] = []
    labels: list[str] = []
    meta: list[WindowMeta] = []
    for utterance in rows:
        blocks.append(_features(utterance))
        labels.extend([utterance.require_label()] * _WINDOWS)
        language = utterance.language or "unknown"
        meta.extend([WindowMeta(utterance.sample_id, utterance.corpus, language)] * _WINDOWS)
    return np.vstack(blocks), labels, meta


# --- harness ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _NnSettings:
    hidden_layer_sizes: tuple[int, ...] = (16,)
    random_state: int = 42
    batch_size: int = 16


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


@dataclass
class _Run:
    model_bytes: bytes
    report: dict[str, Any]
    artifact: dict[str, Any]
    trainer_calls: list[dict[str, Any]]
    aux_loss_by_task: dict[str, list[float]] = field(default_factory=dict)
    aux_trunk_grad_by_task: dict[str, list[float]] = field(default_factory=dict)
    aux_only_ids: frozenset[str] = frozenset()


@dataclass
class _Instruments:
    trunk_weights: list[torch.Tensor] = field(default_factory=list)
    aux_loss_by_task: dict[str, list[float]] = field(default_factory=dict)
    aux_trunk_grad_by_task: dict[str, list[float]] = field(default_factory=dict)


def _instrument(monkeypatch: pytest.MonkeyPatch) -> _Instruments:
    """Records, per batch, each aux task's loss on auxiliary-only rows and its trunk gradient."""
    record = _Instruments()
    original_adamw = torch.optim.AdamW
    original_loss = multitask_mod.MaskedUncertaintyWeightedLoss

    def _spy_adamw(params: Any, *args: Any, **kwargs: Any) -> torch.optim.Optimizer:
        param_list = list(params)
        record.trunk_weights.append(param_list[0])
        return original_adamw(param_list, *args, **kwargs)

    class _SpyLoss(original_loss):  # type: ignore[misc, valid-type]
        def forward(
            self, losses: Mapping[str, torch.Tensor], masks: Mapping[str, torch.Tensor]
        ) -> torch.Tensor:
            aux_only = ~masks["primary_emotion"].to(dtype=torch.bool)
            for task, task_losses in losses.items():
                if task == "primary_emotion":
                    continue
                active = masks[task].to(dtype=torch.bool) & aux_only
                if not bool(torch.any(active)):
                    continue
                value = task_losses[active].mean()
                weighted_aux_loss = super().forward({task: task_losses}, {task: active})
                (grad,) = torch.autograd.grad(
                    weighted_aux_loss,
                    record.trunk_weights[-1],
                    retain_graph=True,
                    allow_unused=True,
                )
                record.aux_loss_by_task.setdefault(task, []).append(float(value.detach()))
                record.aux_trunk_grad_by_task.setdefault(task, []).append(
                    0.0 if grad is None else float(grad.abs().sum())
                )
            return cast(torch.Tensor, super().forward(losses, masks))

    monkeypatch.setattr(torch.optim, "AdamW", _spy_adamw)
    monkeypatch.setattr(multitask_mod, "MaskedUncertaintyWeightedLoss", _SpyLoss)
    return record


def _spy_trainer(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    original = trainer_mod.train_torch_mlp_head

    def _spy(**kwargs: Any) -> trainer_mod.TorchHeadTrainResult:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(trainer_mod, "train_torch_mlp_head", _spy)
    return calls


def _make_pipeline() -> Pipeline:
    return Pipeline(
        [("scaler", StandardScaler()), ("classifier", MLPClassifier(hidden_layer_sizes=(16,)))]
    )


def _train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, include_auxiliary: bool) -> _Run:
    primary, auxiliary = _load_fixture(tmp_path, include_auxiliary=include_auxiliary)
    speaker = {u.sample_id: (u.speaker_id or "").split(":", 1)[-1] for u in primary}
    train_utts = [u for u in primary if speaker[u.sample_id] in _TRAIN_SPEAKERS]
    test_utts = [u for u in primary if u not in train_utts]
    x_train, y_train, train_meta = _build_matrix(train_utts)
    x_test, y_test, test_meta = _build_matrix(test_utts)

    with training_operation_scope(TrainingOperation()) as state:
        state.auxiliary_only_utterances = tuple(auxiliary)
        auxiliary_only = prepare_auxiliary_only_features(
            plan_active=False,
            ensure_consents=lambda _rows: None,
            build_features=lambda rows: (
                _features(rows[0]),
                [WindowMeta(rows[0].sample_id, rows[0].corpus, rows[0].language or "")] * _WINDOWS,
            ),
            logger=logging.getLogger(__name__),
        )
    prepared = MediumTrainingPreparation[Utterance, _SplitMeta, WindowMeta, dict[str, int]](
        train_utterances=train_utts,
        test_utterances=test_utts,
        split_metadata=_SplitMeta(),
        model_id="unit-test/xlsr",
        runtime_device="cpu",
        runtime_dtype="float32",
        x_train=x_train,
        y_train=y_train,
        train_meta=train_meta,
        x_test=x_test,
        y_test=y_test,
        test_meta=test_meta,
        train_noise_stats={},
        test_noise_stats={},
        auxiliary_only=auxiliary_only,
    )
    artifact: dict[str, Any] = {}
    blobs: list[bytes] = []

    def _capture_artifact(**kwargs: Any) -> dict[str, object]:
        artifact.update(kwargs)
        return {}

    def _persist(model: Pipeline, _artifact: dict[str, object]) -> Path:
        provenance = cast(dict[str, Any], artifact["provenance"])
        block = provenance.get("torch_head_training")
        blobs.append(encode_model(model, torch_head_training=block, **_ENCODE_KWARGS))
        path = tmp_path / "model.ser"
        path.write_bytes(blobs[-1])
        return path

    monkeypatch.setattr(
        reporting_mod,
        "datetime",
        SimpleNamespace(now=lambda **_: datetime.fromisoformat(_CREATED_AT)),
    )
    report_path = tmp_path / "report.json"
    with monkeypatch.context() as probes:
        calls = _spy_trainer(probes)
        instruments = _instrument(probes)
        run_medium_profile_training(
            prepared=prepared,
            utterances=list(primary),
            settings=_Settings(report_path),
            logger=logging.getLogger(__name__),
            profile_label="Medium",
            backend_id="hf_xlsr",
            profile_id="medium",
            pooling_strategy="mean_std",
            create_classifier=_make_pipeline,
            min_support=1,
            evaluate_predictions=lambda **kwargs: TrainingEvaluation(
                float(np.mean(np.asarray(kwargs["y_true"]) == np.asarray(kwargs["y_pred"]))),
                0.0,
                0.0,
                {},
            ),
            attach_grouped_metrics=lambda **_kwargs: {},
            build_model_artifact=_capture_artifact,
            extract_artifact_metadata=lambda _artifact: {"profile": "medium"},
            persist_model_artifacts=_persist,
            build_provenance_metadata=lambda **_kwargs: {},
            build_dataset_controls=lambda rows: {"utterances": len(rows)},
            build_medium_noise_controls=lambda **_kwargs: {},
            build_grouped_evaluation_controls=lambda _split: {},
            build_training_report=partial(
                reporting_mod.build_training_report,
                dataset_glob_pattern="*.wav",
                artifact_version=1,
                artifact_schema_version=ARTIFACT_SCHEMA_VERSION,
                globber=lambda _: [],
            ),
            persist_training_report=persist_training_report,
        )
    return _Run(
        model_bytes=blobs[-1],
        report=json.loads(report_path.read_text(encoding="utf-8")),
        artifact=artifact,
        trainer_calls=calls,
        aux_loss_by_task=instruments.aux_loss_by_task,
        aux_trunk_grad_by_task=instruments.aux_trunk_grad_by_task,
        aux_only_ids=frozenset(u.sample_id for u in auxiliary),
    )


@pytest.fixture
def aux_tasks_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(TORCH_HEAD_AUX_TASKS_ENV, "vad,binary_affect")
    yield


def _assert_auxiliary_rows_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Run:
    run = _train(tmp_path, monkeypatch, include_auxiliary=True)
    assert len(run.trainer_calls) == 1
    call = run.trainer_calls[0]
    mask = call["primary_mask"]
    y_fit = list(call["y_train"])
    aux_windows = (_N_ESCORPUS + _N_CORAA) * _WINDOWS

    # Train-only: auxiliary rows are never dev/early-stop or test rows.
    assert run.aux_only_ids == {
        *(f"escorpus-pe:e{i}" for i in range(_N_ESCORPUS)),
        *(f"coraa-ser:c{i}" for i in range(_N_CORAA)),
        "coraa-ser:shared-train",
    }, "loader must drop declared non-train auxiliary rows"
    assert not set(call["dev_sample_ids"]) & run.aux_only_ids
    assert set(call["y_dev"]) <= set(_EMOTIONS)
    assert run.report["dataset_effective_samples"] == (5 * len(_EMOTIONS) + 1) * _WINDOWS

    # Primary mask isolates appended rows; primary class set and weights ignore them.
    assert mask is not None and mask.dtype == np.bool_
    assert int(np.count_nonzero(~mask)) == aux_windows
    assert {y_fit[i] for i in np.flatnonzero(mask)} == set(_EMOTIONS)
    for task, task_mask in call["auxiliary_masks"].items():
        assert task_mask.shape == mask.shape, task
    covered = call["auxiliary_masks"]["vad"] | call["auxiliary_masks"]["binary_affect"]
    assert bool(np.all(covered[~mask]))

    # Labels of auxiliary-only rows never reach primary loss, priors or classes.
    monkeypatch.setattr(execution_mod, "_AUX_ONLY_PRIMARY_PLACEHOLDER", "angry")
    relabelled = _train(tmp_path / "relabelled", monkeypatch, include_auxiliary=True)
    assert (
        relabelled.model_bytes == run.model_bytes
    ), "auxiliary-only labels leaked into the primary head"

    # (1) Auxiliary loss is non-zero and its gradient reaches the shared trunk.
    for task in ("vad", "binary_affect"):
        assert run.aux_loss_by_task.get(task), task
        assert max(run.aux_loss_by_task[task]) > 0.0, task
        assert max(run.aux_trunk_grad_by_task[task]) > 0.0, task

    # (2) The exported artifact carries only the 8-class primary head.
    verified = verify_artifact(run.model_bytes)
    assert tuple(str(c) for c in verified.classifier.classes_) == _EMOTIONS
    probe = np.random.default_rng(0).normal(4.0, 3.0, size=(5, _DIM))
    assert verified.classifier.logits(probe).shape == (5, len(_EMOTIONS))
    assert verified.classifier.predict_proba(probe).shape == (5, len(_EMOTIONS))

    controls = run.report["data_controls"]["classifier"]
    assert controls["aux_only_windows"] == aux_windows
    assert controls["aux_only_sources"]["escorpus-pe"]["utterances"] == _N_ESCORPUS
    assert controls["aux_only_sources"]["coraa-ser"]["utterances"] == _N_CORAA
    assert controls["aux_only_excluded_utterances"]["speaker_overlap"] == 1
    assert run.report["provenance"]["torch_head_training"] == {
        key: controls[key]
        for key in (
            "aux_tasks",
            "aux_target_windows",
            "aux_only_windows",
            "aux_only_sources",
            "aux_only_excluded_utterances",
        )
    }

    return run


def test_manifest_aux_only_rows_supervise_trunk_and_export_primary_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aux_tasks_on: None
) -> None:
    (tmp_path / "relabelled").mkdir()
    _assert_auxiliary_rows_isolated(tmp_path, monkeypatch)


def test_seeded_inverted_mask_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aux_tasks_on: None
) -> None:
    (tmp_path / "relabelled").mkdir()
    original = execution_mod._append_auxiliary_only_rows

    def _inverted(**kwargs: Any) -> Any:
        rows = original(**kwargs)
        assert rows.primary_mask is not None
        return dataclasses.replace(rows, primary_mask=~rows.primary_mask)

    monkeypatch.setattr(execution_mod, "_append_auxiliary_only_rows", _inverted)
    with pytest.raises(ValueError, match="must carry at least one auxiliary target"):
        _assert_auxiliary_rows_isolated(tmp_path, monkeypatch)


def test_seeded_leak_into_primary_loss_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aux_tasks_on: None
) -> None:
    # The trainer receives the mask but ignores it, so auxiliary-only rows train the primary head
    # on their placeholder label. A real class keeps that head exportable; only the
    # label-invariance check ("sad" vs "angry" placeholders must give identical bytes) catches it.
    (tmp_path / "relabelled").mkdir()
    monkeypatch.setattr(execution_mod, "_AUX_ONLY_PRIMARY_PLACEHOLDER", "sad")
    original = trainer_mod.train_torch_mlp_head

    def _ignores_mask(**kwargs: Any) -> trainer_mod.TorchHeadTrainResult:
        return original(**{**kwargs, "primary_mask": None})

    monkeypatch.setattr(trainer_mod, "train_torch_mlp_head", _ignores_mask)
    with pytest.raises(AssertionError, match="leaked into the primary head"):
        _assert_auxiliary_rows_isolated(tmp_path, monkeypatch)


def test_hierarchical_weights_exclude_auxiliary_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aux_tasks_on: None
) -> None:
    monkeypatch.setenv("SER_SAMPLE_WEIGHTING", "hierarchical")
    original = execution_mod.window_sample_weights
    weighted_ids: list[str] = []

    def _record_weights(**kwargs: Any) -> Any:
        weighted_ids.extend(kwargs["sample_ids"])
        return original(**kwargs)

    monkeypatch.setattr(execution_mod, "window_sample_weights", _record_weights)
    run = _train(tmp_path, monkeypatch, include_auxiliary=True)
    call = run.trainer_calls[0]
    mask = call["primary_mask"]
    weights = call["sample_weight"]
    assert len(weighted_ids) == int(mask.sum())
    assert set(weighted_ids).isdisjoint(run.aux_only_ids)
    assert np.all(weights[mask] > 0) and np.all(weights[~mask] == 0)


def test_unset_aux_tasks_matches_primary_only_bytes_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "with").mkdir()
    (tmp_path / "without").mkdir()
    with_aux_rows = _train(tmp_path / "with", monkeypatch, include_auxiliary=True)
    primary_only = _train(tmp_path / "without", monkeypatch, include_auxiliary=False)

    assert with_aux_rows.aux_only_ids == frozenset()
    assert with_aux_rows.model_bytes == primary_only.model_bytes
    assert with_aux_rows.report == primary_only.report
    without_model = [
        {key: value for key, value in run.artifact.items() if key != "model"}
        for run in (with_aux_rows, primary_only)
    ]
    assert without_model[0] == without_model[1]
    call = with_aux_rows.trainer_calls[0]
    assert call["primary_mask"] is None
    assert call["auxiliary_targets"] is None and call["auxiliary_masks"] is None
    assert "torch_head_training" not in with_aux_rows.report["provenance"]
    assert not any(
        key.startswith("aux_") for key in with_aux_rows.report["data_controls"]["classifier"]
    )

    # Main's trainer signature (no primary_mask) reproduces the same bytes for the same seed.
    reference = {key: value for key, value in call.items() if key != "primary_mask"}
    direct = train_torch_mlp_head(**reference)
    block = cast(dict[str, Any], primary_only.artifact["provenance"]).get("torch_head_training")
    assert encode_model(direct.pipeline, torch_head_training=block, **_ENCODE_KWARGS) == (
        primary_only.model_bytes
    )


def test_inactive_aux_env_ignores_auxiliary_rows_in_state(tmp_path: Path) -> None:
    row = Utterance(
        schema_version=2,
        sample_id="coraa-ser:x",
        corpus="coraa-ser",
        audio_path=tmp_path / "x.wav",
        label=None,
        binary_affect="neutral",
    )
    with training_operation_scope(TrainingOperation()) as state:
        state.auxiliary_only_utterances = (row,)
        assert (
            prepare_auxiliary_only_features(
                plan_active=True,
                ensure_consents=lambda _rows: pytest.fail("consent gate must not run"),
                build_features=lambda _rows: pytest.fail("must not encode"),
                logger=logging.getLogger(__name__),
            )
            is None
        )


def test_aux_rows_with_prepared_plan_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aux_tasks_on: None
) -> None:
    row = Utterance(
        schema_version=2,
        sample_id="coraa-ser:x",
        corpus="coraa-ser",
        audio_path=tmp_path / "x.wav",
        label=None,
        binary_affect="neutral",
    )
    with training_operation_scope(TrainingOperation()) as state:
        state.auxiliary_only_utterances = (row,)
        with pytest.raises(trainer_mod.TorchHeadConfigError, match="prepared feature plan"):
            prepare_auxiliary_only_features(
                plan_active=True,
                ensure_consents=lambda _rows: None,
                build_features=lambda _rows: pytest.fail("must not encode"),
                logger=logging.getLogger(__name__),
            )


def test_aux_rows_pass_consent_gate_and_skip_failed_encodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aux_tasks_on: None
) -> None:
    monkeypatch.setenv(TORCH_HEAD_AUX_TASKS_ENV, "binary_affect")
    rows = (
        Utterance(
            2,
            "escorpus-pe:vad",
            "escorpus-pe",
            tmp_path / "vad.wav",
            None,
            vad=VadTarget(0.0, 0.0, 0.0),
        ),
        *(
            Utterance(
                schema_version=2,
                sample_id=f"coraa-ser:{name}",
                corpus="coraa-ser",
                audio_path=tmp_path / f"{name}.wav",
                label=None,
                binary_affect="neutral",
            )
            for name in ("ok", "broken")
        ),
    )
    consented: list[list[str]] = []

    def _build(batch: list[Utterance]) -> tuple[np.ndarray, list[object]]:
        if batch[0].sample_id.endswith("broken"):
            raise OSError("unreadable")
        assert batch[0].label is not None  # feature builders never see a missing label
        return np.ones((1, _DIM)), [WindowMeta(batch[0].sample_id, "coraa-ser", "pt")]

    with training_operation_scope(TrainingOperation()) as state:
        state.auxiliary_only_utterances = rows
        features = prepare_auxiliary_only_features(
            plan_active=False,
            ensure_consents=lambda batch: consented.append([u.sample_id for u in batch]),
            build_features=_build,
            logger=logging.getLogger(__name__),
        )
    assert consented == [["coraa-ser:ok", "coraa-ser:broken"]]
    assert isinstance(features, AuxiliaryOnlyFeatures)
    assert [cast(Utterance, u).label for u in features.utterances] == [None]
    assert features.skipped_sample_ids == ("coraa-ser:broken",)


# --- trainer-level primary mask contract ------------------------------------------------------


def _trainer_inputs() -> (
    tuple[np.ndarray, list[str], np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]
):
    rng = np.random.default_rng(5)
    labels = [_EMOTIONS[i % len(_EMOTIONS)] for i in range(48)]
    x_primary = np.vstack([rng.normal(_EMOTIONS.index(y) * 3.0, 0.4, size=_DIM) for y in labels])
    x_aux = rng.normal(4.0, 2.0, size=(16, _DIM))
    x = np.vstack([x_primary, x_aux]).astype(np.float32)
    mask = np.concatenate([np.ones(48, dtype=np.bool_), np.zeros(16, dtype=np.bool_)])
    affect = np.zeros(64, dtype=np.float32)
    affect[48::2] = 1.0
    affect_mask = ~mask
    return x, labels, mask, {"binary_affect": affect}, {"binary_affect": affect_mask}


def test_trainer_priors_and_classes_ignore_masked_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    x, labels, mask, targets, masks = _trainer_inputs()
    seen: list[np.ndarray] = []
    original = trainer_mod._compute_log_class_priors

    def _spy(y_idx: np.ndarray, n_classes: int) -> Any:
        seen.append(np.asarray(y_idx).copy())
        return original(y_idx, n_classes)

    monkeypatch.setattr(trainer_mod, "_compute_log_class_priors", _spy)
    config = TorchHeadTrainConfig(hidden_dims=(8,), max_epochs=2, logit_adjust_tau=1.0, seed=1)
    result = train_torch_mlp_head(
        x_train=x,
        y_train=[*labels, *(["surprised"] * 16)],
        config=config,
        auxiliary_targets=targets,
        auxiliary_masks=masks,
        primary_mask=mask,
    )
    assert result.classes == _EMOTIONS
    assert len(seen) == 1 and len(seen[0]) == 48
    assert np.bincount(seen[0], minlength=8).tolist() == [6] * 8
    np.testing.assert_allclose(
        result.pipeline.named_steps["scaler"].mean_, x[mask].mean(axis=0, dtype=np.float64)
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda m, am: (m[:-1], am), "aligned"),
        (lambda m, am: (np.zeros_like(m), am), "at least one primary"),
        (
            lambda m, am: (m, {"binary_affect": np.zeros_like(am["binary_affect"])}),
            "auxiliary target",
        ),
    ],
)
def test_trainer_rejects_invalid_primary_masks(mutate: Any, message: str) -> None:
    x, labels, mask, targets, masks = _trainer_inputs()
    bad_mask, bad_masks = mutate(mask, masks)
    with pytest.raises(ValueError, match=message):
        train_torch_mlp_head(
            x_train=x,
            y_train=[*labels, *([""] * 16)],
            config=TorchHeadTrainConfig(hidden_dims=(8,), max_epochs=1),
            auxiliary_targets=targets,
            auxiliary_masks=bad_masks,
            primary_mask=bad_mask,
        )
