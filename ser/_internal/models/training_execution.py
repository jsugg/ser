"""Training execution and reporting helpers extracted from training orchestration."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, Protocol, TypeVar, cast

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from ser._internal.data.test_only_datasets import (
    test_only_marker,
    train_on_test_only_datasets,
)
from ser._internal.models.training_inventory import capture_early_stopping
from ser._internal.models.training_orchestration import build_training_robustness_provenance
from ser._internal.models.training_preparation import can_early_stop
from ser._internal.models.training_types import (
    AccurateTrainingPreparation,
    AuxiliaryOnlyFeatures,
    MediumTrainingPreparation,
    MediumTrainingSettingsLike,
    PersistedArtifactsLike,
    ProfileTrainingExecution,
    SplitMetadataLike,
    TrainingEvaluation,
)
from ser._internal.models.utterance_sampling import window_sample_weights

_UtteranceT = TypeVar("_UtteranceT")
_MetaT = TypeVar("_MetaT")
_NoiseStatsT = TypeVar("_NoiseStatsT")
_ModelT = TypeVar("_ModelT")
_PersistedArtifactsT = TypeVar("_PersistedArtifactsT")
_SplitMetaWithStrategyT = TypeVar(
    "_SplitMetaWithStrategyT",
    bound=SplitMetadataLike,
)


class _PredictableModel(Protocol):
    """Structural contract for classifiers exposing fit/predict methods."""

    def fit(
        self,
        x_train: np.ndarray,
        y_train: Sequence[str],
    ) -> object | None:
        """Fits one model on the provided labels."""
        ...

    def predict(self, x_test: np.ndarray) -> Sequence[object]:
        """Predicts labels for one feature matrix."""
        ...


def execute_profile_training(
    *,
    create_classifier: Callable[[], _ModelT],
    fit_model: Callable[[_ModelT, np.ndarray, Sequence[str]], object | None],
    predict_model: Callable[[_ModelT, np.ndarray], Sequence[str]],
    x_train: np.ndarray,
    y_train: Sequence[str],
    x_test: np.ndarray,
    y_test: Sequence[str],
    test_meta: Sequence[_MetaT],
    min_support: int,
    evaluate_predictions: Callable[[list[str], list[str]], TrainingEvaluation],
    attach_grouped_metrics_for_prediction: Callable[
        [dict[str, object], list[str], list[str], Sequence[_MetaT], int],
        dict[str, object],
    ],
    build_model_artifact: Callable[[_ModelT], dict[str, object]],
    extract_artifact_metadata: Callable[[dict[str, object]], dict[str, object]],
    persist_model_artifacts: Callable[
        [_ModelT, dict[str, object]],
        _PersistedArtifactsT,
    ],
) -> ProfileTrainingExecution[_ModelT, _PersistedArtifactsT]:
    """Runs model fit/eval/grouped-metrics/artifact persistence for profile training."""
    y_train_labels = [str(item) for item in y_train]
    y_test_labels = [str(item) for item in y_test]
    model = create_classifier()
    fit_model(model, x_train, y_train_labels)
    y_pred = [str(item) for item in predict_model(model, x_test)]
    evaluation = evaluate_predictions(y_test_labels, y_pred)
    ser_metrics = attach_grouped_metrics_for_prediction(
        evaluation.ser_metrics,
        y_test_labels,
        y_pred,
        test_meta,
        min_support,
    )
    artifact = build_model_artifact(model)
    artifact_metadata = extract_artifact_metadata(artifact)
    persisted_artifacts = persist_model_artifacts(model, artifact)
    return ProfileTrainingExecution(
        model=model,
        evaluation=evaluation,
        ser_metrics=ser_metrics,
        artifact_metadata=artifact_metadata,
        persisted_artifacts=persisted_artifacts,
    )


type SampleWeightingMode = Literal["unweighted", "hierarchical"]
type HeadTrainerMode = Literal["sklearn", "torch"]
type TorchAuxTaskName = Literal["vad", "binary_affect"]
type TorchVadLossKind = Literal["mse", "ccc", "mse_ccc"]

TORCH_HEAD_AUX_TASKS_ENV: Final[str] = "SER_TORCH_HEAD_AUX_TASKS"
TORCH_HEAD_VAD_LOSS_ENV: Final[str] = "SER_TORCH_HEAD_VAD_LOSS"
TORCH_HEAD_RETAIN_VAD_ENV: Final[str] = "SER_TORCH_HEAD_RETAIN_VAD"
RETAINED_VAD_HEAD_ATTR: Final[str] = "_retained_vad_head"
_RETAIN_VAD_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes"})
_RETAIN_VAD_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", ""})
_AUX_ONLY_PRIMARY_PLACEHOLDER: Final[str] = ""
_TORCH_AUX_TASK_ORDER: Final[tuple[TorchAuxTaskName, ...]] = ("vad", "binary_affect")


def resolve_sample_weighting_mode() -> SampleWeightingMode:
    """Reads ``SER_SAMPLE_WEIGHTING`` (``unweighted`` default or ``hierarchical``)."""
    raw = os.getenv("SER_SAMPLE_WEIGHTING", "").strip().lower()
    if raw in {"hierarchical", "balanced", "utterance_balanced"}:
        return "hierarchical"
    return "unweighted"


def resolve_head_trainer_mode() -> HeadTrainerMode:
    """Reads ``SER_HEAD_TRAINER`` (``sklearn`` default or ``torch``)."""
    raw = os.getenv("SER_HEAD_TRAINER", "").strip().lower()
    if raw == "torch":
        return "torch"
    return "sklearn"


def resolve_torch_head_aux_tasks() -> tuple[TorchAuxTaskName, ...]:
    """Reads ``SER_TORCH_HEAD_AUX_TASKS``; unset disables, blank/unknown entries raise.

    Returns the requested subset of ``vad,binary_affect`` in canonical order.
    """
    from ser._internal.heads.torch_trainer import TorchHeadConfigError

    raw = os.getenv(TORCH_HEAD_AUX_TASKS_ENV)
    if raw is None:
        return ()
    allowed = ",".join(_TORCH_AUX_TASK_ORDER)
    tokens = [token.strip().lower() for token in raw.split(",")]
    if not raw.strip() or any(not token for token in tokens):
        raise TorchHeadConfigError(
            f"{TORCH_HEAD_AUX_TASKS_ENV} must be a comma-separated subset of {allowed!r} "
            f"when set, got {raw!r}."
        )
    unknown = sorted({token for token in tokens if token not in _TORCH_AUX_TASK_ORDER})
    if unknown:
        raise TorchHeadConfigError(
            f"{TORCH_HEAD_AUX_TASKS_ENV} contains unknown task(s) {unknown!r}; "
            f"expected a comma-separated subset of {allowed!r}."
        )
    requested = set(tokens)
    return tuple(task for task in _TORCH_AUX_TASK_ORDER if task in requested)


def resolve_torch_head_vad_loss() -> TorchVadLossKind:
    """Reads ``SER_TORCH_HEAD_VAD_LOSS`` (``mse`` default, ``ccc`` or ``mse_ccc``); unknown raises."""
    from ser._internal.heads.torch_trainer import VAD_LOSS_KINDS, TorchHeadConfigError

    raw = os.getenv(TORCH_HEAD_VAD_LOSS_ENV)
    if raw is None:
        return "mse"
    kind = raw.strip().lower()
    if kind not in VAD_LOSS_KINDS:
        raise TorchHeadConfigError(
            f"{TORCH_HEAD_VAD_LOSS_ENV} must be one of {VAD_LOSS_KINDS!r}, got {raw!r}."
        )
    return cast(TorchVadLossKind, kind)


def retain_torch_vad_head_enabled() -> bool:
    """Reads ``SER_TORCH_HEAD_RETAIN_VAD``: ``1``/``true``/``yes`` enable; unset/``0``/``false``/``no`` disable."""
    from ser._internal.heads.torch_trainer import TorchHeadConfigError

    raw = os.getenv(TORCH_HEAD_RETAIN_VAD_ENV, "")
    value = raw.strip().lower()
    if value in _RETAIN_VAD_TRUTHY:
        return True
    if value in _RETAIN_VAD_FALSY:
        return False
    raise TorchHeadConfigError(
        f"{TORCH_HEAD_RETAIN_VAD_ENV} must be one of 1/true/yes or 0/false/no, got {raw!r}."
    )


def retained_vad_head(model: object) -> tuple[np.ndarray, np.ndarray] | None:
    """Returns the VAD head a Torch fit tagged on ``model`` when retention was opted in."""
    head = getattr(model, RETAINED_VAD_HEAD_ATTR, None)
    return cast(tuple[np.ndarray, np.ndarray], head) if isinstance(head, tuple) else None


def torch_aux_training_active() -> bool:
    """True when ``SER_HEAD_TRAINER=torch`` and ``SER_TORCH_HEAD_AUX_TASKS`` selects any task."""
    return resolve_head_trainer_mode() == "torch" and bool(resolve_torch_head_aux_tasks())


def build_torch_aux_targets(
    *,
    fit_meta: Sequence[object] | None,
    train_utterances: Sequence[object] | None,
    aux_tasks: Sequence[TorchAuxTaskName],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Builds per-window auxiliary targets/masks aligned row-for-row to ``fit_meta``.

    ``fit_meta`` must be the post-holdout fit rows so early-stop rows never carry aux targets.
    ``vad`` -> float32 ``(n, 3)`` ``[valence, arousal, dominance]``; ``binary_affect`` -> float32
    ``(n,)`` with ``neutral`` -> 0.0 and any other non-blank value -> 1.0. Masks flag rows whose
    utterance carries the target.
    """
    from ser._internal.data.manifest import VadTarget

    if not aux_tasks or not fit_meta:
        return {}, {}
    utterance_by_sample: dict[str, object] = {}
    for utterance in train_utterances or ():
        sample_id = getattr(utterance, "sample_id", None)
        if isinstance(sample_id, str) and sample_id:
            utterance_by_sample[sample_id] = utterance

    n_rows = len(fit_meta)
    vad_values = np.zeros((n_rows, 3), dtype=np.float32)
    vad_mask = np.zeros(n_rows, dtype=np.bool_)
    affect_values = np.zeros(n_rows, dtype=np.float32)
    affect_mask = np.zeros(n_rows, dtype=np.bool_)
    for row, meta in enumerate(fit_meta):
        sample_id = getattr(meta, "sample_id", None)
        if not isinstance(sample_id, str):
            continue
        utterance = utterance_by_sample.get(sample_id)
        if utterance is None:
            continue
        vad = getattr(utterance, "vad", None)
        if "vad" in aux_tasks and isinstance(vad, VadTarget):
            try:
                vad.validate()
            except ValueError as err:
                raise ValueError(
                    f"Utterance {sample_id!r} has an invalid VAD target: {err}"
                ) from err
            vad_values[row] = (vad.valence, vad.arousal, vad.dominance)
            vad_mask[row] = True
        affect = getattr(utterance, "binary_affect", None)
        if "binary_affect" in aux_tasks and isinstance(affect, str) and affect.strip():
            affect_values[row] = 0.0 if affect.strip().lower() == "neutral" else 1.0
            affect_mask[row] = True

    targets: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    if "vad" in aux_tasks:
        targets["vad"], masks["vad"] = vad_values, vad_mask
    if "binary_affect" in aux_tasks:
        targets["binary_affect"], masks["binary_affect"] = affect_values, affect_mask
    return targets, masks


def _speaker_group(utterance: object) -> str | None:
    """Corpus-scoped speaker (or sample id) grouping shared with the early-stop holdout carve."""
    from ser._internal.data.manifest import Utterance
    from ser._internal.models.dataset_splitting import resolve_corpus_scoped_speaker_id

    if isinstance(utterance, Utterance):
        resolved = resolve_corpus_scoped_speaker_id(utterance)
        if resolved is not None and resolved.strip():
            return resolved.strip()
    speaker = getattr(utterance, "speaker_id", None)
    if isinstance(speaker, str) and speaker.strip():
        return speaker.strip()
    sample_id = getattr(utterance, "sample_id", None)
    return sample_id if isinstance(sample_id, str) and sample_id else None


@dataclass(frozen=True)
class _TorchFitRows:
    """Torch fit matrix after appending auxiliary-only rows behind a primary-loss mask."""

    x: np.ndarray
    y: list[str]
    sample_weight: np.ndarray | None
    primary_mask: np.ndarray | None
    aux_targets: dict[str, np.ndarray]
    aux_masks: dict[str, np.ndarray]
    report_fields: dict[str, object]


def _append_auxiliary_only_rows(
    *,
    x_fit: np.ndarray,
    y_fit: Sequence[str],
    fit_meta: Sequence[object] | None,
    sample_weight: np.ndarray | None,
    aux_tasks: Sequence[TorchAuxTaskName],
    aux_targets: Mapping[str, np.ndarray],
    aux_masks: Mapping[str, np.ndarray],
    auxiliary_only: AuxiliaryOnlyFeatures | None,
    non_fit_utterances: Sequence[object],
) -> _TorchFitRows:
    """Appends train-only auxiliary rows after the early-stop holdout carve.

    Primary rows keep their order, labels and weights; appended rows get a ``primary_mask`` of
    ``False``, a zero primary sample weight and an empty placeholder label, so they reach only
    their auxiliary heads and the shared trunk. Rows sharing a speaker with any non-fit utterance
    (test, dev/calibration, early-stop holdout) or carrying none of the requested targets are
    dropped, as are windows whose sample id collides with a primary row.
    """
    base = _TorchFitRows(
        x=x_fit,
        y=list(y_fit),
        sample_weight=sample_weight,
        primary_mask=None,
        aux_targets=dict(aux_targets),
        aux_masks=dict(aux_masks),
        report_fields={},
    )
    if not aux_tasks or auxiliary_only is None:
        return base
    blocked_groups = {
        group for group in (_speaker_group(item) for item in non_fit_utterances) if group
    }
    primary_ids = {
        sid
        for sid in (getattr(meta, "sample_id", None) for meta in fit_meta or ())
        if isinstance(sid, str)
    } | {
        sid
        for sid in (getattr(item, "sample_id", None) for item in non_fit_utterances)
        if isinstance(sid, str)
    }
    utterance_by_id: dict[str, object] = {}
    for utterance in auxiliary_only.utterances:
        sample_id = getattr(utterance, "sample_id", None)
        if isinstance(sample_id, str) and sample_id:
            utterance_by_id[sample_id] = utterance
    if len(auxiliary_only.meta) != int(auxiliary_only.x.shape[0]):
        raise ValueError("Auxiliary-only features and metadata row counts differ.")

    speaker_overlap: set[str] = set()
    candidate_rows: list[int] = []
    for row, meta in enumerate(auxiliary_only.meta):
        sample_id = getattr(meta, "sample_id", None)
        utterance = utterance_by_id.get(sample_id) if isinstance(sample_id, str) else None
        if utterance is None or sample_id in primary_ids:
            continue
        if _speaker_group(utterance) in blocked_groups:
            speaker_overlap.add(cast(str, sample_id))
            continue
        candidate_rows.append(row)
    candidate_meta = [auxiliary_only.meta[row] for row in candidate_rows]
    extra_targets, extra_masks = build_torch_aux_targets(
        fit_meta=candidate_meta,
        train_utterances=list(utterance_by_id.values()),
        aux_tasks=aux_tasks,
    )
    has_target = np.zeros(len(candidate_rows), dtype=np.bool_)
    for mask in extra_masks.values():
        has_target |= mask
    kept = [index for index, keep in enumerate(has_target) if keep]
    no_target_ids = {
        cast(str, getattr(candidate_meta[index], "sample_id", ""))
        for index, keep in enumerate(has_target)
        if not keep
    }

    sources: dict[str, dict[str, object]] = {}
    kept_ids: set[str] = set()
    for index in kept:
        meta = candidate_meta[index]
        sample_id = cast(str, getattr(meta, "sample_id", ""))
        utterance = utterance_by_id[sample_id]
        corpus = str(getattr(utterance, "corpus", "") or getattr(meta, "corpus", "unknown"))
        entry = sources.setdefault(
            corpus,
            {
                "utterances": 0,
                "windows": 0,
                "dataset_license_id": getattr(utterance, "dataset_license_id", None),
                "dataset_policy_id": getattr(utterance, "dataset_policy_id", None),
            },
        )
        entry["windows"] = cast(int, entry["windows"]) + 1
        if sample_id not in kept_ids:
            kept_ids.add(sample_id)
            entry["utterances"] = cast(int, entry["utterances"]) + 1

    report_fields: dict[str, object] = {
        "aux_only_windows": len(kept),
        "aux_only_sources": {corpus: sources[corpus] for corpus in sorted(sources)},
        "aux_only_excluded_utterances": {
            "speaker_overlap": len(speaker_overlap),
            "no_requested_target": len(no_target_ids - kept_ids),
            "encoding_failed": len(auxiliary_only.skipped_sample_ids),
        },
    }
    if not kept:
        return _TorchFitRows(
            x=base.x,
            y=base.y,
            sample_weight=base.sample_weight,
            primary_mask=None,
            aux_targets=base.aux_targets,
            aux_masks=base.aux_masks,
            report_fields=report_fields,
        )

    source_rows = [candidate_rows[index] for index in kept]
    x_aux = np.asarray(auxiliary_only.x, dtype=x_fit.dtype)[source_rows]
    n_primary = int(x_fit.shape[0])
    n_aux = len(kept)
    merged_targets: dict[str, np.ndarray] = {}
    merged_masks: dict[str, np.ndarray] = {}
    for task in aux_tasks:
        extra_t = extra_targets[task][kept]
        extra_m = extra_masks[task][kept]
        primary_t = aux_targets.get(task)
        primary_m = aux_masks.get(task)
        if primary_t is None or primary_m is None:
            primary_t = np.zeros((n_primary, *extra_t.shape[1:]), dtype=np.float32)
            primary_m = np.zeros(n_primary, dtype=np.bool_)
        merged_targets[task] = np.concatenate([primary_t, extra_t]).astype(np.float32, copy=False)
        merged_masks[task] = np.concatenate([primary_m, extra_m]).astype(np.bool_, copy=False)
    return _TorchFitRows(
        x=np.concatenate([x_fit, x_aux], axis=0),
        y=[*base.y, *([_AUX_ONLY_PRIMARY_PLACEHOLDER] * n_aux)],
        sample_weight=(
            np.concatenate([sample_weight, np.zeros(n_aux, dtype=sample_weight.dtype)])
            if sample_weight is not None
            else None
        ),
        primary_mask=np.concatenate(
            [np.ones(n_primary, dtype=np.bool_), np.zeros(n_aux, dtype=np.bool_)]
        ),
        aux_targets=merged_targets,
        aux_masks=merged_masks,
        report_fields=report_fields,
    )


def _non_fit_utterances(
    *,
    utterances: Sequence[object],
    test_utterances: Sequence[object],
    fit_meta: Sequence[object] | None,
    calibration_examples: Sequence[tuple[object, object, np.ndarray]] = (),
) -> list[object]:
    """Every primary utterance outside the fitted rows (test, dev, holdout, calibration)."""
    fit_ids = {
        sid
        for sid in (getattr(meta, "sample_id", None) for meta in fit_meta or ())
        if isinstance(sid, str)
    }
    rows: list[object] = [
        item for item in utterances if getattr(item, "sample_id", None) not in fit_ids
    ]
    rows.extend(test_utterances)
    rows.extend(sample for sample, _, _ in calibration_examples)
    return rows


def _torch_aux_fields(
    aux_tasks: Sequence[TorchAuxTaskName],
    aux_masks: Mapping[str, np.ndarray],
) -> dict[str, object]:
    """Returns opt-in auxiliary-task report fields; empty when ``SER_TORCH_HEAD_AUX_TASKS`` unset."""
    if not aux_tasks:
        return {}
    return {
        "aux_tasks": list(aux_tasks),
        "aux_target_windows": {
            task: int(np.count_nonzero(aux_masks[task])) if task in aux_masks else 0
            for task in aux_tasks
        },
    }


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _parse_wave2_float_env(
    name: str,
    default: float,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    max_exclusive: bool = False,
) -> float:
    """Strictly parses an opt-in Wave 2/4A float env var; unset uses default, blank/invalid raises."""
    import math

    from ser._internal.heads.torch_trainer import TorchHeadConfigError

    raw = os.getenv(name)
    if raw is None:
        return default
    stripped = raw.strip()
    if not stripped:
        raise TorchHeadConfigError(f"{name} must be a finite number when set, got empty value.")
    try:
        value = float(stripped)
    except ValueError as err:
        raise TorchHeadConfigError(f"{name} must be a finite number, got {raw!r}.") from err
    if not math.isfinite(value):
        raise TorchHeadConfigError(f"{name} must be a finite number, got {raw!r}.")
    above_max = max_value is not None and (
        value >= max_value if max_exclusive else value > max_value
    )
    if (min_value is not None and value < min_value) or above_max:
        upper_bracket = ")" if max_exclusive else "]"
        raise TorchHeadConfigError(
            f"{name} must be in [{min_value}, {max_value}{upper_bracket}, got {value!r}."
        )
    return value


def _parse_wave2_optional_int_env(
    name: str,
    *,
    min_value: int,
    max_value: int,
) -> int | None:
    """Strictly parses an opt-in Wave 2 integer env var; unset returns None, blank/invalid raises."""
    from ser._internal.heads.torch_trainer import TorchHeadConfigError

    raw = os.getenv(name)
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        raise TorchHeadConfigError(
            f"{name} must be an integer in [{min_value}, {max_value}] when set, got empty value."
        )
    digits = stripped[1:] if stripped.startswith(("+", "-")) else stripped
    if not digits or not digits.isascii() or not digits.isdecimal():
        raise TorchHeadConfigError(f"{name} must be an integer, got {raw!r}.")
    try:
        value = int(stripped, 10)
    except ValueError as err:
        raise TorchHeadConfigError(
            f"{name} must be an integer in [{min_value}, {max_value}], got invalid integer."
        ) from err
    if not (min_value <= value <= max_value):
        raise TorchHeadConfigError(
            f"{name} must be an integer in [{min_value}, {max_value}], got {value!r}."
        )
    return value


def _build_torch_head_config(settings: object) -> Any:
    from ser._internal.heads.torch_trainer import (
        MAX_DISTILL_TEMPERATURE,
        MAX_ENSEMBLE_SEEDS,
        MAX_LOGIT_ADJUST_TAU,
        MIN_DISTILL_TEMPERATURE,
        TorchHeadTrainConfig,
    )

    nn_cfg = getattr(settings, "nn", None)
    hidden = getattr(nn_cfg, "hidden_layer_sizes", (300,))
    seed = int(getattr(nn_cfg, "random_state", 42))
    batch_size_raw = getattr(nn_cfg, "batch_size", 256)
    batch_size = int(batch_size_raw) if isinstance(batch_size_raw, int) else 256
    max_epochs = int(_float_env("SER_TORCH_HEAD_MAX_EPOCHS", 80))
    warmup_epochs_opt = _parse_wave2_optional_int_env(
        "SER_TORCH_HEAD_WARMUP_EPOCHS",
        min_value=0,
        max_value=max(0, max_epochs - 1),
    )
    cfg = TorchHeadTrainConfig(
        hidden_dims=tuple(int(d) for d in hidden),
        dropout=_float_env("SER_TORCH_HEAD_DROPOUT", 0.25),
        learning_rate=_float_env("SER_TORCH_HEAD_LR", 1e-3),
        weight_decay=_float_env("SER_TORCH_HEAD_WEIGHT_DECAY", 1e-2),
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=int(_float_env("SER_TORCH_HEAD_PATIENCE", 12)),
        label_smoothing=_float_env("SER_TORCH_HEAD_LABEL_SMOOTHING", 0.05),
        noise_std=_float_env("SER_TORCH_HEAD_NOISE_STD", 0.02),
        mixup_alpha=_float_env("SER_TORCH_HEAD_MIXUP_ALPHA", 0.2),
        logit_adjust_tau=_parse_wave2_float_env(
            "SER_TORCH_HEAD_LOGIT_ADJUST_TAU",
            0.0,
            min_value=0.0,
            max_value=MAX_LOGIT_ADJUST_TAU,
        ),
        ensemble_seeds=_parse_wave2_optional_int_env(
            "SER_TORCH_HEAD_ENSEMBLE_SEEDS",
            min_value=2,
            max_value=MAX_ENSEMBLE_SEEDS,
        ),
        distill_temperature=_parse_wave2_float_env(
            "SER_TORCH_HEAD_DISTILL_TEMP",
            2.0,
            min_value=MIN_DISTILL_TEMPERATURE,
            max_value=MAX_DISTILL_TEMPERATURE,
        ),
        distill_alpha=_parse_wave2_float_env(
            "SER_TORCH_HEAD_DISTILL_ALPHA",
            0.5,
            min_value=0.0,
            max_value=1.0,
        ),
        ema_decay=_parse_wave2_float_env(
            "SER_TORCH_HEAD_EMA_DECAY",
            0.0,
            min_value=0.0,
            max_value=1.0,
            max_exclusive=True,
        ),
        warmup_epochs=0 if warmup_epochs_opt is None else warmup_epochs_opt,
        seed=seed,
        vad_loss_kind=resolve_torch_head_vad_loss(),
    )
    cfg.validate()
    return cfg


def _has_wave2_torch_options(torch_cfg: Any | None) -> bool:
    return torch_cfg is not None and (
        torch_cfg.logit_adjust_tau > 0.0 or torch_cfg.ensemble_seeds is not None
    )


def _torch_wave2_fields(torch_cfg: Any) -> dict[str, object]:
    """Returns the opt-in Wave 2 loss/distillation fields (distinguishing teacher vs student Mixup)."""
    is_ensemble = torch_cfg.ensemble_seeds is not None
    return {
        "teacher_mixup_alpha": torch_cfg.mixup_alpha,
        "student_mixup_alpha": 0.0 if is_ensemble else torch_cfg.mixup_alpha,
        "logit_adjust_tau": torch_cfg.logit_adjust_tau,
        "ensemble_seeds": torch_cfg.ensemble_seeds if is_ensemble else 1,
        "distill_temperature": torch_cfg.distill_temperature,
        "distill_alpha": torch_cfg.distill_alpha,
    }


def _torch_ema_warmup_fields(torch_cfg: Any | None) -> dict[str, object]:
    """Returns opt-in EMA / LR warmup fields only when explicitly enabled."""
    if torch_cfg is None:
        return {}
    fields: dict[str, object] = {}
    if getattr(torch_cfg, "ema_decay", 0.0) > 0.0:
        fields["ema_decay"] = float(torch_cfg.ema_decay)
    if getattr(torch_cfg, "warmup_epochs", 0) > 0:
        fields["warmup_epochs"] = int(torch_cfg.warmup_epochs)
    vad_loss_kind = getattr(torch_cfg, "vad_loss_kind", "mse")
    if vad_loss_kind != "mse":
        fields["vad_loss_kind"] = str(vad_loss_kind)
    return fields


def _torch_head_report_controls(
    torch_cfg: Any,
    *,
    effective_weighting: str,
    fit_windows: int,
    holdout_windows: int,
    fit_dtype: str | None = None,
    compact: bool = False,
    aux_fields: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Builds Torch head controls for reports; preserves exact main keys when opt-ins are off."""
    if compact:
        controls: dict[str, object] = {
            "trainer": "torch",
            "sample_weighting": effective_weighting,
            "fit_windows": fit_windows,
            "early_stop_holdout_windows": holdout_windows,
        }
    else:
        controls = {
            "trainer": "torch",
            "hidden_layer_sizes": torch_cfg.hidden_dims,
            "dropout": torch_cfg.dropout,
            "learning_rate": torch_cfg.learning_rate,
            "weight_decay": torch_cfg.weight_decay,
            "label_smoothing": torch_cfg.label_smoothing,
            "noise_std": torch_cfg.noise_std,
            "mixup_alpha": torch_cfg.mixup_alpha,
            "max_epochs": torch_cfg.max_epochs,
            "patience": torch_cfg.patience,
            "sample_weighting": effective_weighting,
        }
        if fit_dtype is not None:
            controls["fit_dtype"] = fit_dtype
    if _has_wave2_torch_options(torch_cfg):
        if not compact:
            controls["fit_windows"] = fit_windows
            controls["early_stop_holdout_windows"] = holdout_windows
        controls.update(_torch_wave2_fields(torch_cfg))
    controls.update(_torch_ema_warmup_fields(torch_cfg))
    if aux_fields:
        controls.update(aux_fields)
    return controls


def _torch_wave2_provenance(
    torch_cfg: Any | None,
    aux_fields: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Returns the ``torch_head_training`` provenance block only when opt-in controls are active."""
    block: dict[str, object] = (
        _torch_wave2_fields(torch_cfg) if _has_wave2_torch_options(torch_cfg) else {}
    )
    block.update(_torch_ema_warmup_fields(torch_cfg))
    if aux_fields:
        block.update(aux_fields)
    return {"torch_head_training": block} if block else {}


def _compute_hierarchical_weights(
    train_meta: Sequence[object] | None,
    y_train: Sequence[str],
) -> np.ndarray | None:
    if not train_meta or len(train_meta) != len(y_train):
        return None
    sample_ids: list[str] = []
    corpora: list[str] = []
    for meta in train_meta:
        sid = getattr(meta, "sample_id", None)
        corpus = getattr(meta, "corpus", None)
        if (
            not isinstance(sid, str)
            or not sid.strip()
            or not isinstance(corpus, str)
            or not corpus.strip()
        ):
            return None
        sample_ids.append(sid)
        corpora.append(corpus)
    weights = window_sample_weights(
        sample_ids=sample_ids,
        corpora=corpora,
        labels=[str(item) for item in y_train],
    )
    return np.asarray(weights, dtype=np.float64)


def _carve_grouped_early_stop_holdout(
    *,
    x_train: np.ndarray,
    y_train: Sequence[str],
    train_meta: Sequence[object] | None,
    train_utterances: Sequence[object] | None,
    holdout_fraction: float = 0.10,
) -> tuple[
    np.ndarray,
    list[str],
    Sequence[object] | None,
    np.ndarray | None,
    list[str] | None,
    list[str] | None,
]:
    """Carves a deterministic speaker/utterance-disjoint early-stopping holdout from ``x_train``.

    This keeps the trainer completely isolated from calibration ``dev`` rows and independent of
    the calibration toggle. Returns ``(x_fit, y_fit, fit_meta, x_val, y_val, val_sample_ids)``.
    If fewer than 3 distinct groups or 2 classes exist, returns the full train set with no holdout.
    """
    import hashlib

    y_list = [str(item) for item in y_train]
    if not train_meta or len(train_meta) != len(y_list):
        return x_train, y_list, train_meta, None, None, None

    from ser._internal.data.manifest import Utterance
    from ser._internal.models.dataset_splitting import resolve_corpus_scoped_speaker_id

    speaker_by_sample: dict[str, str] = {}
    for utt in train_utterances or ():
        sid = getattr(utt, "sample_id", None)
        if not isinstance(sid, str) or not sid:
            continue
        if isinstance(utt, Utterance):
            resolved = resolve_corpus_scoped_speaker_id(utt)
            if resolved is not None and resolved.strip():
                speaker_by_sample[sid] = resolved.strip()
                continue
        spk = getattr(utt, "speaker_id", None)
        if isinstance(spk, str) and spk.strip():
            speaker_by_sample[sid] = spk.strip()

    groups: list[str] = []
    sample_ids: list[str] = []
    for idx, meta in enumerate(train_meta):
        sid = getattr(meta, "sample_id", None)
        sid_str = sid if isinstance(sid, str) and sid else f"row:{idx}"
        sample_ids.append(sid_str)
        groups.append(speaker_by_sample.get(sid_str, sid_str))

    unique_groups = sorted(
        set(groups),
        key=lambda g: hashlib.sha256(f"torch-early-stop-v1:{g}".encode()).hexdigest(),
    )
    if len(unique_groups) < 3:
        return x_train, y_list, train_meta, None, None, None

    n_val_groups = max(1, min(len(unique_groups) - 1, round(len(unique_groups) * holdout_fraction)))
    val_groups = set(unique_groups[:n_val_groups])
    fit_idx = [i for i, g in enumerate(groups) if g not in val_groups]
    val_idx = [i for i, g in enumerate(groups) if g in val_groups]
    if not fit_idx or not val_idx:
        return x_train, y_list, train_meta, None, None, None
    fit_classes = {y_list[i] for i in fit_idx}
    val_classes = {y_list[i] for i in val_idx}
    if len(fit_classes) < 2 or not val_classes.issubset(fit_classes):
        return x_train, y_list, train_meta, None, None, None

    x_fit = x_train[fit_idx]
    y_fit = [y_list[i] for i in fit_idx]
    fit_meta = [train_meta[i] for i in fit_idx]
    x_val = x_train[val_idx]
    y_val = [y_list[i] for i in val_idx]
    val_sids = [sample_ids[i] for i in val_idx]
    return x_fit, y_fit, fit_meta, x_val, y_val, val_sids


def execute_default_profile_training(
    *,
    create_classifier: Callable[[], _ModelT],
    x_train: np.ndarray,
    y_train: Sequence[str],
    x_test: np.ndarray,
    y_test: Sequence[str],
    test_meta: Sequence[_MetaT],
    min_support: int,
    evaluate_predictions: Callable[..., TrainingEvaluation],
    attach_grouped_metrics: Callable[..., dict[str, object]],
    build_model_artifact: Callable[[_ModelT], dict[str, object]],
    extract_artifact_metadata: Callable[[dict[str, object]], dict[str, object]],
    persist_model_artifacts: Callable[
        [_ModelT, dict[str, object]],
        _PersistedArtifactsT,
    ],
    sample_weight: np.ndarray | None = None,
    torch_head_config: Any = None,
    x_dev: np.ndarray | None = None,
    y_dev: Sequence[str] | None = None,
    dev_sample_ids: Sequence[str] | None = None,
    auxiliary_targets: Mapping[str, np.ndarray] | None = None,
    auxiliary_masks: Mapping[str, np.ndarray] | None = None,
    primary_mask: np.ndarray | None = None,
    retain_vad_head: bool = False,
) -> ProfileTrainingExecution[_ModelT, _PersistedArtifactsT]:
    """Runs default fit/predict-string profile-training execution."""

    def _fit_model(
        model: _ModelT,
        train_x: np.ndarray,
        train_y: Sequence[str],
    ) -> object | None:
        if resolve_head_trainer_mode() == "torch" and isinstance(model, Pipeline):
            from ser._internal.heads.torch_trainer import train_torch_mlp_head

            result = train_torch_mlp_head(
                x_train=train_x,
                y_train=train_y,
                config=torch_head_config,
                sample_weight=sample_weight,
                x_dev=x_dev,
                y_dev=y_dev,
                dev_sample_ids=dev_sample_ids,
                auxiliary_targets=auxiliary_targets,
                auxiliary_masks=auxiliary_masks,
                primary_mask=primary_mask,
            )
            model.steps[:] = result.pipeline.steps
            vars(model)["_inventory_holdout_ids"] = (
                tuple(dev_sample_ids or ()) if result.best_dev_uar is not None else ()
            )
            if retain_vad_head and result.vad_head is not None:
                vars(model)[RETAINED_VAD_HEAD_ATTR] = result.vad_head
            return model
        if primary_mask is not None:
            raise RuntimeError("Auxiliary-only rows require the Torch head trainer.")
        fit_callable = getattr(cast(_PredictableModel, model), "fit", None)
        if not callable(fit_callable):
            raise RuntimeError("Training model does not expose callable fit(...).")
        with capture_early_stopping(model):
            if sample_weight is not None:
                if isinstance(model, Pipeline) and model.steps:
                    step_name = model.steps[-1][0]
                    fit_result = fit_callable(
                        train_x,
                        train_y,
                        **{f"{step_name}__sample_weight": sample_weight},
                    )
                else:
                    fit_result = fit_callable(train_x, train_y, sample_weight=sample_weight)
            else:
                fit_result = fit_callable(train_x, train_y)
        return cast(object | None, fit_result)

    def _predict_model(
        model: _ModelT,
        test_x: np.ndarray,
    ) -> Sequence[str]:
        predict_callable = getattr(cast(_PredictableModel, model), "predict", None)
        if not callable(predict_callable):
            raise RuntimeError("Training model does not expose callable predict(...).")
        raw_predictions: Any = predict_callable(test_x)
        return [str(item) for item in raw_predictions]

    return execute_profile_training(
        create_classifier=create_classifier,
        fit_model=_fit_model,
        predict_model=_predict_model,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        test_meta=test_meta,
        min_support=min_support,
        evaluate_predictions=lambda y_true, y_pred: evaluate_predictions(
            y_true=y_true,
            y_pred=y_pred,
        ),
        attach_grouped_metrics_for_prediction=(
            lambda ser_metrics, y_true, y_pred, grouped_meta, grouped_min_support: (
                attach_grouped_metrics(
                    ser_metrics=ser_metrics,
                    y_true=y_true,
                    y_pred=y_pred,
                    test_meta=list(grouped_meta),
                    min_support=grouped_min_support,
                )
            )
        ),
        build_model_artifact=build_model_artifact,
        extract_artifact_metadata=extract_artifact_metadata,
        persist_model_artifacts=persist_model_artifacts,
    )


def _fitted_test_only_marker(persisted: PersistedArtifactsLike | Path) -> dict[str, list[str]]:
    """The test-only datasets the published model records as fitted or calibrated on."""
    from ser._internal.models.artifact_safe import verify_artifact

    if not train_on_test_only_datasets():
        return {}
    path = (
        persisted
        if isinstance(persisted, Path)
        else (persisted.secure_path or persisted.pickle_path)
    )
    if path is None or path.suffix != ".ser":
        return {}
    return test_only_marker(record.name for record in verify_artifact(path.read_bytes()).datasets)


def finalize_profile_training_report(
    *,
    profile_label: str,
    logger: logging.Logger,
    evaluation: TrainingEvaluation,
    ser_metrics: dict[str, object],
    artifact_metadata: dict[str, object],
    persisted_artifacts: PersistedArtifactsLike | Path,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: Sequence[str],
    y_test: Sequence[str],
    provenance: dict[str, object],
    data_controls: dict[str, object],
    build_training_report: Callable[..., dict[str, object]],
    persist_training_report: Callable[[dict[str, object]], None],
    report_destination: Path,
) -> dict[str, object]:
    """Logs profile-training outcome and persists the training report."""
    logger.info("%s model trained with %s pooled samples", profile_label, len(x_train))
    logger.info(msg=f"{profile_label} accuracy: {evaluation.accuracy * 100:.2f}%")
    logger.info(msg=f"{profile_label} macro F1 score: {evaluation.macro_f1:.4f}")
    logger.info(msg=f"{profile_label} UAR: {evaluation.uar:.4f}")
    logger.info(
        "%s model saved to %s",
        profile_label,
        (
            persisted_artifacts
            if isinstance(persisted_artifacts, Path)
            else persisted_artifacts.pickle_path
        ),
    )
    if not isinstance(persisted_artifacts, Path) and persisted_artifacts.secure_path is not None:
        logger.info(
            "%s secure model saved to %s",
            profile_label,
            persisted_artifacts.secure_path,
        )
    report_provenance = {
        **provenance,
        "training_robustness": build_training_robustness_provenance(),
    }
    report = build_training_report(
        accuracy=evaluation.accuracy,
        macro_f1=evaluation.macro_f1,
        ser_metrics=ser_metrics,
        train_samples=int(x_train.shape[0]),
        test_samples=int(x_test.shape[0]),
        feature_vector_size=int(x_train.shape[1]),
        labels=[*y_train, *y_test],
        artifacts=persisted_artifacts,
        artifact_metadata=artifact_metadata,
        provenance=report_provenance,
        data_controls=data_controls,
    )
    persist_training_report(report)
    logger.info("%s training report saved to %s", profile_label, report_destination)
    return report


def run_medium_profile_training(
    *,
    prepared: MediumTrainingPreparation[
        _UtteranceT,
        _SplitMetaWithStrategyT,
        _MetaT,
        _NoiseStatsT,
    ],
    utterances: list[_UtteranceT],
    settings: MediumTrainingSettingsLike,
    logger: logging.Logger,
    profile_label: str,
    backend_id: str,
    profile_id: str,
    pooling_strategy: str,
    create_classifier: Callable[[], _ModelT],
    min_support: int,
    evaluate_predictions: Callable[..., TrainingEvaluation],
    attach_grouped_metrics: Callable[..., dict[str, object]],
    build_model_artifact: Callable[..., dict[str, object]],
    extract_artifact_metadata: Callable[[dict[str, object]], dict[str, object]],
    persist_model_artifacts: Callable[
        [_ModelT, dict[str, object]],
        PersistedArtifactsLike | Path,
    ],
    build_provenance_metadata: Callable[..., dict[str, object]],
    build_dataset_controls: Callable[[list[_UtteranceT]], dict[str, object]],
    build_medium_noise_controls: Callable[..., dict[str, object]],
    build_grouped_evaluation_controls: Callable[
        [_SplitMetaWithStrategyT],
        dict[str, object],
    ],
    build_training_report: Callable[..., dict[str, object]],
    persist_training_report: Callable[[dict[str, object], Path], None],
    calibration_examples: Sequence[tuple[object, object, np.ndarray]] = (),
) -> dict[str, object]:
    """Runs medium-profile training execution and persists report artifacts."""

    weighting_mode = resolve_sample_weighting_mode()
    trainer_mode = resolve_head_trainer_mode()
    torch_cfg = _build_torch_head_config(settings) if trainer_mode == "torch" else None
    aux_tasks = resolve_torch_head_aux_tasks() if trainer_mode == "torch" else ()
    retain_vad_head = retain_torch_vad_head_enabled() if trainer_mode == "torch" else False
    x_fit: np.ndarray = prepared.x_train.astype(np.float32, copy=False)
    y_fit: Sequence[str] = prepared.y_train
    fit_meta: Sequence[object] | None = prepared.train_meta
    x_val: np.ndarray | None = None
    y_val: list[str] | None = None
    val_sample_ids: list[str] | None = None
    if trainer_mode == "torch":
        x_fit, y_fit, fit_meta, x_val, y_val, val_sample_ids = _carve_grouped_early_stop_holdout(
            x_train=x_fit,
            y_train=prepared.y_train,
            train_meta=prepared.train_meta,
            train_utterances=prepared.train_utterances,
        )
    aux_targets, aux_masks = build_torch_aux_targets(
        fit_meta=fit_meta,
        train_utterances=prepared.train_utterances,
        aux_tasks=aux_tasks,
    )
    w_fit = (
        _compute_hierarchical_weights(fit_meta, y_fit) if weighting_mode == "hierarchical" else None
    )
    effective_weighting = "hierarchical" if w_fit is not None else "unweighted"
    fit_primary_windows = int(x_fit.shape[0])
    fit_rows = _append_auxiliary_only_rows(
        x_fit=x_fit,
        y_fit=y_fit,
        fit_meta=fit_meta,
        sample_weight=w_fit,
        aux_tasks=aux_tasks,
        aux_targets=aux_targets,
        aux_masks=aux_masks,
        auxiliary_only=prepared.auxiliary_only,
        non_fit_utterances=_non_fit_utterances(
            utterances=utterances,
            test_utterances=prepared.test_utterances,
            fit_meta=fit_meta,
            calibration_examples=calibration_examples,
        ),
    )
    aux_fields = {**_torch_aux_fields(aux_tasks, fit_rows.aux_masks), **fit_rows.report_fields}
    classifier_controls: dict[str, object] = {}

    def create_validated_classifier() -> _ModelT:
        model = create_classifier()
        classifier = model.steps[-1][1] if isinstance(model, Pipeline) else model
        if trainer_mode == "torch" and torch_cfg is not None:
            classifier_controls.clear()
            classifier_controls.update(
                _torch_head_report_controls(
                    torch_cfg,
                    effective_weighting=effective_weighting,
                    fit_windows=fit_primary_windows,
                    holdout_windows=int(x_val.shape[0]) if x_val is not None else 0,
                    fit_dtype="float32",
                    aux_fields=aux_fields,
                )
            )
            return model
        if (
            isinstance(classifier, MLPClassifier)
            and classifier.early_stopping
            and not can_early_stop(prepared.y_train, classifier.validation_fraction)
        ):
            classifier.set_params(early_stopping=False)
            logger.info(
                "Skipping medium MLP early stopping: too few training windows per class for validation."
            )
        if isinstance(classifier, MLPClassifier):
            classifier_controls.clear()
            classifier_controls.update(
                {
                    "hidden_layer_sizes": classifier.hidden_layer_sizes,
                    "alpha": classifier.alpha,
                    "early_stopping": classifier.early_stopping,
                    "n_iter_no_change": classifier.n_iter_no_change,
                    "sample_weighting": effective_weighting,
                    "fit_dtype": "float32",
                }
            )
        return model

    logger.info(
        "Medium dataset loaded successfully (train_files=%s, test_files=%s, split=%s).",
        len(prepared.train_utterances),
        len(prepared.test_utterances),
        prepared.split_metadata.split_strategy,
    )
    provenance = build_provenance_metadata(
        settings=settings,
        backend_id=backend_id,
        profile=profile_id,
    )
    provenance = {
        **provenance,
        "training_robustness": build_training_robustness_provenance(),
        **(
            {"sample_weighting": effective_weighting} if effective_weighting != "unweighted" else {}
        ),
        **_torch_wave2_provenance(torch_cfg, aux_fields),
    }
    execution = execute_default_profile_training(
        create_classifier=create_validated_classifier,
        x_train=fit_rows.x,
        y_train=fit_rows.y,
        x_test=prepared.x_test,
        y_test=prepared.y_test,
        test_meta=prepared.test_meta,
        min_support=min_support,
        evaluate_predictions=evaluate_predictions,
        attach_grouped_metrics=attach_grouped_metrics,
        sample_weight=fit_rows.sample_weight,
        torch_head_config=torch_cfg,
        x_dev=x_val,
        y_dev=y_val,
        dev_sample_ids=val_sample_ids,
        auxiliary_targets=fit_rows.aux_targets or None,
        auxiliary_masks=fit_rows.aux_masks or None,
        primary_mask=fit_rows.primary_mask,
        retain_vad_head=retain_vad_head,
        build_model_artifact=lambda model: build_model_artifact(
            model=model,
            feature_vector_size=int(prepared.x_train.shape[1]),
            training_samples=int(prepared.x_train.shape[0]),
            labels=prepared.y_train,
            backend_id=backend_id,
            profile=profile_id,
            feature_dim=int(prepared.x_train.shape[1]),
            frame_size_seconds=settings.medium_runtime.pool_window_size_seconds,
            frame_stride_seconds=settings.medium_runtime.pool_window_stride_seconds,
            pooling_strategy=pooling_strategy,
            backend_model_id=prepared.model_id,
            torch_device=prepared.runtime_device,
            torch_dtype=prepared.runtime_dtype,
            provenance=provenance,
        ),
        extract_artifact_metadata=extract_artifact_metadata,
        persist_model_artifacts=persist_model_artifacts,
    )
    return finalize_profile_training_report(
        profile_label=profile_label,
        logger=logger,
        evaluation=execution.evaluation,
        ser_metrics=execution.ser_metrics,
        artifact_metadata=execution.artifact_metadata,
        persisted_artifacts=execution.persisted_artifacts,
        x_train=prepared.x_train,
        x_test=prepared.x_test,
        y_train=prepared.y_train,
        y_test=prepared.y_test,
        provenance=provenance,
        data_controls={
            "dataset": {
                **build_dataset_controls(utterances),
                **_fitted_test_only_marker(execution.persisted_artifacts),
            },
            **({"classifier": dict(classifier_controls)} if classifier_controls else {}),
            "medium_noise_controls": build_medium_noise_controls(
                min_window_std=settings.medium_training.min_window_std,
                max_windows_per_clip=settings.medium_training.max_windows_per_clip,
                train_stats=prepared.train_noise_stats,
                test_stats=prepared.test_noise_stats,
            ),
            "medium_grouped_evaluation": build_grouped_evaluation_controls(prepared.split_metadata),
        },
        build_training_report=build_training_report,
        persist_training_report=lambda report: persist_training_report(
            report,
            settings.models.training_report_file,
        ),
        report_destination=settings.models.training_report_file,
    )


def run_accurate_profile_training(
    *,
    prepared: AccurateTrainingPreparation[
        _UtteranceT,
        _SplitMetaWithStrategyT,
        _MetaT,
    ],
    utterances: list[_UtteranceT],
    settings: object,
    logger: logging.Logger,
    profile_label: str,
    backend_id: str,
    profile_id: str,
    pooling_strategy: str,
    frame_size_seconds: float,
    frame_stride_seconds: float,
    create_classifier: Callable[[], _ModelT],
    min_support: int,
    evaluate_predictions: Callable[..., TrainingEvaluation],
    attach_grouped_metrics: Callable[..., dict[str, object]],
    build_model_artifact: Callable[..., dict[str, object]],
    extract_artifact_metadata: Callable[[dict[str, object]], dict[str, object]],
    persist_model_artifacts: Callable[
        [_ModelT, dict[str, object]],
        PersistedArtifactsLike | Path,
    ],
    build_provenance_metadata: Callable[..., dict[str, object]],
    build_dataset_controls: Callable[[list[_UtteranceT]], dict[str, object]],
    build_grouped_evaluation_controls: Callable[
        [_SplitMetaWithStrategyT],
        dict[str, object],
    ],
    build_training_report: Callable[..., dict[str, object]],
    persist_training_report: Callable[[dict[str, object], Path], None],
    report_destination: Path,
) -> dict[str, object]:
    """Runs accurate-profile training execution and persists report artifacts."""
    logger.info(
        "%s dataset loaded successfully (train_files=%s, test_files=%s, split=%s).",
        profile_label,
        len(prepared.train_utterances),
        len(prepared.test_utterances),
        prepared.split_metadata.split_strategy,
    )
    weighting_mode = resolve_sample_weighting_mode()
    trainer_mode = resolve_head_trainer_mode()
    torch_cfg = _build_torch_head_config(settings) if trainer_mode == "torch" else None
    aux_tasks = resolve_torch_head_aux_tasks() if trainer_mode == "torch" else ()
    x_fit: np.ndarray = prepared.x_train
    y_fit: Sequence[str] = prepared.y_train
    fit_meta: Sequence[object] | None = prepared.train_meta
    x_val: np.ndarray | None = None
    y_val: list[str] | None = None
    val_sample_ids: list[str] | None = None
    if trainer_mode == "torch":
        x_fit, y_fit, fit_meta, x_val, y_val, val_sample_ids = _carve_grouped_early_stop_holdout(
            x_train=x_fit,
            y_train=prepared.y_train,
            train_meta=prepared.train_meta,
            train_utterances=prepared.train_utterances,
        )
    aux_targets, aux_masks = build_torch_aux_targets(
        fit_meta=fit_meta,
        train_utterances=prepared.train_utterances,
        aux_tasks=aux_tasks,
    )
    w_fit = (
        _compute_hierarchical_weights(fit_meta, y_fit) if weighting_mode == "hierarchical" else None
    )
    effective_weighting = "hierarchical" if w_fit is not None else "unweighted"
    fit_primary_windows = int(x_fit.shape[0])
    fit_rows = _append_auxiliary_only_rows(
        x_fit=x_fit,
        y_fit=y_fit,
        fit_meta=fit_meta,
        sample_weight=w_fit,
        aux_tasks=aux_tasks,
        aux_targets=aux_targets,
        aux_masks=aux_masks,
        auxiliary_only=prepared.auxiliary_only,
        non_fit_utterances=_non_fit_utterances(
            utterances=utterances,
            test_utterances=prepared.test_utterances,
            fit_meta=fit_meta,
            calibration_examples=prepared.calibration_examples,
        ),
    )
    aux_fields = {**_torch_aux_fields(aux_tasks, fit_rows.aux_masks), **fit_rows.report_fields}
    provenance = build_provenance_metadata(
        settings=settings,
        backend_id=backend_id,
        profile=profile_id,
    )
    provenance = {
        **provenance,
        "training_robustness": build_training_robustness_provenance(),
        **(
            {"sample_weighting": effective_weighting} if effective_weighting != "unweighted" else {}
        ),
        **_torch_wave2_provenance(torch_cfg, aux_fields),
    }
    accurate_classifier_controls: dict[str, object] = {}
    if effective_weighting != "unweighted":
        accurate_classifier_controls["sample_weighting"] = effective_weighting
    if trainer_mode == "torch" and torch_cfg is not None:
        accurate_classifier_controls.update(
            _torch_head_report_controls(
                torch_cfg,
                effective_weighting=effective_weighting,
                fit_windows=fit_primary_windows,
                holdout_windows=int(x_val.shape[0]) if x_val is not None else 0,
                compact=True,
                aux_fields=aux_fields,
            )
        )
    execution = execute_default_profile_training(
        create_classifier=create_classifier,
        x_train=fit_rows.x,
        y_train=fit_rows.y,
        x_test=prepared.x_test,
        y_test=prepared.y_test,
        test_meta=prepared.test_meta,
        min_support=min_support,
        evaluate_predictions=evaluate_predictions,
        attach_grouped_metrics=attach_grouped_metrics,
        sample_weight=fit_rows.sample_weight,
        torch_head_config=torch_cfg,
        x_dev=x_val,
        y_dev=y_val,
        dev_sample_ids=val_sample_ids,
        auxiliary_targets=fit_rows.aux_targets or None,
        auxiliary_masks=fit_rows.aux_masks or None,
        primary_mask=fit_rows.primary_mask,
        build_model_artifact=lambda model: build_model_artifact(
            model=model,
            feature_vector_size=int(prepared.x_train.shape[1]),
            training_samples=int(prepared.x_train.shape[0]),
            labels=prepared.y_train,
            backend_id=backend_id,
            profile=profile_id,
            feature_dim=int(prepared.x_train.shape[1]),
            frame_size_seconds=frame_size_seconds,
            frame_stride_seconds=frame_stride_seconds,
            pooling_strategy=pooling_strategy,
            backend_model_id=prepared.model_id,
            torch_device=prepared.runtime_device,
            torch_dtype=prepared.runtime_dtype,
            provenance=provenance,
        ),
        extract_artifact_metadata=extract_artifact_metadata,
        persist_model_artifacts=persist_model_artifacts,
    )
    return finalize_profile_training_report(
        profile_label=profile_label,
        logger=logger,
        evaluation=execution.evaluation,
        ser_metrics=execution.ser_metrics,
        artifact_metadata=execution.artifact_metadata,
        persisted_artifacts=execution.persisted_artifacts,
        x_train=prepared.x_train,
        x_test=prepared.x_test,
        y_train=prepared.y_train,
        y_test=prepared.y_test,
        provenance=provenance,
        data_controls={
            "dataset": {
                **build_dataset_controls(utterances),
                **_fitted_test_only_marker(execution.persisted_artifacts),
            },
            **(
                {"classifier": accurate_classifier_controls} if accurate_classifier_controls else {}
            ),
            "accurate_grouped_evaluation": build_grouped_evaluation_controls(
                prepared.split_metadata
            ),
        },
        build_training_report=build_training_report,
        persist_training_report=lambda report: persist_training_report(
            report,
            report_destination,
        ),
        report_destination=report_destination,
    )
