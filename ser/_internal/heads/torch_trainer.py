"""PyTorch MLP head trainer with speaker-disjoint dev early stopping and .ser export.

Trains a standard-scaled ReLU MLP head with AdamW, cosine LR schedule, dropout,
label smoothing, optional embedding-space Gaussian jitter / Mixup, optional
hierarchical sample weights, and optional auxiliary multi-task supervision via
:class:`~ser._internal.heads.multitask_loss.MaskedUncertaintyWeightedLoss`.

After training, the fitted weights are exported directly into a standard
``sklearn.pipeline.Pipeline([("scaler", StandardScaler()), ("classifier", MLPClassifier)])``
so the result is 100% compatible with the safe ``.ser`` format and ``SafeClassifier``
runtime without requiring PyTorch at inference time.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer, StandardScaler

MAX_ENSEMBLE_SEEDS: Final[int] = 32
MIN_DISTILL_TEMPERATURE: Final[float] = 0.05
MAX_DISTILL_TEMPERATURE: Final[float] = 100.0
MAX_LOGIT_ADJUST_TAU: Final[float] = 20.0
VAD_LOSS_KINDS: Final[tuple[str, ...]] = ("mse", "ccc", "mse_ccc")
SOFT_LABEL_ROW_SUM_TOLERANCE: Final[float] = 1e-3


class TorchHeadConfigError(ValueError):
    """Invalid opt-in Torch head configuration (surfaces as CLI usage error, exit code 2)."""


@dataclass(frozen=True, slots=True)
class TorchHeadTrainConfig:
    """Hyperparameters for training a PyTorch MLP classifier head."""

    hidden_dims: tuple[int, ...] = (300,)
    dropout: float = 0.25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 256
    max_epochs: int = 80
    patience: int = 12
    label_smoothing: float = 0.05
    noise_std: float = 0.0
    mixup_alpha: float = 0.0
    logit_adjust_tau: float = 0.0
    ensemble_seeds: int | None = None
    distill_temperature: float = 2.0
    distill_alpha: float = 0.5
    seed: int = 42
    ema_decay: float = 0.0
    warmup_epochs: int = 0
    vad_loss_kind: Literal["mse", "ccc", "mse_ccc"] = "mse"

    def validate(self) -> None:
        """Validates opt-in Wave 2/4A controls before fitting."""
        for name, value in (
            ("logit_adjust_tau", self.logit_adjust_tau),
            ("distill_temperature", self.distill_temperature),
            ("distill_alpha", self.distill_alpha),
            ("ema_decay (SER_TORCH_HEAD_EMA_DECAY)", self.ema_decay),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise TorchHeadConfigError(f"{name} must be a finite number, got {value!r}.")
        if not (0.0 <= self.logit_adjust_tau <= MAX_LOGIT_ADJUST_TAU):
            raise TorchHeadConfigError(
                f"logit_adjust_tau must be in [0.0, {MAX_LOGIT_ADJUST_TAU}], "
                f"got {self.logit_adjust_tau!r}."
            )
        if not (MIN_DISTILL_TEMPERATURE <= self.distill_temperature <= MAX_DISTILL_TEMPERATURE):
            raise TorchHeadConfigError(
                f"distill_temperature must be in "
                f"[{MIN_DISTILL_TEMPERATURE}, {MAX_DISTILL_TEMPERATURE}], "
                f"got {self.distill_temperature!r}."
            )
        if not (0.0 <= self.distill_alpha <= 1.0):
            raise TorchHeadConfigError(
                f"distill_alpha must be in [0.0, 1.0], got {self.distill_alpha!r}."
            )
        if not (0.0 <= self.ema_decay < 1.0):
            raise TorchHeadConfigError(
                f"ema_decay (SER_TORCH_HEAD_EMA_DECAY) must be 0.0 (disabled) or in (0.0, 1.0), "
                f"got {self.ema_decay!r}."
            )
        if (
            isinstance(self.warmup_epochs, bool)
            or not isinstance(self.warmup_epochs, int)
            or self.warmup_epochs < 0
            or (self.warmup_epochs > 0 and self.warmup_epochs >= self.max_epochs)
        ):
            raise TorchHeadConfigError(
                f"warmup_epochs (SER_TORCH_HEAD_WARMUP_EPOCHS) must be an integer in "
                f"[0, {max(0, self.max_epochs - 1)}], got {self.warmup_epochs!r} "
                f"(max_epochs={self.max_epochs})."
            )
        if self.vad_loss_kind not in VAD_LOSS_KINDS:
            raise TorchHeadConfigError(
                f"vad_loss_kind must be one of {VAD_LOSS_KINDS}, got {self.vad_loss_kind!r}."
            )
        if self.ensemble_seeds is not None and (
            isinstance(self.ensemble_seeds, bool)
            or not isinstance(self.ensemble_seeds, int)
            or not (2 <= self.ensemble_seeds <= MAX_ENSEMBLE_SEEDS)
        ):
            raise TorchHeadConfigError(
                f"ensemble_seeds must be None (single seed) or an integer in "
                f"[2, {MAX_ENSEMBLE_SEEDS}], got {self.ensemble_seeds!r}."
            )


@dataclass(frozen=True, slots=True)
class TorchHeadTrainResult:
    """Fitted sklearn-compatible Pipeline plus training diagnostics."""

    pipeline: Pipeline
    best_epoch: int
    epochs_run: int
    best_dev_uar: float | None
    classes: tuple[str, ...]
    vad_head: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None


def _import_torch() -> tuple[Any, Any, Any]:
    import torch
    from torch import nn
    from torch.nn import functional as F

    return torch, nn, F


def _utterance_dev_uar(
    *,
    probs: NDArray[np.float64],
    y_true: Sequence[int],
    sample_ids: Sequence[str] | None,
) -> float:
    if sample_ids is None or len(sample_ids) != len(y_true):
        preds = np.argmax(probs, axis=1)
        return float(recall_score(y_true, preds, average="macro", zero_division=cast(Any, 0)))

    grouped_probs: dict[str, list[NDArray[np.float64]]] = {}
    grouped_label: dict[str, int] = {}
    for sid, prob_row, label_idx in zip(sample_ids, probs, y_true, strict=True):
        grouped_probs.setdefault(sid, []).append(prob_row)
        grouped_label[sid] = label_idx
    utt_true: list[int] = []
    utt_pred: list[int] = []
    for sid, rows in grouped_probs.items():
        mean_prob = np.mean(np.vstack(rows), axis=0)
        utt_true.append(grouped_label[sid])
        utt_pred.append(int(np.argmax(mean_prob)))
    return float(recall_score(utt_true, utt_pred, average="macro", zero_division=cast(Any, 0)))


def _export_to_sklearn_pipeline(
    *,
    scaler: StandardScaler,
    linear_layers: Sequence[tuple[NDArray[np.float32], NDArray[np.float32]]],
    classes: tuple[str, ...],
    hidden_dims: tuple[int, ...],
    seed: int,
) -> Pipeline:
    """Builds a fitted ``Pipeline(StandardScaler, MLPClassifier)`` holding the trained weights."""
    for w, b in linear_layers:
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            raise ValueError("Trained torch head produced non-finite weights; refusing export.")
    clf = MLPClassifier(
        hidden_layer_sizes=hidden_dims,
        activation="relu",
        random_state=seed,
    )
    classes_arr = np.asarray(classes, dtype=np.str_)
    clf.classes_ = classes_arr
    lb = LabelBinarizer()
    lb.fit(classes_arr)
    clf_any = cast(Any, clf)
    clf_any._label_binarizer = lb
    clf_any.n_features_in_ = int(linear_layers[0][0].shape[0])
    clf_any.n_outputs_ = int(linear_layers[-1][1].shape[0])
    clf_any.n_layers_ = len(linear_layers) + 1
    clf_any.out_activation_ = "logistic" if len(classes) == 2 else "softmax"
    clf_any.coefs_ = [np.asarray(w, dtype=np.float64) for w, _ in linear_layers]
    clf_any.intercepts_ = [np.asarray(b, dtype=np.float64) for _, b in linear_layers]
    clf_any.n_iter_ = 1
    clf_any.t_ = 1
    clf_any.loss_ = 0.0
    clf_any.loss_curve_ = [0.0]
    return Pipeline([("scaler", scaler), ("classifier", clf)])


@contextmanager
def _scoped_torch_determinism(torch_mod: Any, *, seed: int, num_threads: int = 1) -> Iterator[None]:
    """Scopes CPU RNG state, deterministic mode, and thread count so caller state is restored."""
    prev_rng = torch_mod.random.get_rng_state()
    prev_threads = torch_mod.get_num_threads() if hasattr(torch_mod, "get_num_threads") else None
    prev_det = (
        torch_mod.are_deterministic_algorithms_enabled()
        if hasattr(torch_mod, "are_deterministic_algorithms_enabled")
        else None
    )
    prev_warn = (
        torch_mod.is_deterministic_algorithms_warn_only_enabled()
        if hasattr(torch_mod, "is_deterministic_algorithms_warn_only_enabled")
        else False
    )
    try:
        # Seed only the CPU default generator so non-CPU accelerator RNGs are untouched.
        default_gen = getattr(torch_mod, "default_generator", None)
        if default_gen is not None and hasattr(default_gen, "manual_seed"):
            default_gen.manual_seed(seed)
        else:
            torch_mod.manual_seed(seed)
        if hasattr(torch_mod, "use_deterministic_algorithms"):
            torch_mod.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch_mod, "set_num_threads"):
            torch_mod.set_num_threads(num_threads)
        yield
    finally:
        torch_mod.random.set_rng_state(prev_rng)
        if prev_det is not None and hasattr(torch_mod, "use_deterministic_algorithms"):
            torch_mod.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        if prev_threads is not None and hasattr(torch_mod, "set_num_threads"):
            torch_mod.set_num_threads(prev_threads)


def _compute_log_class_priors(
    y_idx: NDArray[np.int64],
    n_classes: int,
) -> NDArray[np.float32]:
    counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
    priors = np.maximum(counts, 1.0) / float(max(1, len(y_idx)))
    return np.asarray(np.log(priors), dtype=np.float32)


def _compute_binary_log_prior_odds(y_idx: NDArray[np.int64]) -> float:
    """Returns ``log(pi_1 / pi_0)`` for binary logit adjustment on training counts."""
    counts = np.bincount(y_idx, minlength=2).astype(np.float64)
    n_neg = max(1.0, float(counts[0]))
    n_pos = max(1.0, float(counts[1]))
    return float(math.log(n_pos / n_neg))


def _binary_loss_per_sample(
    *,
    F: Any,
    logits: Any,
    targets_idx: Any,
    label_smoothing: float,
) -> Any:
    """Computes binary cross-entropy with logits and optional label smoothing."""
    y_float = targets_idx.to(dtype=logits.dtype)
    if label_smoothing > 0.0:
        y_float = y_float * (1.0 - label_smoothing) + 0.5 * label_smoothing
    return F.binary_cross_entropy_with_logits(logits, y_float, reduction="none")


def _multiclass_loss_per_sample(
    *,
    F: Any,
    logits: Any,
    targets: Any,
    label_smoothing: float,
) -> Any:
    """Computes multiclass cross-entropy with optional label smoothing."""
    return F.cross_entropy(logits, targets, reduction="none", label_smoothing=label_smoothing)


def _predict_pipeline_logits(
    pipeline: Pipeline, x_scaled: NDArray[np.float32]
) -> NDArray[np.float32]:
    clf = cast(Any, pipeline.steps[-1][1])
    values = np.asarray(x_scaled, dtype=np.float64)
    for idx, (coefs, bias) in enumerate(zip(clf.coefs_, clf.intercepts_, strict=True)):
        values = values @ coefs + bias
        if idx < len(clf.coefs_) - 1:
            np.maximum(values, 0.0, out=values)
    return values.astype(np.float32, copy=False)


def train_torch_mlp_head(
    *,
    x_train: NDArray[np.floating[Any]],
    y_train: Sequence[str],
    config: TorchHeadTrainConfig | None = None,
    sample_weight: NDArray[np.floating[Any]] | None = None,
    x_dev: NDArray[np.floating[Any]] | None = None,
    y_dev: Sequence[str] | None = None,
    dev_sample_ids: Sequence[str] | None = None,
    auxiliary_targets: Mapping[str, NDArray[np.floating[Any]]] | None = None,
    auxiliary_masks: Mapping[str, NDArray[np.bool_]] | None = None,
    teacher_logits: NDArray[np.floating[Any]] | None = None,
    primary_mask: NDArray[np.bool_] | None = None,
    num_threads: int = 1,
    y_soft_train: NDArray[np.floating[Any]] | None = None,
) -> TorchHeadTrainResult:
    """Trains a PyTorch ReLU MLP head and exports it as a ``.ser``-compatible sklearn Pipeline.

    When ``config.ensemble_seeds > 1``, trains an ensemble of ``ensemble_seeds`` heads with
    distinct deterministic seeds, averages their teacher logits on ``x_train``, and distills
    the ensemble into a single ``.ser``-compatible student head (zero inference overhead).

    ``primary_mask`` (row-aligned to ``x_train``) marks rows with a primary label. Rows where it
    is ``False`` are auxiliary-only: their ``y_train`` entry is ignored, they never contribute to
    primary cross-entropy, class priors, or the class set, and each must carry at least one
    auxiliary target so it only trains its auxiliary heads and the shared trunk.

    ``y_soft_train`` (optional, shape ``(N, len(classes))`` with columns in sorted class order)
    replaces hard-label cross-entropy with soft-label cross-entropy for multiclass heads. Rows
    on primary-labelled rows must be non-negative and sum to 1 within a small tolerance.
    """
    cfg = config or TorchHeadTrainConfig()
    cfg.validate()
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise TorchHeadConfigError(f"num_threads must be a positive integer, got {num_threads!r}.")
    torch, nn, F = _import_torch()

    x_tr_raw = np.asarray(x_train, dtype=np.float32)
    if x_tr_raw.ndim != 2 or x_tr_raw.shape[0] == 0:
        raise ValueError("x_train must be a non-empty 2D matrix.")
    y_tr_str = [str(label) for label in y_train]
    if len(y_tr_str) != x_tr_raw.shape[0]:
        raise ValueError("x_train and y_train lengths must match.")
    primary_rows = _validate_primary_mask(
        primary_mask,
        n_rows=int(x_tr_raw.shape[0]),
        auxiliary_targets=auxiliary_targets,
        auxiliary_masks=auxiliary_masks,
    )

    classes = tuple(
        sorted({label for label, keep in zip(y_tr_str, primary_rows, strict=True) if keep})
    )
    if len(classes) < 2:
        raise ValueError("At least two classes are required to train a classifier head.")
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    y_tr_idx = np.asarray(
        [
            class_to_idx[label] if keep else 0
            for label, keep in zip(y_tr_str, primary_rows, strict=True)
        ],
        dtype=np.int64,
    )
    y_soft = _validate_soft_labels(y_soft_train, primary_rows=primary_rows, classes=classes)

    scaler = StandardScaler()
    if primary_mask is None:
        x_tr_scaled = np.asarray(scaler.fit_transform(x_tr_raw), dtype=np.float32)
    else:
        scaler.fit(x_tr_raw[primary_rows])
        x_tr_scaled = np.asarray(scaler.transform(x_tr_raw), dtype=np.float32)

    has_dev = x_dev is not None and y_dev is not None and len(y_dev) > 0
    x_dv_t: Any = None
    y_dv_idx: list[int] | None = None
    if has_dev:
        assert x_dev is not None and y_dev is not None
        x_dv_scaled = np.asarray(
            scaler.transform(np.asarray(x_dev, dtype=np.float32)), dtype=np.float32
        )
        y_dv_idx = [class_to_idx[str(label)] for label in y_dev if str(label) in class_to_idx]
        if len(y_dv_idx) == len(y_dev):
            x_dv_t = torch.from_numpy(x_dv_scaled)
        else:
            has_dev = False

    if cfg.ensemble_seeds is not None and teacher_logits is None:
        member_logits: list[NDArray[np.float32]] = []
        for offset in range(cfg.ensemble_seeds):
            member_cfg = TorchHeadTrainConfig(
                hidden_dims=cfg.hidden_dims,
                dropout=cfg.dropout,
                learning_rate=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
                batch_size=cfg.batch_size,
                max_epochs=cfg.max_epochs,
                patience=cfg.patience,
                label_smoothing=cfg.label_smoothing,
                noise_std=cfg.noise_std,
                mixup_alpha=cfg.mixup_alpha,
                logit_adjust_tau=cfg.logit_adjust_tau,
                ensemble_seeds=None,
                ema_decay=cfg.ema_decay,
                warmup_epochs=cfg.warmup_epochs,
                vad_loss_kind=cfg.vad_loss_kind,
                seed=cfg.seed + offset * 1009,
            )
            member = train_torch_mlp_head(
                x_train=x_tr_raw,
                y_train=y_tr_str,
                config=member_cfg,
                sample_weight=sample_weight,
                x_dev=x_dev,
                y_dev=y_dev,
                dev_sample_ids=dev_sample_ids,
                auxiliary_targets=auxiliary_targets,
                auxiliary_masks=auxiliary_masks,
                primary_mask=primary_mask,
                num_threads=num_threads,
                y_soft_train=y_soft,
            )
            member_logits.append(_predict_pipeline_logits(member.pipeline, x_tr_scaled))
        avg_teacher = np.mean(np.stack(member_logits, axis=0), axis=0).astype(np.float32)
        student_cfg = TorchHeadTrainConfig(
            hidden_dims=cfg.hidden_dims,
            dropout=cfg.dropout,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            batch_size=cfg.batch_size,
            max_epochs=cfg.max_epochs,
            patience=cfg.patience,
            label_smoothing=cfg.label_smoothing,
            noise_std=cfg.noise_std,
            mixup_alpha=0.0,
            logit_adjust_tau=cfg.logit_adjust_tau,
            ensemble_seeds=None,
            distill_temperature=cfg.distill_temperature,
            distill_alpha=cfg.distill_alpha,
            ema_decay=cfg.ema_decay,
            warmup_epochs=cfg.warmup_epochs,
            vad_loss_kind=cfg.vad_loss_kind,
            seed=cfg.seed + 99991,
        )
        return train_torch_mlp_head(
            x_train=x_tr_raw,
            y_train=y_tr_str,
            config=student_cfg,
            sample_weight=sample_weight,
            x_dev=x_dev,
            y_dev=y_dev,
            dev_sample_ids=dev_sample_ids,
            auxiliary_targets=auxiliary_targets,
            auxiliary_masks=auxiliary_masks,
            teacher_logits=avg_teacher,
            primary_mask=primary_mask,
            num_threads=num_threads,
            y_soft_train=y_soft,
        )

    rng = np.random.default_rng(cfg.seed)
    with _scoped_torch_determinism(torch, seed=cfg.seed, num_threads=num_threads):
        return _train_torch_mlp_head_scoped(
            torch=torch,
            nn=nn,
            F=F,
            cfg=cfg,
            rng=rng,
            scaler=scaler,
            x_tr_scaled=x_tr_scaled,
            y_tr_idx=y_tr_idx,
            classes=classes,
            sample_weight=sample_weight,
            has_dev=has_dev,
            x_dv_t=x_dv_t,
            y_dv_idx=y_dv_idx,
            dev_sample_ids=dev_sample_ids,
            auxiliary_targets=auxiliary_targets,
            auxiliary_masks=auxiliary_masks,
            teacher_logits=(
                np.asarray(teacher_logits, dtype=np.float32) if teacher_logits is not None else None
            ),
            primary_mask=primary_rows if primary_mask is not None else None,
            y_soft=y_soft,
        )


def _validate_soft_labels(
    y_soft_train: NDArray[np.floating[Any]] | None,
    *,
    primary_rows: NDArray[np.bool_],
    classes: tuple[str, ...],
) -> NDArray[np.float32] | None:
    """Returns row-normalized soft targets, or ``None`` when soft labels are not requested."""
    if y_soft_train is None:
        return None
    if len(classes) == 2:
        raise ValueError("y_soft_train is only supported for multiclass (>2 classes) heads.")
    soft = np.asarray(y_soft_train, dtype=np.float64)
    if soft.ndim != 2 or soft.shape != (primary_rows.shape[0], len(classes)):
        raise ValueError(
            f"y_soft_train must have shape ({primary_rows.shape[0]}, {len(classes)}), "
            f"got {soft.shape}."
        )
    if not bool(np.all(np.isfinite(soft))):
        raise ValueError("y_soft_train must contain only finite values.")
    if bool(np.any(soft < 0.0)):
        raise ValueError("y_soft_train must contain only non-negative values.")
    row_sums = soft[primary_rows].sum(axis=1)
    if bool(np.any(np.abs(row_sums - 1.0) > SOFT_LABEL_ROW_SUM_TOLERANCE)):
        raise ValueError(
            "y_soft_train rows on primary-labelled rows must sum to 1.0 "
            f"(tolerance {SOFT_LABEL_ROW_SUM_TOLERANCE})."
        )
    normalized = soft.copy()
    normalized[primary_rows] = soft[primary_rows] / row_sums[:, None]
    return normalized.astype(np.float32)


def _soft_multiclass_loss_per_sample(
    *,
    F: Any,
    logits: Any,
    soft_targets: Any,
    label_smoothing: float,
) -> Any:
    """Computes soft-label cross-entropy with optional uniform label smoothing."""
    if label_smoothing > 0.0:
        n_classes = int(logits.shape[-1])
        soft_targets = (1.0 - label_smoothing) * soft_targets + label_smoothing / n_classes
    return -(soft_targets * F.log_softmax(logits, dim=-1)).sum(dim=-1)


def _vad_loss_per_sample(
    *,
    F: Any,
    torch: Any,
    pred: Any,
    target: Any,
    mask: Any,
    kind: str,
) -> Any:
    """Per-sample VAD loss; CCC terms are batch-level scalars broadcast over rows."""
    mse = F.mse_loss(pred, target, reduction="none").mean(dim=1)
    if kind == "mse":
        return mse
    active = mask.to(dtype=torch.bool)
    if not bool(torch.any(active)):
        return mse
    from ser._internal.heads.multitask_loss import concordance_correlation_loss

    ccc = concordance_correlation_loss(pred[active], target[active])
    if kind == "ccc":
        return ccc.expand(mse.shape[0])
    return 0.5 * mse + 0.5 * ccc


def _validate_primary_mask(
    primary_mask: NDArray[np.bool_] | None,
    *,
    n_rows: int,
    auxiliary_targets: Mapping[str, NDArray[np.floating[Any]]] | None,
    auxiliary_masks: Mapping[str, NDArray[np.bool_]] | None,
) -> NDArray[np.bool_]:
    """Returns the row-aligned primary mask; every masked-out row must carry an aux target."""
    if primary_mask is None:
        return np.ones(n_rows, dtype=np.bool_)
    mask = np.asarray(primary_mask)
    if mask.dtype != np.bool_ or mask.shape != (n_rows,):
        raise ValueError("primary_mask must be a boolean vector aligned to x_train rows.")
    if not bool(np.any(mask)):
        raise ValueError("primary_mask must keep at least one primary-labelled row.")
    covered = np.zeros(n_rows, dtype=np.bool_)
    for task, aux_mask in (auxiliary_masks or {}).items():
        if auxiliary_targets is None or task not in auxiliary_targets:
            continue
        task_mask = np.asarray(aux_mask, dtype=np.bool_)
        task_targets = np.asarray(auxiliary_targets[task])
        if task_mask.shape == (n_rows,) and task_targets.shape[:1] == (n_rows,):
            covered |= task_mask
    if bool(np.any(~mask & ~covered)):
        raise ValueError(
            "Auxiliary-only rows (primary_mask=False) must carry at least one auxiliary target."
        )
    return mask


def _train_torch_mlp_head_scoped(
    *,
    torch: Any,
    nn: Any,
    F: Any,
    cfg: TorchHeadTrainConfig,
    rng: np.random.Generator,
    scaler: StandardScaler,
    x_tr_scaled: NDArray[np.float32],
    y_tr_idx: NDArray[np.int64],
    classes: tuple[str, ...],
    sample_weight: NDArray[np.floating[Any]] | None,
    has_dev: bool,
    x_dv_t: Any,
    y_dv_idx: list[int] | None,
    dev_sample_ids: Sequence[str] | None,
    auxiliary_targets: Mapping[str, NDArray[np.floating[Any]]] | None,
    auxiliary_masks: Mapping[str, NDArray[np.bool_]] | None,
    teacher_logits: NDArray[np.float32] | None = None,
    primary_mask: NDArray[np.bool_] | None = None,
    y_soft: NDArray[np.float32] | None = None,
) -> TorchHeadTrainResult:

    # Build shared trunk + primary head (binary uses 1 output logit for sklearn parity).
    trunk_layers: list[Any] = []
    in_dim = int(x_tr_scaled.shape[1])
    for hidden_dim in cfg.hidden_dims:
        trunk_layers.append(nn.Linear(in_dim, hidden_dim))
        trunk_layers.append(nn.ReLU())
        if cfg.dropout > 0.0:
            trunk_layers.append(nn.Dropout(cfg.dropout))
        in_dim = hidden_dim
    trunk = nn.Sequential(*trunk_layers)
    out_dim = 1 if len(classes) == 2 else len(classes)
    primary_head = nn.Linear(in_dim, out_dim)

    aux_heads = nn.ModuleDict()
    aux_tensors: dict[str, Any] = {}
    aux_mask_tensors: dict[str, Any] = {}
    multitask_loss: Any = None
    if auxiliary_targets and auxiliary_masks:
        from ser._internal.heads.multitask_loss import MaskedUncertaintyWeightedLoss

        active_aux: list[str] = []
        for task_name, target_arr in auxiliary_targets.items():
            if task_name not in auxiliary_masks:
                continue
            t_arr = np.asarray(target_arr, dtype=np.float32)
            m_arr = np.asarray(auxiliary_masks[task_name], dtype=bool)
            if t_arr.shape[0] != x_tr_scaled.shape[0] or m_arr.shape[0] != x_tr_scaled.shape[0]:
                continue
            if not bool(np.any(m_arr)):
                continue
            t_2d = t_arr[:, None] if t_arr.ndim == 1 else t_arr
            aux_heads[task_name] = nn.Linear(in_dim, int(t_2d.shape[1]))
            aux_tensors[task_name] = torch.from_numpy(t_2d)
            aux_mask_tensors[task_name] = torch.from_numpy(m_arr)
            active_aux.append(task_name)
        if active_aux:
            multitask_loss = MaskedUncertaintyWeightedLoss(["primary_emotion", *active_aux])
    primary_mask_t = torch.from_numpy(primary_mask) if primary_mask is not None else None
    if primary_mask_t is not None and multitask_loss is None:
        raise ValueError("Auxiliary-only rows require at least one active auxiliary head.")

    ema_params: list[Any] = list(trunk.parameters()) + list(primary_head.parameters())
    ema_shadow: list[Any] | None = (
        [param.detach().clone() for param in ema_params] if cfg.ema_decay > 0.0 else None
    )
    vad_ema_params: list[Any] = (
        list(aux_heads["vad"].parameters()) if cfg.ema_decay > 0.0 and "vad" in aux_heads else []
    )
    vad_ema_shadow: list[Any] | None = (
        [param.detach().clone() for param in vad_ema_params] if vad_ema_params else None
    )

    params: list[Any] = list(ema_params)
    if len(aux_heads) > 0:
        params += list(aux_heads.parameters())
    if multitask_loss is not None:
        params += list(multitask_loss.parameters())

    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.max_epochs - cfg.warmup_epochs)
    )

    x_tr_t = torch.from_numpy(x_tr_scaled)
    y_tr_t = torch.from_numpy(y_tr_idx)
    y_soft_t = torch.from_numpy(y_soft) if y_soft is not None else None
    teacher_t = torch.from_numpy(teacher_logits) if teacher_logits is not None else None
    y_primary_idx = y_tr_idx[primary_mask] if primary_mask is not None else y_tr_idx
    log_priors_t = (
        torch.from_numpy(_compute_log_class_priors(y_primary_idx, len(classes)))
        if cfg.logit_adjust_tau > 0.0 and len(classes) > 2
        else None
    )
    binary_prior_offset = (
        cfg.logit_adjust_tau * _compute_binary_log_prior_odds(y_primary_idx)
        if cfg.logit_adjust_tau > 0.0 and len(classes) == 2
        else 0.0
    )
    w_tr_t = (
        torch.from_numpy(np.asarray(sample_weight, dtype=np.float32))
        if sample_weight is not None
        else torch.ones(x_tr_scaled.shape[0], dtype=torch.float32)
    )

    n_samples = x_tr_scaled.shape[0]
    batch_size = max(1, min(cfg.batch_size, n_samples))

    def _snapshot_weights() -> list[tuple[NDArray[np.float32], NDArray[np.float32]]]:
        layers: list[tuple[NDArray[np.float32], NDArray[np.float32]]] = []
        for module in trunk:
            if isinstance(module, nn.Linear):
                layers.append(
                    (
                        module.weight.detach().cpu().numpy().T.copy(),
                        module.bias.detach().cpu().numpy().copy(),
                    )
                )
        layers.append(
            (
                primary_head.weight.detach().cpu().numpy().T.copy(),
                primary_head.bias.detach().cpu().numpy().copy(),
            )
        )
        return layers

    def _snapshot_vad_head() -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        if "vad" not in aux_heads:
            return None
        vad_module = aux_heads["vad"]
        if not isinstance(vad_module, nn.Linear) or int(vad_module.out_features) != 3:
            return None
        return (
            np.asarray(vad_module.weight.detach().cpu().numpy().T, dtype=np.float64).copy(),
            np.asarray(vad_module.bias.detach().cpu().numpy(), dtype=np.float64).copy(),
        )

    @contextmanager
    def _apply_ema_weights() -> Iterator[None]:
        if ema_shadow is None:
            yield
            return
        live_backup = [param.detach().clone() for param in ema_params]
        vad_live_backup = (
            [param.detach().clone() for param in vad_ema_params]
            if vad_ema_shadow is not None
            else None
        )
        with torch.no_grad():
            for param, shadow in zip(ema_params, ema_shadow, strict=True):
                param.copy_(shadow)
            if vad_ema_shadow is not None:
                for param, shadow in zip(vad_ema_params, vad_ema_shadow, strict=True):
                    param.copy_(shadow)
        try:
            yield
        finally:
            with torch.no_grad():
                for param, backup in zip(ema_params, live_backup, strict=True):
                    param.copy_(backup)
                if vad_live_backup is not None:
                    for param, backup in zip(vad_ema_params, vad_live_backup, strict=True):
                        param.copy_(backup)

    best_weights = _snapshot_weights()
    best_vad_head = _snapshot_vad_head()
    best_dev_uar: float | None = None
    best_epoch = 0
    stale_epochs = 0
    epochs_run = 0

    for epoch in range(1, cfg.max_epochs + 1):
        epochs_run = epoch
        if cfg.warmup_epochs > 0:
            if epoch <= cfg.warmup_epochs:
                warmup_scale = float(epoch) / float(cfg.warmup_epochs + 1)
                for group in optimizer.param_groups:
                    group["lr"] = cfg.learning_rate * warmup_scale
            elif epoch == cfg.warmup_epochs + 1:
                for group in optimizer.param_groups:
                    group["lr"] = cfg.learning_rate
        trunk.train()
        primary_head.train()
        aux_heads.train()

        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            idx_t = torch.from_numpy(idx)
            xb = x_tr_t[idx_t]
            yb = y_tr_t[idx_t]
            wb = w_tr_t[idx_t]

            if cfg.noise_std > 0.0:
                xb = xb + torch.randn_like(xb) * cfg.noise_std

            xb_clean = xb
            use_mixup = (
                cfg.mixup_alpha > 0.0
                and xb.shape[0] > 1
                and (multitask_loss is None or teacher_t is None)
            )
            p_idx: Any = None
            if use_mixup and primary_mask_t is not None:
                p_idx = torch.nonzero(primary_mask_t[idx_t], as_tuple=False).squeeze(1)
                use_mixup = p_idx.numel() > 1
            lam = 1.0
            yb_b = yb
            wb_b = wb
            mix_perm: Any = None
            if use_mixup:
                lam = float(rng.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                if p_idx is None:
                    mix_perm = torch.from_numpy(rng.permutation(xb.shape[0]))
                else:
                    mix_perm = torch.arange(xb.shape[0], dtype=torch.long)
                    mix_perm[p_idx] = p_idx[torch.from_numpy(rng.permutation(int(p_idx.numel())))]
                xb = lam * xb + (1.0 - lam) * xb[mix_perm]
                yb_b = yb[mix_perm]
                wb_b = wb[mix_perm]

            optimizer.zero_grad(set_to_none=True)
            features = trunk(xb)
            logits = primary_head(features)

            if len(classes) == 2:
                raw_bin = logits.squeeze(1)
                adj_bin = raw_bin + binary_prior_offset if binary_prior_offset != 0.0 else raw_bin
                if use_mixup:
                    loss_a = _binary_loss_per_sample(
                        F=F,
                        logits=adj_bin,
                        targets_idx=yb,
                        label_smoothing=cfg.label_smoothing,
                    )
                    loss_b = _binary_loss_per_sample(
                        F=F,
                        logits=adj_bin,
                        targets_idx=yb_b,
                        label_smoothing=cfg.label_smoothing,
                    )
                    per_sample = lam * loss_a * wb + (1.0 - lam) * loss_b * wb_b
                else:
                    per_sample = (
                        _binary_loss_per_sample(
                            F=F,
                            logits=adj_bin,
                            targets_idx=yb,
                            label_smoothing=cfg.label_smoothing,
                        )
                        * wb
                    )
            else:
                adj_logits = (
                    logits + cfg.logit_adjust_tau * log_priors_t
                    if log_priors_t is not None
                    else logits
                )
                if y_soft_t is not None:
                    q = y_soft_t[idx_t]
                    if use_mixup:
                        q = lam * q + (1.0 - lam) * q[mix_perm]
                        wb_mix = lam * wb + (1.0 - lam) * wb_b
                    else:
                        wb_mix = wb
                    per_sample = (
                        _soft_multiclass_loss_per_sample(
                            F=F,
                            logits=adj_logits,
                            soft_targets=q,
                            label_smoothing=cfg.label_smoothing,
                        )
                        * wb_mix
                    )
                elif use_mixup:
                    loss_a = _multiclass_loss_per_sample(
                        F=F,
                        logits=adj_logits,
                        targets=yb,
                        label_smoothing=cfg.label_smoothing,
                    )
                    loss_b = _multiclass_loss_per_sample(
                        F=F,
                        logits=adj_logits,
                        targets=yb_b,
                        label_smoothing=cfg.label_smoothing,
                    )
                    per_sample = lam * loss_a * wb + (1.0 - lam) * loss_b * wb_b
                else:
                    per_sample = (
                        _multiclass_loss_per_sample(
                            F=F,
                            logits=adj_logits,
                            targets=yb,
                            label_smoothing=cfg.label_smoothing,
                        )
                        * wb
                    )

            if teacher_t is not None and not use_mixup:
                tb = teacher_t[idx_t]
                temp = cfg.distill_temperature
                if len(classes) == 2:
                    t_prob = torch.sigmoid(tb.squeeze(1) / temp)
                    s_log_prob = F.logsigmoid(logits.squeeze(1) / temp)
                    s_log_1m = F.logsigmoid(-logits.squeeze(1) / temp)
                    kd = -(t_prob * s_log_prob + (1.0 - t_prob) * s_log_1m) * (temp * temp)
                else:
                    t_prob = torch.softmax(tb / temp, dim=1)
                    s_log_prob = F.log_softmax(logits / temp, dim=1)
                    kd = F.kl_div(s_log_prob, t_prob, reduction="none").sum(dim=1) * (temp * temp)
                alpha = cfg.distill_alpha
                per_sample = (1.0 - alpha) * per_sample + alpha * kd * wb

            if multitask_loss is not None:
                features_aux = trunk(xb_clean) if use_mixup else features
                task_losses: dict[str, Any] = {"primary_emotion": per_sample}
                task_masks: dict[str, Any] = {
                    "primary_emotion": (
                        primary_mask_t[idx_t]
                        if primary_mask_t is not None
                        else torch.ones(xb.shape[0], dtype=torch.bool)
                    )
                }
                for task_name, head_module in aux_heads.items():
                    pred_aux = head_module(features_aux)
                    target_aux = aux_tensors[task_name][idx_t]
                    mask_aux = aux_mask_tensors[task_name][idx_t]
                    if task_name == "vad":
                        task_losses[task_name] = _vad_loss_per_sample(
                            F=F,
                            torch=torch,
                            pred=pred_aux,
                            target=target_aux,
                            mask=mask_aux,
                            kind=cfg.vad_loss_kind,
                        )
                    else:
                        task_losses[task_name] = F.mse_loss(
                            pred_aux, target_aux, reduction="none"
                        ).mean(dim=1)
                    task_masks[task_name] = mask_aux
                loss = multitask_loss(task_losses, task_masks)
            else:
                loss = per_sample.mean()

            loss.backward()
            optimizer.step()
            if ema_shadow is not None:
                decay = cfg.ema_decay
                one_minus_decay = 1.0 - decay
                with torch.no_grad():
                    for shadow, param in zip(ema_shadow, ema_params, strict=True):
                        shadow.mul_(decay).add_(param.detach(), alpha=one_minus_decay)
                    if vad_ema_shadow is not None:
                        for shadow, param in zip(vad_ema_shadow, vad_ema_params, strict=True):
                            shadow.mul_(decay).add_(param.detach(), alpha=one_minus_decay)

        if epoch > cfg.warmup_epochs:
            scheduler.step()

        if has_dev and x_dv_t is not None and y_dv_idx is not None:
            with _apply_ema_weights():
                trunk.eval()
                primary_head.eval()
                with torch.no_grad():
                    dev_logits = primary_head(trunk(x_dv_t))
                    if len(classes) == 2:
                        pos = torch.sigmoid(dev_logits.squeeze(1)).cpu().numpy()
                        dev_probs = np.column_stack((1.0 - pos, pos)).astype(np.float64)
                    else:
                        dev_probs = (
                            torch.softmax(dev_logits, dim=1).cpu().numpy().astype(np.float64)
                        )
                dev_uar = _utterance_dev_uar(
                    probs=dev_probs, y_true=y_dv_idx, sample_ids=dev_sample_ids
                )
                if best_dev_uar is None or dev_uar > best_dev_uar + 1e-5:
                    best_dev_uar = dev_uar
                    best_epoch = epoch
                    best_weights = _snapshot_weights()
                    best_vad_head = _snapshot_vad_head()
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= cfg.patience:
                        break
        else:
            with _apply_ema_weights():
                best_epoch = epoch
                best_weights = _snapshot_weights()
                best_vad_head = _snapshot_vad_head()

    pipeline = _export_to_sklearn_pipeline(
        scaler=scaler,
        linear_layers=best_weights,
        classes=classes,
        hidden_dims=cfg.hidden_dims,
        seed=cfg.seed,
    )
    if best_vad_head is not None and not (
        np.all(np.isfinite(best_vad_head[0])) and np.all(np.isfinite(best_vad_head[1]))
    ):
        raise ValueError("Trained torch VAD head produced non-finite weights; refusing export.")
    return TorchHeadTrainResult(
        pipeline=pipeline,
        best_epoch=best_epoch,
        epochs_run=epochs_run,
        best_dev_uar=best_dev_uar,
        classes=classes,
        vad_head=best_vad_head,
    )


__all__ = [
    "TorchHeadTrainConfig",
    "TorchHeadTrainResult",
    "train_torch_mlp_head",
]
