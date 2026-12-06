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
from typing import Any, Final, cast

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
MAX_FOCAL_GAMMA: Final[float] = 10.0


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
    focal_gamma: float = 0.0
    ensemble_seeds: int | None = None
    distill_temperature: float = 2.0
    distill_alpha: float = 0.5
    seed: int = 42

    def validate(self) -> None:
        """Validates finite numeric bounds and integer counts before fitting."""
        if not self.hidden_dims or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in self.hidden_dims
        ):
            raise ValueError("hidden_dims must be a non-empty tuple of positive integers.")
        for name, value in (
            ("dropout", self.dropout),
            ("learning_rate", self.learning_rate),
            ("weight_decay", self.weight_decay),
            ("label_smoothing", self.label_smoothing),
            ("noise_std", self.noise_std),
            ("mixup_alpha", self.mixup_alpha),
            ("logit_adjust_tau", self.logit_adjust_tau),
            ("focal_gamma", self.focal_gamma),
            ("distill_temperature", self.distill_temperature),
            ("distill_alpha", self.distill_alpha),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number, got {value!r}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout!r}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate!r}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay!r}.")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(
                f"label_smoothing must be in [0.0, 1.0), got {self.label_smoothing!r}."
            )
        if self.noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {self.noise_std!r}.")
        if self.mixup_alpha < 0.0:
            raise ValueError(f"mixup_alpha must be >= 0, got {self.mixup_alpha!r}.")
        if not (0.0 <= self.logit_adjust_tau <= MAX_LOGIT_ADJUST_TAU):
            raise ValueError(
                f"logit_adjust_tau must be in [0.0, {MAX_LOGIT_ADJUST_TAU}], "
                f"got {self.logit_adjust_tau!r}."
            )
        if not (0.0 <= self.focal_gamma <= MAX_FOCAL_GAMMA):
            raise ValueError(
                f"focal_gamma must be in [0.0, {MAX_FOCAL_GAMMA}], got {self.focal_gamma!r}."
            )
        if not (MIN_DISTILL_TEMPERATURE <= self.distill_temperature <= MAX_DISTILL_TEMPERATURE):
            raise ValueError(
                f"distill_temperature must be in "
                f"[{MIN_DISTILL_TEMPERATURE}, {MAX_DISTILL_TEMPERATURE}], "
                f"got {self.distill_temperature!r}."
            )
        if not (0.0 <= self.distill_alpha <= 1.0):
            raise ValueError(f"distill_alpha must be in [0.0, 1.0], got {self.distill_alpha!r}.")
        for name, count in (
            ("batch_size", self.batch_size),
            ("max_epochs", self.max_epochs),
            ("patience", self.patience),
            ("seed", self.seed),
        ):
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError(f"{name} must be an integer, got {count!r}.")
        if self.batch_size < 1 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("batch_size, max_epochs, and patience must be >= 1.")
        if self.ensemble_seeds is not None and (
            isinstance(self.ensemble_seeds, bool)
            or not isinstance(self.ensemble_seeds, int)
            or not (2 <= self.ensemble_seeds <= MAX_ENSEMBLE_SEEDS)
        ):
            raise ValueError(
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
def _scoped_torch_determinism(torch_mod: Any, *, seed: int) -> Iterator[None]:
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
            torch_mod.set_num_threads(1)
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
    torch: Any,
    logits: Any,
    targets_idx: Any,
    label_smoothing: float,
    focal_gamma: float,
) -> Any:
    """Computes differentiable binary focal cross-entropy with optional label smoothing.

    Uses ``-expm1(log_pt)`` clamped away from zero so ``(1 - p_t)^gamma`` remains
    differentiable and finite even for ``0 < gamma < 1`` at saturated logits.
    """
    y_float = targets_idx.to(dtype=logits.dtype)
    if label_smoothing > 0.0:
        y_float = y_float * (1.0 - label_smoothing) + 0.5 * label_smoothing
    bce = F.binary_cross_entropy_with_logits(logits, y_float, reduction="none")
    if focal_gamma <= 0.0:
        return bce
    log_pt = torch.where(targets_idx == 1, F.logsigmoid(logits), F.logsigmoid(-logits))
    one_minus_pt = (-torch.expm1(log_pt)).clamp(min=1e-7)
    modulator = one_minus_pt.pow(focal_gamma)
    return modulator * bce


def _multiclass_loss_per_sample(
    *,
    F: Any,
    torch: Any,
    logits: Any,
    targets: Any,
    label_smoothing: float,
    focal_gamma: float,
) -> Any:
    """Computes differentiable multiclass focal cross-entropy with optional label smoothing.

    Uses ``-expm1(log_pt)`` clamped away from zero so ``(1 - p_t)^gamma`` remains
    differentiable and finite even for ``0 < gamma < 1`` at saturated logits.
    """
    ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=label_smoothing)
    if focal_gamma <= 0.0:
        return ce
    log_probs = F.log_softmax(logits, dim=1)
    log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    one_minus_pt = (-torch.expm1(log_pt)).clamp(min=1e-7)
    modulator = one_minus_pt.pow(focal_gamma)
    return modulator * ce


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
) -> TorchHeadTrainResult:
    """Trains a PyTorch ReLU MLP head and exports it as a ``.ser``-compatible sklearn Pipeline.

    When ``config.ensemble_seeds > 1``, trains an ensemble of ``ensemble_seeds`` heads with
    distinct deterministic seeds, averages their teacher logits on ``x_train``, and distills
    the ensemble into a single ``.ser``-compatible student head (zero inference overhead).
    """
    cfg = config or TorchHeadTrainConfig()
    cfg.validate()
    torch, nn, F = _import_torch()

    x_tr_raw = np.asarray(x_train, dtype=np.float32)
    if x_tr_raw.ndim != 2 or x_tr_raw.shape[0] == 0:
        raise ValueError("x_train must be a non-empty 2D matrix.")
    y_tr_str = [str(label) for label in y_train]
    if len(y_tr_str) != x_tr_raw.shape[0]:
        raise ValueError("x_train and y_train lengths must match.")

    classes = tuple(sorted(set(y_tr_str)))
    if len(classes) < 2:
        raise ValueError("At least two classes are required to train a classifier head.")
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    y_tr_idx = np.asarray([class_to_idx[label] for label in y_tr_str], dtype=np.int64)

    scaler = StandardScaler()
    x_tr_scaled = np.asarray(scaler.fit_transform(x_tr_raw), dtype=np.float32)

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
                focal_gamma=cfg.focal_gamma,
                ensemble_seeds=None,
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
            focal_gamma=cfg.focal_gamma,
            ensemble_seeds=None,
            distill_temperature=cfg.distill_temperature,
            distill_alpha=cfg.distill_alpha,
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
        )

    rng = np.random.default_rng(cfg.seed)
    with _scoped_torch_determinism(torch, seed=cfg.seed):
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
        )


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

    params: list[Any] = list(trunk.parameters()) + list(primary_head.parameters())
    if len(aux_heads) > 0:
        params += list(aux_heads.parameters())
    if multitask_loss is not None:
        params += list(multitask_loss.parameters())

    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.max_epochs))

    x_tr_t = torch.from_numpy(x_tr_scaled)
    y_tr_t = torch.from_numpy(y_tr_idx)
    teacher_t = torch.from_numpy(teacher_logits) if teacher_logits is not None else None
    log_priors_t = (
        torch.from_numpy(_compute_log_class_priors(y_tr_idx, len(classes)))
        if cfg.logit_adjust_tau > 0.0 and len(classes) > 2
        else None
    )
    binary_prior_offset = (
        cfg.logit_adjust_tau * _compute_binary_log_prior_odds(y_tr_idx)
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

    best_weights = _snapshot_weights()
    best_dev_uar: float | None = None
    best_epoch = 0
    stale_epochs = 0
    epochs_run = 0

    for epoch in range(1, cfg.max_epochs + 1):
        epochs_run = epoch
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

            use_mixup = cfg.mixup_alpha > 0.0 and xb.shape[0] > 1 and multitask_loss is None
            lam = 1.0
            yb_b = yb
            wb_b = wb
            if use_mixup:
                lam = float(rng.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                mix_perm = torch.from_numpy(rng.permutation(xb.shape[0]))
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
                        torch=torch,
                        logits=adj_bin,
                        targets_idx=yb,
                        label_smoothing=cfg.label_smoothing,
                        focal_gamma=cfg.focal_gamma,
                    )
                    loss_b = _binary_loss_per_sample(
                        F=F,
                        torch=torch,
                        logits=adj_bin,
                        targets_idx=yb_b,
                        label_smoothing=cfg.label_smoothing,
                        focal_gamma=cfg.focal_gamma,
                    )
                    per_sample = lam * loss_a * wb + (1.0 - lam) * loss_b * wb_b
                else:
                    per_sample = (
                        _binary_loss_per_sample(
                            F=F,
                            torch=torch,
                            logits=adj_bin,
                            targets_idx=yb,
                            label_smoothing=cfg.label_smoothing,
                            focal_gamma=cfg.focal_gamma,
                        )
                        * wb
                    )
            else:
                adj_logits = (
                    logits + cfg.logit_adjust_tau * log_priors_t
                    if log_priors_t is not None
                    else logits
                )
                if use_mixup:
                    loss_a = _multiclass_loss_per_sample(
                        F=F,
                        torch=torch,
                        logits=adj_logits,
                        targets=yb,
                        label_smoothing=cfg.label_smoothing,
                        focal_gamma=cfg.focal_gamma,
                    )
                    loss_b = _multiclass_loss_per_sample(
                        F=F,
                        torch=torch,
                        logits=adj_logits,
                        targets=yb_b,
                        label_smoothing=cfg.label_smoothing,
                        focal_gamma=cfg.focal_gamma,
                    )
                    per_sample = lam * loss_a * wb + (1.0 - lam) * loss_b * wb_b
                else:
                    per_sample = (
                        _multiclass_loss_per_sample(
                            F=F,
                            torch=torch,
                            logits=adj_logits,
                            targets=yb,
                            label_smoothing=cfg.label_smoothing,
                            focal_gamma=cfg.focal_gamma,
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
                task_losses: dict[str, Any] = {"primary_emotion": per_sample}
                task_masks: dict[str, Any] = {
                    "primary_emotion": torch.ones(xb.shape[0], dtype=torch.bool)
                }
                for task_name, head_module in aux_heads.items():
                    pred_aux = head_module(features)
                    target_aux = aux_tensors[task_name][idx_t]
                    task_losses[task_name] = F.mse_loss(
                        pred_aux, target_aux, reduction="none"
                    ).mean(dim=1)
                    task_masks[task_name] = aux_mask_tensors[task_name][idx_t]
                loss = multitask_loss(task_losses, task_masks)
            else:
                loss = per_sample.mean()

            loss.backward()
            optimizer.step()

        scheduler.step()

        if has_dev and x_dv_t is not None and y_dv_idx is not None:
            trunk.eval()
            primary_head.eval()
            with torch.no_grad():
                dev_logits = primary_head(trunk(x_dv_t))
                if len(classes) == 2:
                    pos = torch.sigmoid(dev_logits.squeeze(1)).cpu().numpy()
                    dev_probs = np.column_stack((1.0 - pos, pos)).astype(np.float64)
                else:
                    dev_probs = torch.softmax(dev_logits, dim=1).cpu().numpy().astype(np.float64)
            dev_uar = _utterance_dev_uar(
                probs=dev_probs, y_true=y_dv_idx, sample_ids=dev_sample_ids
            )
            if best_dev_uar is None or dev_uar > best_dev_uar + 1e-5:
                best_dev_uar = dev_uar
                best_epoch = epoch
                best_weights = _snapshot_weights()
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= cfg.patience:
                    break
        else:
            best_epoch = epoch
            best_weights = _snapshot_weights()

    pipeline = _export_to_sklearn_pipeline(
        scaler=scaler,
        linear_layers=best_weights,
        classes=classes,
        hidden_dims=cfg.hidden_dims,
        seed=cfg.seed,
    )
    return TorchHeadTrainResult(
        pipeline=pipeline,
        best_epoch=best_epoch,
        epochs_run=epochs_run,
        best_dev_uar=best_dev_uar,
        classes=classes,
    )


__all__ = [
    "TorchHeadTrainConfig",
    "TorchHeadTrainResult",
    "train_torch_mlp_head",
]
