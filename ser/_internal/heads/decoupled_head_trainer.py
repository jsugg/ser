"""Deterministic PyTorch trainer for decoupled ResNet (LN+GELU) + dedicated VAD trunk heads.

Trains two independent branches over standardized embedding features:
1. Categorical head: ``Linear -> LN -> GELU`` projection + ``N`` residual LN+GELU blocks + linear
   output, trained with AdamW, linear warmup + cosine LR decay, optional Mixup / Gaussian jitter /
   soft labels / sample weights / EMA, and speaker-disjoint dev macro-UAR early stopping.
2. Dedicated VAD trunk: standalone ``(Linear -> LN -> GELU)^k -> Linear -> tanh`` network trained
   strictly on VAD-labeled rows with MSE / CCC / joint MSE+CCC loss, EMA, and optional dev VAD
   mean-CCC early stopping — zero gradient interference with the categorical branch.

Both branches export directly to data-only :class:`ScaledResidualHead` and
:class:`DecoupledVadTrunkWeights` structs for zero-PyTorch ``.ser`` inference via ``SafeClassifier``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

from ser._internal.heads.torch_trainer import (
    VAD_LOSS_KINDS,
    TorchHeadConfigError,
    _binary_loss_per_sample,
    _import_torch,
    _multiclass_loss_per_sample,
    _scoped_torch_determinism,
    _soft_multiclass_loss_per_sample,
    _utterance_dev_uar,
    _vad_loss_per_sample,
    _validate_soft_labels,
)
from ser._internal.models.artifact_safe import (
    DecoupledVadTrunkWeights,
    LayerNormParams,
    NormLinearLayer,
    ResidualBlockWeights,
    ResidualHeadWeights,
    ScaledResidualHead,
)

_VAD_SEED_OFFSET: Final[int] = 17009


@dataclass(frozen=True, slots=True)
class DecoupledHeadTrainConfig:
    """Hyperparameters for decoupled ResNet LN+GELU categorical head and dedicated VAD trunk."""

    hidden_dim: int = 512
    num_residual_blocks: int = 1
    dropout: float = 0.30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 512
    max_epochs: int = 50
    patience: int = 10
    label_smoothing: float = 0.05
    noise_std: float = 0.02
    mixup_alpha: float = 0.2
    ema_decay: float = 0.995
    warmup_epochs: int = 5
    grad_clip_norm: float = 2.0
    vad_hidden_dims: tuple[int, ...] = (300, 300)
    vad_dropout: float = 0.20
    vad_learning_rate: float = 1e-3
    vad_weight_decay: float = 1e-2
    vad_batch_size: int = 512
    vad_max_epochs: int = 40
    vad_patience: int = 8
    vad_noise_std: float = 0.015
    vad_warmup_epochs: int = 5
    vad_loss_kind: Literal["mse", "ccc", "mse_ccc"] = "mse_ccc"
    seed: int = 42

    def validate(self) -> None:
        """Validate all decoupled training hyperparameters before fitting."""
        for name, int_val in (
            ("hidden_dim", self.hidden_dim),
            ("num_residual_blocks", self.num_residual_blocks),
            ("batch_size", self.batch_size),
            ("max_epochs", self.max_epochs),
            ("patience", self.patience),
            ("vad_batch_size", self.vad_batch_size),
            ("vad_max_epochs", self.vad_max_epochs),
            ("vad_patience", self.vad_patience),
        ):
            if isinstance(int_val, bool) or not isinstance(int_val, int) or int_val < 1:
                raise TorchHeadConfigError(f"{name} must be a positive integer, got {int_val!r}.")
        if (
            not isinstance(self.vad_hidden_dims, tuple)
            or not self.vad_hidden_dims
            or any(
                isinstance(dim, bool) or not isinstance(dim, int) or dim < 1
                for dim in self.vad_hidden_dims
            )
        ):
            raise TorchHeadConfigError(
                f"vad_hidden_dims must be a non-empty tuple of positive integers, "
                f"got {self.vad_hidden_dims!r}."
            )
        for name, unit_val in (
            ("dropout", self.dropout),
            ("vad_dropout", self.vad_dropout),
            ("ema_decay", self.ema_decay),
            ("label_smoothing", self.label_smoothing),
        ):
            if (
                isinstance(unit_val, bool)
                or not isinstance(unit_val, (int, float))
                or not math.isfinite(unit_val)
                or not (0.0 <= float(unit_val) < 1.0)
            ):
                raise TorchHeadConfigError(f"{name} must be in [0.0, 1.0), got {unit_val!r}.")
        for name, pos_val in (
            ("learning_rate", self.learning_rate),
            ("vad_learning_rate", self.vad_learning_rate),
            ("grad_clip_norm", self.grad_clip_norm),
        ):
            if (
                isinstance(pos_val, bool)
                or not isinstance(pos_val, (int, float))
                or not math.isfinite(pos_val)
                or float(pos_val) <= 0.0
            ):
                raise TorchHeadConfigError(f"{name} must be > 0, got {pos_val!r}.")
        for name, nonneg_val in (
            ("weight_decay", self.weight_decay),
            ("vad_weight_decay", self.vad_weight_decay),
            ("noise_std", self.noise_std),
            ("vad_noise_std", self.vad_noise_std),
            ("mixup_alpha", self.mixup_alpha),
        ):
            if (
                isinstance(nonneg_val, bool)
                or not isinstance(nonneg_val, (int, float))
                or not math.isfinite(nonneg_val)
                or float(nonneg_val) < 0.0
            ):
                raise TorchHeadConfigError(f"{name} must be >= 0, got {nonneg_val!r}.")
        for name, warm, max_ep in (
            ("warmup_epochs", self.warmup_epochs, self.max_epochs),
            ("vad_warmup_epochs", self.vad_warmup_epochs, self.vad_max_epochs),
        ):
            if (
                isinstance(warm, bool)
                or not isinstance(warm, int)
                or warm < 0
                or (warm > 0 and warm >= max_ep)
            ):
                raise TorchHeadConfigError(
                    f"{name} must be in [0, {max(0, max_ep - 1)}], got {warm!r}."
                )
        if self.vad_loss_kind not in VAD_LOSS_KINDS:
            raise TorchHeadConfigError(
                f"vad_loss_kind must be one of {VAD_LOSS_KINDS}, got {self.vad_loss_kind!r}."
            )


@dataclass(frozen=True, slots=True)
class DecoupledHeadTrainResult:
    """Data-only exported residual head, optional dedicated VAD trunk, and fit diagnostics."""

    head: ScaledResidualHead
    vad_trunk: DecoupledVadTrunkWeights | None
    best_epoch: int
    epochs_run: int
    best_dev_uar: float | None
    vad_best_epoch: int | None
    vad_best_dev_ccc: float | None
    classes: tuple[str, ...]


def _ccc_numpy(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    mt, mp = float(y_true.mean()), float(y_pred.mean())
    vt, vp = float(y_true.var()), float(y_pred.var())
    cov = float(np.mean((y_true - mt) * (y_pred - mp)))
    denom = vt + vp + (mt - mp) ** 2
    return float(2.0 * cov / denom) if denom > 1e-12 else 0.0


def _mean_vad_ccc(y_true: NDArray[np.float32], y_pred: NDArray[np.float32]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean([_ccc_numpy(yt[:, d], yp[:, d]) for d in range(3)]))


def _extract_norm_linear(linear: Any, norm: Any) -> NormLinearLayer:
    return NormLinearLayer(
        coefs=np.asarray(linear.weight.detach().cpu().numpy().T, dtype=np.float32).copy(),
        bias=np.asarray(linear.bias.detach().cpu().numpy(), dtype=np.float32).copy(),
        norm=LayerNormParams(
            weight=np.asarray(norm.weight.detach().cpu().numpy(), dtype=np.float32).copy(),
            bias=np.asarray(norm.bias.detach().cpu().numpy(), dtype=np.float32).copy(),
            eps=float(norm.eps),
        ),
    )


def _cosine_warmup_lr(base_lr: float, *, epoch: int, warmup_epochs: int, max_epochs: int) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return max(base_lr * (float(epoch) / float(warmup_epochs)), 1e-6)
    decay_steps = max(1, max_epochs - warmup_epochs)
    progress = min(1.0, max(0.0, float(epoch - warmup_epochs) / float(decay_steps)))
    return max(base_lr * 0.5 * (1.0 + math.cos(math.pi * progress)), 1e-5)


def _ema_step_decay(base_decay: float, step: int) -> float:
    """Step-dependent EMA decay warmup so short runs track learned weights instead of init."""
    return min(base_decay, float(1 + step) / float(10 + step))


@contextmanager
def _apply_ema(
    torch: Any,
    params: list[Any],
    shadow: list[Any] | None,
) -> Iterator[None]:
    if shadow is None:
        yield
        return
    backup = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, s in zip(params, shadow, strict=True):
            p.copy_(s)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, b in zip(params, backup, strict=True):
                p.copy_(b)


def train_dedicated_vad_trunk(
    *,
    x_train_scaled: NDArray[np.floating[Any]],
    vad_targets: NDArray[np.floating[Any]],
    vad_mask: NDArray[np.bool_],
    config: DecoupledHeadTrainConfig,
    x_dev_scaled: NDArray[np.floating[Any]] | None = None,
    vad_dev_targets: NDArray[np.floating[Any]] | None = None,
    vad_dev_mask: NDArray[np.bool_] | None = None,
    num_threads: int = 1,
) -> tuple[DecoupledVadTrunkWeights | None, int | None, float | None]:
    """Trains a standalone ``LN+GELU -> tanh`` VAD trunk strictly on VAD-labeled rows."""
    config.validate()
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise TorchHeadConfigError(f"num_threads must be a positive integer, got {num_threads!r}.")
    x_tr = np.asarray(x_train_scaled, dtype=np.float32)
    if x_tr.ndim != 2 or x_tr.shape[0] == 0:
        raise ValueError("x_train_scaled must be a non-empty 2D matrix.")
    if not np.all(np.isfinite(x_tr)):
        raise ValueError("x_train_scaled must contain only finite values.")
    x_dv: NDArray[np.float32] | None = None
    if x_dev_scaled is not None:
        x_dv = np.asarray(x_dev_scaled, dtype=np.float32)
        if x_dv.ndim != 2 or x_dv.shape[1] != x_tr.shape[1]:
            raise ValueError(
                f"x_dev_scaled must be a 2D matrix with {x_tr.shape[1]} features, got {x_dv.shape}."
            )
        if x_dv.shape[0] > 0 and not np.all(np.isfinite(x_dv)):
            raise ValueError("x_dev_scaled must contain only finite values.")

    mask = np.asarray(vad_mask, dtype=np.bool_)
    targets = np.asarray(vad_targets, dtype=np.float32)
    if mask.ndim != 1 or mask.shape[0] != x_tr.shape[0]:
        raise ValueError("vad_mask must be a 1D boolean vector aligned to x_train.")
    if targets.ndim != 2 or targets.shape != (x_tr.shape[0], 3):
        raise ValueError(f"vad_targets must have shape ({x_tr.shape[0]}, 3).")
    active_idx = np.nonzero(mask)[0]
    if active_idx.size == 0:
        return None, None, None
    if not np.all(np.isfinite(targets[active_idx])):
        raise ValueError("Active vad_targets rows must contain only finite values.")

    torch, nn, F = _import_torch()
    vad_seed = config.seed + _VAD_SEED_OFFSET
    rng = np.random.default_rng(vad_seed)

    with _scoped_torch_determinism(torch, seed=vad_seed, num_threads=num_threads):
        linears = nn.ModuleList()
        norms = nn.ModuleList()
        dropouts = nn.ModuleList()
        width = int(x_tr.shape[1])
        for idx, h_dim in enumerate(config.vad_hidden_dims):
            linears.append(nn.Linear(width, h_dim))
            norms.append(nn.LayerNorm(h_dim))
            drop_rate = config.vad_dropout if idx == 0 else config.vad_dropout * 0.5
            dropouts.append(nn.Dropout(drop_rate) if drop_rate > 0.0 else nn.Identity())
            width = h_dim
        out_head = nn.Linear(width, 3)

        def forward(x_in: Any) -> Any:
            h = x_in
            for lin, ln, drop in zip(linears, norms, dropouts, strict=True):
                h = drop(F.gelu(ln(lin(h))))
            return torch.tanh(out_head(h))

        def snapshot() -> DecoupledVadTrunkWeights:
            return DecoupledVadTrunkWeights(
                layers=tuple(
                    _extract_norm_linear(lin, ln) for lin, ln in zip(linears, norms, strict=True)
                ),
                output=(
                    np.asarray(out_head.weight.detach().cpu().numpy().T, dtype=np.float32).copy(),
                    np.asarray(out_head.bias.detach().cpu().numpy(), dtype=np.float32).copy(),
                ),
            )

        all_params = (
            list(linears.parameters()) + list(norms.parameters()) + list(out_head.parameters())
        )
        ema_shadow: list[Any] | None = (
            [p.detach().clone() for p in all_params] if config.ema_decay > 0.0 else None
        )
        ema_step = 0
        optimizer = torch.optim.AdamW(
            all_params, lr=config.vad_learning_rate, weight_decay=config.vad_weight_decay
        )

        x_tr_t = torch.from_numpy(np.ascontiguousarray(x_tr[active_idx]))
        y_tr_t = torch.from_numpy(np.ascontiguousarray(targets[active_idx]))
        n_rows = int(active_idx.size)
        batch_size = max(1, min(config.vad_batch_size, n_rows))

        has_dev = False
        x_dv_t: Any = None
        y_dv_np: NDArray[np.float32] | None = None
        if x_dv is not None and vad_dev_targets is not None and vad_dev_mask is not None:
            dv_mask = np.asarray(vad_dev_mask, dtype=np.bool_)
            dv_targets = np.asarray(vad_dev_targets, dtype=np.float32)
            dv_idx = np.nonzero(dv_mask)[0]
            if (
                dv_mask.shape == (x_dv.shape[0],)
                and dv_targets.shape == (x_dv.shape[0], 3)
                and dv_idx.size >= 2
                and bool(np.all(np.isfinite(dv_targets[dv_idx])))
            ):
                x_dv_t = torch.from_numpy(np.ascontiguousarray(x_dv[dv_idx]))
                y_dv_np = dv_targets[dv_idx]
                has_dev = True

        best_trunk = snapshot()
        best_epoch = 0
        best_dev_ccc: float | None = None
        stale = 0
        all_ones_mask = torch.ones(batch_size, dtype=torch.bool)

        for epoch in range(1, config.vad_max_epochs + 1):
            lr = _cosine_warmup_lr(
                config.vad_learning_rate,
                epoch=epoch,
                warmup_epochs=config.vad_warmup_epochs,
                max_epochs=config.vad_max_epochs,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            linears.train()
            norms.train()
            dropouts.train()
            out_head.train()

            perm = rng.permutation(n_rows)
            for start in range(0, n_rows, batch_size):
                idx_t = torch.from_numpy(perm[start : start + batch_size])
                xb = x_tr_t[idx_t]
                yb = y_tr_t[idx_t]
                if config.vad_noise_std > 0.0:
                    xb = xb + torch.randn_like(xb) * config.vad_noise_std
                optimizer.zero_grad(set_to_none=True)
                pred = forward(xb)
                batch_mask = (
                    all_ones_mask
                    if xb.shape[0] == batch_size
                    else torch.ones(xb.shape[0], dtype=torch.bool)
                )
                loss = _vad_loss_per_sample(
                    F=F,
                    torch=torch,
                    pred=pred,
                    target=yb,
                    mask=batch_mask,
                    kind=config.vad_loss_kind,
                ).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, config.grad_clip_norm)
                optimizer.step()
                if ema_shadow is not None:
                    ema_step += 1
                    decay = _ema_step_decay(config.ema_decay, ema_step)
                    with torch.no_grad():
                        for s, p in zip(ema_shadow, all_params, strict=True):
                            s.mul_(decay).add_(p.detach(), alpha=1.0 - decay)

            if has_dev and x_dv_t is not None and y_dv_np is not None:
                with _apply_ema(torch, all_params, ema_shadow):
                    linears.eval()
                    norms.eval()
                    dropouts.eval()
                    out_head.eval()
                    with torch.no_grad():
                        pred_dv = forward(x_dv_t).cpu().numpy()
                    mean_ccc = _mean_vad_ccc(y_dv_np, pred_dv)
                    if best_dev_ccc is None or mean_ccc > best_dev_ccc + 1e-4:
                        best_dev_ccc = mean_ccc
                        best_epoch = epoch
                        best_trunk = snapshot()
                        stale = 0
                    else:
                        stale += 1
                        if stale >= config.vad_patience:
                            break
            else:
                with _apply_ema(torch, all_params, ema_shadow):
                    best_epoch = epoch
                    best_trunk = snapshot()

    return best_trunk, best_epoch, best_dev_ccc


def train_decoupled_res_head(
    *,
    x_train: NDArray[np.floating[Any]],
    y_train: Sequence[str],
    config: DecoupledHeadTrainConfig | None = None,
    sample_weight: NDArray[np.floating[Any]] | None = None,
    x_dev: NDArray[np.floating[Any]] | None = None,
    y_dev: Sequence[str] | None = None,
    dev_sample_ids: Sequence[str] | None = None,
    y_soft_train: NDArray[np.floating[Any]] | None = None,
    vad_targets: NDArray[np.floating[Any]] | None = None,
    vad_mask: NDArray[np.bool_] | None = None,
    vad_dev_targets: NDArray[np.floating[Any]] | None = None,
    vad_dev_mask: NDArray[np.bool_] | None = None,
    num_threads: int = 1,
) -> DecoupledHeadTrainResult:
    """Trains a decoupled ResNet LN+GELU categorical head and optional standalone VAD trunk."""
    cfg = config or DecoupledHeadTrainConfig()
    cfg.validate()
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise TorchHeadConfigError(f"num_threads must be a positive integer, got {num_threads!r}.")

    torch, nn, F = _import_torch()
    x_tr_raw = np.asarray(x_train, dtype=np.float32)
    if x_tr_raw.ndim != 2 or x_tr_raw.shape[0] == 0:
        raise ValueError("x_train must be a non-empty 2D matrix.")
    if not np.all(np.isfinite(x_tr_raw)):
        raise ValueError("x_train must contain only finite values.")
    y_tr_str = [str(label) for label in y_train]
    if len(y_tr_str) != x_tr_raw.shape[0]:
        raise ValueError("x_train and y_train lengths must match.")
    sample_weights_arr: NDArray[np.float32] | None = None
    if sample_weight is not None:
        sample_weights_arr = np.asarray(sample_weight, dtype=np.float32)
        if sample_weights_arr.ndim != 1 or sample_weights_arr.shape[0] != x_tr_raw.shape[0]:
            raise ValueError(
                f"sample_weight must be a 1D vector of length {x_tr_raw.shape[0]}, "
                f"got shape {sample_weights_arr.shape}."
            )
        if (
            not np.all(np.isfinite(sample_weights_arr))
            or bool(np.any(sample_weights_arr < 0.0))
            or float(np.sum(sample_weights_arr)) <= 0.0
        ):
            raise ValueError(
                "sample_weight must contain finite non-negative values with positive sum."
            )

    classes = tuple(sorted(set(y_tr_str)))
    if len(classes) < 2:
        raise ValueError("At least two classes are required to train a classifier head.")
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    y_tr_idx = np.asarray([class_to_idx[label] for label in y_tr_str], dtype=np.int64)
    primary_rows = np.ones(x_tr_raw.shape[0], dtype=np.bool_)
    y_soft = _validate_soft_labels(y_soft_train, primary_rows=primary_rows, classes=classes)

    scaler = StandardScaler()
    x_tr_scaled = np.asarray(scaler.fit_transform(x_tr_raw), dtype=np.float32)

    has_dev = x_dev is not None and y_dev is not None and len(y_dev) > 0
    x_dv_scaled: NDArray[np.float32] | None = None
    x_dv_t: Any = None
    y_dv_idx: list[int] | None = None
    if has_dev:
        assert x_dev is not None and y_dev is not None
        x_dv_raw = np.asarray(x_dev, dtype=np.float32)
        if x_dv_raw.ndim != 2 or x_dv_raw.shape[1] != x_tr_raw.shape[1]:
            raise ValueError(
                f"x_dev must be a 2D matrix with {x_tr_raw.shape[1]} features, "
                f"got {x_dv_raw.shape}."
            )
        if x_dv_raw.shape[0] != len(y_dev):
            raise ValueError("x_dev and y_dev lengths must match.")
        if not np.all(np.isfinite(x_dv_raw)):
            raise ValueError("x_dev must contain only finite values.")
        x_dv_scaled = np.asarray(scaler.transform(x_dv_raw), dtype=np.float32)
        y_dv_idx = [class_to_idx[str(label)] for label in y_dev if str(label) in class_to_idx]
        if len(y_dv_idx) == len(y_dev):
            x_dv_t = torch.from_numpy(x_dv_scaled)
        else:
            has_dev = False

    rng = np.random.default_rng(cfg.seed)
    with _scoped_torch_determinism(torch, seed=cfg.seed, num_threads=num_threads):
        in_dim = int(x_tr_scaled.shape[1])
        h_dim = cfg.hidden_dim
        out_dim = 1 if len(classes) == 2 else len(classes)

        proj_lin = nn.Linear(in_dim, h_dim)
        proj_ln = nn.LayerNorm(h_dim)
        proj_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

        blocks_m = nn.ModuleList()
        for _ in range(cfg.num_residual_blocks):
            blocks_m.append(
                nn.ModuleDict(
                    {
                        "lin1": nn.Linear(h_dim, h_dim),
                        "ln1": nn.LayerNorm(h_dim),
                        "drop": nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity(),
                        "lin2": nn.Linear(h_dim, h_dim),
                        "ln2": nn.LayerNorm(h_dim),
                    }
                )
            )
        head_lin = nn.Linear(h_dim, out_dim)

        def forward_cat(x_in: Any) -> Any:
            h = proj_drop(F.gelu(proj_ln(proj_lin(x_in))))
            for blk in blocks_m:
                r = blk["drop"](F.gelu(blk["ln1"](blk["lin1"](h))))
                r = blk["ln2"](blk["lin2"](r))
                h = F.gelu(h + r)
            return head_lin(h)

        def snapshot_cat() -> ResidualHeadWeights:
            return ResidualHeadWeights(
                projection=_extract_norm_linear(proj_lin, proj_ln),
                blocks=tuple(
                    ResidualBlockWeights(
                        first=_extract_norm_linear(blk["lin1"], blk["ln1"]),
                        second=_extract_norm_linear(blk["lin2"], blk["ln2"]),
                    )
                    for blk in blocks_m
                ),
                output=(
                    np.asarray(head_lin.weight.detach().cpu().numpy().T, dtype=np.float32).copy(),
                    np.asarray(head_lin.bias.detach().cpu().numpy(), dtype=np.float32).copy(),
                ),
            )

        all_modules = nn.ModuleList([proj_lin, proj_ln, proj_drop, blocks_m, head_lin])
        all_params = list(all_modules.parameters())
        ema_shadow: list[Any] | None = (
            [p.detach().clone() for p in all_params] if cfg.ema_decay > 0.0 else None
        )
        ema_step = 0
        optimizer = torch.optim.AdamW(
            all_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )

        x_tr_t = torch.from_numpy(x_tr_scaled)
        y_tr_t = torch.from_numpy(y_tr_idx)
        y_soft_t = torch.from_numpy(y_soft) if y_soft is not None else None
        w_tr_t = (
            torch.from_numpy(np.ascontiguousarray(sample_weights_arr))
            if sample_weights_arr is not None
            else torch.ones(x_tr_scaled.shape[0], dtype=torch.float32)
        )

        n_samples = int(x_tr_scaled.shape[0])
        batch_size = max(1, min(cfg.batch_size, n_samples))
        best_weights = snapshot_cat()
        best_epoch = 0
        epochs_run = 0
        best_dev_uar: float | None = None
        stale = 0

        for epoch in range(1, cfg.max_epochs + 1):
            epochs_run = epoch
            lr = _cosine_warmup_lr(
                cfg.learning_rate,
                epoch=epoch,
                warmup_epochs=cfg.warmup_epochs,
                max_epochs=cfg.max_epochs,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            all_modules.train()

            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                idx_t = torch.from_numpy(perm[start : start + batch_size])
                xb = x_tr_t[idx_t]
                yb = y_tr_t[idx_t]
                wb = w_tr_t[idx_t]

                use_mixup = cfg.mixup_alpha > 0.0 and xb.shape[0] > 1
                lam = 1.0
                yb_b = yb
                wb_b = wb
                mix_perm: Any = None
                if use_mixup:
                    lam = float(rng.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                    mix_perm = torch.from_numpy(rng.permutation(xb.shape[0]))
                    xb = lam * xb + (1.0 - lam) * xb[mix_perm]
                    yb_b = yb[mix_perm]
                    wb_b = wb[mix_perm]
                if cfg.noise_std > 0.0:
                    xb = xb + torch.randn_like(xb) * cfg.noise_std

                optimizer.zero_grad(set_to_none=True)
                logits = forward_cat(xb)
                if len(classes) == 2:
                    raw_bin = logits.squeeze(1)
                    if use_mixup:
                        loss_a = _binary_loss_per_sample(
                            F=F, logits=raw_bin, targets_idx=yb, label_smoothing=cfg.label_smoothing
                        )
                        loss_b = _binary_loss_per_sample(
                            F=F,
                            logits=raw_bin,
                            targets_idx=yb_b,
                            label_smoothing=cfg.label_smoothing,
                        )
                        per_sample = lam * loss_a * wb + (1.0 - lam) * loss_b * wb_b
                        weight_sum = (lam * wb + (1.0 - lam) * wb_b).sum().clamp(min=1e-6)
                    else:
                        per_sample = (
                            _binary_loss_per_sample(
                                F=F,
                                logits=raw_bin,
                                targets_idx=yb,
                                label_smoothing=cfg.label_smoothing,
                            )
                            * wb
                        )
                        weight_sum = wb.sum().clamp(min=1e-6)
                elif y_soft_t is not None:
                    q = y_soft_t[idx_t]
                    if use_mixup:
                        q = lam * q + (1.0 - lam) * q[mix_perm]
                        wb_eff = lam * wb + (1.0 - lam) * wb_b
                    else:
                        wb_eff = wb
                    per_sample = (
                        _soft_multiclass_loss_per_sample(
                            F=F,
                            logits=logits,
                            soft_targets=q,
                            label_smoothing=cfg.label_smoothing,
                        )
                        * wb_eff
                    )
                    weight_sum = wb_eff.sum().clamp(min=1e-6)
                elif use_mixup:
                    loss_a = _multiclass_loss_per_sample(
                        F=F, logits=logits, targets=yb, label_smoothing=cfg.label_smoothing
                    )
                    loss_b = _multiclass_loss_per_sample(
                        F=F, logits=logits, targets=yb_b, label_smoothing=cfg.label_smoothing
                    )
                    per_sample = lam * loss_a * wb + (1.0 - lam) * loss_b * wb_b
                    weight_sum = (lam * wb + (1.0 - lam) * wb_b).sum().clamp(min=1e-6)
                else:
                    per_sample = (
                        _multiclass_loss_per_sample(
                            F=F, logits=logits, targets=yb, label_smoothing=cfg.label_smoothing
                        )
                        * wb
                    )
                    weight_sum = wb.sum().clamp(min=1e-6)

                loss = per_sample.sum() / weight_sum
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip_norm)
                optimizer.step()
                if ema_shadow is not None:
                    ema_step += 1
                    decay = _ema_step_decay(cfg.ema_decay, ema_step)
                    with torch.no_grad():
                        for s, p in zip(ema_shadow, all_params, strict=True):
                            s.mul_(decay).add_(p.detach(), alpha=1.0 - decay)

            if has_dev and x_dv_t is not None and y_dv_idx is not None:
                with _apply_ema(torch, all_params, ema_shadow):
                    all_modules.eval()
                    with torch.no_grad():
                        dv_logits = forward_cat(x_dv_t)
                        if len(classes) == 2:
                            pos = torch.sigmoid(dv_logits.squeeze(1)).cpu().numpy()
                            dv_probs = np.column_stack((1.0 - pos, pos)).astype(np.float64)
                        else:
                            dv_probs = (
                                torch.softmax(dv_logits, dim=1).cpu().numpy().astype(np.float64)
                            )
                    dv_uar = _utterance_dev_uar(
                        probs=dv_probs, y_true=y_dv_idx, sample_ids=dev_sample_ids
                    )
                    if best_dev_uar is None or dv_uar > best_dev_uar + 1e-5:
                        best_dev_uar = dv_uar
                        best_epoch = epoch
                        best_weights = snapshot_cat()
                        stale = 0
                    else:
                        stale += 1
                        if stale >= cfg.patience:
                            break
            else:
                with _apply_ema(torch, all_params, ema_shadow):
                    best_epoch = epoch
                    best_weights = snapshot_cat()

    mean_arr = (
        np.asarray(scaler.mean_, dtype=np.float64).copy() if scaler.mean_ is not None else None
    )
    scale_arr = (
        np.asarray(scaler.scale_, dtype=np.float64).copy() if scaler.scale_ is not None else None
    )
    head = ScaledResidualHead(
        classes=classes,
        residual_head=best_weights,
        mean=mean_arr,
        scale=scale_arr,
    )

    vad_trunk: DecoupledVadTrunkWeights | None = None
    vad_best_epoch: int | None = None
    vad_best_dev_ccc: float | None = None
    if vad_targets is not None and vad_mask is not None:
        vad_trunk, vad_best_epoch, vad_best_dev_ccc = train_dedicated_vad_trunk(
            x_train_scaled=x_tr_scaled,
            vad_targets=vad_targets,
            vad_mask=vad_mask,
            config=cfg,
            x_dev_scaled=x_dv_scaled,
            vad_dev_targets=vad_dev_targets,
            vad_dev_mask=vad_dev_mask,
            num_threads=num_threads,
        )

    return DecoupledHeadTrainResult(
        head=head,
        vad_trunk=vad_trunk,
        best_epoch=best_epoch,
        epochs_run=epochs_run,
        best_dev_uar=best_dev_uar,
        vad_best_epoch=vad_best_epoch,
        vad_best_dev_ccc=vad_best_dev_ccc,
        classes=classes,
    )


__all__ = [
    "DecoupledHeadTrainConfig",
    "DecoupledHeadTrainResult",
    "train_decoupled_res_head",
    "train_dedicated_vad_trunk",
]
