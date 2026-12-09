"""Masked uncertainty-weighted objectives for auxiliary training heads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn


def concordance_correlation_loss(preds: Tensor, targets: Tensor, *, eps: float = 1e-8) -> Tensor:
    """Returns the per-dimension mean of ``1 - CCC`` as a scalar tensor.

    Accepts ``(B, D)`` or ``(B,)`` inputs. Batches with fewer than two rows have no defined
    variance, so they fall back to MSE to keep small trailing batches finite.
    """
    if preds.shape != targets.shape:
        raise ValueError("preds and targets must share the same shape.")
    if preds.ndim not in (1, 2):
        raise ValueError("concordance_correlation_loss expects 1D or 2D tensors.")
    preds_2d = preds.unsqueeze(1) if preds.ndim == 1 else preds
    targets_2d = targets.unsqueeze(1) if targets.ndim == 1 else targets
    if preds_2d.shape[0] < 2:
        return torch.mean((preds_2d - targets_2d) ** 2)
    mean_p = preds_2d.mean(dim=0)
    mean_t = targets_2d.mean(dim=0)
    centred_p = preds_2d - mean_p
    centred_t = targets_2d - mean_t
    var_p = (centred_p**2).mean(dim=0)
    var_t = (centred_t**2).mean(dim=0)
    cov = (centred_p * centred_t).mean(dim=0)
    ccc = (2.0 * cov) / (var_p + var_t + (mean_p - mean_t) ** 2 + eps)
    return torch.mean(1.0 - ccc)


def concordance_correlation_coefficient(
    y_true: NDArray[np.floating[Any]],
    y_pred: NDArray[np.floating[Any]],
    *,
    eps: float = 1e-8,
) -> float:
    """Returns Lin's concordance correlation coefficient for two 1D arrays."""
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if true_arr.ndim != 1 or true_arr.shape != pred_arr.shape or true_arr.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1D arrays of equal length.")
    mean_t = float(true_arr.mean())
    mean_p = float(pred_arr.mean())
    var_t = float(true_arr.var())
    var_p = float(pred_arr.var())
    cov = float(np.mean((true_arr - mean_t) * (pred_arr - mean_p)))
    return (2.0 * cov) / (var_t + var_p + (mean_t - mean_p) ** 2 + eps)


class MaskedUncertaintyWeightedLoss(nn.Module):
    """Combines available per-sample task losses with learned uncertainty weights."""

    def __init__(
        self,
        tasks: Sequence[str],
        *,
        primary_task: str = "primary_emotion",
        minimum_primary_weight: float = 0.25,
    ) -> None:
        """Initializes trainable log variances for a fixed task set."""
        super().__init__()
        normalized_tasks = tuple(dict.fromkeys(task.strip() for task in tasks if task.strip()))
        if not normalized_tasks:
            raise ValueError("At least one multitask objective is required.")
        if not 0.0 < minimum_primary_weight <= 1.0:
            raise ValueError("minimum_primary_weight must be within (0, 1].")
        if any("." in task for task in normalized_tasks):
            raise ValueError("Task names cannot contain '.'.")
        self.primary_task = primary_task
        self.minimum_primary_weight = minimum_primary_weight
        self.log_variances = nn.ParameterDict(
            {task: nn.Parameter(torch.zeros((), dtype=torch.float32)) for task in normalized_tasks}
        )

    def forward(
        self,
        losses: Mapping[str, Tensor],
        masks: Mapping[str, Tensor],
    ) -> Tensor:
        """Returns a scalar loss using only targets marked available by each mask."""
        total: Tensor | None = None
        active_tasks = 0
        for task, log_variance in self.log_variances.items():
            if task not in losses or task not in masks:
                continue
            task_losses = losses[task]
            mask = masks[task]
            if task_losses.ndim == 0:
                task_losses = task_losses.unsqueeze(0)
            if mask.shape != task_losses.shape:
                raise ValueError(f"Loss and mask shapes differ for task {task!r}.")
            active = mask.to(dtype=torch.bool)
            if not bool(torch.any(active)):
                continue
            mean_loss = task_losses[active].mean()
            weight = torch.exp(-log_variance)
            if task == self.primary_task:
                weight = torch.clamp_min(weight, self.minimum_primary_weight)
            weighted = weight * mean_loss + log_variance
            total = weighted if total is None else total + weighted
            active_tasks += 1
        if total is None or active_tasks == 0:
            raise ValueError("No available targets were supplied to the multitask loss.")
        return total
