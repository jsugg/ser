"""Tests for masked uncertainty-weighted multitask losses."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ser._internal.heads.multitask_loss import (
    MaskedUncertaintyWeightedLoss,
    concordance_correlation_coefficient,
    concordance_correlation_loss,
)


def test_missing_auxiliary_targets_contribute_no_loss_or_gradient() -> None:
    """Unavailable auxiliary labels remain isolated from the primary objective."""
    objective = MaskedUncertaintyWeightedLoss(("primary_emotion", "vad"))
    primary = torch.tensor([1.0, 3.0], requires_grad=True)
    auxiliary = torch.tensor([100.0, 200.0], requires_grad=True)

    value = objective(
        {"primary_emotion": primary, "vad": auxiliary},
        {
            "primary_emotion": torch.tensor([True, True]),
            "vad": torch.tensor([False, False]),
        },
    )
    value.backward()

    assert value.item() == pytest.approx(2.0)
    assert primary.grad is not None
    assert auxiliary.grad is None
    assert objective.log_variances["vad"].grad is None


def test_loss_rejects_batches_without_any_available_target() -> None:
    """Silent zero-loss batches fail closed."""
    objective = MaskedUncertaintyWeightedLoss(("primary_emotion",))

    with pytest.raises(ValueError, match="No available targets"):
        objective(
            {"primary_emotion": torch.tensor([1.0])},
            {"primary_emotion": torch.tensor([False])},
        )


def test_ccc_loss_is_zero_for_identical_predictions() -> None:
    """Perfect agreement yields zero loss for 2D and 1D inputs."""
    targets = torch.tensor([[0.1, -0.5, 0.3], [0.7, 0.2, -0.4], [-0.3, 0.9, 0.0]])

    assert concordance_correlation_loss(targets.clone(), targets).item() == pytest.approx(
        0.0, abs=1e-6
    )
    assert concordance_correlation_loss(targets[:, 0].clone(), targets[:, 0]).item() == (
        pytest.approx(0.0, abs=1e-6)
    )


def test_ccc_loss_is_two_for_negated_centred_predictions() -> None:
    """Perfect anti-agreement yields CCC of -1, so loss approaches 2."""
    targets = torch.tensor([[-1.0, 2.0], [0.0, -1.0], [1.0, -1.0]])

    value = concordance_correlation_loss(-targets, targets)

    assert value.item() == pytest.approx(2.0, abs=1e-5)


def test_ccc_loss_single_row_batch_is_finite_and_differentiable() -> None:
    """Batch size 1 falls back to MSE instead of producing NaN."""
    preds = torch.tensor([[0.2, 0.4, -0.1]], requires_grad=True)
    targets = torch.tensor([[0.1, 0.4, 0.1]])

    value = concordance_correlation_loss(preds, targets)
    value.backward()

    assert math.isfinite(value.item())
    assert value.item() == pytest.approx(float(((preds - targets) ** 2).mean()))
    assert preds.grad is not None
    assert bool(torch.all(torch.isfinite(preds.grad)))


def test_ccc_loss_rejects_mismatched_shapes() -> None:
    """Shape mismatches fail closed."""
    with pytest.raises(ValueError, match="same shape"):
        concordance_correlation_loss(torch.zeros(4, 3), torch.zeros(4, 2))


def test_ccc_coefficient_perfect_and_negated() -> None:
    """NumPy helper reports 1.0 for identity and -1.0 for centred negation."""
    y_true = np.array([-1.0, -0.2, 0.0, 0.4, 0.8])
    y_true = y_true - y_true.mean()

    assert concordance_correlation_coefficient(y_true, y_true.copy()) == pytest.approx(1.0)
    assert concordance_correlation_coefficient(y_true, -y_true) == pytest.approx(-1.0)


def test_ccc_coefficient_penalizes_bias_and_single_sample_is_finite() -> None:
    """Location shift lowers CCC below Pearson's 1.0; one sample stays finite."""
    y_true = np.array([0.0, 1.0, 2.0, 3.0])

    assert concordance_correlation_coefficient(y_true, y_true + 1.0) < 1.0
    assert math.isfinite(concordance_correlation_coefficient(np.array([0.5]), np.array([0.5])))
    with pytest.raises(ValueError, match="1D"):
        concordance_correlation_coefficient(np.zeros((2, 2)), np.zeros((2, 2)))
