"""Post-hoc per-class logit bias calibration folded into MLPClassifier intercepts."""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    from ser._internal.models.artifact_safe import ScaledResidualHead

CALIBRATE_CLASS_BIAS_ENV: Final = "SER_CALIBRATE_CLASS_BIAS"
_SUPPORTED_ACTIVATIONS: Final = frozenset({"identity", "logistic", "tanh", "relu"})
_OPTIMALITY_GRAD_TOL: Final = 1e-5


def class_bias_calibration_enabled() -> bool:
    """Whether ``SER_CALIBRATE_CLASS_BIAS`` opts into post-hoc per-class logit bias calibration."""
    value = os.getenv(CALIBRATE_CLASS_BIAS_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _extract_scaler_and_mlp(pipeline: object) -> tuple[StandardScaler, MLPClassifier]:
    """Validate and unpack a fitted ``Pipeline(StandardScaler, MLPClassifier)``."""
    if not isinstance(pipeline, Pipeline) or type(pipeline) is not Pipeline:
        raise TypeError("Expected a fitted sklearn Pipeline(StandardScaler, MLPClassifier).")
    if len(pipeline.steps) != 2:
        raise ValueError("Expected a 2-step Pipeline(StandardScaler, MLPClassifier).")
    scaler = pipeline.steps[0][1]
    classifier = pipeline.steps[1][1]
    if type(scaler) is not StandardScaler or type(classifier) is not MLPClassifier:
        raise TypeError("Expected Pipeline steps (StandardScaler, MLPClassifier).")
    if (
        not hasattr(classifier, "coefs_")
        or not hasattr(classifier, "intercepts_")
        or len(classifier.coefs_) == 0
        or len(classifier.coefs_) != len(classifier.intercepts_)
    ):
        raise ValueError("MLPClassifier in pipeline must be fitted before bias calibration.")
    return scaler, classifier


def pipeline_logits(pipeline: Pipeline, features: ArrayLike) -> NDArray[np.float64]:
    """Compute raw pre-activation output logits for a fitted ``Pipeline(StandardScaler, MLPClassifier)``."""
    from scipy.special import expit

    scaler, classifier = _extract_scaler_and_mlp(pipeline)
    activation = str(classifier.activation)
    if activation not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported MLPClassifier activation: {activation!r}.")

    values = np.asarray(features, dtype=np.float64)
    expected_dim = int(np.asarray(classifier.coefs_[0]).shape[0])
    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[1] != expected_dim
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("Invalid feature matrix for pipeline_logits.")

    transformed = values.copy()
    if scaler.with_mean and getattr(scaler, "mean_", None) is not None:
        transformed -= np.asarray(scaler.mean_, dtype=np.float64)
    if scaler.with_std and getattr(scaler, "scale_", None) is not None:
        transformed /= np.asarray(scaler.scale_, dtype=np.float64)

    n_layers = len(classifier.coefs_)
    for index, (coefs, bias) in enumerate(
        zip(classifier.coefs_, classifier.intercepts_, strict=True)
    ):
        transformed = transformed @ np.asarray(coefs, dtype=np.float64)
        transformed += np.asarray(bias, dtype=np.float64)
        if index == n_layers - 1:
            break
        if activation == "relu":
            np.maximum(transformed, 0.0, out=transformed)
        elif activation == "tanh":
            np.tanh(transformed, out=transformed)
        elif activation == "logistic":
            expit(transformed, out=transformed)

    return np.asarray(transformed, dtype=np.float64)


def _solve_lbfgsb(
    loss_and_grad: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    x0: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Run L-BFGS-B with optimality verification and a single tighter retry on non-convergence."""
    from scipy.optimize import minimize

    result = minimize(
        loss_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 500},
    )
    candidate = np.asarray(result.x, dtype=np.float64)
    _, grad = (
        loss_and_grad(candidate)
        if np.all(np.isfinite(candidate))
        else (math.nan, np.full_like(x0, math.nan))
    )
    grad_inf = float(np.max(np.abs(grad))) if np.all(np.isfinite(grad)) else math.inf

    if not result.success or not np.all(np.isfinite(candidate)) or grad_inf > _OPTIMALITY_GRAD_TOL:
        start = candidate if np.all(np.isfinite(candidate)) else x0
        result = minimize(
            loss_and_grad,
            start,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 2000, "maxls": 50},
        )
        candidate = np.asarray(result.x, dtype=np.float64)
        _, grad = (
            loss_and_grad(candidate)
            if np.all(np.isfinite(candidate))
            else (math.nan, np.full_like(x0, math.nan))
        )
        grad_inf = float(np.max(np.abs(grad))) if np.all(np.isfinite(grad)) else math.inf

    if not np.all(np.isfinite(candidate)) or not np.all(np.isfinite(grad)):
        raise ValueError("Class bias optimization produced non-finite offsets or gradients.")
    if not result.success or grad_inf > _OPTIMALITY_GRAD_TOL:
        raise ValueError(
            "Class bias optimization failed to converge "
            f"(success={result.success}, max|grad|={grad_inf:.3e}, message={result.message!r})."
        )
    return candidate


def fit_class_bias_offsets(
    logits: NDArray[np.float64],
    targets: NDArray[np.intp],
    *,
    n_classes: int,
    l2_reg: float = 0.1,
) -> NDArray[np.float64]:
    """Fit per-class logit bias offsets minimizing class-balanced cross-entropy + L2 penalty.

    Solves the strictly convex (for ``l2_reg > 0``) problem via L-BFGS-B:

        min_b  sum_i w_i * CE(z_i + b, y_i) + 0.5 * l2_reg * ||b||_2^2

    where ``w_i = 1 / (K_present * count[y_i])`` weights every present class equally
    (macro-balanced cross-entropy). For multiclass (``n_classes >= 3``), the returned
    offset vector has shape ``(n_classes,)`` and satisfies the zero-sum invariant
    ``mean(b) == 0``. For binary (``n_classes == 2``), logits have shape ``(N, 1)``
    matching ``MLPClassifier`` / ``SafeClassifier`` logistic outputs and the returned
    offset vector has shape ``(1,)``.

    Fallback and regularization constraints:
    - If fewer than two distinct classes appear in ``targets``, returns an all-zero
      offset vector as a deterministic no-op fallback.
    - If two or more classes appear in ``targets`` but any class in ``0..n_classes-1``
      has zero support, ``l2_reg > 0`` is required because an unregularized objective
      has no finite minimizer for absent classes.
    """
    from scipy.special import expit

    if isinstance(n_classes, bool) or not isinstance(n_classes, int) or n_classes < 2:
        raise ValueError("n_classes must be an integer >= 2.")
    if isinstance(l2_reg, bool) or not math.isfinite(float(l2_reg)) or float(l2_reg) < 0.0:
        raise ValueError("l2_reg must be a finite non-negative float.")
    reg = float(l2_reg)

    logits_arr = np.asarray(logits, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.intp)
    expected_cols = 1 if n_classes == 2 else n_classes

    if logits_arr.ndim != 2 or logits_arr.shape[0] == 0 or logits_arr.shape[1] != expected_cols:
        raise ValueError(
            f"Expected logits of shape (N, {expected_cols}) with N >= 1, got {logits_arr.shape}."
        )
    if not np.all(np.isfinite(logits_arr)):
        raise ValueError("logits must contain only finite values.")
    if targets_arr.ndim != 1 or targets_arr.shape[0] != logits_arr.shape[0]:
        raise ValueError(
            f"Expected targets of shape ({logits_arr.shape[0]},), got {targets_arr.shape}."
        )
    if np.any(targets_arr < 0) or np.any(targets_arr >= n_classes):
        raise ValueError(f"targets must be in [0, {n_classes - 1}].")

    counts = np.bincount(targets_arr, minlength=n_classes)
    present_count = int(np.count_nonzero(counts > 0))
    if present_count < 2:
        return np.zeros(expected_cols, dtype=np.float64)
    if present_count < n_classes and reg == 0.0:
        raise ValueError("l2_reg must be > 0 when any class has zero support in targets.")

    class_inv_freq = np.zeros(n_classes, dtype=np.float64)
    present_mask = counts > 0
    class_inv_freq[present_mask] = 1.0 / (present_count * counts[present_mask].astype(np.float64))
    sample_weights = class_inv_freq[targets_arr]

    x0 = np.zeros(expected_cols, dtype=np.float64)

    if n_classes == 2:
        z = logits_arr[:, 0]
        y = targets_arr.astype(np.float64)

        def binary_loss_and_grad(params: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            bias = float(params[0])
            s = z + bias
            # Numerically stable binary cross-entropy: max(s, 0) - y * s + log(1 + exp(-|s|))
            ce_per_sample = np.maximum(s, 0.0) - y * s + np.log1p(np.exp(-np.abs(s)))
            loss = float(np.dot(sample_weights, ce_per_sample)) + 0.5 * reg * (bias * bias)
            probs = expit(s)
            grad = float(np.dot(sample_weights, probs - y)) + reg * bias
            return loss, np.asarray([grad], dtype=np.float64)

        offsets = _solve_lbfgsb(binary_loss_and_grad, x0).reshape(1)
    else:
        rows = np.arange(logits_arr.shape[0], dtype=np.intp)
        class_weight_sums = np.zeros(n_classes, dtype=np.float64)
        class_weight_sums[present_mask] = 1.0 / float(present_count)

        def multiclass_loss_and_grad(
            params: NDArray[np.float64],
        ) -> tuple[float, NDArray[np.float64]]:
            centered = params - float(np.mean(params))
            shifted = logits_arr + centered[np.newaxis, :]
            max_shifted = np.max(shifted, axis=1, keepdims=True)
            stable = shifted - max_shifted
            exp_stable = np.exp(stable)
            sum_exp = np.sum(exp_stable, axis=1, keepdims=True)
            log_probs = stable - np.log(sum_exp)
            probs = exp_stable / sum_exp
            ce = -float(np.dot(sample_weights, log_probs[rows, targets_arr]))
            loss = ce + 0.5 * reg * float(np.dot(centered, centered))
            grad_centered = sample_weights @ probs - class_weight_sums + reg * centered
            # Chain rule through zero-sum projection: J^T g = g - mean(g)
            grad = grad_centered - float(np.mean(grad_centered))
            return loss, np.asarray(grad, dtype=np.float64)

        offsets = _solve_lbfgsb(multiclass_loss_and_grad, x0).reshape(n_classes)
        offsets = offsets - float(np.mean(offsets))

    if not np.all(np.isfinite(offsets)):
        raise ValueError("Class bias optimization produced non-finite offsets.")
    return offsets


def fold_bias_into_pipeline(
    pipeline: Pipeline,
    bias_offsets: NDArray[np.float64],
) -> Pipeline:
    """Return a copy of ``pipeline`` with ``bias_offsets`` added to ``classifier.intercepts_[-1]``.

    Never mutates the caller's pipeline in place. The sum is accumulated in ``float64`` and
    cast back to the output layer's original floating-point dtype so ``encode_model`` and
    ``SafeClassifier`` remain byte-format compatible. For ``float32`` heads (such as
    PyTorch-trained heads), the folded intercept rounds to ``float32`` precision, which is
    exact to ``float32`` machine epsilon for normal model intercepts.
    """
    _, classifier = _extract_scaler_and_mlp(pipeline)
    offsets = np.asarray(bias_offsets, dtype=np.float64)
    last_intercept = np.asarray(classifier.intercepts_[-1])
    if offsets.ndim != 1 or offsets.shape != last_intercept.shape:
        raise ValueError(
            f"bias_offsets shape {offsets.shape} does not match final intercept shape "
            f"{last_intercept.shape}."
        )
    if not np.all(np.isfinite(offsets)):
        raise ValueError("bias_offsets must contain only finite values.")

    copied = copy.deepcopy(pipeline)
    copied_classifier = cast(MLPClassifier, copied.steps[1][1])
    updated_bias = (
        np.asarray(copied_classifier.intercepts_[-1], dtype=np.float64) + offsets
    ).astype(last_intercept.dtype, copy=False)
    if not np.all(np.isfinite(updated_bias)):
        raise ValueError("Folding bias_offsets produced non-finite classifier intercepts.")
    copied_classifier.intercepts_[-1] = updated_bias
    return copied


apply_class_bias_to_pipeline = fold_bias_into_pipeline


def residual_head_logits(
    head: ScaledResidualHead,
    features: ArrayLike,
) -> NDArray[np.float64]:
    """Compute raw pre-activation output logits for a :class:`ScaledResidualHead`."""
    from ser._internal.models.artifact_safe import SafeClassifier, ScaledResidualHead, _Weights

    if not isinstance(head, ScaledResidualHead):
        raise TypeError("Expected a ScaledResidualHead.")
    dimension = int(head.residual_head.projection.coefs.shape[0])
    classifier = SafeClassifier(
        _Weights(
            layers=(),
            activation="gelu",
            mean=head.mean,
            scale=head.scale,
            residual_head=head.residual_head,
        ),
        head.classes,
        dimension,
    )
    return np.asarray(classifier.logits(features), dtype=np.float64)


def fold_bias_into_residual_head(
    head: ScaledResidualHead,
    bias_offsets: NDArray[np.float64],
) -> ScaledResidualHead:
    """Return a copy of ``head`` with ``bias_offsets`` added to ``residual_head.output[1]``.

    Never mutates ``head`` in place. Accumulates in ``float64`` and casts back to the output
    layer's original floating-point dtype.
    """
    from ser._internal.models.artifact_safe import ResidualHeadWeights, ScaledResidualHead

    if not isinstance(head, ScaledResidualHead):
        raise TypeError("Expected a ScaledResidualHead.")
    offsets = np.asarray(bias_offsets, dtype=np.float64)
    out_coefs, out_bias = head.residual_head.output
    last_intercept = np.asarray(out_bias)
    if offsets.ndim != 1 or offsets.shape != last_intercept.shape:
        raise ValueError(
            f"bias_offsets shape {offsets.shape} does not match final intercept shape "
            f"{last_intercept.shape}."
        )
    if not np.all(np.isfinite(offsets)):
        raise ValueError("bias_offsets must contain only finite values.")
    updated_bias = (np.asarray(out_bias, dtype=np.float64) + offsets).astype(
        last_intercept.dtype, copy=False
    )
    if not np.all(np.isfinite(updated_bias)):
        raise ValueError("Folding bias_offsets produced non-finite classifier intercepts.")
    updated_residual = ResidualHeadWeights(
        projection=head.residual_head.projection,
        blocks=head.residual_head.blocks,
        output=(out_coefs, updated_bias),
    )
    return ScaledResidualHead(
        classes=head.classes,
        residual_head=updated_residual,
        mean=head.mean,
        scale=head.scale,
    )


__all__ = [
    "CALIBRATE_CLASS_BIAS_ENV",
    "apply_class_bias_to_pipeline",
    "class_bias_calibration_enabled",
    "fit_class_bias_offsets",
    "fold_bias_into_pipeline",
    "fold_bias_into_residual_head",
    "pipeline_logits",
    "residual_head_logits",
]
