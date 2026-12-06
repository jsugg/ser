"""Unit tests for post-hoc per-class logit bias calibration."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ser._internal.config.schema import default_profile_model_id
from ser._internal.data import Utterance
from ser._internal.models.artifact_safe import encode_model, verify_artifact
from ser._internal.models.bias_calibration import (
    CALIBRATE_CLASS_BIAS_ENV,
    apply_class_bias_to_pipeline,
    class_bias_calibration_enabled,
    fit_class_bias_offsets,
    fold_bias_into_pipeline,
    pipeline_logits,
)
from ser._internal.models.medium_training_preparation import persist_encoder_model
from ser.config import reload_settings


def _macro_uar(preds: NDArray[np.intp], targets: NDArray[np.intp], n_classes: int) -> float:
    recalls = []
    for cls in range(n_classes):
        mask = targets == cls
        if np.any(mask):
            recalls.append(float(np.mean(preds[mask] == cls)))
    return float(np.mean(recalls))


def _fit_synthetic_multiclass_pipeline(
    seed: int = 42,
) -> tuple[Pipeline, NDArray[np.float64], NDArray[np.intp], tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    labels = ("angry", "happy", "neutral", "sad")
    centers = np.asarray(
        [
            [2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    x_parts = []
    y_parts = []
    y_idx_parts = []
    for idx, label in enumerate(labels):
        block = rng.normal(loc=centers[idx], scale=0.65, size=(40, 8))
        x_parts.append(block)
        y_parts.extend([label] * 40)
        y_idx_parts.append(np.full(40, idx, dtype=np.intp))
    x_all = np.vstack(x_parts)
    y_all = np.asarray(y_parts)
    y_idx = np.concatenate(y_idx_parts)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(16,),
                    activation="relu",
                    alpha=2.0,
                    solver="lbfgs",
                    max_iter=500,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(x_all, y_all)
    return pipe, x_all, y_idx, labels


def test_fit_class_bias_offsets_convex_deterministic_and_zero_sum() -> None:
    rng = np.random.default_rng(123)
    # Imbalanced counts across 4 classes with heavy negative bias on class 0.
    counts = (8, 40, 50, 30)
    logits_list = []
    targets_list = []
    for cls, count in enumerate(counts):
        z = rng.normal(loc=0.0, scale=0.8, size=(count, 4))
        z[:, cls] += 2.0
        z[:, 0] -= 4.5  # Induce minority collapse on class 0.
        logits_list.append(z)
        targets_list.append(np.full(count, cls, dtype=np.intp))
    logits = np.vstack(logits_list)
    targets = np.concatenate(targets_list)

    offsets_first = fit_class_bias_offsets(logits, targets, n_classes=4, l2_reg=0.1)
    offsets_second = fit_class_bias_offsets(logits, targets, n_classes=4, l2_reg=0.1)

    assert offsets_first.shape == (4,)
    assert offsets_first.dtype == np.float64
    assert np.all(np.isfinite(offsets_first))
    # Strict determinism.
    assert np.array_equal(offsets_first, offsets_second)
    # Exact zero-sum invariant for multiclass.
    assert abs(float(np.mean(offsets_first))) < 1e-12
    assert abs(float(np.sum(offsets_first))) < 1e-12
    # Collapsed minority class 0 gets a positive offset.
    assert offsets_first[0] > 1.0

    # Verify global optimality: any small zero-sum perturbation increases objective.
    def objective(b: NDArray[np.float64]) -> float:
        shifted = logits + b[np.newaxis, :]
        shifted -= np.max(shifted, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        per_class = [
            -float(np.mean(log_probs[targets == c, c])) for c in range(4) if np.any(targets == c)
        ]
        return float(np.mean(per_class)) + 0.5 * 0.1 * float(np.dot(b, b))

    base_obj = objective(offsets_first)
    for axis in range(4):
        delta = np.zeros(4, dtype=np.float64)
        delta[axis] = 1e-2
        delta -= float(np.mean(delta))
        assert objective(offsets_first + delta) > base_obj
        assert objective(offsets_first - delta) > base_obj


def test_fit_class_bias_offsets_binary_shape_and_recovery() -> None:
    rng = np.random.default_rng(99)
    # 50 class-0 samples and 10 class-1 samples, shifted negatively so class 1 collapses.
    z_neg = rng.normal(loc=-1.5, scale=0.6, size=(50, 1)) - 3.0
    z_pos = rng.normal(loc=1.5, scale=0.6, size=(10, 1)) - 3.0
    logits = np.vstack([z_neg, z_pos])
    targets = np.concatenate([np.zeros(50, dtype=np.intp), np.ones(10, dtype=np.intp)])

    baseline_preds = (logits[:, 0] >= 0.0).astype(np.intp)
    baseline_uar = _macro_uar(baseline_preds, targets, n_classes=2)
    assert baseline_uar < 0.65

    offsets_a = fit_class_bias_offsets(logits, targets, n_classes=2, l2_reg=0.05)
    offsets_b = fit_class_bias_offsets(logits, targets, n_classes=2, l2_reg=0.05)

    assert offsets_a.shape == (1,)
    assert offsets_a.dtype == np.float64
    assert np.all(np.isfinite(offsets_a))
    assert np.array_equal(offsets_a, offsets_b)
    assert offsets_a[0] > 1.0

    calibrated_preds = (logits[:, 0] + offsets_a[0] >= 0.0).astype(np.intp)
    calibrated_uar = _macro_uar(calibrated_preds, targets, n_classes=2)
    assert calibrated_uar > baseline_uar + 0.25


def test_collapse_recovery_and_safe_ser_roundtrip() -> None:
    pipe, x_dev, y_dev, _labels = _fit_synthetic_multiclass_pipeline(seed=7)
    clf = cast(MLPClassifier, pipe.steps[1][1])
    # Scale output layer to realistic logit margins and skew final intercept so angry collapses.
    clf.coefs_[-1] = np.asarray(clf.coefs_[-1], dtype=np.float64) * 0.25
    clf.intercepts_[-1] = np.asarray(clf.intercepts_[-1], dtype=np.float64) * 0.25 + np.asarray(
        [-1.8, 0.6, 0.6, 0.6], dtype=np.float64
    )
    original_intercept = np.asarray(clf.intercepts_[-1], dtype=np.float64).copy()

    raw_logits = pipeline_logits(pipe, x_dev)
    baseline_preds = np.argmax(raw_logits, axis=1).astype(np.intp)
    angry_mask = y_dev == 0
    baseline_angry_recall = float(np.mean(baseline_preds[angry_mask] == 0))
    baseline_uar = _macro_uar(baseline_preds, y_dev, n_classes=4)
    assert baseline_angry_recall < 0.1
    assert baseline_uar < 0.78

    offsets = fit_class_bias_offsets(raw_logits, y_dev, n_classes=4, l2_reg=0.1)
    calibrated_pipe = fold_bias_into_pipeline(pipe, offsets)
    assert apply_class_bias_to_pipeline is fold_bias_into_pipeline

    # Caller's pipeline must never be mutated in place.
    assert np.array_equal(clf.intercepts_[-1], original_intercept)

    shifted_logits = pipeline_logits(calibrated_pipe, x_dev)
    assert np.allclose(shifted_logits, raw_logits + offsets[np.newaxis, :], atol=1e-12)

    calibrated_preds = np.argmax(shifted_logits, axis=1).astype(np.intp)
    calibrated_angry_recall = float(np.mean(calibrated_preds[angry_mask] == 0))
    calibrated_uar = _macro_uar(calibrated_preds, y_dev, n_classes=4)
    assert calibrated_angry_recall > 0.70
    assert calibrated_uar >= baseline_uar + 0.15

    # Encodes cleanly into .ser and SafeClassifier reproduces exact shifted logits.
    raw_ser = encode_model(
        calibrated_pipe,
        model_id="test-bias-calibrated",
        profile="fast",
        feature_version=3,
        enabled_features=None,
        datasets=(),
        split_ledger_digest="0" * 64,
        ser_version="1.5.0",
        created_at="2026-12-06T00:00:00Z",
    )
    verified = verify_artifact(raw_ser)
    safe_logits = verified.classifier.logits(x_dev)
    assert np.allclose(safe_logits, raw_logits + offsets[np.newaxis, :], atol=1e-10)
    safe_preds = np.argmax(safe_logits, axis=1).astype(np.intp)
    assert np.array_equal(safe_preds, calibrated_preds)


def test_fold_bias_preserves_float32_weights_for_torch_head_export() -> None:
    pipe, x_dev, y_dev, _labels = _fit_synthetic_multiclass_pipeline(seed=11)
    clf = cast(MLPClassifier, pipe.steps[1][1])
    clf.coefs_ = [np.asarray(w, dtype=np.float32) for w in clf.coefs_]
    clf.intercepts_ = [np.asarray(b, dtype=np.float32) for b in clf.intercepts_]

    raw_logits = pipeline_logits(pipe, x_dev)
    offsets = fit_class_bias_offsets(raw_logits, y_dev, n_classes=4, l2_reg=0.1)
    calibrated = fold_bias_into_pipeline(pipe, offsets)
    cal_clf = cast(MLPClassifier, calibrated.steps[1][1])
    assert np.asarray(cal_clf.intercepts_[-1]).dtype == np.float32

    raw_ser = encode_model(
        calibrated,
        model_id="test-bias-float32",
        profile="fast",
        feature_version=3,
        enabled_features=None,
        datasets=(),
        split_ledger_digest="1" * 64,
        ser_version="1.5.0",
        created_at="2026-12-06T00:00:00Z",
    )
    verified = verify_artifact(raw_ser)
    safe_logits = verified.classifier.logits(x_dev.astype(np.float32))
    assert np.allclose(safe_logits, raw_logits + offsets[np.newaxis, :], atol=1e-4)


def test_fit_and_fold_validation_errors() -> None:
    with pytest.raises(ValueError, match="n_classes"):
        fit_class_bias_offsets(np.zeros((4, 1)), np.zeros(4, dtype=np.intp), n_classes=1)
    with pytest.raises(ValueError, match="l2_reg"):
        fit_class_bias_offsets(
            np.zeros((4, 3)), np.zeros(4, dtype=np.intp), n_classes=3, l2_reg=-0.1
        )
    with pytest.raises(ValueError, match="Expected logits"):
        fit_class_bias_offsets(np.zeros((4, 2)), np.zeros(4, dtype=np.intp), n_classes=3)
    with pytest.raises(ValueError, match="finite"):
        bad = np.zeros((4, 3))
        bad[0, 0] = np.nan
        fit_class_bias_offsets(bad, np.array([0, 1, 2, 0], dtype=np.intp), n_classes=3)
    with pytest.raises(ValueError, match="targets must be"):
        fit_class_bias_offsets(np.zeros((4, 3)), np.array([0, 1, 2, 3], dtype=np.intp), n_classes=3)

    # Single present class returns zero offsets cleanly.
    zeros = fit_class_bias_offsets(np.ones((5, 3)), np.zeros(5, dtype=np.intp), n_classes=3)
    assert np.array_equal(zeros, np.zeros(3, dtype=np.float64))

    # Absent class with l2_reg == 0 has no finite minimizer and must be rejected.
    partial_targets = np.array([0, 0, 1, 1, 2, 2], dtype=np.intp)
    partial_logits = np.zeros((6, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="l2_reg must be > 0"):
        fit_class_bias_offsets(partial_logits, partial_targets, n_classes=4, l2_reg=0.0)
    # With l2_reg > 0, absent class is regularized cleanly to finite zero-sum offsets.
    reg_offsets = fit_class_bias_offsets(partial_logits, partial_targets, n_classes=4, l2_reg=0.1)
    assert reg_offsets.shape == (4,)
    assert np.all(np.isfinite(reg_offsets))
    assert abs(float(np.mean(reg_offsets))) < 1e-12

    pipe, _, _, _ = _fit_synthetic_multiclass_pipeline(seed=5)
    with pytest.raises(ValueError, match="shape"):
        fold_bias_into_pipeline(pipe, np.zeros(2, dtype=np.float64))
    with pytest.raises(ValueError, match="finite"):
        fold_bias_into_pipeline(pipe, np.asarray([0.0, np.inf, 0.0, 0.0], dtype=np.float64))
    with pytest.raises(TypeError, match="Pipeline"):
        fold_bias_into_pipeline(cast(Pipeline, object()), np.zeros(4, dtype=np.float64))


def test_gradient_optimality_and_extreme_logits_convergence_guard() -> None:
    from scipy.special import expit

    rng = np.random.default_rng(2026)

    # Multiclass analytic gradient norm must vanish at optimum.
    logits_mc = rng.normal(loc=0.0, scale=1.2, size=(60, 4))
    targets_mc = np.repeat(np.arange(4, dtype=np.intp), 15)
    reg = 0.1
    offsets_mc = fit_class_bias_offsets(logits_mc, targets_mc, n_classes=4, l2_reg=reg)
    shifted = logits_mc + offsets_mc[np.newaxis, :]
    shifted -= np.max(shifted, axis=1, keepdims=True)
    probs_mc = np.exp(shifted)
    probs_mc /= np.sum(probs_mc, axis=1, keepdims=True)
    weights_mc = np.full(60, 1.0 / (4 * 15), dtype=np.float64)
    grad_mc = weights_mc @ probs_mc - np.full(4, 0.25, dtype=np.float64) + reg * offsets_mc
    grad_mc -= float(np.mean(grad_mc))
    assert float(np.max(np.abs(grad_mc))) < 1e-6

    # Binary analytic gradient norm must vanish at optimum.
    logits_bin = rng.normal(loc=-1.0, scale=1.0, size=(40, 1))
    targets_bin = np.concatenate([np.zeros(30, dtype=np.intp), np.ones(10, dtype=np.intp)])
    offsets_bin = fit_class_bias_offsets(logits_bin, targets_bin, n_classes=2, l2_reg=reg)
    weights_bin = np.where(targets_bin == 0, 1.0 / (2 * 30), 1.0 / (2 * 10))
    probs_bin = expit(logits_bin[:, 0] + offsets_bin[0])
    grad_bin = float(np.dot(weights_bin, probs_bin - targets_bin)) + reg * float(offsets_bin[0])
    assert abs(grad_bin) < 1e-6

    # Extreme misclassified logits (1e18) saturate float64 line search; must raise rather than
    # silently return an unconverged offset.
    extreme_logits = np.asarray(
        [[1e18, 0.0, 0.0], [1e18, 0.0, 0.0], [1e18, 0.0, 0.0]],
        dtype=np.float64,
    )
    extreme_targets = np.asarray([0, 1, 2], dtype=np.intp)
    with pytest.raises(ValueError, match="failed to converge"):
        fit_class_bias_offsets(extreme_logits, extreme_targets, n_classes=3, l2_reg=0.1)


def test_persist_encoder_model_default_off_parity_and_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipe, x_dev, y_dev, labels = _fit_synthetic_multiclass_pipeline(seed=19)
    clf = cast(MLPClassifier, pipe.steps[1][1])
    clf.coefs_[-1] = np.asarray(clf.coefs_[-1], dtype=np.float64) * 0.25
    clf.intercepts_[-1] = np.asarray(clf.intercepts_[-1], dtype=np.float64) * 0.25 + np.asarray(
        [-1.8, 0.6, 0.6, 0.6], dtype=np.float64
    )
    original_intercept = np.asarray(clf.intercepts_[-1], dtype=np.float64).copy()

    monkeypatch.delenv("SER_MODEL_FILE_NAME", raising=False)
    monkeypatch.delenv("SER_TRAINING_INVENTORY_FILE", raising=False)
    monkeypatch.setenv("SER_MODEL_CREATED_AT", "2026-12-06T00:00:00Z")

    train_sample = Utterance(1, "train_0", "crema-d", tmp_path / "train.wav", "happy")
    calibration_examples = [
        (
            Utterance(idx + 2, f"dev_{idx}", "crema-d", tmp_path / f"dev_{idx}.wav", labels[cls]),
            ((0.0, 1.0),),
            x_dev[idx : idx + 1],
        )
        for idx, cls in enumerate(y_dev)
    ]

    # 1. Default OFF: unset env var must be 100% byte-identical to explicit false.
    monkeypatch.delenv(CALIBRATE_CLASS_BIAS_ENV, raising=False)
    assert class_bias_calibration_enabled() is False

    dir_unset = tmp_path / "unset"
    dir_unset.mkdir()
    settings_unset = replace(
        reload_settings(), models=replace(reload_settings().models, folder=dir_unset)
    )
    path_unset, cal_unset = persist_encoder_model(
        pipe,
        settings=settings_unset,
        encoder_model_id=default_profile_model_id("medium"),
        train_windows=["train_0"],
        fitted_count=1,
        train_utterances=[train_sample],
        split_digest="a" * 64,
        profile="medium",
        calibration_examples=calibration_examples,
    )
    assert cal_unset is not None
    bytes_unset = path_unset.read_bytes()

    monkeypatch.setenv(CALIBRATE_CLASS_BIAS_ENV, "false")
    dir_false = tmp_path / "false"
    dir_false.mkdir()
    settings_false = replace(
        reload_settings(), models=replace(reload_settings().models, folder=dir_false)
    )
    path_false, cal_false = persist_encoder_model(
        pipe,
        settings=settings_false,
        encoder_model_id=default_profile_model_id("medium"),
        train_windows=["train_0"],
        fitted_count=1,
        train_utterances=[train_sample],
        split_digest="a" * 64,
        profile="medium",
        calibration_examples=calibration_examples,
    )
    assert cal_false is not None
    bytes_false = path_false.read_bytes()
    assert bytes_false == bytes_unset
    assert asdict(cal_false) == asdict(cal_unset)

    verified_off = verify_artifact(bytes_unset)
    verified_false = verify_artifact(bytes_false)
    assert verified_false.manifest == verified_off.manifest
    off_preds = np.argmax(verified_off.classifier.logits(x_dev), axis=1).astype(np.intp)
    off_uar = _macro_uar(off_preds, y_dev, n_classes=4)

    # 2. Opt-in ON: SER_CALIBRATE_CLASS_BIAS=true folds class bias before encode_model + temp cal.
    monkeypatch.setenv(CALIBRATE_CLASS_BIAS_ENV, "true")
    assert class_bias_calibration_enabled() is True

    dir_on = tmp_path / "on"
    dir_on.mkdir()
    settings_on = replace(
        reload_settings(), models=replace(reload_settings().models, folder=dir_on)
    )
    path_on, cal_on = persist_encoder_model(
        pipe,
        settings=settings_on,
        encoder_model_id=default_profile_model_id("medium"),
        train_windows=["train_0"],
        fitted_count=1,
        train_utterances=[train_sample],
        split_digest="a" * 64,
        profile="medium",
        calibration_examples=calibration_examples,
    )
    assert cal_on is not None
    # Caller's pipeline still untouched.
    assert np.array_equal(clf.intercepts_[-1], original_intercept)

    bytes_on = path_on.read_bytes()
    assert bytes_on != bytes_unset
    verified_on = verify_artifact(bytes_on)
    on_preds = np.argmax(verified_on.classifier.logits(x_dev), axis=1).astype(np.intp)
    on_uar = _macro_uar(on_preds, y_dev, n_classes=4)
    assert on_uar >= off_uar + 0.15
