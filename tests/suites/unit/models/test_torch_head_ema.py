"""Unit tests for Torch head EMA weight averaging and linear LR warmup."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ser._internal.heads.torch_trainer import (
    TorchHeadConfigError,
    TorchHeadTrainConfig,
    train_torch_mlp_head,
)
from ser._internal.models.artifact_safe import encode_model, verify_artifact
from ser._internal.models.training_execution import (
    _build_torch_head_config,
    _torch_head_report_controls,
    _torch_wave2_provenance,
)
from ser._internal.runtime.commands import classify_training_exception


def _encode_test_pipeline(pipeline: object, *, model_id: str = "torch-ema-test") -> bytes:
    return encode_model(
        pipeline,
        model_id=model_id,
        profile="fast",
        feature_version=3,
        enabled_features=None,
        datasets=(),
        split_ledger_digest="0" * 64,
        ser_version="1.5.0",
        created_at="2026-12-06T00:00:00Z",
    )


def _synthetic_dataset(
    seed: int = 17,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    x_a = rng.normal(loc=-1.8, scale=0.5, size=(24, 8)).astype(np.float32)
    x_b = rng.normal(loc=1.8, scale=0.5, size=(24, 8)).astype(np.float32)
    x_c = rng.normal(loc=0.0, scale=0.5, size=(24, 8)).astype(np.float32)
    x_c[:, 0] += 2.5
    x_train = np.vstack([x_a, x_b, x_c])
    y_train = ["angry"] * 24 + ["happy"] * 24 + ["sad"] * 24

    x_dev = np.vstack(
        [
            rng.normal(loc=-1.8, scale=0.5, size=(6, 8)).astype(np.float32),
            rng.normal(loc=1.8, scale=0.5, size=(6, 8)).astype(np.float32),
            rng.normal(loc=0.0, scale=0.5, size=(6, 8)).astype(np.float32),
        ]
    )
    x_dev[12:, 0] += 2.5
    y_dev = ["angry"] * 6 + ["happy"] * 6 + ["sad"] * 6
    dev_ids = [f"utt_{idx // 2}" for idx in range(len(y_dev))]
    return x_train, y_train, x_dev, y_dev, dev_ids


def test_default_unset_parity_model_bytes_report_keys_and_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset EMA/warmup env vars preserve byte-identical .ser, report keys, and provenance."""
    monkeypatch.delenv("SER_TORCH_HEAD_EMA_DECAY", raising=False)
    monkeypatch.delenv("SER_TORCH_HEAD_WARMUP_EPOCHS", raising=False)
    monkeypatch.delenv("SER_TORCH_HEAD_LOGIT_ADJUST_TAU", raising=False)
    monkeypatch.delenv("SER_TORCH_HEAD_ENSEMBLE_SEEDS", raising=False)

    built_cfg = _build_torch_head_config(SimpleNamespace())
    assert built_cfg.ema_decay == 0.0
    assert built_cfg.warmup_epochs == 0

    med_controls = _torch_head_report_controls(
        built_cfg,
        effective_weighting="unweighted",
        fit_windows=60,
        holdout_windows=12,
        fit_dtype="float32",
    )
    assert "ema_decay" not in med_controls
    assert "warmup_epochs" not in med_controls

    acc_controls = _torch_head_report_controls(
        built_cfg,
        effective_weighting="unweighted",
        fit_windows=60,
        holdout_windows=12,
        compact=True,
    )
    assert "ema_decay" not in acc_controls
    assert "warmup_epochs" not in acc_controls
    assert _torch_wave2_provenance(built_cfg) == {}

    x_train, y_train, x_dev, y_dev, dev_ids = _synthetic_dataset()
    default_cfg = TorchHeadTrainConfig(
        hidden_dims=(24,),
        dropout=0.1,
        learning_rate=1e-2,
        batch_size=16,
        max_epochs=15,
        patience=8,
        seed=42,
    )
    explicit_zero_cfg = TorchHeadTrainConfig(
        hidden_dims=(24,),
        dropout=0.1,
        learning_rate=1e-2,
        batch_size=16,
        max_epochs=15,
        patience=8,
        ema_decay=0.0,
        warmup_epochs=0,
        seed=42,
    )
    res_default = train_torch_mlp_head(
        x_train=x_train,
        y_train=y_train,
        x_dev=x_dev,
        y_dev=y_dev,
        dev_sample_ids=dev_ids,
        config=default_cfg,
    )
    res_zero = train_torch_mlp_head(
        x_train=x_train,
        y_train=y_train,
        x_dev=x_dev,
        y_dev=y_dev,
        dev_sample_ids=dev_ids,
        config=explicit_zero_cfg,
    )
    assert _encode_test_pipeline(res_default.pipeline) == _encode_test_pipeline(res_zero.pipeline)


def test_ema_and_warmup_env_and_config_reject_invalid_values_with_exit_code_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid/blank EMA or warmup values raise TorchHeadConfigError with CLI exit code 2."""
    monkeypatch.delenv("SER_TORCH_HEAD_MAX_EPOCHS", raising=False)
    monkeypatch.delenv("SER_TORCH_HEAD_EMA_DECAY", raising=False)
    monkeypatch.delenv("SER_TORCH_HEAD_WARMUP_EPOCHS", raising=False)

    for bad_cfg, expected_env_name in (
        (TorchHeadTrainConfig(ema_decay=-0.01), "SER_TORCH_HEAD_EMA_DECAY"),
        (TorchHeadTrainConfig(ema_decay=1.0), "SER_TORCH_HEAD_EMA_DECAY"),
        (TorchHeadTrainConfig(ema_decay=1.5), "SER_TORCH_HEAD_EMA_DECAY"),
        (TorchHeadTrainConfig(ema_decay=float("nan")), "SER_TORCH_HEAD_EMA_DECAY"),
        (TorchHeadTrainConfig(ema_decay=float("inf")), "SER_TORCH_HEAD_EMA_DECAY"),
        (TorchHeadTrainConfig(ema_decay=True), "SER_TORCH_HEAD_EMA_DECAY"),
        (TorchHeadTrainConfig(warmup_epochs=-1), "SER_TORCH_HEAD_WARMUP_EPOCHS"),
        (TorchHeadTrainConfig(max_epochs=10, warmup_epochs=10), "SER_TORCH_HEAD_WARMUP_EPOCHS"),
        (TorchHeadTrainConfig(max_epochs=10, warmup_epochs=15), "SER_TORCH_HEAD_WARMUP_EPOCHS"),
        (TorchHeadTrainConfig(warmup_epochs=True), "SER_TORCH_HEAD_WARMUP_EPOCHS"),
    ):
        with pytest.raises(TorchHeadConfigError) as exc_info:
            bad_cfg.validate()
        disp = classify_training_exception(exc_info.value)
        assert disp.exit_code == 2 and disp.include_traceback is False
        assert expected_env_name in disp.message

    for env_name, bad_val in (
        ("SER_TORCH_HEAD_EMA_DECAY", ""),
        ("SER_TORCH_HEAD_EMA_DECAY", "   "),
        ("SER_TORCH_HEAD_EMA_DECAY", "not-a-float"),
        ("SER_TORCH_HEAD_EMA_DECAY", "nan"),
        ("SER_TORCH_HEAD_EMA_DECAY", "inf"),
        ("SER_TORCH_HEAD_EMA_DECAY", "-inf"),
        ("SER_TORCH_HEAD_EMA_DECAY", "-0.1"),
        ("SER_TORCH_HEAD_EMA_DECAY", "1.0"),
        ("SER_TORCH_HEAD_EMA_DECAY", "1.25"),
        ("SER_TORCH_HEAD_WARMUP_EPOCHS", ""),
        ("SER_TORCH_HEAD_WARMUP_EPOCHS", "   "),
        ("SER_TORCH_HEAD_WARMUP_EPOCHS", "-1"),
        ("SER_TORCH_HEAD_WARMUP_EPOCHS", "1.5"),
        ("SER_TORCH_HEAD_WARMUP_EPOCHS", "abc"),
        ("SER_TORCH_HEAD_WARMUP_EPOCHS", "²"),
        ("SER_TORCH_HEAD_WARMUP_EPOCHS", "9" * 4301),
        ("SER_TORCH_HEAD_WARMUP_EPOCHS", "80"),
        ("SER_TORCH_HEAD_WARMUP_EPOCHS", "120"),
    ):
        monkeypatch.setenv(env_name, bad_val)
        with pytest.raises(TorchHeadConfigError) as exc_info:
            _build_torch_head_config(SimpleNamespace())
        disp = classify_training_exception(exc_info.value)
        assert disp.exit_code == 2 and disp.include_traceback is False
        assert env_name in disp.message
        monkeypatch.delenv(env_name, raising=False)

    # Warmup >= custom SER_TORCH_HEAD_MAX_EPOCHS must also fail naming SER_TORCH_HEAD_WARMUP_EPOCHS.
    monkeypatch.setenv("SER_TORCH_HEAD_MAX_EPOCHS", "10")
    monkeypatch.setenv("SER_TORCH_HEAD_WARMUP_EPOCHS", "10")
    with pytest.raises(TorchHeadConfigError) as exc_info:
        _build_torch_head_config(SimpleNamespace())
    disp = classify_training_exception(exc_info.value)
    assert disp.exit_code == 2 and disp.include_traceback is False
    assert "SER_TORCH_HEAD_WARMUP_EPOCHS" in disp.message

    # Explicit zero disables both cleanly.
    monkeypatch.setenv("SER_TORCH_HEAD_EMA_DECAY", "0.0")
    monkeypatch.setenv("SER_TORCH_HEAD_WARMUP_EPOCHS", "0")
    zero_cfg = _build_torch_head_config(SimpleNamespace())
    assert zero_cfg.ema_decay == 0.0
    assert zero_cfg.warmup_epochs == 0


def test_ema_and_warmup_train_deterministically_differ_from_baseline_and_export_ser() -> None:
    """EMA (0.95) + linear warmup (3) is deterministic, alters weights, and exports cleanly."""
    x_train, y_train, x_dev, y_dev, dev_ids = _synthetic_dataset(seed=23)

    base_cfg = TorchHeadTrainConfig(
        hidden_dims=(24,),
        dropout=0.1,
        learning_rate=1e-2,
        batch_size=16,
        max_epochs=20,
        patience=10,
        seed=55,
    )
    ema_warmup_cfg = TorchHeadTrainConfig(
        hidden_dims=(24,),
        dropout=0.1,
        learning_rate=1e-2,
        batch_size=16,
        max_epochs=20,
        patience=10,
        ema_decay=0.95,
        warmup_epochs=3,
        seed=55,
    )
    ema_only_cfg = TorchHeadTrainConfig(
        hidden_dims=(24,),
        dropout=0.1,
        learning_rate=1e-2,
        batch_size=16,
        max_epochs=20,
        patience=10,
        ema_decay=0.95,
        warmup_epochs=0,
        seed=55,
    )

    res_base = train_torch_mlp_head(
        x_train=x_train,
        y_train=y_train,
        x_dev=x_dev,
        y_dev=y_dev,
        dev_sample_ids=dev_ids,
        config=base_cfg,
    )
    res_ema_1 = train_torch_mlp_head(
        x_train=x_train,
        y_train=y_train,
        x_dev=x_dev,
        y_dev=y_dev,
        dev_sample_ids=dev_ids,
        config=ema_warmup_cfg,
    )
    res_ema_2 = train_torch_mlp_head(
        x_train=x_train,
        y_train=y_train,
        x_dev=x_dev,
        y_dev=y_dev,
        dev_sample_ids=dev_ids,
        config=ema_warmup_cfg,
    )
    res_ema_only = train_torch_mlp_head(
        x_train=x_train,
        y_train=y_train,
        x_dev=x_dev,
        y_dev=y_dev,
        dev_sample_ids=dev_ids,
        config=ema_only_cfg,
    )

    raw_base = _encode_test_pipeline(res_base.pipeline)
    raw_ema_1 = _encode_test_pipeline(res_ema_1.pipeline)
    raw_ema_2 = _encode_test_pipeline(res_ema_2.pipeline)
    raw_ema_only = _encode_test_pipeline(res_ema_only.pipeline)

    assert raw_ema_1 == raw_ema_2
    assert raw_ema_1 != raw_base
    assert raw_ema_only != raw_base
    assert res_ema_1.best_dev_uar is not None and res_ema_1.best_dev_uar >= 0.85

    verified = verify_artifact(raw_ema_1)
    safe_probs = verified.classifier.predict_proba(x_dev)
    sk_probs = np.asarray(res_ema_1.pipeline.predict_proba(x_dev), dtype=np.float64)
    assert np.allclose(safe_probs, sk_probs, atol=1e-6)

    # Without dev split, EMA snapshot path also trains deterministically and exports cleanly.
    res_no_dev_1 = train_torch_mlp_head(x_train=x_train, y_train=y_train, config=ema_warmup_cfg)
    res_no_dev_2 = train_torch_mlp_head(x_train=x_train, y_train=y_train, config=ema_warmup_cfg)
    assert res_no_dev_1.best_dev_uar is None
    assert _encode_test_pipeline(res_no_dev_1.pipeline) == _encode_test_pipeline(
        res_no_dev_2.pipeline
    )


def test_opt_in_ema_and_warmup_recorded_in_controls_and_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ema_decay and warmup_epochs appear in report controls and provenance only when opted in."""
    monkeypatch.delenv("SER_TORCH_HEAD_LOGIT_ADJUST_TAU", raising=False)
    monkeypatch.delenv("SER_TORCH_HEAD_ENSEMBLE_SEEDS", raising=False)
    monkeypatch.setenv("SER_TORCH_HEAD_EMA_DECAY", "0.95")
    monkeypatch.delenv("SER_TORCH_HEAD_WARMUP_EPOCHS", raising=False)

    ema_only_cfg = _build_torch_head_config(SimpleNamespace())
    ema_controls = _torch_head_report_controls(
        ema_only_cfg,
        effective_weighting="unweighted",
        fit_windows=50,
        holdout_windows=10,
        fit_dtype="float32",
    )
    assert ema_controls["ema_decay"] == 0.95
    assert "warmup_epochs" not in ema_controls
    assert _torch_wave2_provenance(ema_only_cfg) == {"torch_head_training": {"ema_decay": 0.95}}

    monkeypatch.setenv("SER_TORCH_HEAD_WARMUP_EPOCHS", "3")
    both_cfg = _build_torch_head_config(SimpleNamespace())
    both_controls = _torch_head_report_controls(
        both_cfg,
        effective_weighting="unweighted",
        fit_windows=50,
        holdout_windows=10,
        compact=True,
    )
    assert both_controls["ema_decay"] == 0.95
    assert both_controls["warmup_epochs"] == 3
    assert _torch_wave2_provenance(both_cfg) == {
        "torch_head_training": {"ema_decay": 0.95, "warmup_epochs": 3}
    }


def test_torch_head_train_config_preserves_positional_seed_order() -> None:
    """Appending ema_decay and warmup_epochs after seed preserves positional constructor parity."""
    cfg = TorchHeadTrainConfig(
        (64,),
        0.2,
        1e-3,
        1e-2,
        128,
        40,
        10,
        0.05,
        0.01,
        0.1,
        0.0,
        None,
        2.0,
        0.5,
        123,
    )
    assert cfg.seed == 123
    assert cfg.ema_decay == 0.0
    assert cfg.warmup_epochs == 0
    cfg.validate()
