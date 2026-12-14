"""Tests for decoupled ResNet LN+GELU categorical head and dedicated VAD trunk in .ser artifacts."""

from __future__ import annotations

import base64
import builtins
import hashlib
import json
import subprocess
import sys
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ser._internal.heads.decoupled_head_trainer import (
    DecoupledHeadTrainConfig,
    train_decoupled_res_head,
    train_dedicated_vad_trunk,
)
from ser._internal.heads.torch_trainer import TorchHeadConfigError
from ser._internal.models import artifact_safe
from ser._internal.models.artifact_safe import (
    MAX_FILE_SIZE,
    Calibration,
    DecoupledVadTrunkWeights,
    InvalidModelDataError,
    LayerNormParams,
    NormLinearLayer,
    ReadingPolicy,
    ResidualBlockWeights,
    ResidualHeadWeights,
    ScaledResidualHead,
    declare_calibration,
    declare_reading_policy,
    encode_model,
    load_classifier_payload,
    verify_artifact,
)
from ser._internal.models.bias_calibration import (
    fit_class_bias_offsets,
    fold_bias_into_residual_head,
    residual_head_logits,
)
from ser.runtime.contracts import TrainingAudioForm

_ENCODE_KWARGS: dict[str, Any] = {
    "model_id": "decoupled-res512-test",
    "profile": "fast",
    "feature_version": 3,
    "enabled_features": None,
    "datasets": (),
    "split_ledger_digest": "0" * 64,
    "ser_version": "1.7.0",
    "created_at": "2026-12-14T00:00:00Z",
}


def _fit_sklearn_pipeline(dimension: int = 8, hidden_sizes: tuple[int, ...] = (12, 6)) -> Pipeline:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(48, dimension))
    y = ["calm", "happy", "sad"] * 16
    clf = MLPClassifier(hidden_layer_sizes=hidden_sizes, solver="lbfgs", random_state=7)
    model = make_pipeline(StandardScaler(), clf)
    model.fit(x, y)
    return model


def _make_norm_linear(
    rng: np.random.Generator,
    in_dim: int,
    out_dim: int,
    *,
    dtype: type[np.floating[Any]] = np.float32,
    eps: float = 1e-5,
) -> NormLinearLayer:
    return NormLinearLayer(
        coefs=rng.normal(scale=0.1, size=(in_dim, out_dim)).astype(dtype),
        bias=rng.normal(scale=0.05, size=(out_dim,)).astype(dtype),
        norm=LayerNormParams(
            weight=rng.uniform(0.8, 1.2, size=(out_dim,)).astype(dtype),
            bias=rng.normal(scale=0.05, size=(out_dim,)).astype(dtype),
            eps=eps,
        ),
    )


def _make_residual_head(
    dimension: int = 8,
    hidden: int = 16,
    classes: tuple[str, ...] = ("angry", "happy", "neutral", "sad"),
    num_blocks: int = 1,
    *,
    dtype: type[np.floating[Any]] = np.float32,
    seed: int = 13,
) -> ScaledResidualHead:
    rng = np.random.default_rng(seed)
    out_dim = 1 if len(classes) == 2 else len(classes)
    blocks = tuple(
        ResidualBlockWeights(
            first=_make_norm_linear(rng, hidden, hidden, dtype=dtype),
            second=_make_norm_linear(rng, hidden, hidden, dtype=dtype),
        )
        for _ in range(num_blocks)
    )
    head = ResidualHeadWeights(
        projection=_make_norm_linear(rng, dimension, hidden, dtype=dtype),
        blocks=blocks,
        output=(
            rng.normal(scale=0.1, size=(hidden, out_dim)).astype(dtype),
            rng.normal(scale=0.05, size=(out_dim,)).astype(dtype),
        ),
    )
    return ScaledResidualHead(
        classes=classes,
        residual_head=head,
        mean=rng.normal(scale=0.2, size=(dimension,)).astype(np.float64),
        scale=rng.uniform(0.5, 2.0, size=(dimension,)).astype(np.float64),
    )


def _make_vad_trunk(
    dimension: int = 8,
    hidden_dims: tuple[int, ...] = (12, 12),
    *,
    dtype: type[np.floating[Any]] = np.float32,
    seed: int = 29,
) -> DecoupledVadTrunkWeights:
    rng = np.random.default_rng(seed)
    layers: list[NormLinearLayer] = []
    width = dimension
    for h in hidden_dims:
        layers.append(_make_norm_linear(rng, width, h, dtype=dtype))
        width = h
    return DecoupledVadTrunkWeights(
        layers=tuple(layers),
        output=(
            rng.normal(scale=0.1, size=(width, 3)).astype(dtype),
            rng.normal(scale=0.05, size=(3,)).astype(dtype),
        ),
    )


def _extract_parts(artifact: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    header_size = int.from_bytes(artifact[14:18], "big")
    manifest = json.loads(artifact[18 : 18 + header_size])
    payload = json.loads(artifact[18 + header_size : -32])
    return manifest, payload


def _repack(
    artifact: bytes,
    *,
    manifest: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
) -> bytes:
    old_manifest, old_payload = _extract_parts(artifact)
    selected_manifest = old_manifest if manifest is None else manifest
    selected_payload = old_payload if payload is None else payload
    raw_payload = json.dumps(selected_payload, sort_keys=True, separators=(",", ":")).encode()
    selected_manifest["payload_sha256"] = hashlib.sha256(raw_payload).hexdigest()
    raw_header = json.dumps(selected_manifest, sort_keys=True, separators=(",", ":")).encode()
    body = artifact[:14] + len(raw_header).to_bytes(4, "big") + raw_header + raw_payload
    return body + hashlib.sha256(body).digest()


def _torch_residual_logits(head: ScaledResidualHead, x_raw: np.ndarray) -> np.ndarray:
    x = x_raw.astype(np.float64, copy=True)
    if head.mean is not None:
        x -= head.mean
    if head.scale is not None:
        x /= head.scale
    xt = torch.from_numpy(x.astype(np.float32))

    def _run_norm_linear(inp: torch.Tensor, layer: NormLinearLayer) -> torch.Tensor:
        lin = nn.Linear(layer.coefs.shape[0], layer.coefs.shape[1])
        lin.weight.data.copy_(torch.from_numpy(layer.coefs.T.astype(np.float32)))
        lin.bias.data.copy_(torch.from_numpy(layer.bias.astype(np.float32)))
        ln = nn.LayerNorm(layer.coefs.shape[1], eps=layer.norm.eps)
        ln.weight.data.copy_(torch.from_numpy(layer.norm.weight.astype(np.float32)))
        ln.bias.data.copy_(torch.from_numpy(layer.norm.bias.astype(np.float32)))
        return cast(torch.Tensor, ln(lin(inp)))

    with torch.no_grad():
        h = torch.nn.functional.gelu(_run_norm_linear(xt, head.residual_head.projection))
        for block in head.residual_head.blocks:
            r = torch.nn.functional.gelu(_run_norm_linear(h, block.first))
            r = _run_norm_linear(r, block.second)
            h = torch.nn.functional.gelu(h + r)
        out_w, out_b = head.residual_head.output
        out_lin = nn.Linear(out_w.shape[0], out_w.shape[1])
        out_lin.weight.data.copy_(torch.from_numpy(out_w.T.astype(np.float32)))
        out_lin.bias.data.copy_(torch.from_numpy(out_b.astype(np.float32)))
        return np.asarray(out_lin(h).numpy(), dtype=np.float64)


def _torch_vad_trunk_forward(
    trunk: DecoupledVadTrunkWeights,
    x_raw: np.ndarray,
    *,
    mean: np.ndarray | None,
    scale: np.ndarray | None,
) -> np.ndarray:
    x = x_raw.astype(np.float64, copy=True)
    if mean is not None:
        x -= mean
    if scale is not None:
        x /= scale
    xt = torch.from_numpy(x.astype(np.float32))
    with torch.no_grad():
        h = xt
        for layer in trunk.layers:
            lin = nn.Linear(layer.coefs.shape[0], layer.coefs.shape[1])
            lin.weight.data.copy_(torch.from_numpy(layer.coefs.T.astype(np.float32)))
            lin.bias.data.copy_(torch.from_numpy(layer.bias.astype(np.float32)))
            ln = nn.LayerNorm(layer.coefs.shape[1], eps=layer.norm.eps)
            ln.weight.data.copy_(torch.from_numpy(layer.norm.weight.astype(np.float32)))
            ln.bias.data.copy_(torch.from_numpy(layer.norm.bias.astype(np.float32)))
            h = torch.nn.functional.gelu(ln(lin(h)))
        out_w, out_b = trunk.output
        out_lin = nn.Linear(out_w.shape[0], 3)
        out_lin.weight.data.copy_(torch.from_numpy(out_w.T.astype(np.float32)))
        out_lin.bias.data.copy_(torch.from_numpy(out_b.astype(np.float32)))
        return np.asarray(torch.tanh(out_lin(h)).numpy(), dtype=np.float64)


def test_default_mlp_encode_is_byte_identical_and_omits_new_extensions() -> None:
    model = _fit_sklearn_pipeline()
    default_bytes = encode_model(model, **_ENCODE_KWARGS)
    explicit_none = encode_model(model, vad_trunk=None, **_ENCODE_KWARGS)
    assert default_bytes == explicit_none

    manifest, payload = _extract_parts(default_bytes)
    assert "head_architecture" not in manifest
    assert "vad_trunk" not in manifest
    assert "head_architecture" not in manifest["required"]
    assert "vad_trunk" not in manifest["required"]
    assert "residual_head" not in payload
    assert "vad_trunk" not in payload


@pytest.mark.parametrize(
    ("classes", "num_blocks"),
    [
        (("angry", "happy", "neutral", "sad"), 1),
        (("angry", "happy", "neutral", "sad"), 2),
        (("calm", "sad"), 1),
    ],
)
def test_residual_head_and_vad_trunk_parity_without_torch_at_inference(
    classes: tuple[str, ...],
    num_blocks: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = _make_residual_head(dimension=10, hidden=16, classes=classes, num_blocks=num_blocks)
    vad_trunk = _make_vad_trunk(dimension=10, hidden_dims=(14, 10))
    raw = encode_model(head, vad_trunk=vad_trunk, **_ENCODE_KWARGS)

    manifest, payload = _extract_parts(raw)
    assert manifest["head_architecture"] == "res_ln_gelu"
    assert manifest["vad_trunk"] == "ln_gelu_tanh"
    assert "head_architecture" in manifest["required"]
    assert "vad_trunk" in manifest["required"]
    assert "residual_head" in payload
    assert "vad_trunk" in payload
    assert "layers" not in payload
    assert "vad_head" not in payload

    probe = np.random.default_rng(77).normal(size=(19, 10)).astype(np.float32)
    expected_logits = _torch_residual_logits(head, probe)
    expected_vad = _torch_vad_trunk_forward(vad_trunk, probe, mean=head.mean, scale=head.scale)

    original_import = builtins.__import__

    def restricted_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        if name.split(".")[0] in {"torch", "pickle", "joblib", "sklearn"}:
            raise AssertionError(f"Forbidden runtime import: {name}")
        return original_import(name, globals, locals, fromlist, level)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", restricted_import)
        verified = verify_artifact(raw)
        clf = verified.classifier
        got_logits = clf.logits(probe)
        got_probs = clf.predict_proba(probe)
        got_preds = clf.predict(probe)
        got_vad = clf.predict_vad(probe)

    np.testing.assert_allclose(got_logits, expected_logits, atol=1e-5)
    assert got_probs.shape == (19, len(classes))
    np.testing.assert_allclose(got_probs.sum(axis=1), 1.0, atol=1e-6)
    assert got_preds.shape == (19,)
    assert got_vad is not None
    assert got_vad.shape == (19, 3)
    assert got_vad.dtype == np.float64
    assert np.all(got_vad >= -1.0) and np.all(got_vad <= 1.0)
    np.testing.assert_allclose(got_vad, expected_vad, atol=1e-5)

    # Preserved through load_classifier_payload, declare_calibration, and declare_reading_policy.
    reloaded = load_classifier_payload(
        verified.payload,
        labels=verified.labels,
        dimension=verified.dimension,
    )
    np.testing.assert_allclose(reloaded.logits(probe), got_logits, atol=0.0)
    reloaded_vad = reloaded.predict_vad(probe)
    assert reloaded_vad is not None
    np.testing.assert_allclose(reloaded_vad, got_vad, atol=0.0)

    calibrated = verify_artifact(
        declare_calibration(
            verified,
            Calibration(temperature=1.35, n_samples=20, pre_ece=0.12, post_ece=0.05),
        )
    )
    cal_required = calibrated.manifest["required"]
    assert isinstance(cal_required, list)
    assert "head_architecture" in cal_required
    assert "vad_trunk" in cal_required
    cal_vad = calibrated.classifier.predict_vad(probe)
    assert cal_vad is not None
    np.testing.assert_allclose(cal_vad, got_vad, atol=0.0)

    with_policy = verify_artifact(
        declare_reading_policy(
            calibrated,
            ReadingPolicy(
                confidence_floor=0.45,
                proven_language_set_id="v17/en-es-pt",
                proven_languages=("en", "es", "pt"),
            ),
        )
    )
    pol_required = with_policy.manifest["required"]
    assert isinstance(pol_required, list)
    assert "head_architecture" in pol_required
    assert "vad_trunk" in pol_required
    pol_vad = with_policy.classifier.predict_vad(probe)
    assert pol_vad is not None
    np.testing.assert_allclose(pol_vad, got_vad, atol=0.0)


def test_mlp_pipeline_with_decoupled_vad_trunk_works_independently() -> None:
    model = _fit_sklearn_pipeline(dimension=8, hidden_sizes=(12, 6))
    vad_trunk = _make_vad_trunk(dimension=8, hidden_dims=(10, 10))
    raw_plain = encode_model(model, **_ENCODE_KWARGS)
    raw_vad = encode_model(model, vad_trunk=vad_trunk, **_ENCODE_KWARGS)

    manifest, payload = _extract_parts(raw_vad)
    assert "head_architecture" not in manifest
    assert manifest["vad_trunk"] == "ln_gelu_tanh"
    assert manifest["required"] == ["vad_trunk"]
    assert "layers" in payload and "vad_trunk" in payload

    verified_plain = verify_artifact(raw_plain)
    verified_vad = verify_artifact(raw_vad)
    probe = np.random.default_rng(5).normal(size=(11, 8))
    np.testing.assert_allclose(
        verified_vad.classifier.predict_proba(probe),
        verified_plain.classifier.predict_proba(probe),
        atol=0.0,
    )
    scaler: StandardScaler = model.named_steps["standardscaler"]
    expected_vad = _torch_vad_trunk_forward(
        vad_trunk,
        probe,
        mean=np.asarray(scaler.mean_, dtype=np.float64),
        scale=np.asarray(scaler.scale_, dtype=np.float64),
    )
    got_vad = verified_vad.classifier.predict_vad(probe)
    assert got_vad is not None
    np.testing.assert_allclose(got_vad, expected_vad, atol=1e-5)


def test_production_scale_2048_res512_and_2x300_vad_fits_under_max_file_size() -> None:
    head = _make_residual_head(
        dimension=2048,
        hidden=512,
        classes=("angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"),
        num_blocks=1,
        dtype=np.float32,
    )
    vad_trunk = _make_vad_trunk(dimension=2048, hidden_dims=(300, 300), dtype=np.float32)
    raw = encode_model(
        head,
        vad_trunk=vad_trunk,
        model_id="v17-res512-2x300",
        profile="medium",
        encoder_model_id="facebook/wav2vec2-xls-r-300m@" + "a" * 40,
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        training_audio=TrainingAudioForm(16000, 1, True),
        created_at="2026-12-14T00:00:00Z",
    )
    assert len(raw) < MAX_FILE_SIZE
    verified = verify_artifact(raw)
    probe = np.random.default_rng(3).normal(size=(4, 2048)).astype(np.float32)
    probs = verified.classifier.predict_proba(probe)
    vad = verified.classifier.predict_vad(probe)
    assert probs.shape == (4, 8)
    assert vad is not None and vad.shape == (4, 3)


@pytest.mark.parametrize(
    "tamper",
    [
        "omit-head-arch-from-required",
        "omit-vad-trunk-from-required",
        "unknown-head-arch",
        "unknown-vad-trunk",
        "head-arch-without-payload",
        "payload-without-head-arch",
        "vad-trunk-without-payload",
        "payload-without-vad-trunk",
        "both-vad-head-and-vad-trunk",
        "empty-blocks",
        "bad-block-width",
        "bad-ln-eps-zero",
        "bad-ln-eps-neg",
        "bad-ln-eps-bool",
        "nan-ln-weight",
        "empty-vad-layers",
        "bad-vad-out-dim",
        "extra-residual-key",
        "extra-vad-trunk-key",
        "dtype-mismatch-in-norm-layer",
    ],
)
def test_malformed_residual_or_vad_trunk_fails_closed_before_classifier_construction(
    tamper: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = _make_residual_head(dimension=8, hidden=12, num_blocks=1)
    vad_trunk = _make_vad_trunk(dimension=8, hidden_dims=(10, 6))
    raw = encode_model(head, vad_trunk=vad_trunk, **_ENCODE_KWARGS)
    manifest, payload = _extract_parts(raw)

    def _b64(arr: np.ndarray) -> dict[str, Any]:
        return {
            "dtype": arr.dtype.name,
            "shape": list(arr.shape),
            "order": "C",
            "data": base64.b64encode(arr.astype(arr.dtype.newbyteorder("<")).tobytes()).decode(
                "ascii"
            ),
        }

    if tamper == "omit-head-arch-from-required":
        manifest["required"] = [k for k in manifest["required"] if k != "head_architecture"]
    elif tamper == "omit-vad-trunk-from-required":
        manifest["required"] = [k for k in manifest["required"] if k != "vad_trunk"]
    elif tamper == "unknown-head-arch":
        manifest["head_architecture"] = "transformer_v9"
    elif tamper == "unknown-vad-trunk":
        manifest["vad_trunk"] = "gru_v9"
    elif tamper == "head-arch-without-payload":
        mlp_raw = encode_model(_fit_sklearn_pipeline(dimension=8), **_ENCODE_KWARGS)
        m2, p2 = _extract_parts(mlp_raw)
        m2["head_architecture"] = "res_ln_gelu"
        m2["required"] = ["head_architecture"]
        manifest, payload = m2, p2
    elif tamper == "payload-without-head-arch":
        manifest.pop("head_architecture")
        manifest["required"] = [k for k in manifest["required"] if k != "head_architecture"]
    elif tamper == "vad-trunk-without-payload":
        payload.pop("vad_trunk")
    elif tamper == "payload-without-vad-trunk":
        manifest.pop("vad_trunk")
        manifest["required"] = [k for k in manifest["required"] if k != "vad_trunk"]
    elif tamper == "both-vad-head-and-vad-trunk":
        payload["vad_head"] = {
            "coefs": _b64(np.zeros((12, 3), dtype=np.float32)),
            "bias": _b64(np.zeros((3,), dtype=np.float32)),
        }
    elif tamper == "empty-blocks":
        payload["residual_head"]["blocks"] = []
    elif tamper == "bad-block-width":
        payload["residual_head"]["blocks"][0]["first"]["coefs"] = _b64(
            np.zeros((12, 10), dtype=np.float32)
        )
    elif tamper == "bad-ln-eps-zero":
        payload["residual_head"]["projection"]["norm"]["eps"] = 0.0
    elif tamper == "bad-ln-eps-neg":
        payload["residual_head"]["projection"]["norm"]["eps"] = -1e-5
    elif tamper == "bad-ln-eps-bool":
        payload["residual_head"]["projection"]["norm"]["eps"] = True
    elif tamper == "nan-ln-weight":
        bad = np.ones((12,), dtype=np.float32)
        bad[0] = np.nan
        payload["residual_head"]["projection"]["norm"]["weight"] = _b64(bad)
    elif tamper == "empty-vad-layers":
        payload["vad_trunk"]["layers"] = []
    elif tamper == "bad-vad-out-dim":
        payload["vad_trunk"]["output"]["coefs"] = _b64(np.zeros((6, 2), dtype=np.float32))
    elif tamper == "extra-residual-key":
        payload["residual_head"]["unexpected"] = 1
    elif tamper == "extra-vad-trunk-key":
        payload["vad_trunk"]["unexpected"] = 1
    elif tamper == "dtype-mismatch-in-norm-layer":
        payload["residual_head"]["projection"]["norm"]["weight"] = _b64(
            np.ones((12,), dtype=np.float64)
        )

    tampered = _repack(raw, manifest=manifest, payload=payload)
    monkeypatch.setattr(
        artifact_safe, "SafeClassifier", lambda *_a, **_k: pytest.fail("constructed classifier")
    )
    with pytest.raises(InvalidModelDataError):
        verify_artifact(tampered)


def test_encode_model_rejects_both_vad_head_and_vad_trunk() -> None:
    model = _fit_sklearn_pipeline(dimension=8, hidden_sizes=(12, 6))
    vad_head = (np.zeros((6, 3), dtype=np.float64), np.zeros((3,), dtype=np.float64))
    vad_trunk = _make_vad_trunk(dimension=8, hidden_dims=(10,))
    with pytest.raises(InvalidModelDataError):
        encode_model(model, vad_head=vad_head, vad_trunk=vad_trunk, **_ENCODE_KWARGS)


def test_bias_calibration_folding_for_residual_head() -> None:
    head = _make_residual_head(dimension=8, hidden=12, classes=("angry", "happy", "neutral", "sad"))
    rng = np.random.default_rng(101)
    x = rng.normal(size=(32, 8)).astype(np.float32)
    y = np.asarray([i % 4 for i in range(32)], dtype=np.intp)

    raw_before = encode_model(head, **_ENCODE_KWARGS)
    logits_before = residual_head_logits(head, x)
    np.testing.assert_allclose(
        logits_before, verify_artifact(raw_before).classifier.logits(x), atol=1e-6
    )

    offsets = fit_class_bias_offsets(logits_before, y, n_classes=4, l2_reg=0.05)
    orig_bias_copy = head.residual_head.output[1].copy()
    folded = fold_bias_into_residual_head(head, offsets)

    # Original head is never mutated.
    np.testing.assert_array_equal(head.residual_head.output[1], orig_bias_copy)
    assert folded.residual_head.output[1].dtype == head.residual_head.output[1].dtype

    logits_after = residual_head_logits(folded, x)
    np.testing.assert_allclose(logits_after, logits_before + offsets[None, :], atol=1e-5)
    np.testing.assert_allclose(
        verify_artifact(encode_model(folded, **_ENCODE_KWARGS)).classifier.logits(x),
        logits_after,
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="shape"):
        fold_bias_into_residual_head(head, np.zeros((3,), dtype=np.float64))
    with pytest.raises(ValueError, match="finite"):
        fold_bias_into_residual_head(head, np.array([0.0, np.nan, 0.0, 0.0], dtype=np.float64))


def test_train_decoupled_res_head_end_to_end_deterministic_and_truly_decoupled() -> None:
    rng = np.random.default_rng(55)
    n_samples = 80
    in_dim = 10
    labels = ("angry", "happy", "neutral", "sad")
    y_train = [labels[i % len(labels)] for i in range(n_samples)]
    x_train = np.vstack(
        [
            rng.normal(loc=float(i % len(labels)) * 1.5, scale=0.5, size=in_dim)
            for i in range(n_samples)
        ]
    ).astype(np.float32)
    vad_targets = rng.uniform(-0.9, 0.9, size=(n_samples, 3)).astype(np.float32)
    vad_mask = np.asarray([i % 2 == 0 for i in range(n_samples)], dtype=np.bool_)

    cfg = DecoupledHeadTrainConfig(
        hidden_dim=16,
        num_residual_blocks=1,
        dropout=0.1,
        batch_size=16,
        max_epochs=5,
        patience=3,
        warmup_epochs=1,
        ema_decay=0.95,
        mixup_alpha=0.2,
        noise_std=0.01,
        vad_hidden_dims=(12, 12),
        vad_dropout=0.1,
        vad_max_epochs=5,
        vad_patience=3,
        vad_warmup_epochs=1,
        vad_loss_kind="mse_ccc",
        seed=42,
    )

    res_with_vad = train_decoupled_res_head(
        x_train=x_train,
        y_train=y_train,
        config=cfg,
        x_dev=x_train[:16],
        y_dev=y_train[:16],
        vad_targets=vad_targets,
        vad_mask=vad_mask,
        vad_dev_targets=vad_targets[:16],
        vad_dev_mask=vad_mask[:16],
    )
    res_repeat = train_decoupled_res_head(
        x_train=x_train,
        y_train=y_train,
        config=cfg,
        x_dev=x_train[:16],
        y_dev=y_train[:16],
        vad_targets=vad_targets,
        vad_mask=vad_mask,
        vad_dev_targets=vad_targets[:16],
        vad_dev_mask=vad_mask[:16],
    )
    res_no_vad = train_decoupled_res_head(
        x_train=x_train,
        y_train=y_train,
        config=cfg,
        x_dev=x_train[:16],
        y_dev=y_train[:16],
    )

    assert res_with_vad.vad_trunk is not None
    assert res_no_vad.vad_trunk is None

    # Exact byte-identical determinism for repeated seeded training.
    bytes_a = encode_model(res_with_vad.head, vad_trunk=res_with_vad.vad_trunk, **_ENCODE_KWARGS)
    bytes_b = encode_model(res_repeat.head, vad_trunk=res_repeat.vad_trunk, **_ENCODE_KWARGS)
    assert bytes_a == bytes_b

    # True decoupling: categorical head bytes are identical with or without VAD training.
    cat_only_from_vad_run = encode_model(res_with_vad.head, **_ENCODE_KWARGS)
    cat_only_from_no_vad_run = encode_model(res_no_vad.head, **_ENCODE_KWARGS)
    assert cat_only_from_vad_run == cat_only_from_no_vad_run

    # Verify SafeClassifier matches PyTorch reference on unseen probe features.
    probe = rng.normal(size=(12, in_dim)).astype(np.float32)
    verified = verify_artifact(bytes_a)
    np.testing.assert_allclose(
        verified.classifier.logits(probe),
        _torch_residual_logits(res_with_vad.head, probe),
        atol=1e-5,
    )
    got_vad = verified.classifier.predict_vad(probe)
    assert got_vad is not None
    np.testing.assert_allclose(
        got_vad,
        _torch_vad_trunk_forward(
            res_with_vad.vad_trunk,
            probe,
            mean=res_with_vad.head.mean,
            scale=res_with_vad.head.scale,
        ),
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"hidden_dim": 0},
        {"num_residual_blocks": 0},
        {"vad_hidden_dims": ()},
        {"vad_hidden_dims": (16, 0)},
        {"ema_decay": 1.0},
        {"dropout": 1.0},
        {"vad_dropout": -0.1},
        {"warmup_epochs": 5, "max_epochs": 5},
        {"vad_loss_kind": "invalid"},
    ],
)
def test_decoupled_head_train_config_validation(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(TorchHeadConfigError):
        DecoupledHeadTrainConfig(**bad_kwargs).validate()


def test_train_decoupled_res_head_binary_and_soft_labels() -> None:
    rng = np.random.default_rng(88)
    x_bin = rng.normal(size=(40, 6)).astype(np.float32)
    y_bin = ["calm", "sad"] * 20
    cfg = DecoupledHeadTrainConfig(
        hidden_dim=12,
        num_residual_blocks=1,
        dropout=0.0,
        batch_size=16,
        max_epochs=3,
        patience=2,
        warmup_epochs=0,
        ema_decay=0.0,
        mixup_alpha=0.2,
        vad_warmup_epochs=0,
        vad_max_epochs=3,
        seed=7,
    )
    res_bin = train_decoupled_res_head(x_train=x_bin, y_train=y_bin, config=cfg)
    raw_bin = encode_model(res_bin.head, **_ENCODE_KWARGS)
    verified_bin = verify_artifact(raw_bin)
    probe = rng.normal(size=(7, 6)).astype(np.float32)
    np.testing.assert_allclose(
        verified_bin.classifier.logits(probe),
        _torch_residual_logits(res_bin.head, probe),
        atol=1e-5,
    )

    y_multi = ["angry", "happy", "neutral", "sad"] * 10
    soft = np.full((40, 4), 0.05, dtype=np.float32)
    for idx in range(40):
        soft[idx, idx % 4] = 0.85
    res_soft = train_decoupled_res_head(
        x_train=x_bin,
        y_train=y_multi,
        y_soft_train=soft,
        config=cfg,
    )
    raw_soft = encode_model(res_soft.head, **_ENCODE_KWARGS)
    verified_soft = verify_artifact(raw_soft)
    np.testing.assert_allclose(
        verified_soft.classifier.logits(probe),
        _torch_residual_logits(res_soft.head, probe),
        atol=1e-5,
    )


def test_encode_model_rejects_malformed_residual_head_and_vad_trunk() -> None:
    valid_head = _make_residual_head(dimension=8, hidden=12, num_blocks=1)
    # Shared vad_head is forbidden on ScaledResidualHead.
    with pytest.raises(InvalidModelDataError):
        encode_model(
            valid_head,
            vad_head=(np.zeros((12, 3), dtype=np.float32), np.zeros((3,), dtype=np.float32)),
            **_ENCODE_KWARGS,
        )
    # Empty residual blocks rejected.
    bad_empty_blocks = ScaledResidualHead(
        classes=valid_head.classes,
        residual_head=ResidualHeadWeights(
            projection=valid_head.residual_head.projection,
            blocks=(),
            output=valid_head.residual_head.output,
        ),
        mean=valid_head.mean,
        scale=valid_head.scale,
    )
    with pytest.raises(InvalidModelDataError):
        encode_model(bad_empty_blocks, **_ENCODE_KWARGS)
    # Wrong input dimension on vad_trunk rejected.
    wrong_dim_vad = _make_vad_trunk(dimension=6, hidden_dims=(10,))
    with pytest.raises(InvalidModelDataError):
        encode_model(valid_head, vad_trunk=wrong_dim_vad, **_ENCODE_KWARGS)


def test_ema_warmup_tracks_learned_weights_on_short_runs() -> None:
    rng = np.random.default_rng(123)
    n_samples = 64
    in_dim = 10
    labels = ("angry", "happy", "neutral", "sad")
    centers = np.eye(4, in_dim, dtype=np.float32) * 4.0
    y_idx = np.asarray([i % 4 for i in range(n_samples)], dtype=np.int64)
    y_train = [labels[int(k)] for k in y_idx]
    x_train = (centers[y_idx] + rng.normal(scale=0.35, size=(n_samples, in_dim))).astype(np.float32)
    vad_proj = np.zeros((in_dim, 3), dtype=np.float32)
    vad_proj[:3, :3] = np.eye(3, dtype=np.float32) * 0.25
    vad_targets = np.tanh(x_train @ vad_proj).astype(np.float32)
    vad_mask = np.ones(n_samples, dtype=np.bool_)

    cfg = DecoupledHeadTrainConfig(
        hidden_dim=16,
        num_residual_blocks=1,
        dropout=0.0,
        learning_rate=1e-2,
        batch_size=16,
        max_epochs=5,
        patience=5,
        warmup_epochs=0,
        mixup_alpha=0.0,
        noise_std=0.0,
        ema_decay=0.995,
        vad_hidden_dims=(16, 16),
        vad_dropout=0.0,
        vad_learning_rate=1e-2,
        vad_batch_size=16,
        vad_max_epochs=5,
        vad_patience=5,
        vad_warmup_epochs=0,
        vad_noise_std=0.0,
        vad_loss_kind="mse_ccc",
        seed=42,
    )
    res = train_decoupled_res_head(
        x_train=x_train,
        y_train=y_train,
        config=cfg,
        vad_targets=vad_targets,
        vad_mask=vad_mask,
    )
    assert res.vad_trunk is not None
    verified = verify_artifact(encode_model(res.head, vad_trunk=res.vad_trunk, **_ENCODE_KWARGS))
    preds = verified.classifier.predict(x_train)
    train_acc = float(np.mean(preds == np.asarray(y_train)))
    assert (
        train_acc >= 0.85
    ), f"EMA lagged behind learned weights on short run (acc={train_acc:.3f})"

    vad_pred = verified.classifier.predict_vad(x_train)
    assert vad_pred is not None
    cccs = []
    for d in range(3):
        yt, yp = vad_targets[:, d].astype(np.float64), vad_pred[:, d]
        mt, mp = float(yt.mean()), float(yp.mean())
        vt, vp = float(yt.var()), float(yp.var())
        cov = float(np.mean((yt - mt) * (yp - mp)))
        cccs.append(2.0 * cov / (vt + vp + (mt - mp) ** 2 + 1e-12))
    mean_ccc = float(np.mean(cccs))
    assert mean_ccc >= 0.70, f"VAD EMA lagged behind learned weights (mean_ccc={mean_ccc:.3f})"


def test_train_dedicated_vad_trunk_validates_config_and_casts_float64_inputs() -> None:
    rng = np.random.default_rng(71)
    x64 = rng.normal(size=(32, 8)).astype(np.float64)
    y_vad = rng.uniform(-0.8, 0.8, size=(32, 3)).astype(np.float64)
    mask = np.ones(32, dtype=np.bool_)

    with pytest.raises(TorchHeadConfigError):
        train_dedicated_vad_trunk(
            x_train_scaled=x64,
            vad_targets=y_vad,
            vad_mask=mask,
            config=DecoupledHeadTrainConfig(vad_hidden_dims=()),
        )
    with pytest.raises(TorchHeadConfigError):
        train_dedicated_vad_trunk(
            x_train_scaled=x64,
            vad_targets=y_vad,
            vad_mask=mask,
            config=DecoupledHeadTrainConfig(
                vad_hidden_dims=(8,), vad_max_epochs=3, vad_warmup_epochs=0
            ),
            num_threads=0,
        )

    bad_x = x64.copy()
    bad_x[0, 0] = np.nan
    cfg_ok = DecoupledHeadTrainConfig(
        vad_hidden_dims=(10,),
        vad_max_epochs=3,
        vad_patience=2,
        vad_warmup_epochs=0,
        vad_batch_size=16,
        ema_decay=0.95,
        seed=9,
    )
    with pytest.raises(ValueError, match="finite"):
        train_dedicated_vad_trunk(
            x_train_scaled=bad_x, vad_targets=y_vad, vad_mask=mask, config=cfg_ok
        )

    trunk, best_ep, best_ccc = train_dedicated_vad_trunk(
        x_train_scaled=x64,
        vad_targets=y_vad,
        vad_mask=mask,
        config=cfg_ok,
        x_dev_scaled=x64[:10],
        vad_dev_targets=y_vad[:10],
        vad_dev_mask=mask[:10],
    )
    assert trunk is not None and best_ep is not None and best_ccc is not None
    raw = encode_model(_fit_sklearn_pipeline(dimension=8), vad_trunk=trunk, **_ENCODE_KWARGS)
    verified = verify_artifact(raw)
    assert verified.classifier.predict_vad(x64[:4]) is not None


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("nan-x-train", "finite"),
        ("inf-x-train", "finite"),
        ("nan-x-dev", "finite"),
        ("bad-x-dev-dim", "feature"),
        ("bad-weight-len", "sample_weight"),
        ("nan-weight", "sample_weight"),
        ("neg-weight", "sample_weight"),
        ("zero-weight-sum", "sample_weight"),
    ],
)
def test_train_decoupled_res_head_rejects_invalid_inputs_up_front(case: str, match: str) -> None:
    rng = np.random.default_rng(19)
    x = rng.normal(size=(24, 6)).astype(np.float32)
    y = ["angry", "happy", "sad"] * 8
    x_dev = rng.normal(size=(6, 6)).astype(np.float32)
    y_dev = ["angry", "happy", "sad"] * 2
    weights: np.ndarray = np.ones(24, dtype=np.float32)

    if case == "nan-x-train":
        x[1, 2] = np.nan
    elif case == "inf-x-train":
        x[0, 0] = np.inf
    elif case == "nan-x-dev":
        x_dev[0, 0] = np.nan
    elif case == "bad-x-dev-dim":
        x_dev = rng.normal(size=(6, 5)).astype(np.float32)
    elif case == "bad-weight-len":
        weights = np.ones(10, dtype=np.float32)
    elif case == "nan-weight":
        weights[3] = np.nan
    elif case == "neg-weight":
        weights[2] = -1.0
    elif case == "zero-weight-sum":
        weights = np.zeros(24, dtype=np.float32)

    cfg = DecoupledHeadTrainConfig(
        hidden_dim=8, max_epochs=2, warmup_epochs=0, vad_max_epochs=2, vad_warmup_epochs=0
    )
    with pytest.raises(ValueError, match=match):
        train_decoupled_res_head(
            x_train=x,
            y_train=y,
            config=cfg,
            sample_weight=weights,
            x_dev=x_dev,
            y_dev=y_dev,
        )


def test_api_import_still_leaves_torch_and_scipy_unloaded() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, ser.api; assert 'torch' not in sys.modules and 'scipy' not in sys.modules",
        ],
        check=True,
    )
