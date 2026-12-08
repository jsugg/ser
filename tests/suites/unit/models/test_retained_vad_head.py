"""Tests for opt-in retained continuous VAD head in safe .ser artifacts."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ser._internal.heads.torch_trainer import TorchHeadTrainConfig, train_torch_mlp_head
from ser._internal.models.artifact_safe import (
    Calibration,
    InvalidModelDataError,
    declare_calibration,
    encode_model,
    load_classifier_payload,
    verify_artifact,
)

_ENCODE_KWARGS: dict[str, Any] = {
    "model_id": "retained-vad-test",
    "profile": "fast",
    "feature_version": 3,
    "enabled_features": None,
    "datasets": (),
    "split_ledger_digest": "0" * 64,
    "ser_version": "1.5.1",
    "created_at": "2026-12-08T00:00:00Z",
}


def _fit_sklearn_pipeline(dimension: int = 8, hidden_sizes: tuple[int, ...] = (12, 6)) -> Pipeline:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(48, dimension))
    y = ["calm", "happy", "sad"] * 16
    clf = MLPClassifier(hidden_layer_sizes=hidden_sizes, solver="lbfgs", random_state=7)
    model = make_pipeline(StandardScaler(), clf)
    model.fit(x, y)
    return model


def _repack_with_payload(artifact: bytes, payload_obj: dict[str, object]) -> bytes:
    header_size = int.from_bytes(artifact[14:18], "big")
    manifest = json.loads(artifact[18 : 18 + header_size])
    new_payload = json.dumps(payload_obj, sort_keys=True, separators=(",", ":")).encode()
    manifest["payload_sha256"] = hashlib.sha256(new_payload).hexdigest()
    new_header = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    body = artifact[:14] + len(new_header).to_bytes(4, "big") + new_header + new_payload
    return body + hashlib.sha256(body).digest()


def _extract_payload(artifact: bytes) -> dict[str, object]:
    header_size = int.from_bytes(artifact[14:18], "big")
    loaded: object = json.loads(artifact[18 + header_size : -32])
    assert isinstance(loaded, dict)
    return loaded


def test_encode_model_without_vad_head_is_byte_identical_and_omits_key() -> None:
    model = _fit_sklearn_pipeline()
    default_bytes = encode_model(model, **_ENCODE_KWARGS)
    none_bytes = encode_model(model, vad_head=None, **_ENCODE_KWARGS)

    assert default_bytes == none_bytes
    payload = _extract_payload(default_bytes)
    assert "vad_head" not in payload

    verified = verify_artifact(default_bytes)
    probe = np.random.default_rng(1).normal(size=(5, 8))
    assert verified.classifier.predict_vad(probe) is None


def test_torch_trainer_vad_head_absent_when_not_trained() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(40, 6)).astype(np.float32)
    y = ["angry", "happy", "neutral", "sad"] * 10
    cfg = TorchHeadTrainConfig(hidden_dims=(10,), max_epochs=3, batch_size=16, seed=5)

    no_aux = train_torch_mlp_head(x_train=x, y_train=y, config=cfg)
    assert no_aux.vad_head is None

    all_false_mask = train_torch_mlp_head(
        x_train=x,
        y_train=y,
        config=cfg,
        auxiliary_targets={"vad": np.zeros((40, 3), dtype=np.float32)},
        auxiliary_masks={"vad": np.zeros(40, dtype=np.bool_)},
    )
    assert all_false_mask.vad_head is None

    other_aux_only = train_torch_mlp_head(
        x_train=x,
        y_train=y,
        config=cfg,
        auxiliary_targets={"binary_affect": np.ones(40, dtype=np.float32)},
        auxiliary_masks={"binary_affect": np.ones(40, dtype=np.bool_)},
    )
    assert other_aux_only.vad_head is None


@pytest.mark.parametrize("hidden_dims", [(16,), (20, 10)])
def test_end_to_end_retained_vad_head_matches_pytorch_forward_pass(
    hidden_dims: tuple[int, ...],
) -> None:
    rng = np.random.default_rng(23)
    n_samples = 64
    in_dim = 8
    labels = ("angry", "happy", "neutral", "sad")
    y_train = [labels[i % len(labels)] for i in range(n_samples)]
    x_train = np.vstack(
        [
            rng.normal(loc=float(i % len(labels)) * 2.0, scale=0.4, size=in_dim)
            for i in range(n_samples)
        ]
    ).astype(np.float32)
    vad_targets = rng.uniform(-1.0, 1.0, size=(n_samples, 3)).astype(np.float32)
    vad_mask = np.asarray([i % 2 == 0 for i in range(n_samples)], dtype=np.bool_)

    cfg = TorchHeadTrainConfig(
        hidden_dims=hidden_dims,
        dropout=0.1,
        max_epochs=6,
        patience=4,
        batch_size=16,
        seed=42,
    )
    result = train_torch_mlp_head(
        x_train=x_train,
        y_train=y_train,
        config=cfg,
        x_dev=x_train[:12],
        y_dev=y_train[:12],
        auxiliary_targets={"vad": vad_targets},
        auxiliary_masks={"vad": vad_mask},
    )

    assert result.vad_head is not None
    vad_coefs, vad_bias = result.vad_head
    assert vad_coefs.shape == (hidden_dims[-1], 3)
    assert vad_bias.shape == (3,)
    assert vad_coefs.dtype == np.float64
    assert vad_bias.dtype == np.float64
    assert np.all(np.isfinite(vad_coefs)) and np.all(np.isfinite(vad_bias))

    raw_with_vad = encode_model(result.pipeline, vad_head=result.vad_head, **_ENCODE_KWARGS)
    raw_without_vad = encode_model(result.pipeline, **_ENCODE_KWARGS)

    payload = _extract_payload(raw_with_vad)
    assert "vad_head" in payload

    verified_vad = verify_artifact(raw_with_vad)
    verified_plain = verify_artifact(raw_without_vad)

    probe = rng.normal(size=(15, in_dim)).astype(np.float32)

    # Categorical outputs must be completely unaffected by retaining the VAD head.
    np.testing.assert_allclose(
        verified_vad.classifier.logits(probe),
        verified_plain.classifier.logits(probe),
        atol=0.0,
    )
    np.testing.assert_allclose(
        verified_vad.classifier.predict_proba(probe),
        verified_plain.classifier.predict_proba(probe),
        atol=0.0,
    )
    np.testing.assert_array_equal(
        verified_vad.classifier.predict(probe),
        verified_plain.classifier.predict(probe),
    )

    # Compare SafeClassifier.predict_vad against an explicit PyTorch forward pass.
    scaler: StandardScaler = result.pipeline.named_steps["scaler"]
    clf: MLPClassifier = result.pipeline.named_steps["classifier"]
    x_scaled_t = torch.from_numpy(np.asarray(scaler.transform(probe), dtype=np.float32))
    with torch.no_grad():
        h = x_scaled_t
        for coefs, bias in zip(clf.coefs_[:-1], clf.intercepts_[:-1], strict=True):
            layer = torch.nn.Linear(coefs.shape[0], coefs.shape[1])
            layer.weight.copy_(torch.from_numpy(np.asarray(coefs.T, dtype=np.float32)))
            layer.bias.copy_(torch.from_numpy(np.asarray(bias, dtype=np.float32)))
            h = torch.relu(layer(h))
        vad_layer = torch.nn.Linear(vad_coefs.shape[0], 3)
        vad_layer.weight.copy_(torch.from_numpy(np.asarray(vad_coefs.T, dtype=np.float32)))
        vad_layer.bias.copy_(torch.from_numpy(np.asarray(vad_bias, dtype=np.float32)))
        expected_vad = vad_layer(h).numpy().astype(np.float64)

    predicted_vad = verified_vad.classifier.predict_vad(probe)
    assert predicted_vad is not None
    assert predicted_vad.shape == (15, 3)
    assert predicted_vad.dtype == np.float64
    np.testing.assert_allclose(predicted_vad, expected_vad, atol=1e-5)

    # Preserved through load_classifier_payload and declare_calibration.
    reloaded = load_classifier_payload(
        verified_vad.payload,
        labels=verified_vad.labels,
        dimension=verified_vad.dimension,
    )
    reloaded_vad = reloaded.predict_vad(probe)
    assert reloaded_vad is not None
    np.testing.assert_allclose(reloaded_vad, predicted_vad, atol=0.0)

    calibrated = verify_artifact(
        declare_calibration(
            verified_vad,
            Calibration(temperature=1.2, n_samples=12, pre_ece=0.1, post_ece=0.05),
        )
    )
    cal_vad = calibrated.classifier.predict_vad(probe)
    assert cal_vad is not None
    np.testing.assert_allclose(cal_vad, predicted_vad, atol=0.0)


@pytest.mark.parametrize(
    "bad_vad_head",
    [
        # Wrong hidden_dim (penultimate layer width is 6)
        (np.zeros((5, 3), dtype=np.float64), np.zeros((3,), dtype=np.float64)),
        # Wrong output dim (2 instead of 3)
        (np.zeros((6, 2), dtype=np.float64), np.zeros((3,), dtype=np.float64)),
        # Wrong bias shape
        (np.zeros((6, 3), dtype=np.float64), np.zeros((2,), dtype=np.float64)),
        (np.zeros((6, 3), dtype=np.float64), np.zeros((3, 1), dtype=np.float64)),
        # 1D coefs
        (np.zeros((18,), dtype=np.float64), np.zeros((3,), dtype=np.float64)),
        # Non-finite values in coefs / bias
        (np.full((6, 3), np.nan, dtype=np.float64), np.zeros((3,), dtype=np.float64)),
        (np.full((6, 3), np.inf, dtype=np.float64), np.zeros((3,), dtype=np.float64)),
        (np.zeros((6, 3), dtype=np.float64), np.array([0.0, -np.inf, 0.0], dtype=np.float64)),
        # Mismatched dtypes
        (np.zeros((6, 3), dtype=np.float32), np.zeros((3,), dtype=np.float64)),
        # Unsupported dtype
        (np.zeros((6, 3), dtype=np.float16), np.zeros((3,), dtype=np.float16)),
        # Not a 2-tuple
        (np.zeros((6, 3), dtype=np.float64),),
    ],
)
def test_encode_model_rejects_malformed_vad_head(bad_vad_head: Any) -> None:
    model = _fit_sklearn_pipeline(dimension=8, hidden_sizes=(12, 6))
    with pytest.raises(InvalidModelDataError):
        encode_model(model, vad_head=bad_vad_head, **_ENCODE_KWARGS)


@pytest.mark.parametrize(
    "mutation",
    [
        "null",
        "empty-object",
        "extra-key",
        "wrong-hidden-width",
        "wrong-output-width",
        "wrong-bias-length",
        "dtype-mismatch",
        "non-finite-coefs",
        "non-finite-bias",
    ],
)
def test_verify_artifact_rejects_malformed_vad_head_payload(mutation: str) -> None:
    model = _fit_sklearn_pipeline(dimension=8, hidden_sizes=(12, 6))
    valid_vad = (
        np.ones((6, 3), dtype=np.float64) * 0.25,
        np.array([0.1, -0.2, 0.3], dtype=np.float64),
    )
    artifact = encode_model(model, vad_head=valid_vad, **_ENCODE_KWARGS)
    payload = _extract_payload(artifact)

    def _b64_array(arr: np.ndarray) -> dict[str, object]:
        import base64

        return {
            "dtype": arr.dtype.name,
            "shape": list(arr.shape),
            "order": "C",
            "data": base64.b64encode(arr.astype(arr.dtype.newbyteorder("<")).tobytes()).decode(
                "ascii"
            ),
        }

    if mutation == "null":
        payload["vad_head"] = None
    elif mutation == "empty-object":
        payload["vad_head"] = {}
    elif mutation == "extra-key":
        assert isinstance(payload["vad_head"], dict)
        payload["vad_head"]["extra"] = 1
    elif mutation == "wrong-hidden-width":
        payload["vad_head"] = {
            "coefs": _b64_array(np.zeros((5, 3), dtype=np.float64)),
            "bias": _b64_array(np.zeros((3,), dtype=np.float64)),
        }
    elif mutation == "wrong-output-width":
        payload["vad_head"] = {
            "coefs": _b64_array(np.zeros((6, 4), dtype=np.float64)),
            "bias": _b64_array(np.zeros((3,), dtype=np.float64)),
        }
    elif mutation == "wrong-bias-length":
        payload["vad_head"] = {
            "coefs": _b64_array(np.zeros((6, 3), dtype=np.float64)),
            "bias": _b64_array(np.zeros((2,), dtype=np.float64)),
        }
    elif mutation == "dtype-mismatch":
        payload["vad_head"] = {
            "coefs": _b64_array(np.zeros((6, 3), dtype=np.float32)),
            "bias": _b64_array(np.zeros((3,), dtype=np.float64)),
        }
    elif mutation == "non-finite-coefs":
        bad = np.zeros((6, 3), dtype=np.float64)
        bad[0, 0] = np.nan
        payload["vad_head"] = {
            "coefs": _b64_array(bad),
            "bias": _b64_array(np.zeros((3,), dtype=np.float64)),
        }
    elif mutation == "non-finite-bias":
        bad = np.array([0.0, np.inf, 0.0], dtype=np.float64)
        payload["vad_head"] = {
            "coefs": _b64_array(np.zeros((6, 3), dtype=np.float64)),
            "bias": _b64_array(bad),
        }

    tampered = _repack_with_payload(artifact, payload)
    with pytest.raises(InvalidModelDataError):
        verify_artifact(tampered)
