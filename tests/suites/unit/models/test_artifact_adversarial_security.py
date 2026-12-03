"""Fail-closed checks for untrusted safe model artifacts."""

from __future__ import annotations

import base64
import hashlib
import json
import pickle
import struct
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

from ser._internal.analysis import analyzer
from ser._internal.analysis.artifact import open_model, read_model_file
from ser._internal.analysis.errors import AnalysisModelLoadError
from ser._internal.models import artifact_safe
from ser._internal.models.artifact_safe import MAGIC
from ser.api import UtteranceAnalyzer
from ser.profiles import ProfileName
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm


def _fit(dimension: int) -> MLPClassifier:
    model = MLPClassifier(hidden_layer_sizes=(3,), solver="lbfgs", random_state=9)
    model.fit(np.arange(20 * dimension, dtype=np.float64).reshape(20, dimension), ["a", "b"] * 10)
    return model


@pytest.fixture(scope="module")
def artifacts() -> dict[str, bytes]:
    fast = artifact_safe.encode_model(
        _fit(12),
        model_id="fixture-fast",
        feature_version=1,
        enabled_features=("chroma",),
        datasets=(LicenceRecord("fixture", "test", "open", "fixture"),),
        training_audio=TrainingAudioForm(16000, 1, True),
    )
    medium = artifact_safe.encode_model(
        _fit(4),
        model_id="fixture-medium",
        feature_version=1,
        encoder_model_id="org/model@" + "a" * 40,
        encoder_licence=LicenceRecord("encoder", "test", "open", "fixture"),
        pooling_strategy="mean_std",
        datasets=(LicenceRecord("fixture", "test", "open", "fixture"),),
        training_audio=TrainingAudioForm(16000, 1, True),
    )
    return {"fast": fast, "medium": medium}


def _parts(data: bytes) -> tuple[dict[str, Any], bytes, int]:
    _, version, size = struct.unpack_from(">10sII", data)
    start = struct.calcsize(">10sII") + size
    return json.loads(data[18:start]), data[start:-32], version


def _frame(manifest: dict[str, Any], payload: bytes, version: int = 1) -> bytes:
    header = json.dumps(manifest, separators=(",", ":")).encode()
    body = struct.pack(">10sII", MAGIC, version, len(header)) + header + payload
    return body + hashlib.sha256(body).digest()


def _rewrite(
    data: bytes, *, manifest: dict[str, Any] | None = None, payload: bytes | None = None
) -> bytes:
    old_manifest, old_payload, version = _parts(data)
    selected = old_manifest if manifest is None else manifest
    raw = old_payload if payload is None else payload
    selected["payload_sha256"] = hashlib.sha256(raw).hexdigest()
    return _frame(selected, raw, version)


@pytest.mark.parametrize("profile", ["fast", "medium"])
@pytest.mark.parametrize(
    "damage",
    [
        "truncated-header",
        "huge-manifest",
        "trailing-garbage",
        "trailer-bit",
        "payload-digest",
        "wrong-magic",
        "future-version",
        "zero-version",
        "non-utf8",
        "bom",
        "duplicate-key",
        "nan",
        "infinity",
        "negative-infinity",
        "surrogate",
        "deep-json",
        "deep-payload",
    ],
)
def test_framing_and_json_corruption_fails_closed(
    artifacts: dict[str, bytes], profile: str, damage: str
) -> None:
    data = artifacts[profile]
    if damage == "truncated-header":
        data = data[:8]
    elif damage == "huge-manifest":
        data = data[:14] + b"\xff\xff\xff\xff" + data[18:]
    elif damage == "trailing-garbage":
        body = data[:-32] + b"garbage"
        data = body + hashlib.sha256(body).digest()
    elif damage == "trailer-bit":
        data = data[:-1] + bytes([data[-1] ^ 1])
    elif damage == "payload-digest":
        data = data[:-33] + bytes([data[-33] ^ 1]) + data[-32:]
    elif damage == "wrong-magic":
        data = b"BAD-MODEL\0" + data[10:]
    elif damage == "future-version":
        data = data[:10] + (2).to_bytes(4, "big") + data[14:]
    elif damage == "zero-version":
        data = data[:10] + bytes(4) + data[14:]
    elif damage in {
        "non-utf8",
        "bom",
        "duplicate-key",
        "nan",
        "infinity",
        "negative-infinity",
        "deep-json",
        "deep-payload",
        "surrogate",
    }:
        manifest, payload, version = _parts(data)
        if damage == "deep-payload":
            payload = (b"[" * 1500) + b"0" + (b"]" * 1500)
            manifest["payload_sha256"] = hashlib.sha256(payload).hexdigest()
            header = json.dumps(manifest).encode()
        elif damage == "non-utf8":
            header = b"\xff"
        elif damage == "bom":
            header = b"\xef\xbb\xbf" + json.dumps(manifest).encode()
        elif damage == "duplicate-key":
            header = b'{"profile":"fast",' + json.dumps(manifest)[1:].encode()
        elif damage == "surrogate":
            manifest["model_id"] = "bad\ud800"
            header = json.dumps(manifest).encode()
        else:
            token = {"nan": "NaN", "infinity": "Infinity", "negative-infinity": "-Infinity"}.get(
                damage
            )
            text = (
                "[" * 1500 + "0" + "]" * 1500
                if damage == "deep-json"
                else json.dumps(manifest).replace(
                    '"format_version": 1', f'"format_version": {token}'
                )
            )
            header = text.encode()
        body = struct.pack(">10sII", MAGIC, version, len(header)) + header + payload
        data = body + hashlib.sha256(body).digest()
    with pytest.raises((ValueError, AnalysisModelLoadError)):
        artifact_safe.verify_artifact(data)


@pytest.mark.parametrize("profile", ["fast", "medium"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("required", ["future_ext"]),
        ("required", ["calibration"]),
        (
            "calibration",
            {
                "method": "unknown",
                "temperature": 1,
                "fitted_on": "dev",
                "n_samples": 1,
                "pre_ece": 0,
                "post_ece": 0,
            },
        ),
    ],
)
def test_extension_declarations_fail_closed(
    artifacts: dict[str, bytes], profile: str, field: str, value: object
) -> None:
    manifest, payload, _ = _parts(artifacts[profile])
    manifest[field] = value
    with pytest.raises(ValueError):
        artifact_safe.verify_artifact(_rewrite(artifacts[profile], manifest=manifest))


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf")])
def test_invalid_calibration_fails_closed(artifacts: dict[str, bytes], temperature: float) -> None:
    manifest, _, _ = _parts(artifacts["fast"])
    manifest["calibration"] = {
        "method": "temperature_scaling",
        "temperature": temperature,
        "fitted_on": "dev",
        "n_samples": 2,
        "pre_ece": 0.2,
        "post_ece": 0.1,
    }
    manifest["required"] = ["calibration"]
    with pytest.raises(ValueError):
        artifact_safe.verify_artifact(_rewrite(artifacts["fast"], manifest=manifest))


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_id", "org/model@short"),
        ("model_id", "org/model@main"),
        ("model_id", "../local-model"),
        ("expected_feature_dim", 5),
        ("frame_stride_seconds", 4.0),
        ("training_audio", {"sample_rate_hz": 16000, "channels": 1, "canonical_conversion": False}),
    ],
)
def test_medium_policy_refusals(artifacts: dict[str, bytes], field: str, value: object) -> None:
    manifest, _, _ = _parts(artifacts["medium"])
    if field == "training_audio":
        manifest["features"][field] = value
    else:
        manifest["features"][field] = value
    with pytest.raises((ValueError, AnalysisModelLoadError)):
        open_model(
            _rewrite(artifacts["medium"], manifest=manifest),
            profile="medium",
            expected_sha256=None,
            allow_legacy_baseline=False,
        )


@pytest.mark.parametrize(("actual", "requested"), [("fast", "medium"), ("medium", "fast")])
def test_cross_profile_open_is_refused(
    artifacts: dict[str, bytes], actual: str, requested: ProfileName
) -> None:
    with pytest.raises(AnalysisModelLoadError):
        open_model(
            artifacts[actual], profile=requested, expected_sha256=None, allow_legacy_baseline=False
        )


def test_file_read_is_regular_and_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "oversize.ser"
    path.write_bytes(bytes(artifact_safe.MAX_FILE_SIZE + 1))
    with pytest.raises(AnalysisModelLoadError, match="size"):
        read_model_file(path)
    with pytest.raises(AnalysisModelLoadError):
        read_model_file("/dev/null")
    monkeypatch.setattr(
        artifact_safe, "_decode_json", lambda *_args: pytest.fail("parsed oversize file")
    )
    with pytest.raises(ValueError, match="size"):
        artifact_safe.verify_artifact(bytes(artifact_safe.MAX_FILE_SIZE + 1))


@pytest.mark.parametrize(
    "attack",
    ["huge-hidden", "matrix-mismatch", "zero-scale", "negative-scale", "nan-weight", "inf-weight"],
)
def test_pathological_weight_arrays_refuse_before_classifier_construction(
    artifacts: dict[str, bytes], attack: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, payload_bytes, _ = _parts(artifacts["fast"])
    payload = json.loads(payload_bytes)
    if attack == "huge-hidden":
        payload["layers"][0]["bias"]["shape"] = [2**31]
    elif attack == "matrix-mismatch":
        payload["layers"][0]["coefs"]["shape"][0] += 1
    elif attack in {"zero-scale", "negative-scale"}:
        values = np.ones((12,), dtype=np.float64)
        values[0] = 0 if attack == "zero-scale" else -1
        payload["scale"] = {
            "dtype": "float64",
            "shape": [12],
            "order": "C",
            "data": base64.b64encode(values.tobytes()).decode(),
        }
    else:
        dtype = np.dtype(payload["layers"][0]["coefs"]["dtype"])
        values = np.ones(payload["layers"][0]["coefs"]["shape"], dtype=dtype)
        values[0, 0] = np.nan if attack == "nan-weight" else np.inf
        payload["layers"][0]["coefs"]["data"] = base64.b64encode(values.tobytes()).decode()
    raw_payload = json.dumps(payload, separators=(",", ":")).encode()
    manifest["payload_sha256"] = hashlib.sha256(raw_payload).hexdigest()
    raw = _frame(manifest, raw_payload)
    monkeypatch.setattr(
        artifact_safe, "SafeClassifier", lambda *_a, **_k: pytest.fail("constructed classifier")
    )
    with pytest.raises(ValueError):
        artifact_safe.verify_artifact(raw)


@pytest.mark.parametrize("kind", ["pickle", "disguised-safe", "fast", "medium"])
def test_inspect_and_load_never_unpickle(
    artifacts: dict[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("unpickle forbidden")

    monkeypatch.setattr(pickle, "load", forbidden)
    monkeypatch.setattr(pickle, "loads", forbidden)
    profile = cast(ProfileName, kind if kind in {"fast", "medium"} else "fast")
    raw = (
        artifacts[kind]
        if kind in artifacts
        else (b"\x80\x04crafted pickle" if kind == "pickle" else b"not a pickle or safe artifact")
    )
    path = tmp_path / f"{kind}.ser"
    path.write_bytes(raw)
    if kind in {"pickle", "disguised-safe"}:
        with pytest.raises(AnalysisModelLoadError):
            UtteranceAnalyzer.inspect_model(profile=profile, model_path=path)
        with pytest.raises(AnalysisModelLoadError):
            UtteranceAnalyzer.load(profile=profile, model_path=path)
        return
    UtteranceAnalyzer.inspect_model(profile=profile, model_path=path)
    monkeypatch.setattr(analyzer, "_start", lambda *_args, **_kwargs: object())
    UtteranceAnalyzer.load(profile=profile, model_path=path)
