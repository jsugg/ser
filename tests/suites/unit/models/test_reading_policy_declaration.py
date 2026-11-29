"""Declaring a reading policy on a verified safe model without touching anything else."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ser._internal.models import artifact_safe
from ser._internal.models.artifact_safe import ReadingPolicy
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

_FLOOR = ReadingPolicy(0.5)
_LANGUAGES = ReadingPolicy(None, "fixture-en", ("en",))
_BOTH = ReadingPolicy(0.5, "fixture-en", ("en",))
_NONE = ReadingPolicy()


def _model(policy: ReadingPolicy = _NONE) -> bytes:
    rng = np.random.default_rng(3)
    classifier = MLPClassifier(hidden_layer_sizes=(4,), solver="lbfgs", random_state=3)
    model = make_pipeline(StandardScaler(), classifier)
    model.fit(rng.normal(size=(36, 12)), ["calm", "happy", "sad"] * 12)
    return artifact_safe.encode_model(
        model,
        feature_version=2,
        model_id="fixture-fast",
        enabled_features=("chroma",),
        training_audio=TrainingAudioForm(16000, 1, True),
        datasets=(LicenceRecord("fixture", "MIT", "open", "generated"),),
        split_ledger_digest="b" * 64,
        ser_version="1.0.0",
        reading_policy=policy,
    )


def _manifest(data: bytes) -> dict[str, object]:
    size = int.from_bytes(data[14:18], "big")
    return dict(json.loads(data[18 : 18 + size]))


def _payload(data: bytes) -> bytes:
    return data[18 + int.from_bytes(data[14:18], "big") : -32]


def _framed(manifest: dict[str, object], payload: bytes) -> bytes:
    header = json.dumps(manifest).encode()
    body = artifact_safe.MAGIC + (1).to_bytes(4, "big") + len(header).to_bytes(4, "big")
    body += header + payload
    return body + hashlib.sha256(body).digest()


@pytest.mark.parametrize("policy", [_FLOOR, _LANGUAGES, _BOTH])
def test_declared_model_matches_a_converted_one_except_for_the_policy(
    policy: ReadingPolicy,
) -> None:
    source = _model()
    declared = artifact_safe.declare_reading_policy(artifact_safe.verify_artifact(source), policy)
    assert _payload(declared) == _payload(source)
    expected = _manifest(_model(policy))
    expected["provenance"] = _manifest(source)["provenance"]
    assert _manifest(declared) == expected
    verified = artifact_safe.verify_artifact(declared)
    assert verified.reading_policy == policy
    assert verified.feature_version == 2


def test_policy_keys_are_listed_in_required_in_conversion_order() -> None:
    declared = artifact_safe.declare_reading_policy(artifact_safe.verify_artifact(_model()), _BOTH)
    assert _manifest(declared)["required"] == ["confidence_floor", "proven_language_set"]


def test_replacing_a_policy_keeps_only_the_new_keys() -> None:
    source = artifact_safe.verify_artifact(_model(_BOTH))
    declared = artifact_safe.declare_reading_policy(source, _LANGUAGES)
    manifest = _manifest(declared)
    assert "confidence_floor" not in manifest
    assert manifest["required"] == ["proven_language_set"]
    assert artifact_safe.verify_artifact(declared).reading_policy == _LANGUAGES


def test_an_empty_policy_is_refused() -> None:
    with pytest.raises(ValueError):
        artifact_safe.declare_reading_policy(
            artifact_safe.verify_artifact(_model()), ReadingPolicy()
        )


@pytest.mark.parametrize(
    "required", [["calibration"], ["confidence_floor", "unknown"], ["unknown"]]
)
def test_unknown_required_entries_in_the_input_are_refused(required: list[str]) -> None:
    source = _model(_FLOOR)
    manifest = {**_manifest(source), "required": required}
    with pytest.raises(ValueError, match="required extensions"):
        artifact_safe.verify_artifact(_framed(manifest, _payload(source)))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"confidence_floor": 0.25}', ReadingPolicy(0.25)),
        ('{"confidence_floor": 1}', ReadingPolicy(1.0)),
        (
            '{"proven_language_set": {"id": "set-1", "languages": ["es", "en"]}}',
            ReadingPolicy(None, "set-1", ("es", "en")),
        ),
    ],
)
def test_policy_file_is_read_with_the_provenance_rules(text: str, expected: ReadingPolicy) -> None:
    assert artifact_safe.read_reading_policy(text.encode()) == expected


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{}", "confidence_floor, proven_language_set or both"),
        ('{"confidence_floor": 0.5, "datasets": []}', "no other key"),
        ("[]", "Invalid safe model reading policy."),
        (
            '{"confidence_floor": 0.5, "confidence_floor": 0.5}',
            "Invalid safe model reading policy.",
        ),
        ('{"confidence_floor": 1.5}', "Invalid safe model confidence floor."),
        ('{"confidence_floor": true}', "Invalid safe model confidence floor."),
        (
            '{"proven_language_set": {"id": "a b", "languages": ["en"]}}',
            "Invalid safe model proven language set id.",
        ),
        (
            '{"proven_language_set": {"id": "a", "languages": ["fr"]}}',
            "Invalid safe model proven languages.",
        ),
        (
            '{"proven_language_set": {"id": "a", "languages": []}}',
            "Invalid safe model proven languages.",
        ),
    ],
)
def test_invalid_policy_files_are_refused(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        artifact_safe.read_reading_policy(text.encode())
