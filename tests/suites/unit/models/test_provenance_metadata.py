"""Tests for provenance metadata emitted in artifacts and training reports."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from sklearn.neural_network import MLPClassifier

import ser._internal.license_check as license_check
import ser._internal.models.artifact_envelope as artifact_envelope
import ser._internal.models.training_support as training_support
from ser import config
from ser._internal.license_check import build_provenance_metadata, persist_backend_consent


def _classifier() -> MLPClassifier:
    """Builds deterministic classifier for artifact metadata tests."""
    return MLPClassifier(
        hidden_layer_sizes=(2,),
        max_iter=5,
        solver="lbfgs",
        random_state=0,
    )


def test_build_provenance_metadata_contains_required_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provenance helper should emit stable required fields for audits."""
    monkeypatch.setenv("SER_CODE_REVISION", "deadbeef")
    settings = config.reload_settings()

    provenance = build_provenance_metadata(
        settings=settings,
        backend_id="hf_whisper",
        profile="accurate",
    )

    assert provenance["code_revision"] == "deadbeef"
    assert isinstance(provenance["dependency_manifest_fingerprint"], str)
    assert provenance["backend_id"] == "hf_whisper"
    assert provenance["backend_license_id"] == "MIT"
    assert provenance["profile"] == "accurate"
    assert provenance["dataset_glob_pattern"] == settings.dataset.glob_pattern
    assert provenance["runtime_restricted_backends_enabled"] is False
    assert provenance["backend_is_restricted"] is False
    assert provenance["backend_access_allowed"] is True
    assert provenance["backend_access_source"] == "unrestricted"
    assert isinstance(provenance["restricted_backend_policy_fingerprint"], str)
    assert isinstance(provenance["license_source_url"], str)


def test_dependency_fingerprint_is_the_digest_of_the_lock_file() -> None:
    lock = Path(license_check.__file__).resolve().parents[2] / "uv.lock"
    provenance = build_provenance_metadata(
        settings=config.reload_settings(), backend_id="handcrafted", profile="fast"
    )

    assert provenance["dependency_manifest_fingerprint"] == (
        hashlib.sha256(lock.read_bytes()).hexdigest()
    )
    assert "dependency_manifest_fingerprint_reason" not in provenance


def test_dependency_fingerprint_is_null_with_a_reason_without_a_lock_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(license_check, "_DEPENDENCY_LOCK", tmp_path / "uv.lock")
    provenance = build_provenance_metadata(
        settings=config.reload_settings(), backend_id="handcrafted", profile="fast"
    )

    assert provenance["dependency_manifest_fingerprint"] is None
    assert provenance["dependency_manifest_fingerprint_reason"] == (
        "uv.lock is not available in this installation."
    )


def test_build_provenance_metadata_records_persisted_consent_details(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Restricted backend provenance should include persisted consent details."""
    monkeypatch.setenv(
        "SER_RESTRICTED_BACKENDS_CONSENT_FILE",
        str(tmp_path / "restricted-backend-consent.json"),
    )
    settings = config.reload_settings()
    persist_backend_consent(
        settings=settings,
        backend_id="emotion2vec",
        consent_source="unit_test",
    )

    provenance = build_provenance_metadata(
        settings=settings,
        backend_id="emotion2vec",
        profile="accurate-research",
    )

    assert provenance["backend_is_restricted"] is True
    assert provenance["backend_access_allowed"] is True
    assert provenance["backend_access_source"] == "persisted_consent"
    assert provenance["restricted_backend_consent_source"] == "unit_test"
    assert isinstance(provenance["restricted_backend_consent_accepted_at_utc"], str)


def test_build_model_artifact_persists_provenance_payload() -> None:
    """Artifact metadata envelope should preserve validated provenance payload."""
    provenance = {
        "code_revision": "cafebabe",
        "dependency_manifest_fingerprint": "f00d",
        "backend_id": "hf_xlsr",
        "backend_license_id": "Apache-2.0",
        "profile": "medium",
        "dataset_glob_pattern": "ser/dataset/ravdess/Actor_*/*.wav",
        "runtime_restricted_backends_enabled": False,
        "license_source_url": "https://huggingface.co/facebook/wav2vec2-xls-r-300m",
    }
    artifact = artifact_envelope.build_model_artifact(
        model=_classifier(),
        feature_vector_size=4,
        training_samples=12,
        labels=["happy", "sad"],
        backend_id="hf_xlsr",
        profile="medium",
        feature_dim=4,
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        pooling_strategy="mean_std",
        provenance=provenance,
    )

    loaded = artifact_envelope.deserialize_model_artifact(artifact)
    assert loaded.artifact_metadata is not None
    assert loaded.artifact_metadata["provenance"] == provenance


_ENCODER = {
    "model_id": "facebook/wav2vec2-xls-r-300m",
    "revision": "13c621bf60edceade45b15915ef17bfbe73e4979",
    "files": {
        "config.json": "1" * 64,
        "model.safetensors": "683ca455157e8c9da75a67eb0c7737768f3db9f0876e3ca1fec53320babdfe6b",
        "preprocessor_config.json": "2" * 64,
    },
}


def _medium_artifact(provenance: dict[str, object]) -> dict[str, object]:
    return artifact_envelope.build_model_artifact(
        model=_classifier(),
        feature_vector_size=4,
        training_samples=12,
        labels=["happy", "sad"],
        backend_id="hf_xlsr",
        profile="medium",
        feature_dim=4,
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        pooling_strategy="mean_std",
        provenance=provenance,
    )


def test_model_artifact_keeps_the_encoder_weights_commit_and_file_digests() -> None:
    loaded = artifact_envelope.deserialize_model_artifact(
        _medium_artifact({"profile": "medium", "encoder": _ENCODER})
    )

    assert loaded.artifact_metadata is not None
    assert loaded.artifact_metadata["provenance"] == {"profile": "medium", "encoder": _ENCODER}


@pytest.mark.parametrize(
    "encoder",
    [
        {**_ENCODER, "revision": "main"},
        {**_ENCODER, "model_id": ""},
        {**_ENCODER, "files": {"model.safetensors": "not-a-digest"}},
        {**_ENCODER, "files": []},
    ],
)
def test_model_artifact_refuses_a_malformed_encoder_record(encoder: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="encoder"):
        _medium_artifact({"encoder": encoder})


def test_build_training_report_includes_provenance_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training report should include provenance block when provided by caller."""
    settings = cast(
        config.AppConfig,
        SimpleNamespace(dataset=SimpleNamespace(glob_pattern="unused")),
    )

    provenance = {
        "code_revision": "cafebabe",
        "dependency_manifest_fingerprint": "f00d",
        "backend_id": "handcrafted",
        "backend_license_id": "ISC",
        "profile": "fast",
        "dataset_glob_pattern": "unused",
        "runtime_restricted_backends_enabled": False,
        "license_source_url": "https://github.com/librosa/librosa/blob/main/LICENSE.md",
    }
    report = training_support.build_training_report(
        accuracy=1.0,
        macro_f1=1.0,
        ser_metrics={
            "labels": ["happy", "sad"],
            "uar": 1.0,
            "macro_f1": 1.0,
            "per_class_recall": {"happy": 1.0, "sad": 1.0},
            "confusion_matrix": [[1, 0], [0, 1]],
        },
        train_samples=2,
        test_samples=2,
        feature_vector_size=4,
        labels=["happy", "sad", "happy", "sad"],
        artifacts=training_support.PersistedArtifacts(
            pickle_path=Path("ser_model.pkl"),
            secure_path=None,
        ),
        artifact_metadata={
            "artifact_version": artifact_envelope.MODEL_ARTIFACT_VERSION,
            "artifact_schema_version": "v2",
            "created_at_utc": "2026-01-01T00:00:00+00:00",
            "feature_vector_size": 4,
            "training_samples": 2,
            "labels": ["happy", "sad"],
            "backend_id": "handcrafted",
            "profile": "fast",
            "feature_dim": 4,
            "frame_size_seconds": 3.0,
            "frame_stride_seconds": 1.0,
            "pooling_strategy": "mean",
            "provenance": provenance,
        },
        provenance=provenance,
        settings=settings,
        globber=lambda _pattern: ["file_0.wav"],
    )

    assert report["provenance"] == provenance
