"""Model files: one read, one verified identity, one licence record (ADR 0001)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Protocol, cast

from ser._internal.analysis.errors import (
    AnalysisFeatureVersionError,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    AnalysisModelUnavailableError,
)
from ser._internal.models import artifact_safe
from ser._internal.utils.feature_version import (
    LEGACY_FEATURE_VERSION,
    UnsupportedFeatureVersionError,
    feature_version_from_revision,
)
from ser.profiles import ProfileName
from ser.runtime.contracts import (
    LanguageHint,
    LicenceRecord,
    ModelCalibration,
    ModelFormat,
    ModelIdentity,
    ModelManifest,
    ModelProvenance,
    TrainingAudioForm,
)

LEGACY_MODEL_NOTICE: Final = (
    "Loading a legacy pickle analysis model is deprecated; use a safe model artifact."
)
LEGACY_MODEL_SUFFIXES: Final = frozenset({".pkl", ".pickle", ".skops"})


def refuse_legacy_path(path: str | os.PathLike[str], profile: ProfileName) -> None:
    """Refuses a safe-only profile's legacy-named file before anything opens it."""
    if os.path.splitext(os.fspath(path))[1].lower() in LEGACY_MODEL_SUFFIXES:
        raise _safe_only_refusal(profile)


def _safe_only_refusal(profile: ProfileName) -> AnalysisModelNotConformingError:
    return AnalysisModelNotConformingError(
        f"{profile.capitalize()} analysis requires a safe model."
    )


class _ModelRefused(AnalysisModelLoadError):
    """A model file failed an explicit check before backend startup."""


class ModelProfileMismatch(_ModelRefused):
    """The file is verified but belongs to another profile."""


@dataclass(frozen=True)
class ArtifactMetadata:
    """What a format reads from a model file before the payload is deserialised.

    Safe artifacts must carry ``model_id`` and ``label_set_id``. ``model_revision``
    is the legacy envelope's revision; safe formats leave it ``None``.
    """

    profile: ProfileName
    backend_id: str
    model_id: str | None
    label_set_id: str | None
    labels: tuple[str, ...]
    training_audio: TrainingAudioForm | None
    provenance: ModelProvenance | None
    model_revision: str | None = None
    enabled_features: tuple[str, ...] | None = None
    feature_version: int = LEGACY_FEATURE_VERSION
    confidence_floor: float | None = None
    proven_language_set_id: str | None = None
    proven_languages: tuple[LanguageHint, ...] | None = None
    encoder_spec: artifact_safe.EncoderSpec | None = None
    encoder_runtime: artifact_safe.EncoderRuntime | None = None
    stream_encoder_runtime: artifact_safe.StreamEncoderRuntime | None = None
    temperature: float | None = None
    calibration: ModelCalibration | None = None


@dataclass(frozen=True)
class OpenedArtifact:
    """Metadata plus the payload bytes that ``provenance.payload_sha256`` must match."""

    metadata: ArtifactMetadata
    payload: bytes
    legacy_version_mismatch: bool = False


class ArtifactFormat(Protocol):
    """One on-disk model format."""

    @property
    def name(self) -> ModelFormat:
        """Format name recorded in the manifest."""
        ...

    def claims(self, data: bytes) -> bool:
        """Whether ``data`` is in this format; inspects magic bytes only."""
        ...

    def open(self, data: bytes) -> OpenedArtifact:
        """Splits ``data`` into metadata and payload."""
        ...


class SafeModelFormat:
    """Data-only model format (ADR 0004)."""

    @property
    def name(self) -> ModelFormat:
        return "safe"

    def claims(self, data: bytes) -> bool:
        return data.startswith(artifact_safe.MAGIC)

    def open(self, data: bytes) -> OpenedArtifact:
        try:
            verified = artifact_safe.verify_artifact(data)
        except UnsupportedFeatureVersionError as err:
            raise AnalysisFeatureVersionError(str(err)) from None
        except ValueError as err:
            raise _ModelRefused(str(err)) from None
        if verified.encoder_spec is None and verified.enabled_features is None:
            raise AnalysisModelNotConformingError("The model does not record its feature subset.")
        return OpenedArtifact(
            ArtifactMetadata(
                profile=verified.profile,
                backend_id=(
                    verified.encoder_spec.backend_id
                    if verified.encoder_spec is not None
                    else "handcrafted"
                ),
                encoder_spec=verified.encoder_spec,
                encoder_runtime=verified.encoder_runtime,
                stream_encoder_runtime=verified.stream_encoder_runtime,
                model_id=verified.model_id,
                label_set_id=verified.label_set_id,
                labels=verified.labels,
                enabled_features=verified.enabled_features,
                feature_version=verified.feature_version,
                training_audio=verified.training_audio,
                confidence_floor=verified.reading_policy.confidence_floor,
                proven_language_set_id=verified.reading_policy.proven_language_set_id,
                proven_languages=verified.reading_policy.proven_languages,
                temperature=(
                    verified.calibration.temperature if verified.calibration is not None else None
                ),
                calibration=(
                    ModelCalibration(
                        method=verified.calibration.method,
                        temperature=verified.calibration.temperature,
                        fitted_on=verified.calibration.fitted_on,
                        n_samples=verified.calibration.n_samples,
                        pre_ece=verified.calibration.pre_ece,
                        post_ece=verified.calibration.post_ece,
                    )
                    if verified.calibration is not None
                    else None
                ),
                provenance=ModelProvenance(
                    payload_sha256=hashlib.sha256(verified.payload).hexdigest(),
                    encoder=verified.encoder,
                    datasets=verified.datasets,
                    training_rows_sha256=verified.training_rows_sha256,
                ),
            ),
            verified.payload,
        )


class LegacyPickleFormat:
    """Model envelopes written by ``ser --train`` before brief P2-4."""

    @property
    def name(self) -> ModelFormat:
        return "legacy-pickle"

    def claims(self, data: bytes) -> bool:
        # SER's historical writer uses pickle's binary protocol.
        return data.startswith(b"\x80")

    def open(self, data: bytes) -> OpenedArtifact:
        """Unpickles; call only after the caller opted in to a legacy baseline."""
        from ser._internal.analysis.legacy import load_legacy

        model, version_mismatch = load_legacy(data)
        metadata = model.artifact_metadata
        if metadata is None:
            raise ValueError("Missing legacy metadata.")
        revision = cast(str | None, metadata.get("model_revision"))
        try:
            feature_version = feature_version_from_revision(revision)
        except UnsupportedFeatureVersionError as err:
            raise AnalysisFeatureVersionError(str(err)) from None
        return OpenedArtifact(
            ArtifactMetadata(
                profile=cast(ProfileName, metadata["profile"]),
                backend_id=cast(str, metadata["backend_id"]),
                model_id=None,
                label_set_id=None,
                labels=tuple(cast(list[str], metadata["labels"])),
                training_audio=None,
                provenance=None,
                model_revision=revision,
                feature_version=feature_version,
            ),
            data,
            legacy_version_mismatch=version_mismatch,
        )


def artifact_formats() -> tuple[ArtifactFormat, ...]:
    """Formats analysis can inspect and verify."""
    return (SafeModelFormat(), LegacyPickleFormat())


def read_model_file(path: str | os.PathLike[str]) -> bytes:
    """The only read of a model file; its bytes are hashed and kept for restarts."""
    try:
        with open(
            path,
            "rb",
            opener=lambda name, flags: os.open(name, flags | getattr(os, "O_NONBLOCK", 0)),
        ) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise _ModelRefused("The model must be a regular file.")
            if info.st_size > artifact_safe.MAX_FILE_SIZE:
                raise _ModelRefused("Invalid model file size.")
            data = stream.read(artifact_safe.MAX_FILE_SIZE + 1)
            if len(data) > artifact_safe.MAX_FILE_SIZE:
                raise _ModelRefused("Invalid model file size.")
            return data
    except FileNotFoundError:
        raise AnalysisModelUnavailableError("No model file is available.") from None
    except (OSError, ValueError):
        raise _ModelRefused("The model file could not be read.") from None


_LICENCE_CLASSES = {"open", "non-commercial", "research-only", "academic-only", "share-alike"}


def _complete_licence(record: object) -> bool:
    return (
        isinstance(record, LicenceRecord)
        and all(
            isinstance(value, str) and value.strip()
            for value in (record.name, record.licence, record.source)
        )
        and record.licence_class in _LICENCE_CLASSES
    )


def open_model(
    data: bytes,
    *,
    profile: ProfileName,
    expected_sha256: str | None,
    allow_legacy_baseline: bool,
    legacy_notice: Callable[[str], None] | None = None,
    safe_only: bool = False,
) -> tuple[ModelManifest, OpenedArtifact]:
    """Identifies and verifies model bytes, in this order.

    1. ``model_sha256`` is the SHA-256 of ``data``; it must equal ``expected_sha256``.
    2. A legacy pickle without ``allow_legacy_baseline`` is refused unopened.
    3. A safe artifact must carry provenance whose ``payload_sha256`` matches the
       payload, even with the opt-in.
    4. That provenance must be complete: ``encoder`` is a licence record or
       ``"none"``, at least one dataset is listed, and every record has a
       non-empty ``name``, ``licence`` and ``source`` and a known ``licence_class``.
       Anything less raises ``AnalysisModelLoadError``, even with the opt-in.
    5. A safe artifact must carry ``model_id`` and ``label_set_id``.
    6. The profile must match; training audio that is not canonical, or unknown,
       needs the opt-in and makes the model a baseline.
    7. Baseline ids are ``baseline:<name>@<model_sha256>``, where ``<name>`` is the
       artifact's ``model_id``, else its ``model_revision``, else
       ``<profile>-<backend_id>``. A legacy file without ``label_set_id`` gets
       ``labels:`` plus the SHA-256 of the sorted unique labels as compact JSON.

    ``model_sha256`` is the model's identity. A safe artifact's ``model_id`` is
    copied verbatim and is not promised unique: two different files may share it.

    An opted-in legacy pickle raises ``FutureWarning`` at the public API caller's
    line, unless this call was given ``legacy_notice``: then only that is called.
    """
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise _ModelRefused("The model digest does not match.") from None

    artifact_format = next((fmt for fmt in artifact_formats() if fmt.claims(data)), None)
    if artifact_format is None:
        raise _ModelRefused("Unrecognised model format.") from None
    legacy = artifact_format.name == "legacy-pickle"
    if legacy and safe_only:
        raise _safe_only_refusal(profile) from None
    if legacy and not allow_legacy_baseline:
        raise AnalysisModelNotConformingError(
            "The legacy model requires baseline opt-in."
        ) from None
    if legacy:
        from pickle import UnpicklingError

        if legacy_notice is None:
            warnings.warn(LEGACY_MODEL_NOTICE, FutureWarning, stacklevel=4)
        try:
            opened = artifact_format.open(data)
        except (AnalysisFeatureVersionError, MemoryError):
            raise
        except (EOFError, UnpicklingError, ValueError):
            raise _ModelRefused("The model artifact could not be opened.") from None
        except Exception:
            raise AnalysisModelLoadError("The model artifact could not be opened.") from None
    else:
        opened = artifact_format.open(data)

    metadata = opened.metadata
    provenance = metadata.provenance
    model_id = metadata.model_id
    label_set_id = metadata.label_set_id
    if not legacy:
        if (
            provenance is None
            or provenance.payload_sha256 != hashlib.sha256(opened.payload).hexdigest()
        ):
            raise _ModelRefused("The model payload lacks verified provenance.") from None
        if (
            (provenance.encoder != "none" and not _complete_licence(provenance.encoder))
            or not provenance.datasets
            or not all(map(_complete_licence, provenance.datasets))
        ):
            raise _ModelRefused("The model licence record is incomplete.") from None
        if not model_id or not label_set_id:
            raise _ModelRefused("The model or label set identifier is missing.") from None
    if metadata.profile != profile:
        raise ModelProfileMismatch("The model does not match the requested profile.") from None
    baseline = legacy or metadata.training_audio != TrainingAudioForm(16_000, 1, True)
    if baseline:
        if not allow_legacy_baseline:
            raise AnalysisModelNotConformingError("The model requires baseline opt-in.") from None
        name = model_id or metadata.model_revision or f"{profile}-{metadata.backend_id}"
        model_id = f"baseline:{name}@{digest}"
    if legacy:
        encoded_labels = json.dumps(sorted(set(metadata.labels)), separators=(",", ":")).encode()
        label_set_id = f"labels:{hashlib.sha256(encoded_labels).hexdigest()}"
    if (
        not model_id
        or not label_set_id
        or not all(not any(map(str.isspace, identifier)) for identifier in (model_id, label_set_id))
    ):
        raise _ModelRefused("The model identifiers are invalid.") from None
    if legacy and legacy_notice is not None:
        legacy_notice(LEGACY_MODEL_NOTICE)
    identity = ModelIdentity(profile, model_id, digest, label_set_id, metadata.labels)
    return (
        ModelManifest(
            identity,
            artifact_format.name,
            metadata.training_audio,
            provenance,
            baseline,
            metadata.confidence_floor,
            metadata.proven_language_set_id,
            metadata.proven_languages,
            metadata.calibration,
        ),
        opened,
    )


__all__ = [
    "LEGACY_MODEL_NOTICE",
    "LEGACY_MODEL_SUFFIXES",
    "ArtifactFormat",
    "ArtifactMetadata",
    "LegacyPickleFormat",
    "ModelProfileMismatch",
    "OpenedArtifact",
    "artifact_formats",
    "open_model",
    "read_model_file",
    "refuse_legacy_path",
]
