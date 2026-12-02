"""Model artifact candidate discovery and load-resolution helpers."""

from __future__ import annotations

import hashlib
import io
import logging
import pickle
import warnings
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Literal, Protocol, TypeVar, cast

from sklearn.exceptions import InconsistentVersionWarning

from ser._internal.analysis.artifact import read_model_file
from ser._internal.analysis.errors import AnalysisModelUnavailableError
from ser._internal.analysis.legacy import LegacyModelOptInRequired

type ArtifactFormat = Literal["pickle", "skops"]

_LOGGER = logging.getLogger(__name__)
# (artifact path, saved version, running version) already reported in this process.
_REPORTED_VERSION_MISMATCHES: set[tuple[str, str, str]] = set()


class ModelCandidateLike(Protocol):
    """Structural contract for model artifact candidates."""

    @property
    def path(self) -> Path: ...

    @property
    def artifact_format(self) -> ArtifactFormat: ...


class LoadedModelLike(Protocol):
    """Structural contract for loaded model metadata access."""

    @property
    def artifact_metadata(self) -> dict[str, object] | None: ...


ModelCandidateT = TypeVar("ModelCandidateT", bound=ModelCandidateLike)
LoadedModelT = TypeVar("LoadedModelT", bound=LoadedModelLike)
SettingsT = TypeVar("SettingsT")
ResolveModelForLoading = Callable[..., tuple[ModelCandidateT, LoadedModelT]]
EnvelopeLoadedModelT = TypeVar("EnvelopeLoadedModelT")
SecureLoadedModelT = TypeVar("SecureLoadedModelT")
PickleLoadedModelT = TypeVar("PickleLoadedModelT")


_ARTIFACT_DISCOVERY_PATTERNS: tuple[tuple[str, ArtifactFormat], ...] = (
    ("ser_model*.skops", "skops"),
    ("ser_model*.pkl", "pickle"),
)


class _SkopsGetUntrustedTypes(Protocol):
    def __call__(self, *, data: bytes) -> object: ...


class _SkopsLoad(Protocol):
    def __call__(self, file: io.BytesIO, *, trusted: list[object]) -> object: ...


class ModelFileChangedError(ValueError):
    """The model file's bytes differ from the digest it was chosen by."""


def read_model_bytes(path: Path, expected_sha256: str | None = None) -> tuple[bytes, str]:
    """The model file read once, and its digest; refused before use if it is not the expected one."""
    if expected_sha256 is not None:
        try:
            data = read_model_file(path)
        except AnalysisModelUnavailableError:
            raise FileNotFoundError from None
    else:
        data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ModelFileChangedError("The model file changed after it was selected.")
    return data, digest


def build_model_artifact_envelope(
    *,
    artifact_version: int,
    model: object,
    metadata: dict[str, object],
) -> dict[str, object]:
    """Builds one versioned model artifact envelope payload."""
    return {
        "artifact_version": artifact_version,
        "model": model,
        "metadata": metadata,
    }


def deserialize_model_artifact_envelope(
    payload: object,
    *,
    artifact_version: int,
    supported_artifact_versions: frozenset[int] | None = None,
    model_instance_check: Callable[[object], bool],
    normalize_metadata: Callable[[dict[str, object]], dict[str, object]],
    read_positive_int: Callable[[dict[str, object], str], int],
    loaded_model_factory: Callable[
        [object, int | None, dict[str, object]],
        EnvelopeLoadedModelT,
    ],
) -> EnvelopeLoadedModelT:
    """Validates and unwraps one versioned model artifact envelope payload."""
    if not isinstance(payload, dict):
        raise ValueError(
            "Model artifact payload must be a versioned dictionary envelope "
            f"(received {type(payload).__name__})."
        )

    resolved_artifact_version = payload.get("artifact_version")
    supported_versions = supported_artifact_versions or frozenset({artifact_version})
    if resolved_artifact_version not in supported_versions:
        raise ValueError(
            "Unsupported model artifact version "
            f"{resolved_artifact_version!r}; supported versions are {sorted(supported_versions)}. "
            "Regenerate artifacts with current training code."
        )

    model = payload.get("model")
    if not model_instance_check(model):
        raise ValueError(
            "Unexpected model object type in artifact envelope: " f"{type(model).__name__}."
        )

    metadata_obj = payload.get("metadata")
    if not isinstance(metadata_obj, dict):
        raise ValueError("Model artifact metadata is missing or invalid.")
    if metadata_obj.get("artifact_version") != resolved_artifact_version:
        raise ValueError("Model artifact envelope and metadata versions must match.")
    normalized_metadata = normalize_metadata(metadata_obj)
    expected_feature_size = read_positive_int(
        normalized_metadata,
        "feature_vector_size",
    )
    return loaded_model_factory(
        model,
        expected_feature_size,
        normalized_metadata,
    )


def load_secure_model_artifact(
    *,
    candidate_path: Path,
    model_instance_check: Callable[[object], bool],
    training_report_file: Path,
    read_training_report_feature_size: Callable[[Path], int | None],
    loaded_model_factory: Callable[[object, int | None], SecureLoadedModelT],
    import_module_fn: Callable[[str], object] = import_module,
    data: bytes | None = None,
) -> SecureLoadedModelT:
    """Loads one secure model artifact with strict trust and payload checks.

    The trust check and the load read the same bytes: `data`, or one read of the file.
    """
    try:
        skops_module = import_module_fn("skops.io")
    except ModuleNotFoundError as err:
        raise RuntimeError("Secure model artifact found but `skops` is not installed.") from err

    get_untrusted_types_raw = getattr(skops_module, "get_untrusted_types", None)
    load_raw = getattr(skops_module, "load", None)
    if not callable(get_untrusted_types_raw) or not callable(load_raw):
        raise RuntimeError("Secure model artifact found but `skops` API is unavailable.")
    get_untrusted_types = cast(_SkopsGetUntrustedTypes, get_untrusted_types_raw)
    load_secure = cast(_SkopsLoad, load_raw)
    if data is None:
        data = candidate_path.read_bytes()
    untrusted_types_raw = get_untrusted_types(data=data)
    if not isinstance(untrusted_types_raw, list | tuple | set | frozenset):
        raise ValueError("Secure model artifact trust metadata is invalid.")
    untrusted_types = set(untrusted_types_raw)
    if untrusted_types:
        raise ValueError(
            "Secure model artifact contains untrusted types; refusing automatic "
            f"trust for {candidate_path}."
        )

    payload = load_secure(io.BytesIO(data), trusted=[])
    if not model_instance_check(payload):
        raise ValueError(
            "Unexpected secure model payload type: "
            f"{type(payload).__name__}. Expected sklearn classifier/pipeline."
        )
    feature_size = read_training_report_feature_size(training_report_file)
    return loaded_model_factory(payload, feature_size)


def report_sklearn_version_mismatch(
    candidate_path: Path,
    caught: Sequence[warnings.WarningMessage],
    *,
    logger: logging.Logger,
) -> None:
    """Logs one WARNING when an artifact was pickled under another scikit-learn version."""
    mismatches = [
        cast(InconsistentVersionWarning, record.message)
        for record in caught
        if isinstance(record.message, InconsistentVersionWarning)
    ]
    if not mismatches:
        return
    saved_version = mismatches[0].original_sklearn_version
    running_version = mismatches[0].current_sklearn_version
    key = (str(candidate_path), saved_version, running_version)
    if key in _REPORTED_VERSION_MISMATCHES:
        return
    _REPORTED_VERSION_MISMATCHES.add(key)
    estimators = sorted({mismatch.estimator_name for mismatch in mismatches})
    logger.warning(
        "Model artifact was saved with scikit-learn %s and is loaded with %s "
        "(estimators: %s). Predictions are not guaranteed to match; re-train with "
        "`ser --train` or re-save the artifact under scikit-learn %s to remove this warning.",
        saved_version,
        running_version,
        ", ".join(estimators),
        running_version,
    )


class LegacyPickleUnpicklingError(ValueError):
    """The bytes of a legacy pickle could not be unpickled."""


class ModelFeatureMismatchError(ValueError):
    """The model expects another feature vector size than its encoder gives."""


def load_pickle_model_artifact(
    *,
    candidate_path: Path,
    deserialize_payload: Callable[[object], PickleLoadedModelT],
    logger: logging.Logger | None = None,
    data: bytes | None = None,
) -> PickleLoadedModelT:
    """Loads one compatibility pickle artifact, surfacing only version-skew warnings.

    With `data` the pickle is read from those bytes and the file is not opened.
    """
    if data is None:
        data = candidate_path.read_bytes()
    # Recording keeps unpickling noise out of user output; version skew is reported explicitly.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            payload = pickle.loads(data)
        except MemoryError:
            raise
        except Exception as err:
            raise LegacyPickleUnpicklingError("The legacy pickle could not be unpickled.") from err
    report_sklearn_version_mismatch(candidate_path, caught, logger=logger or _LOGGER)
    return deserialize_payload(payload)


def discover_model_candidates(
    folder: Path,
    *,
    candidate_factory: Callable[[Path, ArtifactFormat], ModelCandidateT],
) -> list[ModelCandidateT]:
    """Discovers model artifacts in a folder using SER naming conventions."""
    if not folder.exists():
        return []

    discovered: list[ModelCandidateT] = []
    for pattern, artifact_format in _ARTIFACT_DISCOVERY_PATTERNS:
        for path in sorted(folder.glob(pattern)):
            if path.is_file():
                discovered.append(candidate_factory(path, artifact_format))
    return discovered


def model_load_candidates(
    *,
    folder: Path,
    secure_model_file: Path,
    model_file: Path,
    candidate_factory: Callable[[Path, ArtifactFormat], ModelCandidateT],
    named_model_file: bool = False,
) -> tuple[ModelCandidateT, ...]:
    """Returns model artifacts in preferred load order from primary storage.

    A configured ``.ser`` file is a safe model and is never a pickle candidate.
    A model file the user named is the only candidate, so it never gives way.
    """
    if named_model_file:
        return (
            candidate_factory(model_file, "skops" if model_file.suffix == ".skops" else "pickle"),
        )
    discovered_primary = discover_model_candidates(
        folder,
        candidate_factory=candidate_factory,
    )
    ordered: tuple[ModelCandidateT, ...] = (
        candidate_factory(secure_model_file, "skops"),
        *(() if model_file.suffix == ".ser" else (candidate_factory(model_file, "pickle"),)),
        *discovered_primary,
    )

    deduped: list[ModelCandidateT] = []
    seen: set[tuple[str, ArtifactFormat]] = set()
    for candidate in ordered:
        key: tuple[str, ArtifactFormat] = (
            str(candidate.path),
            candidate.artifact_format,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return tuple(deduped)


def resolve_model_for_loading_from_settings(
    settings: SettingsT,
    *,
    folder: Path,
    secure_model_file: Path,
    model_file: Path,
    candidate_factory: Callable[[Path, ArtifactFormat], ModelCandidateT],
    load_secure_model_for_settings: Callable[[ModelCandidateT, SettingsT], LoadedModelT],
    load_pickle_model: Callable[[ModelCandidateT], LoadedModelT],
    logger: logging.Logger,
    expected_backend_id: str | None = None,
    expected_profile: str | None = None,
    expected_backend_model_id: str | None = None,
    named_model_file: bool = False,
) -> tuple[ModelCandidateT, LoadedModelT]:
    """Resolves one compatible model artifact using settings-derived paths."""
    candidates = model_load_candidates(
        folder=folder,
        secure_model_file=secure_model_file,
        model_file=model_file,
        candidate_factory=candidate_factory,
        named_model_file=named_model_file,
    )

    def load_secure_model(candidate: ModelCandidateT) -> LoadedModelT:
        return load_secure_model_for_settings(candidate, settings)

    return resolve_model_for_loading(
        candidates=candidates,
        load_secure_model=load_secure_model,
        load_pickle_model=load_pickle_model,
        logger=logger,
        expected_backend_id=expected_backend_id,
        expected_profile=expected_profile,
        expected_backend_model_id=expected_backend_model_id,
    )


def artifact_matches_expected_profile(
    artifact_metadata: object,
    *,
    expected_backend_id: str | None,
    expected_profile: str | None,
    expected_backend_model_id: str | None,
) -> bool:
    """Checks whether artifact metadata matches expected backend/profile values."""
    if (
        expected_backend_id is None
        and expected_profile is None
        and expected_backend_model_id is None
    ):
        return True
    if not isinstance(artifact_metadata, dict):
        return False
    if (
        expected_backend_id is not None
        and artifact_metadata.get("backend_id") != expected_backend_id
    ):
        return False
    if expected_profile is not None and artifact_metadata.get("profile") != expected_profile:
        return False
    if expected_backend_model_id is not None:
        backend_model_id = artifact_metadata.get("backend_model_id")
        if (
            not isinstance(backend_model_id, str)
            or backend_model_id.strip() != expected_backend_model_id
        ):
            return False
    return True


def resolve_model_for_loading(
    *,
    candidates: tuple[ModelCandidateT, ...],
    load_secure_model: Callable[[ModelCandidateT], LoadedModelT],
    load_pickle_model: Callable[[ModelCandidateT], LoadedModelT],
    logger: logging.Logger,
    expected_backend_id: str | None = None,
    expected_profile: str | None = None,
    expected_backend_model_id: str | None = None,
    compatibility_check: Callable[[LoadedModelT], bool] | None = None,
) -> tuple[ModelCandidateT, LoadedModelT]:
    """Finds and loads the first valid model artifact candidate."""
    existing_candidates: list[ModelCandidateT] = [
        candidate for candidate in candidates if candidate.path.exists()
    ]
    if not existing_candidates:
        raise FileNotFoundError("Model not found. Train it first with `ser --train`.")

    last_error: Exception | None = None
    rejected_candidate = False
    unpinned_encoder = False
    refused_legacy = False
    for candidate in existing_candidates:
        try:
            loaded_model: LoadedModelT = (
                load_secure_model(candidate)
                if candidate.artifact_format == "skops"
                else load_pickle_model(candidate)
            )
            if compatibility_check is not None:
                if compatibility_check(loaded_model):
                    return candidate, loaded_model
            elif artifact_matches_expected_profile(
                loaded_model.artifact_metadata,
                expected_backend_id=expected_backend_id,
                expected_profile=expected_profile,
                expected_backend_model_id=expected_backend_model_id,
            ):
                return candidate, loaded_model
            rejected_candidate = True
            metadata = loaded_model.artifact_metadata
            if isinstance(metadata, dict) and metadata.get("backend_id") == "hf_xlsr":
                recorded_id = metadata.get("backend_model_id")
                unpinned_encoder |= isinstance(recorded_id, str) and "@" not in recorded_id
        except LegacyModelOptInRequired:
            refused_legacy = True
        except MemoryError:
            raise
        except Exception as err:
            last_error = err
            logger.debug("Failed to load %s model artifact.", candidate.artifact_format)

    if refused_legacy:
        raise LegacyModelOptInRequired()
    if rejected_candidate:
        expected_constraints: list[str] = []
        if expected_backend_id is not None:
            expected_constraints.append(f"backend_id={expected_backend_id!r}")
        if expected_profile is not None:
            expected_constraints.append(f"profile={expected_profile!r}")
        if expected_backend_model_id is not None:
            expected_constraints.append(f"backend_model_id={expected_backend_model_id!r}")
        constraint_text = ", ".join(expected_constraints)
        raise FileNotFoundError(
            f"No compatible model artifact is available for {constraint_text}. "
            "Train/select a matching artifact and retry."
            + (
                " A medium model here was trained before encoder pinning; retrain it."
                if unpinned_encoder
                else ""
            )
        )

    raise ValueError("Failed to deserialize model from any candidate path.") from last_error


def load_model_with_resolution(
    *,
    settings: SettingsT | None,
    settings_resolver: Callable[[], SettingsT],
    resolve_model: ResolveModelForLoading[ModelCandidateT, LoadedModelT],
    logger: logging.Logger,
    expected_backend_id: str | None = None,
    expected_profile: str | None = None,
    expected_backend_model_id: str | None = None,
) -> LoadedModelT:
    """Loads one model with compatibility filters and stable error semantics."""
    try:
        active_settings = settings if settings is not None else settings_resolver()
        candidate, loaded_model = resolve_model(
            active_settings,
            expected_backend_id=expected_backend_id,
            expected_profile=expected_profile,
            expected_backend_model_id=expected_backend_model_id,
        )
        logger.info("Model loaded (%s).", candidate.path.name)
        return loaded_model
    except (FileNotFoundError, LegacyModelOptInRequired, MemoryError):
        raise
    except Exception as err:
        logger.error("Failed to load model from configured locations.")
        raise ValueError("Failed to load model from configured locations.") from err
