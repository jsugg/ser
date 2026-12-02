"""Select the fast runtime from verified model bytes."""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ser._internal.analysis.artifact import (
    ModelProfileMismatch,
    OpenedArtifact,
    SafeModelFormat,
    open_model,
    read_model_file,
)
from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.analysis.errors import (
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    AnalysisModelUnavailableError,
)
from ser._internal.analysis.fast import FastBackend, load_fast
from ser._internal.analysis.legacy import LegacyModelOptInRequired
from ser._internal.analysis.pipeline import AnalysisJob, PipelineOutcome, run_pipeline
from ser._internal.config.schema import DEFAULT_FAST_MODEL_FILE_NAME
from ser._internal.models.artifact_cli import destination_taken
from ser._internal.models.artifact_envelope import LoadedModel
from ser._internal.models.artifact_loading import (
    LegacyPickleUnpicklingError,
    ModelFileChangedError,
)
from ser._internal.utils.feature_version import (
    UnsupportedFeatureVersionError,
    feature_version_from_revision,
)
from ser.config import AppConfig
from ser.runtime.contracts import AnalysisConfig, ModelManifest

_LOGGER = logging.getLogger(__name__)
_UNSCORABLE = (
    "This command scores only safe fast models trained on canonical 16 kHz audio. "
    "Retrain with `ser --train` to replace this one."
)
_UNPICKLABLE = "The legacy pickle could not be unpickled."
_NOT_FAST_PICKLE = "The legacy pickle does not hold a fast model artifact."
_NOT_LOADABLE_SKOPS = "The skops model could not be loaded."
_NOT_FAST_MODEL = "The model file does not hold a fast-profile model."
_MISSING = "The model file does not exist."
_UNREADABLE = "The model file could not be read."
_CHANGED = "The model file changed after it was selected."
_CONTRACT = "This fast pickle records a feature contract."
_CONVERT = "`ser models convert --trust-pickle --provenance FILE OLD.pkl {}`"


class FastArtifactLoadError(RuntimeError):
    """The configured fast artifact cannot be used for prediction."""


@dataclass(frozen=True)
class CanonicalFastModel:
    backend: FastBackend
    labels: tuple[str, ...]

    def score(self, file: str) -> PipelineOutcome:
        outcome = run_pipeline(
            self.backend,
            AnalysisJob(file, None, None, None),
            AnalysisConfig(),
            deadline_monotonic_s=lambda: float("inf"),
            report_duration=lambda _duration, _rate: None,
            labels=self.labels,
        )
        if outcome.status == "unreadable":
            raise FileNotFoundError("The audio file could not be read.")
        if outcome.status == "model_error":
            raise RuntimeError("The fast model could not score the audio.")
        return outcome


type FastRuntimeModel = LoadedModel | CanonicalFastModel


def _open_scorable(data: bytes) -> tuple[ModelManifest, OpenedArtifact] | None:
    """The verified model, or None when it verifies but this command cannot score it."""
    try:
        return open_model(data, profile="fast", expected_sha256=None, allow_legacy_baseline=False)
    except (AnalysisModelNotConformingError, ModelProfileMismatch):
        return None


def _choice_refusal(failed: list[str], scorable: list[str]) -> str:
    choose = "Set SER_MODEL_FILE_NAME to the file name of the one to use"
    if not failed:
        return f"Several safe fast models could be used: {', '.join(scorable)}. {choose}."
    refusal = f"These safe fast models cannot be verified: {', '.join(failed)}."
    if scorable:
        return f"{refusal} {choose}: {', '.join(scorable)}."
    return f"{refusal} Replace or remove them, or retrain with `ser --train`."


def _named_model(settings: AppConfig, defaults: tuple[str, ...] = ()) -> Path | None:
    """The model file the user named, as opposed to the built-in default name.

    The settings keep only the resolved file name, so a name equal to the default,
    or to one of a profile's `defaults`, counts as named only when
    `SER_MODEL_FILE_NAME` set it. An empty or blank value is not a name.
    """
    models = settings.models
    if models.model_file_name.strip() in ("", DEFAULT_FAST_MODEL_FILE_NAME, *defaults) and not (
        os.environ.get("SER_MODEL_FILE_NAME", "").strip()
    ):
        return None
    return models.model_file


@dataclass(frozen=True)
class FastModelChoice:
    """The model chosen once, before anything is loaded.

    `file` is the exact file to load and `sha256` the digest of the bytes that were
    chosen; `safe` says whether it is a safe model. Without `file` the legacy loader
    resolves an unnamed model. `passed_over` says why `ser_model.ser` was not used.
    """

    named: bool
    file: Path | None = None
    sha256: str | None = None
    safe: bool = False
    skipped_safe: bool = False
    passed_over: str | None = None


def _refusal(file: Path | None, reason: object) -> FastArtifactLoadError:
    return FastArtifactLoadError(f"{file.name}: {reason}" if file is not None else str(reason))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _notice(used: str, passed_over: str | None) -> str:
    reason = f" {DEFAULT_FAST_MODEL_FILE_NAME} was not used: {passed_over}" if passed_over else ""
    return f"{used}; set SER_MODEL_FILE_NAME to choose another.{reason}"


def choose_fast_model(settings: AppConfig) -> FastModelChoice:
    """The model to score, chosen once; the notice for a discovered model is logged here.

    A named model is used or refused with its file name. Without a name the default
    comes first by its exact name, then a single scorable other `ser_model*.ser`;
    otherwise the legacy loader resolves the model.
    """
    named = _named_model(settings)
    if named is None:
        return _discover(settings)
    try:
        return _choose_named(named)
    except (FastArtifactLoadError, AnalysisModelLoadError, AnalysisModelUnavailableError) as err:
        raise _refusal(named, err) from None


def _choose_named(path: Path) -> FastModelChoice:
    try:
        data = read_model_file(path)
    except AnalysisModelUnavailableError:
        raise FastArtifactLoadError(_MISSING) from None
    if not SafeModelFormat().claims(data):
        if path.suffix != ".ser":
            return FastModelChoice(named=True, file=path, sha256=_digest(data))
        raise FastArtifactLoadError("The configured model does not use the safe model format.")
    if _open_scorable(data) is None:
        raise FastArtifactLoadError(_UNSCORABLE)
    return FastModelChoice(named=True, file=path, sha256=_digest(data), safe=True)


def _discover(settings: AppConfig) -> FastModelChoice:
    """The model to score when none is named.

    The default file comes first by its exact name and is refused, with its name,
    when it fails verification. A verified safe model this command cannot score
    (non-canonical or unknown training audio) gives way. Among other
    `ser_model*.ser` files a single scorable one is used; several, or any that
    fails verification, are refused with their file names, never chosen by name
    order or age.
    """
    folder = settings.models.folder
    default = folder / DEFAULT_FAST_MODEL_FILE_NAME
    passed_over: str | None = None
    if default.is_file():
        try:
            data = read_model_file(default)
            if not SafeModelFormat().claims(data):
                raise FastArtifactLoadError(
                    "The configured model does not use the safe model format."
                )
            opened = _open_scorable(data)
        except (
            FastArtifactLoadError,
            AnalysisModelLoadError,
            AnalysisModelUnavailableError,
        ) as err:
            raise _refusal(default, err) from None
        if opened is not None:
            return FastModelChoice(named=False, file=default, sha256=_digest(data), safe=True)
        passed_over = _UNSCORABLE

    others = sorted(p for p in folder.glob("ser_model*.ser") if p.is_file() and p != default)
    failed: list[str] = []
    scorable: list[tuple[Path, str]] = []
    for path in others:
        try:
            data = read_model_file(path)
            if not SafeModelFormat().claims(data):
                failed.append(f"{path.name} (It does not use the safe model format.)")
                continue
            opened = _open_scorable(data)
        except (AnalysisModelLoadError, AnalysisModelUnavailableError) as err:
            failed.append(f"{path.name} ({err})")
            continue
        if opened is not None:
            scorable.append((path, _digest(data)))
    if failed or len(scorable) > 1:
        raise FastArtifactLoadError(_choice_refusal(failed, [path.name for path, _ in scorable]))
    if scorable:
        path, digest = scorable[0]
        _LOGGER.warning(_notice(f"Using the discovered safe fast model {path.name}", passed_over))
        return FastModelChoice(named=False, file=path, sha256=digest, safe=True)
    return FastModelChoice(
        named=False, skipped_safe=default.is_file() or bool(others), passed_over=passed_over
    )


def _canonical_model(
    settings: AppConfig, manifest: ModelManifest, opened: OpenedArtifact
) -> CanonicalFastModel:
    backend = load_fast(
        BackendLoadRequest(
            manifest.artifact_format,
            opened.payload,
            manifest,
            None,
            feature_flags=settings.feature_flags,
            enabled_features=opened.metadata.enabled_features,
            feature_version=opened.metadata.feature_version,
            temperature=opened.metadata.temperature,
        )
    )
    return CanonicalFastModel(backend, manifest.identity.labels)


def _free_name(folder: Path) -> str:
    name, index = "converted.ser", 1
    while destination_taken(folder / name):
        index += 1
        name = f"converted-{index}.ser"
    return name


def _contract_refusal(settings: AppConfig) -> str:
    """Conversion advice that works in the models directory as it is now."""
    folder = settings.models.folder
    if not (folder.is_dir() and os.access(folder, os.W_OK | os.X_OK)):
        return (
            f"{_CONTRACT} The models directory cannot be written: convert it with matching "
            "training provenance into a writable directory you choose, "
            f"{_CONVERT.format('DIR/converted.ser')}, then set SER_MODEL_FILE_NAME to the full "
            "path of DIR/converted.ser."
        )
    advice = f"{_CONTRACT} Convert it with matching training provenance into the models directory: "
    default = folder / DEFAULT_FAST_MODEL_FILE_NAME
    if settings.models.model_file == default and not destination_taken(default):
        return f"{advice}{_CONVERT.format(DEFAULT_FAST_MODEL_FILE_NAME)}."
    name = _free_name(folder)
    return f"{advice}{_CONVERT.format(name)}, then set SER_MODEL_FILE_NAME={name}."


def ensure_legacy_fast_scoring(loaded_model: LoadedModel, settings: AppConfig) -> None:
    metadata = loaded_model.artifact_metadata or {}
    revision = metadata.get("model_revision")
    if revision is not None:
        try:
            feature_version_from_revision(revision)
        except UnsupportedFeatureVersionError as err:
            raise FastArtifactLoadError(str(err)) from None
        raise FastArtifactLoadError(_contract_refusal(settings))


def load_fast_model_for_prediction(
    settings: AppConfig,
    *,
    load_legacy: Callable[[bool, str | None], LoadedModel],
    choice: FastModelChoice | None = None,
    announce: Callable[[str], object] | None = None,
) -> FastRuntimeModel:
    """The model to score, loaded exactly as chosen.

    Without `choice` the model is chosen here. A chosen file that is gone or whose
    bytes changed is refused with its name. `load_legacy` receives whether the model
    file was named, so that the legacy loader tries only that file, and the digest its
    bytes must have before they are unpickled. `announce`
    receives the notice for a legacy model used in place of `ser_model.ser`.
    """
    if choice is None:
        choice = choose_fast_model(settings)
    try:
        return _load_chosen(settings, choice, load_legacy, announce or _LOGGER.warning)
    except (AnalysisModelLoadError, AnalysisModelUnavailableError) as err:
        raise _refusal(choice.file, err) from None
    except FastArtifactLoadError as err:
        if choice.file is None:
            raise
        raise _refusal(choice.file, err) from None


def _legacy_failure(err: BaseException, file: Path) -> str:
    causes: list[BaseException] = []
    cause: BaseException | None = err
    while cause is not None:
        causes.append(cause)
        cause = cause.__cause__
    if any(isinstance(cause, ModelFileChangedError) for cause in causes):
        return _CHANGED
    if any(isinstance(cause, FileNotFoundError) for cause in causes):
        return _MISSING
    if any(isinstance(cause, OSError) for cause in causes):
        return _UNREADABLE
    if file.suffix == ".skops":
        return _NOT_LOADABLE_SKOPS
    if any(isinstance(cause, LegacyPickleUnpicklingError) for cause in causes):
        return _UNPICKLABLE
    return _NOT_FAST_PICKLE


def _read_chosen(file: Path, sha256: str | None) -> bytes:
    try:
        data = read_model_file(file)
    except AnalysisModelUnavailableError:
        raise FastArtifactLoadError(_MISSING) from None
    if _digest(data) != sha256:
        raise FastArtifactLoadError(_CHANGED)
    return data


def _load_chosen(
    settings: AppConfig,
    choice: FastModelChoice,
    load_legacy: Callable[[bool, str | None], LoadedModel],
    announce: Callable[[str], object],
) -> FastRuntimeModel:
    if choice.file is not None and choice.safe:
        opened = _open_scorable(_read_chosen(choice.file, choice.sha256))
        if opened is None:
            raise FastArtifactLoadError(_UNSCORABLE)
        return _canonical_model(settings, *opened)

    try:
        legacy = load_legacy(choice.named, choice.sha256 if choice.file is not None else None)
    except LegacyModelOptInRequired as err:
        raise FastArtifactLoadError(str(err)) from None
    except FileNotFoundError:
        if choice.file is not None:
            if not choice.file.exists():
                raise FastArtifactLoadError(_MISSING) from None
            raise FastArtifactLoadError(_NOT_FAST_MODEL) from None
        if choice.skipped_safe:
            raise FastArtifactLoadError(_UNSCORABLE) from None
        raise
    except ValueError as err:
        cause: BaseException | None = err
        while cause is not None:
            if isinstance(cause, ValueError) and cause.args == (
                "Model artifact metadata contains invalid 'model_revision' value.",
            ):
                raise FastArtifactLoadError(_contract_refusal(settings)) from None
            cause = cause.__cause__
        if choice.file is not None:
            raise FastArtifactLoadError(_legacy_failure(err, choice.file)) from None
        if choice.skipped_safe:
            raise FastArtifactLoadError(_UNSCORABLE) from None
        raise
    ensure_legacy_fast_scoring(legacy, settings)
    if choice.passed_over and not choice.named and legacy.source_name:
        announce(
            _notice(f"Using the discovered legacy model {legacy.source_name}", choice.passed_over)
        )
    return legacy
