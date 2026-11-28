"""Select the fast runtime from verified model bytes."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from ser._internal.analysis.artifact import (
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
from ser._internal.models.artifact_loading import LegacyPickleUnpicklingError
from ser.config import AppConfig
from ser.runtime.contracts import AnalysisConfig, ModelManifest

_LOGGER = logging.getLogger(__name__)
_UNSCORABLE = (
    "This command scores only safe fast models trained on canonical 16 kHz audio. "
    "Retrain with `ser --train` to replace this one."
)
_UNPICKLABLE = "The legacy pickle could not be unpickled."
_NOT_FAST_PICKLE = "The legacy pickle does not hold a fast model artifact."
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
    except AnalysisModelNotConformingError:
        return None


def _choice_refusal(failed: list[str], scorable: list[str]) -> str:
    choose = "Set SER_MODEL_FILE_NAME to the file name of the one to use"
    if not failed:
        return f"Several safe fast models could be used: {', '.join(scorable)}. {choose}."
    refusal = f"These safe fast models cannot be verified: {', '.join(failed)}."
    if scorable:
        return f"{refusal} {choose}: {', '.join(scorable)}."
    return f"{refusal} Replace or remove them, or retrain with `ser --train`."


def _named_model(settings: AppConfig) -> Path | None:
    """The model file the user named, as opposed to the built-in default name.

    The settings keep only the resolved file name, so a name equal to the default
    counts as named only when `SER_MODEL_FILE_NAME` set it.
    """
    models = settings.models
    if models.model_file_name != DEFAULT_FAST_MODEL_FILE_NAME or os.environ.get(
        "SER_MODEL_FILE_NAME"
    ):
        return models.model_file
    return None


def _read_named_model(settings: AppConfig, path: Path) -> CanonicalFastModel | None:
    """The named model, or None for a legacy file; every other outcome is a refusal."""
    try:
        data = read_model_file(path)
    except AnalysisModelUnavailableError:
        raise FastArtifactLoadError("The model file does not exist.") from None
    if not SafeModelFormat().claims(data):
        if path.suffix != ".ser":
            return None
        raise FastArtifactLoadError("The configured model does not use the safe model format.")
    opened = _open_scorable(data)
    if opened is None:
        raise FastArtifactLoadError(_UNSCORABLE)
    return _canonical_model(settings, *opened)


def _discover(
    settings: AppConfig,
) -> tuple[tuple[Path, ModelManifest, OpenedArtifact] | None, bool, str | None]:
    """The model to score when none is named, whether a safe model was skipped, and
    why the default was passed over for it.

    The default file comes first by its exact name and is refused, with its name,
    when it fails verification. A verified safe model this command cannot score
    (non-canonical or unknown training audio) gives way. Among
    other `ser_model*.ser` files a single scorable one is used; several, or any
    that fails verification, are refused with their file names, never chosen by
    name order or age.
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
            raise FastArtifactLoadError(f"{default.name}: {err}") from None
        if opened is not None:
            return (default, *opened), False, None
        passed_over = _UNSCORABLE

    others = sorted(p for p in folder.glob("ser_model*.ser") if p.is_file() and p != default)
    failed: list[str] = []
    scorable: list[tuple[Path, ModelManifest, OpenedArtifact]] = []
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
            scorable.append((path, *opened))
    if failed or len(scorable) > 1:
        raise FastArtifactLoadError(_choice_refusal(failed, [path.name for path, *_ in scorable]))
    if scorable:
        return scorable[0], False, passed_over
    return None, default.is_file() or bool(others), None


def _announce(path: Path, passed_over: str | None) -> None:
    reason = f" {DEFAULT_FAST_MODEL_FILE_NAME} was not used: {passed_over}" if passed_over else ""
    _LOGGER.warning(
        "Using the discovered safe fast model %s; set SER_MODEL_FILE_NAME to choose another.%s",
        path.name,
        reason,
    )


def pin_discovered_fast_model(settings: AppConfig) -> AppConfig:
    """Settings naming the model discovery picks, announced here.

    An isolated worker then loads exactly that file, and the notice reaches the
    caller's log instead of being lost in the worker. Refusals are left to the
    worker, which reports them as it would inline.
    """
    if _named_model(settings) is not None:
        return settings
    try:
        found, _, passed_over = _discover(settings)
    except (FastArtifactLoadError, AnalysisModelLoadError, AnalysisModelUnavailableError):
        return settings
    if found is None or found[0].name == DEFAULT_FAST_MODEL_FILE_NAME:
        return settings
    _announce(found[0], passed_over)
    return replace(settings, models=replace(settings.models, model_file_name=found[0].name))


def _read_canonical_fast_model(settings: AppConfig) -> tuple[CanonicalFastModel | None, bool]:
    """The model to score, and whether a safe model was skipped as unscorable."""
    named = _named_model(settings)
    if named is not None:
        return _read_named_model(settings, named), False
    found, skipped_safe, passed_over = _discover(settings)
    if found is None:
        return None, skipped_safe
    path, manifest, opened = found
    if path.name != DEFAULT_FAST_MODEL_FILE_NAME:
        _announce(path, passed_over)
    return _canonical_model(settings, manifest, opened), False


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
    if metadata.get("model_revision") is not None:
        raise FastArtifactLoadError(_contract_refusal(settings))


def load_fast_model_for_prediction(
    settings: AppConfig, *, load_legacy: Callable[[bool], LoadedModel]
) -> FastRuntimeModel:
    """The model to score; a named model is used or refused with its file name.

    `load_legacy` receives whether the model file was named, so that the legacy
    loader tries only that file.
    """
    named = _named_model(settings)
    try:
        return _load_fast_model(settings, load_legacy, named)
    except FastArtifactLoadError as err:
        if named is None:
            raise
        raise FastArtifactLoadError(f"{named.name}: {err}") from None


def _legacy_failure(err: BaseException) -> str:
    cause: BaseException | None = err
    while cause is not None:
        if isinstance(cause, LegacyPickleUnpicklingError):
            return _UNPICKLABLE
        cause = cause.__cause__
    return _NOT_FAST_PICKLE


def _load_fast_model(
    settings: AppConfig, load_legacy: Callable[[bool], LoadedModel], named: Path | None
) -> FastRuntimeModel:
    try:
        canonical, skipped_safe = _read_canonical_fast_model(settings)
    except (AnalysisModelLoadError, AnalysisModelUnavailableError) as err:
        raise FastArtifactLoadError(str(err)) from None
    if canonical is not None:
        return canonical

    try:
        legacy = load_legacy(named is not None)
    except LegacyModelOptInRequired as err:
        raise FastArtifactLoadError(str(err)) from None
    except FileNotFoundError:
        if named is not None:
            if not named.exists():
                raise FastArtifactLoadError("The model file does not exist.") from None
            raise FastArtifactLoadError(_NOT_FAST_PICKLE) from None
        if skipped_safe:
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
        if named is not None:
            raise FastArtifactLoadError(_legacy_failure(err)) from None
        if skipped_safe:
            raise FastArtifactLoadError(_UNSCORABLE) from None
        raise
    ensure_legacy_fast_scoring(legacy, settings)
    return legacy
