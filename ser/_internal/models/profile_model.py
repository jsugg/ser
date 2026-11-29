"""Choose the model file of a pickle profile once and load exactly that file."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from ser._internal.analysis.artifact import SafeModelFormat, read_model_file
from ser._internal.analysis.errors import AnalysisModelLoadError, AnalysisModelUnavailableError
from ser._internal.config.schema import ArtifactProfileName, profile_artifact_file_names
from ser._internal.models.artifact_loading import LegacyPickleUnpicklingError
from ser._internal.models.fast_model import (
    _MISSING,
    _NOT_LOADABLE_SKOPS,
    FastArtifactLoadError,
    FastModelChoice,
    _digest,
    _named_model,
    _read_chosen,
    _refusal,
)
from ser.config import AppConfig

_LOGGER = logging.getLogger(__name__)

type LoadProfileModel[ModelT] = Callable[[AppConfig, bool], ModelT]
"""Loads the configured model for a profile; the flag says to load only the named file."""

type ReportChoice = Callable[[str, str, str | None], object]
"""Receives the chosen file's name, its digest and the notice for a discovered file."""


def _default_name(settings: AppConfig, profile: ArtifactProfileName) -> str:
    models = settings.models
    return profile_artifact_file_names(
        profile=profile,
        medium_model_id=models.medium_model_id,
        accurate_model_id=models.accurate_model_id,
        accurate_research_model_id=models.accurate_research_model_id,
    )[0]


def choose_profile_model[ModelT](
    settings: AppConfig, profile: ArtifactProfileName, load: LoadProfileModel[ModelT]
) -> tuple[FastModelChoice, ModelT]:
    """The model to use, chosen once, and the model loaded from it.

    A named model is loaded alone or refused with its file name. Without a name the
    profile's files are discovered as before; a file other than the profile's default
    is named in a warning.
    """
    named = _named_model(settings, (_default_name(settings, profile),))
    if named is not None:
        data = _read_named(named)
        choice = FastModelChoice(named=True, file=named, sha256=_digest(data))
        return choice, _load_exactly(settings, profile, named, data, load)
    return _discover(settings, profile, load, lambda _name, _digest, notice: _warn(notice))


def choose_isolated_profile_model(
    settings: AppConfig, profile: ArtifactProfileName
) -> FastModelChoice:
    """The choice an isolated worker is given; it reads and hashes but never unpickles.

    A named model is the choice. Without a name the worker discovers the model once
    and reports it before it scores.
    """
    named = _named_model(settings, (_default_name(settings, profile),))
    if named is None:
        return FastModelChoice(named=False)
    data = _read_named(named)
    _refuse_safe_format(named, data, profile)
    return FastModelChoice(named=True, file=named, sha256=_digest(data))


def _warn(notice: str | None) -> None:
    if notice is not None:
        _LOGGER.warning("%s", notice)


def _discover[ModelT](
    settings: AppConfig,
    profile: ArtifactProfileName,
    load: LoadProfileModel[ModelT],
    report: ReportChoice,
) -> tuple[FastModelChoice, ModelT]:
    loaded = load(settings, False)
    source_name = getattr(loaded, "source_name", None)
    if not isinstance(source_name, str):
        return FastModelChoice(named=False), loaded
    file = settings.models.folder / source_name
    digest = _digest(read_model_file(file))
    notice = (
        None
        if source_name in (_default_name(settings, profile), settings.models.secure_model_file_name)
        else (
            f"Using the discovered {profile} model {source_name}; "
            "set SER_MODEL_FILE_NAME to choose another."
        )
    )
    report(source_name, digest, notice)
    return FastModelChoice(named=False, file=file, sha256=digest), loaded


def load_named_profile_model[ModelT](
    settings: AppConfig, profile: ArtifactProfileName, load: LoadProfileModel[ModelT]
) -> ModelT:
    """Loads the configured model file alone, as a named model, or refuses it with its name."""
    file = settings.models.model_file
    return _load_exactly(settings, profile, file, _read_named(file), load)


def _read_named(file: Path) -> bytes:
    try:
        return read_model_file(file)
    except AnalysisModelUnavailableError:
        raise _refusal(file, _MISSING) from None
    except AnalysisModelLoadError as err:
        raise _refusal(file, err) from None


def load_chosen_profile_model[ModelT](
    settings: AppConfig,
    profile: ArtifactProfileName,
    choice: FastModelChoice | None,
    load: LoadProfileModel[ModelT],
    report: ReportChoice,
) -> ModelT:
    """What an isolated worker loads: exactly the named file, or the one it discovers.

    A named file is refused if it is gone or its bytes changed since it was chosen.
    Without a name the model is discovered here, once, and `report` receives it.
    """
    if choice is not None and not choice.named:
        return _discover(settings, profile, load, report)[1]
    if choice is None or choice.file is None or choice.sha256 is None:
        raise FastArtifactLoadError("No model file was chosen for this worker.")
    try:
        data = _read_chosen(choice.file, choice.sha256)
    except FastArtifactLoadError as err:
        raise _refusal(choice.file, err) from None
    return _load_exactly(settings, profile, choice.file, data, load)


def _load_exactly[ModelT](
    settings: AppConfig,
    profile: ArtifactProfileName,
    file: Path,
    data: bytes,
    load: LoadProfileModel[ModelT],
) -> ModelT:
    _refuse_safe_format(file, data, profile)
    exact = replace(settings, models=replace(settings.models, model_file_name=str(file)))
    try:
        return load(exact, True)
    except FileNotFoundError as err:
        raise _refusal(file, _MISSING if not file.exists() else err) from None
    except ValueError as err:
        raise _refusal(file, _load_failure(err, file, profile)) from None


def _refuse_safe_format(file: Path, data: bytes, profile: str) -> None:
    if file.suffix == ".ser" or SafeModelFormat().claims(data):
        raise _refusal(
            file,
            f"The {profile} profile has no safe model format yet; name a pickle trained for it.",
        )


def _load_failure(err: BaseException, file: Path, profile: str) -> str:
    if file.suffix == ".skops":
        return _NOT_LOADABLE_SKOPS
    cause: BaseException | None = err
    while cause is not None:
        if isinstance(cause, LegacyPickleUnpicklingError):
            return "The pickle could not be unpickled."
        cause = cause.__cause__
    return f"The pickle does not hold a model artifact for the {profile} profile."
