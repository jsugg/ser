"""Select the fast runtime from verified model bytes."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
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
from ser._internal.models.artifact_envelope import LoadedModel
from ser.config import AppConfig
from ser.runtime.contracts import AnalysisConfig, ModelManifest

_LOGGER = logging.getLogger(__name__)
_UNSCORABLE = (
    "This command scores only safe fast models trained on canonical 16 kHz audio. "
    "Retrain with `ser --train` to replace this one."
)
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


def _read_canonical_fast_model(settings: AppConfig) -> tuple[CanonicalFastModel | None, bool]:
    """The model to score, and whether a safe model was skipped as unscorable.

    The explicitly configured file comes first, then the default file by its exact
    name. A verified safe model this command cannot score (non-canonical or unknown
    training audio) gives way to the next. Among other `ser_model*.ser` files a
    single scorable one is used; several, or any that fails verification, are
    refused with their file names, never chosen by name order or age.
    """
    folder = settings.models.folder
    preferred = tuple(
        dict.fromkeys((settings.models.model_file, folder / DEFAULT_FAST_MODEL_FILE_NAME))
    )
    present = [path for path in preferred if path.is_file()]
    for path in present:
        data = read_model_file(path)
        if not SafeModelFormat().claims(data):
            if path.suffix != ".ser":
                return None, False
            raise FastArtifactLoadError("The configured model does not use the safe model format.")
        opened = _open_scorable(data)
        if opened is not None:
            return _canonical_model(settings, *opened), False

    others = sorted(p for p in folder.glob("ser_model*.ser") if p.is_file() and p not in preferred)
    failed: list[str] = []
    scorable: list[tuple[Path, tuple[ModelManifest, OpenedArtifact]]] = []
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
            scorable.append((path, opened))
    if failed or len(scorable) > 1:
        raise FastArtifactLoadError(_choice_refusal(failed, [path.name for path, _ in scorable]))
    if scorable:
        path, opened = scorable[0]
        _LOGGER.info(
            "Using the discovered safe fast model %s; set SER_MODEL_FILE_NAME to choose another.",
            path.name,
        )
        return _canonical_model(settings, *opened), False
    return None, bool(present or others)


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
    while (folder / name).exists():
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
    if settings.models.model_file == default and not default.exists():
        return f"{advice}{_CONVERT.format(DEFAULT_FAST_MODEL_FILE_NAME)}."
    name = _free_name(folder)
    return f"{advice}{_CONVERT.format(name)}, then set SER_MODEL_FILE_NAME={name}."


def ensure_legacy_fast_scoring(loaded_model: LoadedModel, settings: AppConfig) -> None:
    metadata = loaded_model.artifact_metadata or {}
    if metadata.get("model_revision") is not None:
        raise FastArtifactLoadError(_contract_refusal(settings))


def load_fast_model_for_prediction(
    settings: AppConfig, *, load_legacy: Callable[[], LoadedModel]
) -> FastRuntimeModel:
    try:
        canonical, skipped_safe = _read_canonical_fast_model(settings)
    except (AnalysisModelLoadError, AnalysisModelUnavailableError) as err:
        raise FastArtifactLoadError(str(err)) from None
    if canonical is not None:
        return canonical

    try:
        legacy = load_legacy()
    except LegacyModelOptInRequired as err:
        raise FastArtifactLoadError(str(err)) from None
    except FileNotFoundError:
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
        if skipped_safe:
            raise FastArtifactLoadError(_UNSCORABLE) from None
        raise
    ensure_legacy_fast_scoring(legacy, settings)
    return legacy
