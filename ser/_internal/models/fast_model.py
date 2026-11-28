"""Select the fast runtime from verified model bytes."""

from __future__ import annotations

import logging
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
from ser._internal.models.artifact_envelope import LoadedModel
from ser.config import AppConfig
from ser.runtime.contracts import AnalysisConfig, ModelManifest

_LOGGER = logging.getLogger(__name__)
_UNSCORABLE = (
    "This command scores only safe fast models trained on canonical 16 kHz audio. "
    "Retrain with `ser --train` to replace this one."
)
_CONTRACT_REFUSAL = (
    "This fast pickle records a feature contract. Convert it with matching training provenance "
    "into the models directory: `ser models convert --trust-pickle --provenance FILE OLD.pkl "
    "ser_model.ser`. If SER_MODEL_FILE_NAME is set, or ser_model.ser exists, convert to "
    "NEW.ser instead and set SER_MODEL_FILE_NAME=NEW.ser."
)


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


def _safe_candidates(settings: AppConfig) -> list[tuple[Path, bool]]:
    """The configured file first, then each discovered `ser_model*.ser` by name."""
    path = settings.models.model_file
    configured = [(path, False)] if path.is_file() else []
    discovered = sorted(p for p in settings.models.folder.glob("ser_model*.ser") if p.is_file())
    return configured + [(p, True) for p in discovered if p != path]


def _read_canonical_fast_model(settings: AppConfig) -> tuple[CanonicalFastModel | None, bool]:
    """The first canonical safe model, and whether a safe model was skipped.

    A verified safe model that this command cannot score (non-canonical or unknown
    training audio) is skipped, so it never hides a usable pickle.
    """
    candidates = _safe_candidates(settings)
    for path, discovered in candidates:
        data = read_model_file(path)
        if not SafeModelFormat().claims(data):
            if path.suffix != ".ser":
                return None, False
            raise FastArtifactLoadError("The configured model does not use the safe model format.")
        try:
            manifest, opened = open_model(
                data,
                profile="fast",
                expected_sha256=None,
                allow_legacy_baseline=False,
            )
        except AnalysisModelNotConformingError:
            continue
        if discovered:
            _LOGGER.info(
                "Using a discovered safe fast model; set SER_MODEL_FILE_NAME to choose one."
            )
        return _canonical_model(settings, manifest, opened), False
    return None, bool(candidates)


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


def ensure_legacy_fast_scoring(loaded_model: LoadedModel) -> None:
    metadata = loaded_model.artifact_metadata or {}
    if metadata.get("model_revision") is not None:
        raise FastArtifactLoadError(_CONTRACT_REFUSAL)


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
                raise FastArtifactLoadError(_CONTRACT_REFUSAL) from None
            cause = cause.__cause__
        if skipped_safe:
            raise FastArtifactLoadError(_UNSCORABLE) from None
        raise
    ensure_legacy_fast_scoring(legacy)
    return legacy
