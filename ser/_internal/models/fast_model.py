"""Select the fast runtime from verified model bytes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ser._internal.analysis.artifact import SafeModelFormat, open_model, read_model_file
from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.analysis.errors import AnalysisModelLoadError, AnalysisModelUnavailableError
from ser._internal.analysis.fast import FastBackend, load_fast
from ser._internal.analysis.legacy import LegacyModelOptInRequired
from ser._internal.analysis.pipeline import AnalysisJob, PipelineOutcome, run_pipeline
from ser._internal.models.artifact_envelope import LoadedModel
from ser.config import AppConfig
from ser.runtime.contracts import AnalysisConfig

_CONTRACT_REFUSAL = (
    "This fast pickle records a feature contract. Convert it with matching training provenance "
    "using `ser models convert --trust-pickle --provenance FILE OLD.pkl NEW.ser`."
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


def _read_canonical_fast_model(settings: AppConfig) -> CanonicalFastModel | None:
    path = settings.models.model_file
    try:
        data = read_model_file(path)
    except AnalysisModelUnavailableError:
        paths = sorted(settings.models.folder.glob("ser_model*.ser"))
        if not paths:
            return None
        data = read_model_file(paths[0])
    else:
        if path.suffix != ".ser" and not SafeModelFormat().claims(data):
            return None
    if not SafeModelFormat().claims(data):
        raise FastArtifactLoadError("The configured model does not use the safe model format.")

    manifest, opened = open_model(
        data,
        profile="fast",
        expected_sha256=None,
        allow_legacy_baseline=False,
    )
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
        canonical = _read_canonical_fast_model(settings)
    except (AnalysisModelLoadError, AnalysisModelUnavailableError) as err:
        raise FastArtifactLoadError(str(err)) from None
    if canonical is not None:
        return canonical

    try:
        legacy = load_legacy()
    except LegacyModelOptInRequired as err:
        raise FastArtifactLoadError(str(err)) from None
    except ValueError as err:
        cause: BaseException | None = err
        while cause is not None:
            if isinstance(cause, ValueError) and cause.args == (
                "Model artifact metadata contains invalid 'model_revision' value.",
            ):
                raise FastArtifactLoadError(_CONTRACT_REFUSAL) from None
            cause = cause.__cause__
        raise
    ensure_legacy_fast_scoring(legacy)
    return legacy
