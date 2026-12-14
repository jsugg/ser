"""Exception family raised by utterance analysis.

Bad audio never raises: it becomes a record status. These exceptions cover caller
mistakes and models that cannot be loaded. Messages never contain caller-supplied
paths or audio content, and are raised ``from None`` so that no chained exception
carries them either. ``KeyboardInterrupt`` and ``MemoryError`` propagate unchanged in
inline isolation; inside the worker process they end the call as ``model_error``.
"""

from __future__ import annotations

from typing import Literal


class AnalysisError(Exception):
    """Base class of every exception raised by utterance analysis."""


class AnalysisUsageError(AnalysisError, ValueError):
    """The caller broke the call contract (argument types, values, or lifecycle)."""


class AnalysisClosedError(AnalysisUsageError):
    """``analyze`` was called after ``close()`` began, or was still queued when it began."""


class StreamCapacityError(AnalysisError):
    """Opening a stream would exceed ``StreamConfig.max_concurrent_streams``."""


class StreamClosedError(AnalysisUsageError):
    """A stream operation was called after ``close()``, ``cancel()``, or unreset ``finalize()``."""


class AnalysisModelUnavailableError(AnalysisError):
    """No model file exists for the requested profile; nothing is downloaded."""


class AnalysisModelLoadError(AnalysisError):
    """A model file exists but cannot be loaded, fails verification, or is incompatible.

    Verification failures include a payload whose SHA-256 differs from its provenance
    record, a safe artifact without provenance, and an ``expected_sha256`` mismatch.
    """


def backend_extra_message(profile: Literal["medium", "accurate"]) -> str:
    """The public refusal when a profile's optional dependencies are absent."""
    return f"Install `ser[{profile}]` to use {profile} analysis."


class _BackendExtraRequired(AnalysisModelLoadError):
    """An encoder backend's optional dependencies are absent."""

    def __init__(self, profile: Literal["medium", "accurate"], missing: list[str]) -> None:
        self.public_message = backend_extra_message(profile)
        super().__init__(
            f"{profile.capitalize()} analysis requires {', '.join(missing)}. "
            f"{self.public_message}"
        )


class _MediumOnnxRefused(AnalysisModelLoadError):
    """The ONNX medium encoder is unavailable; the message names the fix."""


class AnalysisFeatureVersionError(AnalysisModelLoadError):
    """The model declares a feature version this reader cannot compute."""


class AnalysisModelNotConformingError(AnalysisModelLoadError):
    """A model requires baseline opt-in or records no feature subset.

    Legacy pickles and models with noncanonical or unknown training audio require
    ``allow_legacy_baseline``. A safe model without a feature subset is always refused.
    """


__all__ = [
    "AnalysisClosedError",
    "AnalysisError",
    "AnalysisModelLoadError",
    "AnalysisModelNotConformingError",
    "AnalysisModelUnavailableError",
    "AnalysisUsageError",
    "StreamCapacityError",
    "StreamClosedError",
]
