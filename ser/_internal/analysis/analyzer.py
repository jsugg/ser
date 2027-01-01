"""Public utterance analyser: load a model once, analyse many utterances quietly."""

from __future__ import annotations

import logging
import math
import os
import time
import weakref
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Condition
from types import TracebackType
from typing import Self, TypeVar, cast, overload

import numpy as np
from numpy.typing import NDArray

from ser import __version__
from ser._internal.analysis import artifact, backend, cache_policy, worker
from ser._internal.analysis.errors import (
    AnalysisClosedError,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    AnalysisUsageError,
    _BackendExtraRequired,
    _MediumOnnxRefused,
)
from ser._internal.analysis.pipeline import (
    AnalysisJob,
    PipelineOutcome,
    analysis_deadline_s,
    compute_uncertainty,
    run_pipeline,
    top_label,
)
from ser._internal.config.schema import encoder_analysis_file
from ser.config import AppConfig, reload_settings
from ser.profiles import ProfileName
from ser.runtime.contracts import (
    MAX_TIMEOUT_FLOOR_S,
    MAX_TIMEOUT_PER_AUDIO_SECOND,
    MAX_WORKER_START_TIMEOUT_S,
    AnalysisConfig,
    AnalysisTargets,
    LanguageHint,
    ModelManifest,
)
from ser.runtime.schema import (
    UTTERANCE_SCHEMA_VERSION,
    UTTERANCE_SCHEMA_VERSION_V3,
    UnacceptedModelOutput,
    UnacceptedModelOutputV3,
    UtteranceDimensions,
    UtteranceFrame,
    UtteranceFrameV3,
    UtteranceRecord,
    UtteranceRecordV3,
    UtteranceUncertainty,
)

_LOGGER = logging.getLogger(__name__)


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_config(config: AnalysisConfig) -> None:
    if not isinstance(config, AnalysisConfig) or not isinstance(config.targets, AnalysisTargets):
        raise AnalysisUsageError("Invalid analysis configuration.") from None
    for field, value, limit in (
        ("timeout_floor_s", config.timeout_floor_s, MAX_TIMEOUT_FLOOR_S),
        ("timeout_per_audio_second", config.timeout_per_audio_second, MAX_TIMEOUT_PER_AUDIO_SECOND),
    ):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value <= limit:
            raise AnalysisUsageError(f"{field} must be above 0 and at most {limit:g}.") from None
    targets = config.targets
    positive = (
        config.min_duration_s,
        config.max_duration_s,
        config.worker_start_timeout_s,
        targets.p95_real_time_factor,
        targets.cold_start_s,
    )
    if (
        not all(_finite_number(value) and value > 0 for value in positive)
        or config.max_duration_s < config.min_duration_s
        or config.worker_start_timeout_s > MAX_WORKER_START_TIMEOUT_S
        or not _finite_number(config.silence_rms_dbfs)
        or config.silence_rms_dbfs > 0
        or config.isolation not in ("worker", "inline")
        or type(config.max_threads) is not int
        or config.max_threads < 1
        or type(config.worker_nice) is not int
        or not 0 <= config.worker_nice <= 19
        or type(targets.steady_memory_bytes) is not int
        or targets.steady_memory_bytes < 1
        or config.schema_version not in (UTTERANCE_SCHEMA_VERSION, UTTERANCE_SCHEMA_VERSION_V3)
        or not isinstance(config.frame_mode, str)
        or config.frame_mode not in ("window", "phrase")
        or type(config.phrase_pause_hops) is not int
        or config.phrase_pause_hops < 1
        or type(config.phrase_min_active_hops) is not int
        or config.phrase_min_active_hops < 1
        or type(config.phrase_max_hops) is not int
        or config.phrase_max_hops < config.phrase_min_active_hops
    ):
        raise AnalysisUsageError("Invalid analysis configuration.") from None


def _loader(profile: ProfileName) -> backend.BackendLoader:
    loader = backend.backend_loaders().get(profile)
    if loader is None:
        raise AnalysisUsageError("No analysis backend serves the requested profile.") from None
    return loader


def _open_model(
    *,
    profile: ProfileName,
    model_path: str | os.PathLike[str] | None,
    expected_sha256: str | None,
    allow_legacy_baseline: bool,
    settings: AppConfig | None,
    legacy_notice: Callable[[str], None] | None = None,
    safe_only: bool = False,
) -> tuple[ModelManifest, artifact.OpenedArtifact]:
    if model_path is None:
        models = (settings if settings is not None else reload_settings()).models
        model_path = (
            encoder_analysis_file(models, profile)
            if profile in ("medium", "accurate")
            else models.model_file
        )
        if profile == "medium" and allow_legacy_baseline and not model_path.exists():
            model_path = models.model_file
    if safe_only:
        artifact.refuse_legacy_path(model_path, profile)
    return artifact.open_model(
        artifact.read_model_file(model_path),
        profile=profile,
        expected_sha256=expected_sha256,
        allow_legacy_baseline=allow_legacy_baseline,
        legacy_notice=legacy_notice,
        safe_only=safe_only,
    )


class _InlineSession:
    def __init__(
        self,
        request: backend.BackendLoadRequest,
        loader: backend.BackendLoader,
        start_timeout_s: float,
    ) -> None:
        # librosa decides per function, when its module loads, whether to cache results
        # on disk; nested calls go through those module globals, so no uncached form
        # can be chosen per call here.
        if cache_policy.audio_cache_enabled(os.environ):
            raise AnalysisUsageError(
                "In-process analysis cannot run while LIBROSA_CACHE_DIR turns on librosa's"
                " data cache; unset it or use worker isolation."
            )
        # Checked between stages only: a stage already running is not interrupted.
        deadline = time.monotonic() + start_timeout_s
        try:
            compile_cache = cache_policy.compile_cache(os.environ)
        except cache_policy.UnsupportedCompiler as error:
            raise AnalysisModelLoadError(str(error)) from None
        try:
            with cache_policy.installed(compile_cache):
                self._start(
                    replace(request, compile_cache_root=compile_cache.root), loader, deadline
                )
        except cache_policy.UnsupportedCompiler as error:
            raise AnalysisModelLoadError(str(error)) from None
        except (AnalysisModelLoadError, MemoryError):
            raise
        except Exception:
            raise AnalysisModelLoadError("The analysis backend could not start.") from None
        finally:
            for notice in compile_cache.notices():
                _LOGGER.warning(notice)
        self._labels = request.manifest.identity.labels
        self._condition = Condition()
        self._queue: deque[object] = deque()
        self._busy = self._closing = self._closed = False

    def _start(
        self, request: backend.BackendLoadRequest, loader: backend.BackendLoader, deadline: float
    ) -> None:
        try:
            self._backend = loader(request)
        except _BackendExtraRequired as error:
            raise AnalysisModelLoadError(error.public_message) from None
        except _MediumOnnxRefused as error:
            raise AnalysisModelLoadError(str(error)) from None
        except (AnalysisModelNotConformingError, MemoryError):
            raise
        except Exception:
            raise AnalysisModelLoadError("The analysis backend could not start.") from None
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError
            warm_up = getattr(self._backend, "warm_up", None)
            if callable(warm_up):
                warm_up(deadline_monotonic_s=deadline)
            if time.monotonic() >= deadline:
                raise TimeoutError
        except BaseException as error:
            self._backend.close()
            if isinstance(error, MemoryError) or not isinstance(error, Exception):
                raise
            if isinstance(error, TimeoutError):
                raise AnalysisModelLoadError(
                    "The analysis backend did not start within worker_start_timeout_s."
                ) from None
            raise AnalysisModelLoadError("The analysis backend could not start.") from None

    def check_open(self) -> None:
        with self._condition:
            if self._closing:
                raise AnalysisClosedError("The analyzer is closed.") from None

    def run(
        self,
        job: AnalysisJob,
        *,
        entry_monotonic_s: float,
        known_duration_s: float | None,
        config: AnalysisConfig,
    ) -> PipelineOutcome:
        deadline = entry_monotonic_s + analysis_deadline_s(config, known_duration_s)
        ticket = object()
        with self._condition:
            self._queue.append(ticket)
            try:
                while True:
                    self.check_open()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return PipelineOutcome(
                            "timeout", None, known_duration_s, job.sample_rate_hz, 0, 0
                        )
                    if not self._busy and self._queue[0] is ticket:
                        self._busy = True
                        break
                    self._condition.wait(timeout=remaining)
            finally:
                self._queue.remove(ticket)
                self._condition.notify_all()

        def extend(duration_s: float, _sample_rate_hz: int) -> None:
            nonlocal deadline
            if time.monotonic() < deadline:
                deadline = entry_monotonic_s + analysis_deadline_s(config, duration_s)

        try:
            return run_pipeline(
                self._backend,
                job,
                config,
                deadline_monotonic_s=lambda: deadline,
                report_duration=extend,
                labels=self._labels,
            )
        finally:
            with self._condition:
                self._busy = False
                self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            if self._closing:
                self._condition.wait_for(lambda: self._closed)
                return
            self._closing = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: not self._busy)
        try:
            self._backend.close()
        except MemoryError:
            raise
        except Exception:
            _LOGGER.debug("Could not close the inline analysis backend.")
        finally:
            with self._condition:
                self._closed = True
                self._condition.notify_all()


@dataclass(frozen=True)
class _LoadedSession:
    manifest: ModelManifest
    config: AnalysisConfig
    runner: _InlineSession | worker.WorkerSupervisor


def _dimensions_dict(dimensions: Mapping[str, float] | None) -> UtteranceDimensions | None:
    if dimensions is None:
        return None
    return {
        "valence": float(dimensions["valence"]),
        "arousal": float(dimensions["arousal"]),
        "dominance": float(dimensions["dominance"]),
    }


def _record(
    manifest: ModelManifest, outcome: PipelineOutcome, language: LanguageHint | None
) -> UtteranceRecord:
    identity = manifest.identity
    status = outcome.status
    labels: dict[str, float] | None = None
    name: str | None = None
    confidence: float | None = None
    frames: list[UtteranceFrame] | None = None
    unaccepted: UnacceptedModelOutput | None = None
    if status == "ok" and outcome.scores is not None:
        scores = dict(outcome.scores.labels)
        best_label, best_score = top_label(scores)
        if manifest.proven_languages is not None and language not in manifest.proven_languages:
            status = "language_unproven"
        elif manifest.confidence_floor is not None and best_score < manifest.confidence_floor:
            status = "low_confidence"
        if status == "ok":
            labels, name, confidence = scores, best_label, best_score
            frames = [
                {"start_s": frame.start_s, "end_s": frame.end_s, "labels": dict(frame.labels)}
                for frame in outcome.scores.frames
            ]
        else:
            unaccepted = {"scores": scores, "confidence": best_score, "language": language}
    record: UtteranceRecord = {
        "schema_version": UTTERANCE_SCHEMA_VERSION,
        "ser_version": __version__,
        "model_id": identity.model_id,
        "model_sha256": identity.model_sha256,
        "label_set_id": identity.label_set_id,
        "labels": labels,
        "top_label": name,
        "confidence": confidence,
        "frames": frames,
        "dimensions": None,
        "audio": {
            "duration_s": outcome.duration_s,
            "input_sample_rate_hz": outcome.input_sample_rate_hz,
        },
        "status": status,
        "timing_ms": {"features": outcome.features_ms, "predict": outcome.predict_ms},
        "confidence_floor": manifest.confidence_floor,
        "proven_language_set_id": manifest.proven_language_set_id,
    }
    if unaccepted is not None:
        record["unaccepted_model_output"] = unaccepted
    return record


def _record_v3(
    manifest: ModelManifest, outcome: PipelineOutcome, language: LanguageHint | None
) -> UtteranceRecordV3:
    identity = manifest.identity
    status = outcome.status
    labels: dict[str, float] | None = None
    name: str | None = None
    confidence: float | None = None
    frames: list[UtteranceFrameV3] | None = None
    dimensions: UtteranceDimensions | None = None
    uncertainty: UtteranceUncertainty | None = None
    unaccepted: UnacceptedModelOutputV3 | None = None
    if status == "ok" and outcome.scores is not None:
        scores = dict(outcome.scores.labels)
        best_label, best_score = top_label(scores)
        vad_dims = _dimensions_dict(outcome.scores.dimensions)
        if manifest.proven_languages is not None and language not in manifest.proven_languages:
            status = "language_unproven"
        elif manifest.confidence_floor is not None and best_score < manifest.confidence_floor:
            status = "low_confidence"
        if status == "ok":
            labels, name, confidence = scores, best_label, best_score
            dimensions = vad_dims
            uncertainty = compute_uncertainty(scores)
            frames = [
                {
                    "start_s": frame.start_s,
                    "end_s": frame.end_s,
                    "labels": dict(frame.labels),
                    "dimensions": _dimensions_dict(frame.dimensions),
                }
                for frame in outcome.scores.frames
            ]
        else:
            # Decouple continuous VAD from categorical confidence_floor on eligible
            # proven-language speech (language_unproven keeps top-level dimensions None).
            if status == "low_confidence":
                dimensions = vad_dims
            unaccepted = {
                "scores": scores,
                "confidence": best_score,
                "language": language,
                "dimensions": vad_dims,
            }
    record: UtteranceRecordV3 = {
        "schema_version": UTTERANCE_SCHEMA_VERSION_V3,
        "ser_version": __version__,
        "model_id": identity.model_id,
        "model_sha256": identity.model_sha256,
        "label_set_id": identity.label_set_id,
        "labels": labels,
        "top_label": name,
        "confidence": confidence,
        "frames": frames,
        "dimensions": dimensions,
        "uncertainty": uncertainty,
        "audio": {
            "duration_s": outcome.duration_s,
            "input_sample_rate_hz": outcome.input_sample_rate_hz,
        },
        "status": status,
        "timing_ms": {"features": outcome.features_ms, "predict": outcome.predict_ms},
        "confidence_floor": manifest.confidence_floor,
        "proven_language_set_id": manifest.proven_language_set_id,
    }
    if unaccepted is not None:
        record["unaccepted_model_output"] = unaccepted
    return record


def _job(
    audio: str | os.PathLike[str] | NDArray[np.float32],
    rate: int | None,
    language: LanguageHint | None,
    *,
    include_dimensions: bool = False,
) -> AnalysisJob:
    if language is not None and (
        not isinstance(language, str) or language not in ("en", "es", "pt")
    ):
        raise AnalysisUsageError("Unsupported language hint.") from None
    if isinstance(audio, (str, os.PathLike)):
        if rate is not None:
            raise AnalysisUsageError("A path must not specify a sample rate.") from None
        try:
            path = os.fspath(audio)
            if isinstance(path, str):
                return AnalysisJob(
                    os.path.abspath(path) if path else path,
                    None,
                    None,
                    language,
                    include_dimensions=include_dimensions,
                )
        except (TypeError, ValueError, OSError):
            pass
        raise AnalysisUsageError("Invalid audio path.") from None
    if (
        not isinstance(audio, np.ndarray)
        or audio.dtype != np.float32
        or audio.ndim != 1
        or type(rate) is not int
        or rate <= 0
    ):
        raise AnalysisUsageError(
            "Expected mono float32 samples and a positive integer rate."
        ) from None
    return AnalysisJob(None, audio, rate, language, include_dimensions=include_dimensions)


def _prepare(
    profile: ProfileName, config: AnalysisConfig | None, settings: AppConfig | None
) -> tuple[AnalysisConfig, backend.BackendLoader, AppConfig]:
    config = config if config is not None else AnalysisConfig()
    _validate_config(config)
    loader = _loader(profile)
    return config, loader, settings if settings is not None else reload_settings()


_AnalyzerT = TypeVar("_AnalyzerT", bound="UtteranceAnalyzer")


def _onnx_graph_path(settings: AppConfig) -> str:
    """Resolved only for an ONNX head, so a bad override cannot affect other models."""
    models = settings.models
    try:
        override = os.environ.get("SER_MEDIUM_ONNX_PATH", "").strip()
        if models.medium_onnx_path is not None:
            path = models.medium_onnx_path
        elif override:
            path = Path(override).expanduser()
        else:
            path = models.model_cache_dir / "onnx" / "medium-xlsr-int8.onnx"
        return os.path.abspath(path)
    except (OSError, RuntimeError, TypeError, ValueError):
        raise AnalysisModelLoadError("The medium ONNX encoder graph path is invalid.") from None


def _start(
    cls: type[_AnalyzerT],
    manifest: ModelManifest,
    opened: artifact.OpenedArtifact,
    config: AnalysisConfig,
    loader: backend.BackendLoader,
    settings: AppConfig,
) -> _AnalyzerT:
    if opened.metadata.stream_encoder_runtime is not None:
        raise AnalysisModelLoadError(
            f"Streaming model artifact (encoder_runtime.kind="
            f"{opened.metadata.stream_encoder_runtime.kind!r}) requires StreamingAnalyzer."
        ) from None
    onnx_runtime = opened.metadata.encoder_runtime is not None
    request = backend.BackendLoadRequest(
        manifest.artifact_format,
        opened.payload,
        manifest,
        config.max_threads if config.isolation == "worker" else None,
        feature_flags=settings.feature_flags,
        enabled_features=opened.metadata.enabled_features,
        feature_version=opened.metadata.feature_version,
        encoder_spec=opened.metadata.encoder_spec,
        encoder_runtime=opened.metadata.encoder_runtime,
        onnx_path=_onnx_graph_path(settings) if onnx_runtime else None,
        onnx_threads=config.max_threads if onnx_runtime else None,
        temperature=opened.metadata.temperature,
    )
    worker_runner: worker.WorkerSupervisor | None = None
    if config.isolation == "inline":
        runner: _InlineSession | worker.WorkerSupervisor = _InlineSession(
            request, loader, config.worker_start_timeout_s
        )
    else:
        worker_runner = worker.WorkerSupervisor(
            request,
            loader,
            worker.WorkerSettings(
                config.max_threads, config.worker_nice, config.worker_start_timeout_s
            ),
        )
        runner = worker_runner
    analyzer = cls(_LoadedSession(manifest, config, runner))
    if worker_runner is not None:
        analyzer._finalizer = weakref.finalize(analyzer, worker_runner.close_nowait)
    return analyzer


# Logged by each ``load`` itself, so that the record's function is ``load``.
_VERSION_MISMATCH = "Legacy analysis model was saved with a different scikit-learn version."


class UtteranceAnalyzer:
    """Analyses single utterances with one model, loaded once.

    Create instances with ``UtteranceAnalyzer.load``. ``analyze`` is synchronous and
    safe to call from several threads; calls on one instance run one at a time in
    arrival order, and time spent waiting counts towards the caller's deadline.
    """

    def __init__(self, session: _LoadedSession, /) -> None:
        """Not part of the interface; use ``load``."""
        self._session = session
        self._finalizer: weakref.finalize | None = None

    @classmethod
    def load(
        cls,
        *,
        profile: ProfileName,
        model_path: str | os.PathLike[str] | None = None,
        expected_sha256: str | None = None,
        allow_legacy_baseline: bool = False,
        config: AnalysisConfig | None = None,
        settings: AppConfig | None = None,
    ) -> Self:
        """Reads and verifies the model file once and starts the worker.

        In scripts, call worker-mode ``load`` under ``if __name__ == "__main__":``
        so the spawned worker can import the main module safely.

        Raises:
            AnalysisUsageError: Unsupported profile or invalid ``config``.
            AnalysisModelUnavailableError: No model file for ``profile``.
            AnalysisModelNotConformingError: A baseline model without
                ``allow_legacy_baseline`` or a safe model that records no feature subset.
            AnalysisModelLoadError: The file is unreadable, fails verification or
                ``expected_sha256``, or the backend cannot start.
        """
        config, loader, settings = _prepare(profile, config, settings)
        manifest, opened = _open_model(
            profile=profile,
            model_path=model_path,
            expected_sha256=expected_sha256,
            allow_legacy_baseline=allow_legacy_baseline,
            settings=settings,
            safe_only=profile == "accurate",
        )
        analyzer = _start(cls, manifest, opened, config, loader, settings)
        if opened.legacy_version_mismatch:
            _LOGGER.warning(_VERSION_MISMATCH)
        return analyzer

    @staticmethod
    def inspect_model(
        *,
        profile: ProfileName,
        model_path: str | os.PathLike[str] | None = None,
        allow_legacy_baseline: bool = False,
        settings: AppConfig | None = None,
        expected_sha256: str | None = None,
    ) -> ModelManifest:
        """Verifies a model file and returns its manifest without loading the model.

        A caller applies its licence allow-list to the result, then passes
        ``manifest.identity.model_sha256`` as ``expected_sha256`` to ``load``.
        A caller that already knows the digest passes it here too: a file with
        another digest is refused before anything in it is deserialised.
        Raises like ``load``.
        """
        _loader(profile)
        manifest, _ = _open_model(
            profile=profile,
            model_path=model_path,
            expected_sha256=expected_sha256,
            allow_legacy_baseline=allow_legacy_baseline,
            settings=settings,
            safe_only=profile == "accurate",
        )
        return manifest

    @property
    def model_manifest(self) -> ModelManifest:
        """Manifest of the loaded model; its identity is copied into every record."""
        return self._session.manifest

    def _run_analysis(
        self,
        audio: str | os.PathLike[str] | NDArray[np.float32],
        *,
        sample_rate_hz: int | None,
        language: LanguageHint | None,
        include_dimensions: bool,
    ) -> tuple[PipelineOutcome, LanguageHint | None]:
        entry = time.monotonic()
        self._session.runner.check_open()
        job = _job(audio, sample_rate_hz, language, include_dimensions=include_dimensions)
        duration = (
            len(job.samples) / job.sample_rate_hz
            if job.samples is not None and job.sample_rate_hz is not None
            else None
        )
        outcome = self._session.runner.run(
            job,
            entry_monotonic_s=entry,
            known_duration_s=duration,
            config=self._session.config,
        )
        return outcome, job.language

    @overload
    def analyze(
        self,
        audio: str | os.PathLike[str],
        *,
        language: LanguageHint | None = None,
    ) -> UtteranceRecord: ...

    @overload
    def analyze(
        self,
        audio: NDArray[np.float32],
        *,
        sample_rate_hz: int,
        language: LanguageHint | None = None,
    ) -> UtteranceRecord: ...

    def analyze(
        self,
        audio: str | os.PathLike[str] | NDArray[np.float32],
        *,
        sample_rate_hz: int | None = None,
        language: LanguageHint | None = None,
    ) -> UtteranceRecord:
        """Analyses one utterance: an audio file path, or mono float32 samples and rate.

        Argument type, dtype, shape and rate are checked first and raise
        ``AnalysisUsageError``. Bad audio yields a non-``ok`` status; a deadline
        yields ``timeout`` no later than the deadline, and a result fully received
        before it is returned. Raises ``AnalysisClosedError`` if ``close()`` began
        before this call started.

        Emits ``ser.utterance/v2`` by default, or ``ser.utterance/v3`` when
        ``AnalysisConfig(schema_version="ser.utterance/v3")`` is configured (use
        :meth:`analyze_v3` for static ``UtteranceRecordV3`` typing).
        """
        want_v3 = self._session.config.schema_version == UTTERANCE_SCHEMA_VERSION_V3
        outcome, resolved_language = self._run_analysis(
            audio,
            sample_rate_hz=sample_rate_hz,
            language=language,
            include_dimensions=want_v3,
        )
        if want_v3:
            return cast(
                UtteranceRecord,
                cast(object, _record_v3(self.model_manifest, outcome, resolved_language)),
            )
        return _record(self.model_manifest, outcome, resolved_language)

    @overload
    def analyze_v3(
        self,
        audio: str | os.PathLike[str],
        *,
        language: LanguageHint | None = None,
    ) -> UtteranceRecordV3: ...

    @overload
    def analyze_v3(
        self,
        audio: NDArray[np.float32],
        *,
        sample_rate_hz: int,
        language: LanguageHint | None = None,
    ) -> UtteranceRecordV3: ...

    def analyze_v3(
        self,
        audio: str | os.PathLike[str] | NDArray[np.float32],
        *,
        sample_rate_hz: int | None = None,
        language: LanguageHint | None = None,
    ) -> UtteranceRecordV3:
        """Analyses one utterance and always returns a ``ser.utterance/v3`` record."""
        outcome, resolved_language = self._run_analysis(
            audio,
            sample_rate_hz=sample_rate_hz,
            language=language,
            include_dimensions=True,
        )
        return _record_v3(self.model_manifest, outcome, resolved_language)

    def close(self) -> None:
        """Lets the call in flight finish or reach its deadline, then stops the worker.

        Queued calls and later calls raise ``AnalysisClosedError``. Idempotent;
        leaving a ``with`` block calls it.
        """
        self._session.runner.close()
        if self._finalizer is not None:
            self._finalizer.detach()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def load(
    *,
    legacy_notice: Callable[[str], None],
    profile: ProfileName,
    model_path: str | os.PathLike[str] | None,
    expected_sha256: str | None,
    allow_legacy_baseline: bool,
    config: AnalysisConfig | None,
    settings: AppConfig | None,
) -> UtteranceAnalyzer:
    """``UtteranceAnalyzer.load``, except that this load's legacy notice goes to
    ``legacy_notice`` instead of a ``FutureWarning``.

    The callback is an argument of this call only, passed down to the opening of
    this load's model file; every other load, nested, concurrent or later, warns.
    Named ``load`` so that its log records name the same function as the public
    load's; import it as ``load_reporting_legacy_notice``.
    """
    config, loader, settings = _prepare(profile, config, settings)
    manifest, opened = _open_model(
        profile=profile,
        model_path=model_path,
        expected_sha256=expected_sha256,
        allow_legacy_baseline=allow_legacy_baseline,
        settings=settings,
        legacy_notice=legacy_notice,
        safe_only=profile == "accurate",
    )
    analyzer = _start(UtteranceAnalyzer, manifest, opened, config, loader, settings)
    if opened.legacy_version_mismatch:
        _LOGGER.warning(_VERSION_MISMATCH)
    return analyzer


__all__ = ["UtteranceAnalyzer", "load"]
