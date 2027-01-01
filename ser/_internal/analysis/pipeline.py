"""One analysis call, run in the worker or inline: decode to validated scores."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ser._internal.analysis import audio_input
from ser._internal.analysis.backend import (
    VAD_DIMENSION_KEYS,
    AnalysisBackend,
    BackendFrame,
    BackendScores,
    OptionalDimensionsBackend,
)
from ser._internal.utils.audio_utils import CanonicalAudio
from ser._internal.utils.feature_version import LEGACY_FEATURE_VERSION
from ser.runtime.contracts import AnalysisConfig, LanguageHint
from ser.runtime.schema import UtteranceStatus, UtteranceUncertainty

_LOGGER = logging.getLogger(__name__)
_DIMENSION_KEY_SET = frozenset(VAD_DIMENSION_KEYS)
_PHRASE_HOP_SECONDS = 0.32

# ``coverage_weighted_mean`` sums about three rounded terms per second of audio and
# divides once, so a pooled score leaves [0, 1] by at most about (terms + 2) * 2**-53:
# under 1e-13 at the default 120 s limit, under 1e-9 up to about 3e6 s. Anything
# further out is a backend error, not rounding.
_ROUNDING_TOLERANCE = 1e-9


@dataclass(frozen=True)
class AnalysisJob:
    """One validated call: a path, or mono float32 samples and their rate."""

    path: str | None
    samples: NDArray[np.float32] | None
    sample_rate_hz: int | None
    language: LanguageHint | None
    include_dimensions: bool = False


@dataclass(frozen=True)
class PipelineOutcome:
    """Everything a record holds besides identity and versions."""

    status: UtteranceStatus
    scores: BackendScores | None
    duration_s: float | None
    input_sample_rate_hz: int | None
    features_ms: int
    predict_ms: int


def analysis_deadline_s(config: AnalysisConfig, duration_s: float | None) -> float:
    """Seconds from ``analyze`` entry to the deadline.

    ``max(timeout_floor_s, timeout_per_audio_second * duration_s)`` once the source
    duration is known, ``timeout_floor_s`` before. Array input knows it at entry; a
    path learns it while decoding, and the deadline is then extended once.
    """
    return max(config.timeout_floor_s, config.timeout_per_audio_second * (duration_s or 0.0))


def segment_active_phrases(
    samples: NDArray[np.float32] | NDArray[np.float64],
    sample_rate_hz: int,
    *,
    silence_rms_dbfs: float,
    phrase_pause_hops: int,
    phrase_min_active_hops: int,
    phrase_max_hops: int,
) -> tuple[tuple[int, int], ...]:
    """Segments canonical mono samples into pause-bounded active phrase ``(start, end)`` indices.

    Matches ``StreamSession``'s 0.32 s hop RMS state machine: leading/trailing silence and
    inter-phrase pauses of at least ``phrase_pause_hops`` silent hops are excluded once a phrase
    has accumulated ``phrase_min_active_hops`` active hops, and phrases cap at
    ``phrase_max_hops`` active hops.
    """
    total = int(samples.size)
    if total <= 0 or sample_rate_hz <= 0:
        return ()
    hop_samples = max(1, int(round(_PHRASE_HOP_SECONDS * float(sample_rate_hz))))
    spans: list[tuple[int, int]] = []
    phrase_start = 0
    phrase_end = 0
    active_hops = 0
    silent_run = 0

    for start_sample in range(0, total, hop_samples):
        end_sample = min(start_sample + hop_samples, total)
        hop = samples[start_sample:end_sample]
        mean_sq = float(np.mean(np.square(hop, dtype=np.float64)))
        active = mean_sq > 0.0 and (20.0 * math.log10(math.sqrt(mean_sq)) >= silence_rms_dbfs)
        if active:
            silent_run = 0
            if active_hops == 0:
                phrase_start = start_sample
            active_hops += 1
            phrase_end = end_sample
            if active_hops >= phrase_max_hops:
                spans.append((phrase_start, phrase_end))
                active_hops = 0
                silent_run = 0
        elif active_hops > 0:
            silent_run += 1
            if silent_run >= phrase_pause_hops and active_hops >= phrase_min_active_hops:
                spans.append((phrase_start, phrase_end))
                active_hops = 0
                silent_run = 0

    if active_hops > 0 and phrase_end > phrase_start:
        spans.append((phrase_start, phrase_end))
    return tuple(spans)


def _aggregate_phrase_backend_scores(
    phrase_frames: list[BackendFrame], labels: tuple[str, ...]
) -> BackendScores:
    """Duration-weighted utterance aggregation over independently scored phrase frames."""
    weights = [max(frame.end_s - frame.start_s, 0.0) for frame in phrase_frames]
    total_w = math.fsum(weights)
    if total_w <= 0.0:
        weights = [1.0] * len(phrase_frames)
        total_w = float(len(phrase_frames))

    agg_labels = {
        label: math.fsum(
            w * float(frame.labels[label]) for w, frame in zip(weights, phrase_frames, strict=True)
        )
        / total_w
        for label in labels
    }
    all_have_dims = all(frame.dimensions is not None for frame in phrase_frames)
    agg_dims: dict[str, float] | None = None
    final_frames: list[BackendFrame] = phrase_frames
    if all_have_dims:
        agg_dims = {
            key: math.fsum(
                w * float(frame.dimensions[key])
                for w, frame in zip(weights, phrase_frames, strict=True)
                if frame.dimensions is not None
            )
            / total_w
            for key in VAD_DIMENSION_KEYS
        }
    elif any(frame.dimensions is not None for frame in phrase_frames):
        final_frames = [
            BackendFrame(frame.start_s, frame.end_s, frame.labels, dimensions=None)
            for frame in phrase_frames
        ]
    return BackendScores(agg_labels, tuple(final_frames), dimensions=agg_dims)


def _score_backend(
    backend: AnalysisBackend,
    features: object,
    job: AnalysisJob,
    *,
    deadline_monotonic_s: float,
) -> BackendScores:
    if not job.include_dimensions and isinstance(backend, OptionalDimensionsBackend):
        return backend.score_without_dimensions(
            features, language=job.language, deadline_monotonic_s=deadline_monotonic_s
        )
    return backend.score(features, language=job.language, deadline_monotonic_s=deadline_monotonic_s)


def run_pipeline(
    backend: AnalysisBackend,
    job: AnalysisJob,
    config: AnalysisConfig,
    *,
    deadline_monotonic_s: Callable[[], float],
    report_duration: Callable[[float, int], None],
    labels: tuple[str, ...],
    report_features: Callable[[int, int], None] | None = None,
) -> PipelineOutcome:
    """One call, in this order; the first step that decides the status ends it.

    1. Argument checks raise ``AnalysisUsageError``; ``analyze`` does them first.
    2. Decode a path (failure is ``unreadable``). A source with zero samples, or a
       source duration outside ``[min_duration_s, max_duration_s]``, is
       ``too_short`` or ``too_long`` without conversion.
    3. Convert exactly once through ``audio_utils.to_canonical_audio``; a
       ``ValueError`` there (non-finite samples) is ``unreadable``.
    4. ``silent`` when ``20 * log10(rms)`` of the canonical mono samples, full scale
       1.0, before any feature transform, is strictly below ``silence_rms_dbfs``.
    5. Extract, score, and validate with ``validated_scores``.

    ``duration_s`` and ``input_sample_rate_hz`` are the source's whenever known,
    including for ``too_short`` and ``too_long``. ``report_duration`` is called
    once, as soon as the source duration is known. Timing uses
    ``time.monotonic_ns`` floored to whole milliseconds: ``features_ms`` covers
    decode, conversion and extraction, ``predict_ms`` covers scoring; a stage that
    never started reports 0.
    """
    started_ns = time.monotonic_ns()
    predict_ns: int | None = None
    features_ms = 0
    rate = job.sample_rate_hz
    duration = len(job.samples) / rate if job.samples is not None and rate is not None else None

    def finish(status: UtteranceStatus, scores: BackendScores | None = None) -> PipelineOutcome:
        end_ns = time.monotonic_ns()
        if time.monotonic() >= deadline_monotonic_s():
            status, scores = "timeout", None
        _LOGGER.debug("Analysis pipeline completed: %s", status)
        return PipelineOutcome(
            status,
            scores,
            duration,
            rate,
            (end_ns - started_ns) // 1_000_000 if predict_ns is None else features_ms,
            (end_ns - predict_ns) // 1_000_000 if predict_ns is not None else 0,
        )

    if time.monotonic() >= deadline_monotonic_s():
        return PipelineOutcome("timeout", None, duration, rate, 0, 0)
    feature_version: int = getattr(backend, "feature_version", LEGACY_FEATURE_VERSION)
    if job.path is not None:
        decoded = audio_input.decode_file(
            job.path, max_duration_s=config.max_duration_s, feature_version=feature_version
        )
        if isinstance(decoded, audio_input.UnreadableAudio):
            return finish("unreadable")
        rate = decoded.sample_rate_hz
        if isinstance(decoded, audio_input.OversizedAudio):
            duration = decoded.duration_s
            report_duration(duration, rate)
            return finish("too_long")
        duration = len(decoded.samples) / rate
        report_duration(duration, rate)
    else:
        assert job.samples is not None and rate is not None
        assert duration is not None
        decoded = audio_input.DecodedAudio(job.samples, rate)
    if time.monotonic() >= deadline_monotonic_s():
        return finish("timeout")
    if duration < config.min_duration_s:
        return finish("too_short")
    if duration > config.max_duration_s:
        return finish("too_long")
    try:
        canonical = audio_input.canonicalize(decoded, feature_version=feature_version)
    except ValueError:
        return finish("unreadable")
    if time.monotonic() >= deadline_monotonic_s():
        return finish("timeout")
    mean_square = float(np.mean(np.square(canonical.samples, dtype=np.float64)))
    if mean_square == 0.0 or 20 * math.log10(math.sqrt(mean_square)) < config.silence_rms_dbfs:
        return finish("silent")
    if time.monotonic() >= deadline_monotonic_s():
        return finish("timeout")
    try:
        phrase_spans: tuple[tuple[int, int], ...] = ()
        if config.frame_mode == "phrase":
            phrase_spans = segment_active_phrases(
                canonical.samples,
                canonical.sample_rate,
                silence_rms_dbfs=config.silence_rms_dbfs,
                phrase_pause_hops=config.phrase_pause_hops,
                phrase_min_active_hops=config.phrase_min_active_hops,
                phrase_max_hops=config.phrase_max_hops,
            )

        if phrase_spans:
            phrase_frames: list[BackendFrame] = []
            extract_ns_total = 0
            predict_ns_total = 0
            sr = float(canonical.sample_rate)
            for start_sample, end_sample in phrase_spans:
                if time.monotonic() >= deadline_monotonic_s():
                    return finish("timeout")
                phrase_dur_s = float(end_sample - start_sample) / sr
                phrase_audio = CanonicalAudio(
                    samples=canonical.samples[start_sample:end_sample],
                    sample_rate=canonical.sample_rate,
                    original_sample_rate=canonical.original_sample_rate,
                    duration_seconds=phrase_dur_s,
                )
                t_ext = time.monotonic_ns()
                phrase_features = backend.extract(
                    phrase_audio, deadline_monotonic_s=deadline_monotonic_s()
                )
                t_pred = time.monotonic_ns()
                extract_ns_total += t_pred - t_ext
                if time.monotonic() >= deadline_monotonic_s():
                    return finish("timeout")
                phrase_raw = _score_backend(
                    backend, phrase_features, job, deadline_monotonic_s=deadline_monotonic_s()
                )
                predict_ns_total += time.monotonic_ns() - t_pred
                phrase_valid = validated_scores(phrase_raw, labels, phrase_dur_s)
                if phrase_valid is None:
                    return finish("model_error")
                start_s = float(start_sample) / sr
                end_s = min(float(end_sample) / sr, duration)
                if end_s <= start_s:
                    continue
                phrase_frames.append(
                    BackendFrame(
                        start_s,
                        end_s,
                        phrase_valid.labels,
                        dimensions=phrase_valid.dimensions,
                    )
                )
            if not phrase_frames:
                return finish("model_error")
            now_ns = time.monotonic_ns()
            features_ms = max(0, (now_ns - started_ns - predict_ns_total) // 1_000_000)
            predict_ns = now_ns - predict_ns_total
            if report_features is not None:
                report_features(features_ms, predict_ns)
            raw_scores = _aggregate_phrase_backend_scores(phrase_frames, labels)
            scores = validated_scores(raw_scores, labels, duration, allow_frame_gaps=True)
        else:
            features = backend.extract(canonical, deadline_monotonic_s=deadline_monotonic_s())
            if time.monotonic() >= deadline_monotonic_s():
                return finish("timeout")
            predict_ns = time.monotonic_ns()
            features_ms = (predict_ns - started_ns) // 1_000_000
            if report_features is not None:
                report_features(features_ms, predict_ns)
            raw_scores = _score_backend(
                backend, features, job, deadline_monotonic_s=deadline_monotonic_s()
            )
            scores = validated_scores(raw_scores, labels, duration)
    except MemoryError:
        raise
    except Exception:
        return finish("model_error")
    return finish("ok", scores) if scores is not None else finish("model_error")


def validated_scores(
    scores: BackendScores,
    labels: tuple[str, ...],
    duration_s: float,
    *,
    allow_frame_gaps: bool = False,
) -> BackendScores | None:
    """Backend output as the record carries it, or ``None`` for ``model_error``.

    Valid: utterance and frame scores have exactly ``labels`` as keys, each is
    finite and in ``[0, 1]`` within 1e-9 (rounding), and each set sums
    to 1 within 1e-6 once clamped into ``[0, 1]``; frames are sorted, lie in
    ``[0, duration_s]``, and leave no gap from 0 to ``duration_s``. Valid score sets
    are returned clamped and divided by their sum, so every value is in ``[0, 1]``.
    """
    label_set = set(labels)

    def normalize(values: Mapping[str, float]) -> dict[str, float] | None:
        if values.keys() != label_set or any(
            not (math.isfinite(value) and -_ROUNDING_TOLERANCE <= value <= 1 + _ROUNDING_TOLERANCE)
            for value in values.values()
        ):
            return None
        clamped = {key: min(max(value, 0.0), 1.0) for key, value in values.items()}
        total = math.fsum(clamped.values())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
            return None
        return {key: value / total for key, value in clamped.items()}

    def normalize_dimensions(values: Mapping[str, float]) -> dict[str, float] | None:
        if values.keys() != _DIMENSION_KEY_SET:
            return None
        clamped: dict[str, float] = {}
        for key, value in values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not (-1.0 - _ROUNDING_TOLERANCE <= value <= 1.0 + _ROUNDING_TOLERANCE)
            ):
                return None
            clamped[key] = min(max(float(value), -1.0), 1.0)
        return clamped

    utterance = normalize(scores.labels)
    if utterance is None:
        return None
    has_dimensions = scores.dimensions is not None
    utterance_dimensions: dict[str, float] | None = None
    if has_dimensions:
        assert scores.dimensions is not None
        utterance_dimensions = normalize_dimensions(scores.dimensions)
        if utterance_dimensions is None:
            return None

    frames: list[BackendFrame] = []
    covered_to = previous_start = 0.0
    for frame in scores.frames:
        if allow_frame_gaps:
            if not covered_to <= frame.start_s < frame.end_s <= duration_s:
                return None
        else:
            if not previous_start <= frame.start_s <= covered_to:
                return None
            if not frame.start_s < frame.end_s <= duration_s:
                return None
        normalized = normalize(frame.labels)
        if normalized is None:
            return None
        frame_dimensions: dict[str, float] | None = None
        if has_dimensions:
            if frame.dimensions is None:
                return None
            frame_dimensions = normalize_dimensions(frame.dimensions)
            if frame_dimensions is None:
                return None
        elif frame.dimensions is not None:
            return None
        frames.append(
            BackendFrame(
                float(frame.start_s),
                float(frame.end_s),
                normalized,
                dimensions=frame_dimensions,
            )
        )
        previous_start = frame.start_s
        covered_to = max(covered_to, frame.end_s)
    if not frames or (not allow_frame_gaps and covered_to != duration_s):
        return None
    return BackendScores(utterance, tuple(frames), dimensions=utterance_dimensions)


def top_label(labels: Mapping[str, float]) -> tuple[str, float]:
    """Most probable label; ties go to the alphabetically first."""
    label = min(labels, key=lambda name: (-labels[name], name))
    return label, labels[label]


def compute_uncertainty(labels: Mapping[str, float]) -> UtteranceUncertainty:
    """Natural-log entropy (nats), normalized entropy, and top-2 margin from calibrated labels.

    Uses ``0 * ln(0) = 0`` for zero-probability classes. For ``K <= 1``, ``normalized_entropy``
    is ``0.0`` and ``top2_margin`` is ``p_(1)``. ``entropy`` is non-negative and both
    ``normalized_entropy`` and ``top2_margin`` are clamped into ``[0.0, 1.0]``.
    """
    probs = [float(value) for value in labels.values()]
    raw_entropy = -math.fsum(p * math.log(p) for p in probs if p > 0.0)
    entropy = max(0.0, raw_entropy)
    k = len(probs)
    if k <= 1:
        normalized_entropy = 0.0
        top2_margin = min(max(probs[0] if probs else 0.0, 0.0), 1.0)
    else:
        normalized_entropy = min(max(entropy / math.log(k), 0.0), 1.0)
        ordered = sorted(probs, reverse=True)
        top2_margin = min(max(ordered[0] - ordered[1], 0.0), 1.0)
    return {
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "top2_margin": top2_margin,
    }


__all__ = [
    "AnalysisJob",
    "PipelineOutcome",
    "analysis_deadline_s",
    "compute_uncertainty",
    "run_pipeline",
    "segment_active_phrases",
    "top_label",
    "validated_scores",
]
