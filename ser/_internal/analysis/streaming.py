"""Stateful O(1) incremental ``ser.stream/v1`` analyzer and multiplexed stream sessions."""

from __future__ import annotations

import math
import os
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import TracebackType
from typing import TYPE_CHECKING, Any, Final, Literal, Self, cast

import numpy as np
from numpy.typing import NDArray

from ser import __version__
from ser._internal.analysis import artifact
from ser._internal.analysis.errors import (
    AnalysisClosedError,
    AnalysisModelLoadError,
    AnalysisUsageError,
    StreamCapacityError,
    StreamClosedError,
)
from ser._internal.analysis.pipeline import compute_uncertainty, top_label
from ser._internal.models.artifact_safe import (
    SafeClassifier,
    StreamEncoderRuntime,
    load_classifier_payload,
)
from ser.config import AppConfig, reload_settings
from ser.profiles import ProfileName
from ser.runtime.contracts import (
    LanguageHint,
    ModelManifest,
    StreamConfig,
)
from ser.runtime.schema import (
    STREAM_SCHEMA_VERSION,
    UTTERANCE_SCHEMA_VERSION_V3,
    StreamFinalEvent,
    StreamPartialEvent,
    StreamPartialStatus,
    UnacceptedModelOutputV3,
    UtteranceDimensions,
    UtteranceFrameV3,
    UtteranceRecordV3,
    UtteranceStatus,
    UtteranceUncertainty,
)

if TYPE_CHECKING:
    from ser._internal.repr.onnx_stream_nemotron import (
        NemotronStreamState,
        OnnxStreamNemotronBackend,
    )
    from ser._internal.repr.onnx_stream_xlsr import (
        StatefulStreamEncoder,
        StreamingCausalNorm,
        StreamState,
    )

_ROUNDING_TOLERANCE: Final[float] = 1e-9
STREAM_SAMPLE_RATE_HZ: Final[int] = 16_000
STREAM_FRAME_RF: Final[int] = 400
STREAM_FRAME_TAIL: Final[int] = 80


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _rms_dbfs(samples: NDArray[np.float32]) -> float:
    mean_sq = float(np.mean(np.square(samples, dtype=np.float64))) if samples.size else 0.0
    return -120.0 if mean_sq <= 0.0 else 20.0 * math.log10(math.sqrt(mean_sq))


def validate_stream_config(config: StreamConfig) -> None:
    """Validate ``StreamConfig`` fields; raise ``AnalysisUsageError`` on invalid values."""
    if not isinstance(config, StreamConfig):
        raise AnalysisUsageError("Invalid stream configuration.") from None
    if (
        not _finite_number(config.min_duration_s)
        or not _finite_number(config.max_duration_s)
        or config.min_duration_s <= 0.0
        or config.max_duration_s < config.min_duration_s
        or not _finite_number(config.silence_rms_dbfs)
        or config.silence_rms_dbfs > 0.0
        or type(config.emit_interval_hops) is not int
        or config.emit_interval_hops < 1
        or type(config.min_emit_hops) is not int
        or config.min_emit_hops < 1
        or not _finite_number(config.ema_dimensions_alpha)
        or not (0.0 < float(config.ema_dimensions_alpha) <= 1.0)
        or (
            config.rolling_decay_tau_s is not None
            and (
                not _finite_number(config.rolling_decay_tau_s) or config.rolling_decay_tau_s <= 0.0
            )
        )
        or type(config.max_concurrent_streams) is not int
        or config.max_concurrent_streams < 1
        or config.isolation != "inline"
        or type(config.max_threads) is not int
        or config.max_threads < 1
        or not isinstance(config.frame_mode, str)
        or config.frame_mode not in ("hop", "phrase")
        or type(config.phrase_pause_hops) is not int
        or config.phrase_pause_hops < 1
        or type(config.phrase_min_active_hops) is not int
        or config.phrase_min_active_hops < 1
        or type(config.phrase_max_hops) is not int
        or config.phrase_max_hops < config.phrase_min_active_hops
    ):
        raise AnalysisUsageError("Invalid stream configuration.") from None


def _validate_language(language: object) -> LanguageHint | None:
    if language is None:
        return None
    if language == "en":
        return "en"
    if language == "es":
        return "es"
    if language == "pt":
        return "pt"
    raise AnalysisUsageError("Unsupported language hint.") from None


def _validate_pcm_chunk(samples: object, sample_rate_hz: object) -> NDArray[np.float32]:
    if type(sample_rate_hz) is not int or sample_rate_hz != STREAM_SAMPLE_RATE_HZ:
        raise AnalysisUsageError(
            f"ser.stream/v1 requires sample_rate_hz={STREAM_SAMPLE_RATE_HZ}."
        ) from None
    if not isinstance(samples, np.ndarray) or samples.dtype != np.float32 or samples.ndim != 1:
        raise AnalysisUsageError("Expected 1D mono float32 PCM samples.") from None
    if samples.size > 0 and not bool(np.all(np.isfinite(samples))):
        raise AnalysisUsageError("PCM samples must contain only finite values.") from None
    return np.array(samples, dtype=np.float32, copy=True)


def _normalize_probs(
    raw: NDArray[np.floating[Any]], labels: tuple[str, ...]
) -> dict[str, float] | None:
    if raw.shape != (len(labels),):
        return None
    clamped: dict[str, float] = {}
    for label, val in zip(labels, raw.tolist(), strict=True):
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
            or not (-_ROUNDING_TOLERANCE <= val <= 1.0 + _ROUNDING_TOLERANCE)
        ):
            return None
        clamped[label] = min(max(float(val), 0.0), 1.0)
    total = math.fsum(clamped.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        return None
    return {k: v / total for k, v in clamped.items()}


def _normalize_vad(raw: NDArray[np.floating[Any]] | None) -> UtteranceDimensions | None:
    if raw is None:
        return None
    if raw.shape != (3,):
        return None
    vals: list[float] = []
    for val in raw.tolist():
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
            or not (-1.0 - _ROUNDING_TOLERANCE <= val <= 1.0 + _ROUNDING_TOLERANCE)
        ):
            return None
        vals.append(min(max(float(val), -1.0), 1.0))
    return {"valence": vals[0], "arousal": vals[1], "dominance": vals[2]}


def _aggregate_phrase_frames(
    frames: Sequence[UtteranceFrameV3], label_names: tuple[str, ...]
) -> tuple[dict[str, float] | None, UtteranceDimensions | None]:
    if not frames:
        return None, None

    weights = [max(f["end_s"] - f["start_s"], 0.0) for f in frames]
    if not any(weights):
        weights = [1.0] * len(frames)

    expected_labels = set(label_names)
    probabilities = []
    dimensions = []
    for frame in frames:
        labels = frame["labels"]
        if labels.keys() != expected_labels:
            return None, None
        row = np.asarray([labels[name] for name in label_names])
        if _normalize_probs(row, label_names) is None:
            return None, None
        probabilities.append(row)
        dims = frame["dimensions"]
        if dims is not None:
            dimensions.append([dims["valence"], dims["arousal"], dims["dominance"]])

    if len(frames) == 1:
        vad = frames[0]["dimensions"]
        if dimensions and _normalize_vad(np.asarray(dimensions[0])) is None:
            vad = None
        return frames[0]["labels"], vad

    scores = _normalize_probs(np.average(probabilities, axis=0, weights=weights), label_names)
    if scores is None or len(dimensions) != len(frames):
        return scores, None
    return scores, _normalize_vad(np.average(dimensions, axis=0, weights=weights))


class _RunningStats:
    """O(1) memory parallel Welford accumulator for mean and population std over frames."""

    def __init__(self, dim: int, *, decay_tau_s: float | None = None, hop_s: float = 0.32) -> None:
        self._dim = dim
        self._decay = None if decay_tau_s is None else math.exp(-hop_s / decay_tau_s)
        self._ref_frames: int | None = None
        self.count = 0
        self.weight_sum = 0.0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self._ema_m1 = np.zeros(dim, dtype=np.float64)
        self._ema_m2 = np.zeros(dim, dtype=np.float64)

    def reset(self) -> None:
        self._ref_frames = None
        self.count = 0
        self.weight_sum = 0.0
        self.mean.fill(0.0)
        self.m2.fill(0.0)
        self._ema_m1.fill(0.0)
        self._ema_m2.fill(0.0)

    def update_batch(self, frames: NDArray[np.float32]) -> None:
        x = np.asarray(frames, dtype=np.float64)
        n_b = int(x.shape[0])
        if n_b == 0:
            return
        mean_b = x.mean(axis=0)
        m2_b = np.sum((x - mean_b[None, :]) ** 2, axis=0)
        if self._decay is not None:
            if self._ref_frames is None:
                self._ref_frames = n_b
            decay_b = self._decay ** (float(n_b) / float(self._ref_frames))
            self.weight_sum = decay_b * self.weight_sum + float(n_b)
            self._ema_m1 = decay_b * self._ema_m1 + x.sum(axis=0)
            self._ema_m2 = decay_b * self._ema_m2 + np.sum(x**2, axis=0)
        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            return
        total = self.count + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / total)
        self.m2 = self.m2 + m2_b + (delta**2) * (self.count * n_b / total)
        self.count = total

    def pooled_mean_std(self, *, use_rolling: bool = False) -> NDArray[np.float64]:
        if self.count == 0:
            return np.zeros((1, self._dim * 2), dtype=np.float64)
        if use_rolling and self._decay is not None and self.weight_sum > 0.0:
            mean = self._ema_m1 / self.weight_sum
            ex2 = self._ema_m2 / self.weight_sum
            var = np.maximum(ex2 - mean**2, 0.0)
            return np.asarray(
                np.concatenate([mean, np.sqrt(var)], axis=0)[None, :], dtype=np.float64
            )
        var = np.maximum(self.m2 / float(self.count), 0.0)
        return np.asarray(
            np.concatenate([self.mean, np.sqrt(var)], axis=0)[None, :], dtype=np.float64
        )


def _release_slot_once(analyzer: StreamingAnalyzer, released_flag: list[bool]) -> None:
    """Idempotent finalizer callback releasing a stream concurrency slot on close or GC."""
    if not released_flag[0]:
        released_flag[0] = True
        analyzer._release_stream()


class StreamSession:
    """Single active utterance stream backed by an O(1) KV-cache state.

    Single-threaded per session instance; multiple sessions may run concurrently on one
    ``StreamingAnalyzer`` up to ``StreamConfig.max_concurrent_streams``.
    """

    def __init__(
        self,
        analyzer: StreamingAnalyzer,
        *,
        language: LanguageHint | None,
    ) -> None:
        self._analyzer = analyzer
        self._language: LanguageHint | None = language
        self._config = analyzer._config
        self._manifest = analyzer._manifest
        self._classifier = analyzer._classifier
        self._encoder = analyzer._encoder
        self._raw_hop_encoder: OnnxStreamNemotronBackend | None = (
            cast("OnnxStreamNemotronBackend", self._encoder)
            if hasattr(self._encoder, "run_raw_hop")
            else None
        )
        self._hop_samples = (
            self._raw_hop_encoder.hop_samples
            if self._raw_hop_encoder is not None
            else self._encoder.chunk_frames * 320
        )
        self._state_mode: Literal["open", "too_long", "failed", "finalized", "closed"] = "open"
        from ser._internal.repr.onnx_stream_xlsr import StreamingCausalNorm as _CausalNorm

        self._norm: StreamingCausalNorm = _CausalNorm(sample_rate_hz=STREAM_SAMPLE_RATE_HZ)
        self._enc_state: StreamState | NemotronStreamState | None = self._encoder.init_state()
        self._active_stats = _RunningStats(
            self._encoder.hidden_size,
            decay_tau_s=self._config.rolling_decay_tau_s,
            hop_s=self._hop_samples / float(STREAM_SAMPLE_RATE_HZ),
        )
        self._all_stats = _RunningStats(
            self._encoder.hidden_size,
            decay_tau_s=self._config.rolling_decay_tau_s,
            hop_s=self._hop_samples / float(STREAM_SAMPLE_RATE_HZ),
        )
        self._phrase_stats = _RunningStats(self._encoder.hidden_size)
        self._frames: list[UtteranceFrameV3]
        self._phrase_frames: list[UtteranceFrameV3]
        self._slot_released: list[bool] = [False]
        self._finalizer = weakref.finalize(self, _release_slot_once, analyzer, self._slot_released)
        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self._norm.reset()
        self._enc_state = self._encoder.init_state()
        self._active_stats.reset()
        self._all_stats.reset()
        self._tail_raw: NDArray[np.float32] | None = None
        self._tail_norm: NDArray[np.float32] | None = None
        self._pending_raw = np.empty(0, dtype=np.float32)
        self._total_samples = 0
        self._sum_sq = 0.0
        self._hops_processed = 0
        self._last_emit_hop = 0
        self._seq = 0
        self._ema_dimensions: dict[str, float] | None = None
        self._clear_frames()
        self._features_ns = 0
        self._predict_ns = 0

    def _reset_phrase(self) -> None:
        self._phrase_stats.reset()
        self._phrase_start_s = 0.0
        self._phrase_end_s = 0.0
        self._phrase_active_hops = 0
        self._phrase_silent_run = 0

    def _clear_frames(self) -> None:
        self._frames = []
        self._phrase_frames = []
        self._reset_phrase()

    def _mark_broken(self, mode: Literal["too_long", "failed"]) -> None:
        self._state_mode = mode
        self._enc_state = None
        self._pending_raw = np.empty(0, dtype=np.float32)
        self._clear_frames()

    def _require_pushable(self) -> None:
        if self._state_mode != "open" or self._analyzer._closed:
            raise StreamClosedError(
                "StreamSession cannot accept audio in its current state "
                "(call reset() before reusing an open session)."
            ) from None

    def _require_finalizable(self) -> None:
        if self._state_mode in ("finalized", "closed") or self._analyzer._closed:
            raise StreamClosedError(
                "StreamSession is closed or finalized (call reset() before reusing)."
            ) from None

    def _score_pooled(
        self, pooled: NDArray[np.float64]
    ) -> tuple[dict[str, float] | None, UtteranceDimensions | None]:
        t0 = time.monotonic_ns()
        try:
            probs_arr = np.asarray(self._classifier.predict_proba(pooled), dtype=np.float64)[0]
            probs = _normalize_probs(probs_arr, self._manifest.identity.labels)
            if probs is None:
                return None, None
            raw_vad = self._classifier.predict_bounded_vad(pooled)
            if raw_vad is not None:
                dims = _normalize_vad(np.asarray(raw_vad, dtype=np.float64)[0])
                if dims is None:
                    return None, None
            else:
                dims = None
            return probs, dims
        finally:
            self._predict_ns += time.monotonic_ns() - t0

    def _apply_policy(
        self,
        scores: Mapping[str, float],
        *,
        language: LanguageHint | None,
    ) -> tuple[Literal["ok", "low_confidence", "language_unproven"], str, float]:
        best_label, best_score = top_label(scores)
        if (
            self._manifest.proven_languages is not None
            and language not in self._manifest.proven_languages
        ):
            return "language_unproven", best_label, best_score
        if (
            self._manifest.confidence_floor is not None
            and best_score < self._manifest.confidence_floor
        ):
            return "low_confidence", best_label, best_score
        return "ok", best_label, best_score

    def _flush_phrase(self) -> bool:
        if (
            self._phrase_active_hops == 0
            or self._phrase_stats.count == 0
            or self._phrase_end_s <= self._phrase_start_s
        ):
            self._reset_phrase()
            return True
        probs, dims = self._score_pooled(self._phrase_stats.pooled_mean_std(use_rolling=False))
        if probs is None:
            return False
        self._phrase_frames.append(
            {
                "start_s": self._phrase_start_s,
                "end_s": self._phrase_end_s,
                "labels": probs,
                "dimensions": dims,
            }
        )
        self._reset_phrase()
        return True

    def _record_hop_frame(
        self,
        hidden: NDArray[np.float32],
        *,
        active: bool,
        start_s: float,
        end_s: float,
    ) -> bool:
        if self._config.frame_mode == "phrase":
            if end_s <= start_s:
                return True
            if active:
                self._phrase_silent_run = 0
                if self._phrase_active_hops == 0:
                    self._phrase_start_s = start_s
                self._phrase_stats.update_batch(hidden)
                self._phrase_active_hops += 1
                self._phrase_end_s = end_s
                if self._phrase_active_hops >= self._config.phrase_max_hops:
                    return self._flush_phrase()
            elif self._phrase_active_hops > 0:
                self._phrase_silent_run += 1
                if (
                    self._phrase_silent_run >= self._config.phrase_pause_hops
                    and self._phrase_active_hops >= self._config.phrase_min_active_hops
                ):
                    return self._flush_phrase()
            return True

        h64 = hidden.astype(np.float64)
        hop_pooled = np.concatenate([h64.mean(axis=0), h64.std(axis=0)], axis=0)[None, :]
        probs, dims = self._score_pooled(hop_pooled)
        if probs is None:
            return False
        self._frames.append(
            {
                "start_s": 0.0 if not self._frames else start_s,
                "end_s": end_s,
                "labels": probs,
                "dimensions": dims,
            }
        )
        return True

    def _run_one_hop(
        self,
        raw_hop: NDArray[np.float32],
        *,
        hop_start_s: float,
        hop_end_s: float,
        force_run: bool = False,
    ) -> bool:
        assert self._enc_state is not None
        active = _rms_dbfs(raw_hop) >= self._config.silence_rms_dbfs

        # Skip leading pre-speech silent hops so silent room noise neither pollutes
        # the causal normalizer's running variance nor fills the encoder KV cache.
        if not force_run and self._active_stats.count == 0 and not active:
            if self._raw_hop_encoder is None:
                self._tail_raw = raw_hop[-STREAM_FRAME_TAIL:].copy()
            self._hops_processed += 1
            return True

        try:
            t0 = time.monotonic_ns()
            if self._raw_hop_encoder is not None:
                hidden, self._enc_state = self._raw_hop_encoder.run_raw_hop(
                    raw_hop, cast("NemotronStreamState", self._enc_state)
                )
            else:
                assert self._tail_raw is not None
                if self._tail_norm is None:
                    self._tail_norm = self._norm.push(self._tail_raw)
                if raw_hop.size < self._hop_samples:
                    raw_hop = np.pad(raw_hop, (0, self._hop_samples - raw_hop.size))
                norm_new = self._norm.push(raw_hop)
                window = np.concatenate([self._tail_norm, norm_new])[None, :]
                self._tail_norm = window[0, -STREAM_FRAME_TAIL:].copy()
                hidden, self._enc_state = cast("StatefulStreamEncoder", self._encoder).run_hop(
                    window, cast("StreamState", self._enc_state)
                )
            self._features_ns += time.monotonic_ns() - t0

            self._all_stats.update_batch(hidden)
            if active:
                self._active_stats.update_batch(hidden)
            if self._config.frame_mode == "phrase":
                start_sample = self._hops_processed * self._hop_samples
                if self._raw_hop_encoder is None:
                    # XLS-R consumes an initial priming prefix outside the RMS hop.
                    start_sample += STREAM_FRAME_TAIL
                hop_start_s = start_sample / STREAM_SAMPLE_RATE_HZ
                hop_end_s = min(start_sample + self._hop_samples, self._total_samples) / (
                    STREAM_SAMPLE_RATE_HZ
                )
            frame_ok = self._record_hop_frame(
                hidden, active=active, start_s=hop_start_s, end_s=hop_end_s
            )
        except BaseException:
            self._mark_broken("failed")
            if self._analyzer._closed:
                raise StreamClosedError(
                    "StreamingAnalyzer was closed while running a hop."
                ) from None
            raise

        if not frame_ok:
            self._mark_broken("failed")
            return False

        self._hops_processed += 1
        return True

    def _build_partial(
        self, *, forced_status: Literal["too_long", "model_error"] | None = None
    ) -> StreamPartialEvent:
        self._seq += 1
        elapsed_s = self._total_samples / float(STREAM_SAMPLE_RATE_HZ)
        identity = self._manifest.identity
        status: StreamPartialStatus
        labels: dict[str, float] | None = None
        best_name: str | None = None
        confidence: float | None = None
        dimensions: UtteranceDimensions | None = None
        uncertainty: UtteranceUncertainty | None = None
        ema_dims: UtteranceDimensions | None = None
        unaccepted: UnacceptedModelOutputV3 | None = None

        if forced_status is not None:
            status = forced_status
        elif elapsed_s < self._config.min_duration_s:
            status = "too_short"
        elif self._active_stats.count == 0:
            status = "silent"
        else:
            pooled = self._active_stats.pooled_mean_std(
                use_rolling=self._config.rolling_decay_tau_s is not None
            )
            scores, vad_dims = self._score_pooled(pooled)
            if scores is None:
                self._mark_broken("failed")
                status = "model_error"
            else:
                policy_status, best_label, best_score = self._apply_policy(
                    scores, language=self._language
                )
                status = policy_status
                if policy_status in ("ok", "low_confidence"):
                    dimensions = vad_dims
                    if vad_dims is not None:
                        alpha = float(self._config.ema_dimensions_alpha)
                        if self._ema_dimensions is None:
                            self._ema_dimensions = {
                                "valence": vad_dims["valence"],
                                "arousal": vad_dims["arousal"],
                                "dominance": vad_dims["dominance"],
                            }
                        else:
                            self._ema_dimensions = {
                                "valence": alpha * vad_dims["valence"]
                                + (1.0 - alpha) * self._ema_dimensions["valence"],
                                "arousal": alpha * vad_dims["arousal"]
                                + (1.0 - alpha) * self._ema_dimensions["arousal"],
                                "dominance": alpha * vad_dims["dominance"]
                                + (1.0 - alpha) * self._ema_dimensions["dominance"],
                            }
                        ema_dims = {
                            "valence": self._ema_dimensions["valence"],
                            "arousal": self._ema_dimensions["arousal"],
                            "dominance": self._ema_dimensions["dominance"],
                        }
                if policy_status == "ok":
                    labels, best_name, confidence = scores, best_label, best_score
                    uncertainty = compute_uncertainty(scores)
                else:
                    unaccepted = UnacceptedModelOutputV3(
                        scores=scores,
                        confidence=best_score,
                        language=self._language,
                        dimensions=vad_dims,
                    )

        event: StreamPartialEvent = {
            "schema_version": STREAM_SCHEMA_VERSION,
            "kind": "partial",
            "is_final": False,
            "seq": self._seq,
            "elapsed_s": elapsed_s,
            "hops_processed": self._hops_processed,
            "model_id": identity.model_id,
            "model_sha256": identity.model_sha256,
            "label_set_id": identity.label_set_id,
            "status": status,
            "labels": labels,
            "top_label": best_name,
            "confidence": confidence,
            "dimensions": dimensions,
            "uncertainty": uncertainty,
            "ema_dimensions": ema_dims,
            "confidence_floor": self._manifest.confidence_floor,
            "proven_language_set_id": self._manifest.proven_language_set_id,
        }
        if unaccepted is not None:
            event["unaccepted_model_output"] = unaccepted
        return event

    def push_pcm(
        self,
        samples: NDArray[np.float32],
        *,
        sample_rate_hz: int = STREAM_SAMPLE_RATE_HZ,
    ) -> list[StreamPartialEvent]:
        """Push mono 16 kHz float32 PCM samples and return 0+ incremental partial events."""
        self._require_pushable()
        chunk = _validate_pcm_chunk(samples, sample_rate_hz)
        if chunk.size == 0:
            return []

        self._total_samples += int(chunk.size)
        self._sum_sq += float(np.sum(np.square(chunk, dtype=np.float64)))
        if self._total_samples / float(STREAM_SAMPLE_RATE_HZ) > self._config.max_duration_s:
            self._mark_broken("too_long")
            return [self._build_partial(forced_status="too_long")]

        self._pending_raw = (
            chunk if self._pending_raw.size == 0 else np.concatenate([self._pending_raw, chunk])
        )
        partials: list[StreamPartialEvent] = []

        if self._raw_hop_encoder is None and self._tail_raw is None:
            if self._pending_raw.size < STREAM_FRAME_TAIL:
                return partials
            self._tail_raw = self._pending_raw[:STREAM_FRAME_TAIL].copy()
            self._pending_raw = self._pending_raw[STREAM_FRAME_TAIL:]

        while self._pending_raw.size >= self._hop_samples:
            hop_raw = self._pending_raw[: self._hop_samples]
            self._pending_raw = self._pending_raw[self._hop_samples :]
            hop_start_s = self._hops_processed * (self._hop_samples / float(STREAM_SAMPLE_RATE_HZ))
            hop_end_s = (self._hops_processed + 1) * (
                self._hop_samples / float(STREAM_SAMPLE_RATE_HZ)
            )
            if not self._run_one_hop(hop_raw, hop_start_s=hop_start_s, hop_end_s=hop_end_s):
                partials.append(self._build_partial(forced_status="model_error"))
                break
            if self._hops_processed >= self._config.min_emit_hops and (
                self._last_emit_hop == 0
                or (self._hops_processed - self._last_emit_hop) >= self._config.emit_interval_hops
            ):
                self._last_emit_hop = self._hops_processed
                partials.append(self._build_partial())
                if self._state_mode != "open":
                    break

        return partials

    def finalize(
        self,
        *,
        reset: bool = True,
        language: LanguageHint | None = None,
    ) -> StreamFinalEvent:
        """Flush any remaining tail and emit the terminal ``StreamFinalEvent`` with nested v3 record.

        When ``language`` is supplied, it overrides the opening ``language`` hint for
        terminal policy evaluation (supporting live STT workflows that discover verified
        utterance language after audio ingestion begins) without mutating the session's
        configured opening hint if ``reset=True``.
        """
        self._require_finalizable()
        effective_language = (
            _validate_language(language) if language is not None else self._language
        )
        elapsed_s = self._total_samples / float(STREAM_SAMPLE_RATE_HZ)
        identity = self._manifest.identity

        status: UtteranceStatus
        labels: dict[str, float] | None = None
        best_name: str | None = None
        confidence: float | None = None
        frames: list[UtteranceFrameV3] | None = None
        dimensions: UtteranceDimensions | None = None
        uncertainty: UtteranceUncertainty | None = None
        unaccepted: UnacceptedModelOutputV3 | None = None

        if self._state_mode == "failed":
            status = "model_error"
        elif self._state_mode == "too_long":
            status = "too_long"
        elif self._total_samples == 0 or elapsed_s < self._config.min_duration_s:
            status = "too_short"
        else:
            mean_sq = self._sum_sq / float(self._total_samples)
            if (
                mean_sq == 0.0
                or 20.0 * math.log10(math.sqrt(mean_sq)) < self._config.silence_rms_dbfs
            ):
                status = "silent"
            else:
                hop_ok = True
                phrase_mode = self._config.frame_mode == "phrase"
                force_tail = self._all_stats.count == 0 if phrase_mode else not self._frames
                if self._raw_hop_encoder is not None:
                    assert self._enc_state is not None
                    active = _rms_dbfs(self._pending_raw) >= self._config.silence_rms_dbfs
                    try:
                        t0 = time.monotonic_ns()
                        tail_h, self._enc_state = self._raw_hop_encoder.flush_raw_tail(
                            self._pending_raw,
                            cast("NemotronStreamState", self._enc_state),
                            force_run=force_tail,
                        )
                        self._features_ns += time.monotonic_ns() - t0
                        self._pending_raw = np.empty(0, dtype=np.float32)
                        if tail_h is not None and tail_h.shape[0] > 0:
                            self._all_stats.update_batch(tail_h)
                            if active or force_tail:
                                self._active_stats.update_batch(tail_h)
                            hop_start_s = self._hops_processed * (
                                self._hop_samples / float(STREAM_SAMPLE_RATE_HZ)
                            )
                            if phrase_mode:
                                hop_start_s = (
                                    self._hops_processed * self._hop_samples / STREAM_SAMPLE_RATE_HZ
                                )
                            hop_ok = self._record_hop_frame(
                                tail_h, active=active, start_s=hop_start_s, end_s=elapsed_s
                            )
                            if hop_ok:
                                self._hops_processed += 1
                            else:
                                self._mark_broken("failed")
                    except BaseException:
                        self._mark_broken("failed")
                        if self._analyzer._closed:
                            raise StreamClosedError(
                                "StreamingAnalyzer was closed while flushing tail."
                            ) from None
                        raise
                else:
                    # Flush remaining samples into a final zero-padded hop if needed
                    if self._tail_raw is None:
                        padded_tail = np.pad(
                            self._pending_raw,
                            (0, max(0, STREAM_FRAME_TAIL - self._pending_raw.size)),
                        )
                        self._tail_raw = padded_tail[:STREAM_FRAME_TAIL].copy()
                        self._pending_raw = self._pending_raw[STREAM_FRAME_TAIL:]
                    if force_tail or self._pending_raw.size >= STREAM_FRAME_RF:
                        tail_hop = self._pending_raw
                        if not phrase_mode:
                            pad_len = max(0, self._hop_samples - tail_hop.size)
                            tail_hop = np.pad(tail_hop, (0, pad_len))[: self._hop_samples]
                        hop_start_s = self._hops_processed * (
                            self._hop_samples / float(STREAM_SAMPLE_RATE_HZ)
                        )
                        hop_ok = self._run_one_hop(
                            tail_hop,
                            hop_start_s=hop_start_s,
                            hop_end_s=elapsed_s,
                            force_run=force_tail,
                        )
                        self._pending_raw = np.empty(0, dtype=np.float32)

                has_features = self._all_stats.count > 0 if phrase_mode else bool(self._frames)
                if not hop_ok or not has_features or (phrase_mode and not self._flush_phrase()):
                    status = "model_error"
                else:
                    if phrase_mode and self._phrase_frames:
                        scores, vad_dims = _aggregate_phrase_frames(
                            self._phrase_frames, identity.labels
                        )
                    else:
                        stats = (
                            self._active_stats if self._active_stats.count > 0 else self._all_stats
                        )
                        scores, vad_dims = self._score_pooled(
                            stats.pooled_mean_std(use_rolling=False)
                        )
                    if scores is None:
                        status = "model_error"
                    else:
                        policy_status, best_label, best_score = self._apply_policy(
                            scores, language=effective_language
                        )
                        status = policy_status
                        if policy_status == "ok":
                            labels, best_name, confidence = scores, best_label, best_score
                            dimensions = vad_dims
                            uncertainty = compute_uncertainty(scores)
                            if phrase_mode:
                                frames = [
                                    cast(UtteranceFrameV3, dict(f)) for f in self._phrase_frames
                                ] or [
                                    {
                                        "start_s": 0.0,
                                        "end_s": elapsed_s,
                                        "labels": scores,
                                        "dimensions": vad_dims,
                                    }
                                ]
                                if dimensions is None:
                                    for phrase_frame in frames:
                                        phrase_frame["dimensions"] = None
                            else:
                                # Align last frame to elapsed_s so coverage is gap-free.
                                final_frames = [dict(frame) for frame in self._frames]
                                final_frames[-1]["end_s"] = elapsed_s
                                if dimensions is None:
                                    for f in final_frames:
                                        f["dimensions"] = None
                                elif any(f["dimensions"] is None for f in final_frames):
                                    for f in final_frames:
                                        if f["dimensions"] is None:
                                            f["dimensions"] = dict(dimensions)
                                frames = cast(list[UtteranceFrameV3], final_frames)
                        else:
                            if policy_status == "low_confidence":
                                dimensions = vad_dims
                            unaccepted = UnacceptedModelOutputV3(
                                scores=scores,
                                confidence=best_score,
                                language=effective_language,
                                dimensions=vad_dims,
                            )

        features_ms = self._features_ns // 1_000_000
        predict_ms = self._predict_ns // 1_000_000
        hops_done = self._hops_processed

        record: UtteranceRecordV3 = {
            "schema_version": UTTERANCE_SCHEMA_VERSION_V3,
            "ser_version": __version__,
            "model_id": identity.model_id,
            "model_sha256": identity.model_sha256,
            "label_set_id": identity.label_set_id,
            "labels": labels,
            "top_label": best_name,
            "confidence": confidence,
            "frames": frames,
            "dimensions": dimensions,
            "uncertainty": uncertainty,
            "audio": {
                "duration_s": elapsed_s,
                "input_sample_rate_hz": STREAM_SAMPLE_RATE_HZ,
            },
            "status": status,
            "timing_ms": {"features": features_ms, "predict": predict_ms},
            "confidence_floor": self._manifest.confidence_floor,
            "proven_language_set_id": self._manifest.proven_language_set_id,
        }
        if unaccepted is not None:
            record["unaccepted_model_output"] = unaccepted

        event: StreamFinalEvent = {
            "schema_version": STREAM_SCHEMA_VERSION,
            "kind": "final",
            "is_final": True,
            "elapsed_s": elapsed_s,
            "hops_processed": hops_done,
            "timing_ms": {"features": features_ms, "predict": predict_ms},
            "record": record,
        }

        if reset:
            self._state_mode = "open"
            self._reset_buffers()
        else:
            self._state_mode = "finalized"
            self._enc_state = None
            self._pending_raw = np.empty(0, dtype=np.float32)
            self._clear_frames()
        return event

    def reset(self) -> None:
        """Zero KV cache, positional conv buffer, causal norm, and pooled stats for reuse."""
        if self._state_mode == "closed" or self._analyzer._closed:
            raise StreamClosedError("Cannot reset a closed StreamSession.") from None
        self._state_mode = "open"
        self._reset_buffers()

    def cancel(self) -> None:
        """Drop stream state immediately without running the final head and free concurrency slot."""
        self.close()

    def close(self) -> None:
        """Release stream state and decrement active stream count idempotently."""
        if self._state_mode == "closed":
            return
        self._state_mode = "closed"
        self._enc_state = None
        self._pending_raw = np.empty(0, dtype=np.float32)
        self._clear_frames()
        self._finalizer.detach()
        _release_slot_once(self._analyzer, self._slot_released)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _resolve_stream_onnx_paths(
    *,
    frontend_onnx_path: str | os.PathLike[str] | None,
    step_onnx_path: str | os.PathLike[str] | None,
    settings: AppConfig,
) -> tuple[Path, Path]:
    cache_root = settings.models.model_cache_dir / "onnx" / "stream"
    fe_env = os.environ.get("SER_STREAM_FRONTEND_ONNX_PATH", "").strip()
    st_env = os.environ.get("SER_STREAM_STEP_ONNX_PATH", "").strip()
    fe = (
        Path(frontend_onnx_path)
        if frontend_onnx_path is not None
        else (Path(fe_env).expanduser() if fe_env else cache_root / "frontend.onnx")
    )
    st = (
        Path(step_onnx_path)
        if step_onnx_path is not None
        else (Path(st_env).expanduser() if st_env else cache_root / "step_dyn_int8.onnx")
    )
    return fe, st


@dataclass(frozen=True)
class _LoadedStreamSession:
    """Private loaded streaming model state (not part of the public interface)."""

    manifest: ModelManifest
    classifier: SafeClassifier
    encoder: StatefulStreamEncoder | OnnxStreamNemotronBackend
    config: StreamConfig


class StreamingAnalyzer:
    """Load-once stateful ``ser.stream/v1`` analyzer supporting multiplexed concurrent streams.

    Create instances with ``StreamingAnalyzer.load``. Thread-safe for opening/closing
    streams and querying ``active_streams``; each returned ``StreamSession`` holds
    independent O(1) KV-cache state and should be driven by one caller thread at a time.
    """

    def __init__(self, session: _LoadedStreamSession, /) -> None:
        """Not part of the interface; use ``load``."""
        self._manifest = session.manifest
        self._classifier = session.classifier
        self._encoder = session.encoder
        self._config = session.config
        self._lock = Lock()
        self._active_streams = 0
        self._closed = False

    @classmethod
    def _open_streaming_artifact(
        cls,
        *,
        profile: ProfileName,
        model_path: str | os.PathLike[str],
        expected_sha256: str | None,
    ) -> tuple[ModelManifest, artifact.OpenedArtifact, StreamEncoderRuntime]:
        if profile != "medium":
            raise AnalysisUsageError(
                "StreamingAnalyzer currently supports only profile='medium'."
            ) from None
        manifest, opened = artifact.open_model(
            artifact.read_model_file(model_path),
            profile=profile,
            expected_sha256=expected_sha256,
            allow_legacy_baseline=False,
            safe_only=True,
        )
        runtime = opened.metadata.stream_encoder_runtime
        if runtime is None:
            raise AnalysisModelLoadError(
                "StreamingAnalyzer requires a streaming model artifact "
                "(encoder_runtime.kind='onnx-stream-int8')."
            ) from None
        return manifest, opened, runtime

    @classmethod
    def _from_encoder(
        cls,
        *,
        model_path: str | os.PathLike[str],
        encoder: StatefulStreamEncoder | OnnxStreamNemotronBackend,
        expected_sha256: str | None = None,
        config: StreamConfig | None = None,
    ) -> Self:
        cfg = config if config is not None else StreamConfig()
        validate_stream_config(cfg)
        manifest, opened, _ = cls._open_streaming_artifact(
            profile="medium", model_path=model_path, expected_sha256=expected_sha256
        )
        spec = opened.metadata.encoder_spec
        if spec is None:
            raise AnalysisModelLoadError(
                "Streaming model artifact is missing encoder metadata."
            ) from None
        classifier = load_classifier_payload(
            opened.payload,
            labels=manifest.identity.labels,
            dimension=spec.expected_feature_dim,
            encoder_spec=spec,
            temperature=opened.metadata.temperature,
        )
        return cls(_LoadedStreamSession(manifest, classifier, encoder, cfg))

    @classmethod
    def load(
        cls,
        *,
        profile: ProfileName = "medium",
        model_path: str | os.PathLike[str],
        expected_sha256: str | None = None,
        frontend_onnx_path: str | os.PathLike[str] | None = None,
        step_onnx_path: str | os.PathLike[str] | None = None,
        config: StreamConfig | None = None,
        settings: AppConfig | None = None,
    ) -> Self:
        """Verify ``.ser`` manifest and digest-pinned ONNX streaming graphs, then load once."""
        cfg = config if config is not None else StreamConfig()
        validate_stream_config(cfg)
        resolved_settings = settings if settings is not None else reload_settings()
        manifest, opened, runtime = cls._open_streaming_artifact(
            profile=profile, model_path=model_path, expected_sha256=expected_sha256
        )
        spec = opened.metadata.encoder_spec
        if spec is None:
            raise AnalysisModelLoadError(
                "Streaming model artifact is missing encoder metadata."
            ) from None
        fe_path, st_path = _resolve_stream_onnx_paths(
            frontend_onnx_path=frontend_onnx_path,
            step_onnx_path=step_onnx_path,
            settings=resolved_settings,
        )
        from ser._internal.repr.onnx_xlsr import OnnxGraphDigestMismatch

        encoder: StatefulStreamEncoder | OnnxStreamNemotronBackend
        try:
            if runtime.kind == "onnx-stream-fastconformer-int8":
                from ser._internal.repr.onnx_stream_nemotron import OnnxStreamNemotronBackend

                encoder = OnnxStreamNemotronBackend(
                    frontend_path=fe_path,
                    step_path=st_path,
                    runtime=runtime,
                    max_threads=cfg.max_threads,
                )
            else:
                from ser._internal.repr.onnx_stream_xlsr import OnnxStreamXLSRBackend

                encoder = OnnxStreamXLSRBackend(
                    frontend_path=fe_path,
                    step_path=st_path,
                    runtime=runtime,
                    max_threads=cfg.max_threads,
                )
        except OnnxGraphDigestMismatch:
            raise AnalysisModelLoadError(
                "Streaming ONNX graph digest does not match the model manifest pin."
            ) from None
        except FileNotFoundError:
            raise AnalysisModelLoadError(
                "Streaming ONNX graph file is missing; provide frontend_onnx_path and step_onnx_path."
            ) from None
        except (OSError, ValueError, RuntimeError) as err:
            raise AnalysisModelLoadError(f"Could not load streaming ONNX graph: {err}") from None

        try:
            if spec.expected_feature_dim != encoder.hidden_size * 2:
                raise AnalysisModelLoadError(
                    "Streaming head input dimension does not match encoder mean+std width."
                ) from None

            classifier = load_classifier_payload(
                opened.payload,
                labels=manifest.identity.labels,
                dimension=spec.expected_feature_dim,
                encoder_spec=spec,
                temperature=opened.metadata.temperature,
            )
        except BaseException:
            encoder.close()
            raise
        return cls(_LoadedStreamSession(manifest, classifier, encoder, cfg))

    @property
    def model_manifest(self) -> ModelManifest:
        """Manifest of the verified streaming model."""
        return self._manifest

    @property
    def active_streams(self) -> int:
        """Number of currently open ``StreamSession`` slots."""
        with self._lock:
            return self._active_streams

    def open_stream(self, *, language: LanguageHint | None = None) -> StreamSession:
        """Allocate one bounded O(1) ``StreamSession`` (raises ``StreamCapacityError`` if full)."""
        resolved_language = _validate_language(language)
        with self._lock:
            if self._closed:
                raise AnalysisClosedError("StreamingAnalyzer is closed.") from None
            if self._active_streams >= self._config.max_concurrent_streams:
                raise StreamCapacityError(
                    f"Maximum concurrent streams ({self._config.max_concurrent_streams}) reached."
                ) from None
            self._active_streams += 1
        try:
            return StreamSession(self, language=resolved_language)
        except BaseException:
            self._release_stream()
            raise

    def _release_stream(self) -> None:
        with self._lock:
            if self._active_streams > 0:
                self._active_streams -= 1

    def close(self) -> None:
        """Close the analyzer and release ONNX sessions idempotently."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._encoder.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


__all__ = [
    "StreamSession",
    "StreamingAnalyzer",
    "validate_stream_config",
]
