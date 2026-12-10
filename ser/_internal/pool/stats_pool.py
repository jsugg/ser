"""Deterministic statistics pooling helpers for encoded frame sequences."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from types import MappingProxyType
from typing import Any, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from ser._internal.repr import EncodedSequence, PoolingWindow, overlap_frame_mask

type PooledFeatureMatrix = NDArray[np.float64]
type FrameActiveMask = NDArray[np.bool_]


class _PoolFunction(Protocol):
    def __call__(
        self,
        encoded: EncodedSequence,
        windows: Sequence[PoolingWindow],
        *,
        frame_active_mask: FrameActiveMask | None = None,
    ) -> PooledFeatureMatrix: ...


type _PoolingStrategy = tuple[_PoolFunction, int]

_DEFAULT_POOLING_STRATEGY = "mean_std"
_POOLING_STRATEGY_ENV = "SER_POOLING_STRATEGY"
_SILENCE_GATE_ENV = "SER_POOLING_SILENCE_GATE_DBFS"
_SILENCE_GATE_MIN_DBFS = -120.0
_SILENCE_GATE_MAX_DBFS = 0.0
_MIN_ACTIVE_FRAMES_PER_WINDOW = 2
_RMS_EPSILON = 1e-12


def speech_active_frame_mask(
    samples: NDArray[np.floating[Any]],
    sample_rate: int,
    encoded: EncodedSequence,
    *,
    threshold_dbfs: float = -60.0,
) -> FrameActiveMask:
    """Flag encoded frames whose source-audio RMS level reaches a dBFS threshold.

    Args:
        samples: Mono waveform aligned with the encoded frame timestamps.
        sample_rate: Waveform sample rate in Hz.
        encoded: Encoded frame sequence whose frames are evaluated.
        threshold_dbfs: Minimum frame RMS level, in dBFS, to count as active.

    Returns:
        Boolean mask of shape `(frame_count,)`; empty audio slices count as silent.

    Raises:
        ValueError: If samples are not a non-empty 1D array, the sample rate is not
            positive, the threshold is not finite, or the sequence has no frames.
    """
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("samples must be a non-empty 1D array.")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if not math.isfinite(threshold_dbfs):
        raise ValueError("threshold_dbfs must be a finite number.")
    frame_count = int(encoded.embeddings.shape[0])
    if frame_count <= 0:
        raise ValueError("encoded must contain at least one frame.")

    signal = np.asarray(samples, dtype=np.float64)
    sample_count = int(signal.size)
    rms_dbfs = np.empty(frame_count, dtype=np.float64)
    for index in range(frame_count):
        start = min(
            max(int(round(float(encoded.frame_start_seconds[index]) * sample_rate)), 0),
            sample_count,
        )
        end = min(
            max(int(round(float(encoded.frame_end_seconds[index]) * sample_rate)), 0),
            sample_count,
        )
        segment = signal[start:end]
        rms = float(np.sqrt(np.mean(segment**2))) if segment.size else 0.0
        rms_dbfs[index] = 20.0 * np.log10(rms + _RMS_EPSILON)
    return np.asarray(rms_dbfs >= threshold_dbfs, dtype=np.bool_)


def resolve_silence_gate_dbfs() -> float | None:
    """Read the opt-in pooling silence gate threshold from the environment.

    Returns:
        Threshold in dBFS, or `None` when the gate is unset or empty (disabled).

    Raises:
        ValueError: If the value is not a finite float within `[-120.0, 0.0]`.
    """
    raw = os.getenv(_SILENCE_GATE_ENV, "")
    if not raw:
        return None
    try:
        threshold = float(raw)
    except ValueError:
        raise ValueError(f"Invalid {_SILENCE_GATE_ENV} {raw!r}: expected a float.") from None
    if not math.isfinite(threshold) or not (
        _SILENCE_GATE_MIN_DBFS <= threshold <= _SILENCE_GATE_MAX_DBFS
    ):
        raise ValueError(
            f"Invalid {_SILENCE_GATE_ENV} {raw!r}: expected a finite value in "
            f"[{_SILENCE_GATE_MIN_DBFS}, {_SILENCE_GATE_MAX_DBFS}]."
        )
    return threshold


def _validate_frame_active_mask(
    encoded: EncodedSequence, frame_active_mask: FrameActiveMask | None
) -> None:
    if frame_active_mask is None:
        return
    expected_shape = (int(encoded.embeddings.shape[0]),)
    if frame_active_mask.shape != expected_shape:
        raise ValueError(
            f"frame_active_mask shape {frame_active_mask.shape} must equal {expected_shape}."
        )
    if frame_active_mask.dtype != np.bool_:
        raise ValueError("frame_active_mask must have boolean dtype.")


def _window_frame_mask(
    encoded: EncodedSequence,
    window: PoolingWindow,
    frame_active_mask: FrameActiveMask | None,
) -> NDArray[np.bool_]:
    mask = overlap_frame_mask(encoded, window)
    if frame_active_mask is None:
        return mask
    gated = np.logical_and(mask, frame_active_mask)
    # Too few active frames (e.g. an all-silent window): keep every overlapping frame.
    if int(np.count_nonzero(gated)) < _MIN_ACTIVE_FRAMES_PER_WINDOW:
        return mask
    return gated


def mean_std_pool(
    encoded: EncodedSequence,
    windows: Sequence[PoolingWindow],
    *,
    frame_active_mask: FrameActiveMask | None = None,
) -> PooledFeatureMatrix:
    """Pools encoded frames into mean+std feature vectors for each window.

    Args:
        encoded: Encoded frame sequence.
        windows: Temporal windows to pool.
        frame_active_mask: Optional per-frame activity mask; when given, each window
            pools only its active frames unless fewer than two overlap it.

    Returns:
        Matrix of shape `(len(windows), feature_dim * 2)`.

    Raises:
        ValueError: If a window is outside encoded bounds or overlaps no frames, or
            the activity mask shape or dtype is invalid.
    """
    _validate_frame_active_mask(encoded, frame_active_mask)
    feature_dim = int(encoded.embeddings.shape[1])
    if not windows:
        return np.empty((0, feature_dim * 2), dtype=np.float64)

    pooled_rows: list[NDArray[np.float64]] = []
    for window in windows:
        mask = _window_frame_mask(encoded, window, frame_active_mask)
        selected = np.asarray(encoded.embeddings[mask], dtype=np.float64)
        mean_vector = selected.mean(axis=0)
        std_vector = selected.std(axis=0)
        pooled_rows.append(np.concatenate((mean_vector, std_vector), axis=0))

    return np.vstack(pooled_rows).astype(np.float64, copy=False)


def mean_std_q10_q90_pool(
    encoded: EncodedSequence,
    windows: Sequence[PoolingWindow],
    *,
    frame_active_mask: FrameActiveMask | None = None,
) -> PooledFeatureMatrix:
    """Pool each window into per-feature mean, standard deviation, p10, and p90.

    `frame_active_mask` gates frames exactly as in `mean_std_pool`.
    """
    _validate_frame_active_mask(encoded, frame_active_mask)
    feature_dim = int(encoded.embeddings.shape[1])
    pooled = np.empty((len(windows), feature_dim * 4), dtype=np.float64)
    for index, window in enumerate(windows):
        mask = _window_frame_mask(encoded, window, frame_active_mask)
        selected = np.asarray(encoded.embeddings[mask], dtype=np.float64)
        p10, p90 = np.quantile(selected, (0.1, 0.9), axis=0)
        pooled[index] = np.concatenate((selected.mean(axis=0), selected.std(axis=0), p10, p90))
    return pooled


POOLING_STRATEGIES: Final[MappingProxyType[str, _PoolingStrategy]] = MappingProxyType(
    {"mean_std": (mean_std_pool, 2), "mean_std_q10_q90": (mean_std_q10_q90_pool, 4)}
)


def _get_pooling_strategy(strategy: str, *, setting: str = "pooling strategy") -> _PoolingStrategy:
    try:
        return POOLING_STRATEGIES[strategy]
    except KeyError:
        raise ValueError(
            f"Invalid {setting} {strategy!r}. Choose from {', '.join(POOLING_STRATEGIES)}."
        ) from None


def pool_encoded_sequence(
    encoded: EncodedSequence,
    windows: Sequence[PoolingWindow],
    *,
    strategy: str = _DEFAULT_POOLING_STRATEGY,
    frame_active_mask: FrameActiveMask | None = None,
) -> PooledFeatureMatrix:
    """Pool an encoded sequence using a registered strategy and optional frame gate."""
    pool, _ = _get_pooling_strategy(strategy)
    return pool(encoded, windows, frame_active_mask=frame_active_mask)


def pooled_feature_multiplier(strategy: str) -> int:
    """Return the number of statistics per input feature for a strategy."""
    _, multiplier = _get_pooling_strategy(strategy)
    return multiplier


def resolve_pooling_strategy() -> str:
    """Read and validate the pooling strategy configured in the environment."""
    strategy = os.getenv(_POOLING_STRATEGY_ENV, _DEFAULT_POOLING_STRATEGY)
    _get_pooling_strategy(strategy, setting=_POOLING_STRATEGY_ENV)
    return strategy
