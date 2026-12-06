"""Deterministic statistics pooling helpers for encoded frame sequences."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ser._internal.repr import EncodedSequence, PoolingWindow, overlap_frame_mask

type PooledFeatureMatrix = NDArray[np.float64]
type _PoolingStrategy = tuple[
    Callable[[EncodedSequence, Sequence[PoolingWindow]], PooledFeatureMatrix], int
]

_DEFAULT_POOLING_STRATEGY = "mean_std"
_POOLING_STRATEGY_ENV = "SER_POOLING_STRATEGY"


def mean_std_pool(
    encoded: EncodedSequence,
    windows: Sequence[PoolingWindow],
) -> PooledFeatureMatrix:
    """Pools encoded frames into mean+std feature vectors for each window.

    Args:
        encoded: Encoded frame sequence.
        windows: Temporal windows to pool.

    Returns:
        Matrix of shape `(len(windows), feature_dim * 2)`.

    Raises:
        ValueError: If a window is outside encoded bounds or overlaps no frames.
    """
    feature_dim = int(encoded.embeddings.shape[1])
    if not windows:
        return np.empty((0, feature_dim * 2), dtype=np.float64)

    pooled_rows: list[NDArray[np.float64]] = []
    for window in windows:
        mask = overlap_frame_mask(encoded, window)
        selected = np.asarray(encoded.embeddings[mask], dtype=np.float64)
        mean_vector = selected.mean(axis=0)
        std_vector = selected.std(axis=0)
        pooled_rows.append(np.concatenate((mean_vector, std_vector), axis=0))

    return np.vstack(pooled_rows).astype(np.float64, copy=False)


def mean_std_q10_q90_pool(
    encoded: EncodedSequence,
    windows: Sequence[PoolingWindow],
) -> PooledFeatureMatrix:
    """Pool each window into per-feature mean, standard deviation, p10, and p90."""
    feature_dim = int(encoded.embeddings.shape[1])
    pooled = np.empty((len(windows), feature_dim * 4), dtype=np.float64)
    for index, window in enumerate(windows):
        mask = overlap_frame_mask(encoded, window)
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
) -> PooledFeatureMatrix:
    """Pool an encoded sequence using a registered strategy."""
    pool, _ = _get_pooling_strategy(strategy)
    return pool(encoded, windows)


def pooled_feature_multiplier(strategy: str) -> int:
    """Return the number of statistics per input feature for a strategy."""
    _, multiplier = _get_pooling_strategy(strategy)
    return multiplier


def resolve_pooling_strategy() -> str:
    """Read and validate the pooling strategy configured in the environment."""
    strategy = os.getenv(_POOLING_STRATEGY_ENV, _DEFAULT_POOLING_STRATEGY)
    _get_pooling_strategy(strategy, setting=_POOLING_STRATEGY_ENV)
    return strategy
