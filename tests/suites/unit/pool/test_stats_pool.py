"""Tests for temporal pooling statistics and strategy selection."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest

from ser._internal import pool
from ser._internal.repr import EncodedSequence, PoolingWindow


@pytest.fixture
def encoded() -> EncodedSequence:
    return EncodedSequence(
        embeddings=np.array([[1.0, -2.0], [5.0, 10.0], [-3.0, 4.0]], dtype=np.float32),
        frame_start_seconds=np.array([0.0, 1.0, 2.0], dtype=np.float64),
        frame_end_seconds=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        backend_id="test",
    )


def test_mean_std_pool_legacy_values(encoded: EncodedSequence) -> None:
    windows = [PoolingWindow(1.0, 3.0), PoolingWindow(0.0, 2.0)]

    pooled = pool.mean_std_pool(encoded, windows)

    assert pooled.dtype == np.float64
    np.testing.assert_array_equal(pooled, [[1.0, 7.0, 4.0, 3.0], [3.0, 4.0, 2.0, 6.0]])


def test_enriched_pool_matches_numpy_on_overlapping_windows(encoded: EncodedSequence) -> None:
    windows = [PoolingWindow(0.25, 2.75), PoolingWindow(0.5, 2.0)]
    frames = encoded.embeddings.astype(np.float64)
    expected = []
    for selected in (frames, frames[:2]):
        p10, p90 = np.quantile(selected, (0.1, 0.9), axis=0)
        expected.append(np.concatenate((selected.mean(axis=0), selected.std(axis=0), p10, p90)))

    pooled = pool.mean_std_q10_q90_pool(encoded, windows)

    assert pooled.dtype == np.float64
    np.testing.assert_array_equal(pooled, expected)


def test_enriched_pool_single_frame_has_zero_std(encoded: EncodedSequence) -> None:
    pooled = pool.mean_std_q10_q90_pool(encoded, [PoolingWindow(1.0, 2.0)])

    assert pooled.dtype == np.float64
    np.testing.assert_array_equal(pooled, [[5.0, 10.0, 0.0, 0.0, 5.0, 10.0, 5.0, 10.0]])


def test_enriched_pool_returns_empty_float64_matrix(encoded: EncodedSequence) -> None:
    pooled = pool.mean_std_q10_q90_pool(encoded, [])

    assert pooled.shape == (0, 8)
    assert pooled.dtype == np.float64


def test_enriched_pool_rejects_out_of_bounds_windows(encoded: EncodedSequence) -> None:
    with pytest.raises(ValueError, match="outside encoded sequence range"):
        pool.mean_std_q10_q90_pool(encoded, [PoolingWindow(0.0, 4.0)])


def test_pooling_strategies_is_immutable() -> None:
    assert isinstance(pool.POOLING_STRATEGIES, MappingProxyType)
    assert dict(pool.POOLING_STRATEGIES) == {
        "mean_std": (pool.mean_std_pool, 2),
        "mean_std_q10_q90": (pool.mean_std_q10_q90_pool, 4),
    }


def test_dispatch_defaults_to_legacy_pooling(encoded: EncodedSequence) -> None:
    windows = [PoolingWindow(0.25, 2.75)]

    np.testing.assert_array_equal(
        pool.pool_encoded_sequence(encoded, windows), pool.mean_std_pool(encoded, windows)
    )


@pytest.mark.parametrize(("strategy", "multiplier"), [("mean_std", 2), ("mean_std_q10_q90", 4)])
def test_dispatch_matches_registered_strategy(
    encoded: EncodedSequence, strategy: str, multiplier: int
) -> None:
    windows = [PoolingWindow(0.25, 2.75)]
    expected_pool, _ = pool.POOLING_STRATEGIES[strategy]

    pooled = pool.pool_encoded_sequence(encoded, windows, strategy=strategy)

    assert pooled.shape == (1, encoded.embeddings.shape[1] * multiplier)
    np.testing.assert_array_equal(pooled, expected_pool(encoded, windows))


@pytest.mark.parametrize(("strategy", "multiplier"), [("mean_std", 2), ("mean_std_q10_q90", 4)])
def test_pooled_feature_multiplier(strategy: str, multiplier: int) -> None:
    assert pool.pooled_feature_multiplier(strategy) == multiplier


def test_dispatch_rejects_unknown_strategy(encoded: EncodedSequence) -> None:
    with pytest.raises(ValueError, match="unknown"):
        pool.pool_encoded_sequence(encoded, [], strategy="unknown")


def test_pooled_feature_multiplier_rejects_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="unknown"):
        pool.pooled_feature_multiplier("unknown")


def test_resolve_pooling_strategy_defaults_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SER_POOLING_STRATEGY", raising=False)

    assert pool.resolve_pooling_strategy() == "mean_std"


@pytest.mark.parametrize("strategy", ["mean_std", "mean_std_q10_q90"])
def test_resolve_pooling_strategy_accepts_registered_name(
    monkeypatch: pytest.MonkeyPatch, strategy: str
) -> None:
    monkeypatch.setenv("SER_POOLING_STRATEGY", strategy)

    assert pool.resolve_pooling_strategy() == strategy


@pytest.mark.parametrize("strategy", ["", "  ", "unknown"])
def test_resolve_pooling_strategy_rejects_invalid_name(
    monkeypatch: pytest.MonkeyPatch, strategy: str
) -> None:
    monkeypatch.setenv("SER_POOLING_STRATEGY", strategy)

    with pytest.raises(ValueError, match="SER_POOLING_STRATEGY"):
        pool.resolve_pooling_strategy()
