"""Tests for temporal pooling statistics and strategy selection."""

from __future__ import annotations

from collections.abc import Callable
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ser._internal import pool
from ser._internal.pool import stats_pool
from ser._internal.repr import EncodedSequence, PoolingWindow

_SAMPLE_RATE = 16_000
_FRAME_SECONDS = 0.02

type _PoolFn = Callable[..., NDArray[np.float64]]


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


def _silence_sine_silence() -> tuple[np.ndarray, EncodedSequence]:
    silence = np.zeros(_SAMPLE_RATE, dtype=np.float64)
    tone_time = np.arange(_SAMPLE_RATE, dtype=np.float64) / _SAMPLE_RATE
    tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * tone_time)
    samples = np.concatenate((silence, tone, silence))
    frame_count = round(3.0 / _FRAME_SECONDS)
    starts = np.arange(frame_count, dtype=np.float64) * _FRAME_SECONDS
    embeddings = np.random.default_rng(7).normal(size=(frame_count, 3)).astype(np.float32)
    encoded = EncodedSequence(
        embeddings=embeddings,
        frame_start_seconds=starts,
        frame_end_seconds=starts + _FRAME_SECONDS,
        backend_id="test",
    )
    return samples, encoded


@pytest.mark.parametrize("pool_fn", [stats_pool.mean_std_pool, stats_pool.mean_std_q10_q90_pool])
def test_frame_active_mask_none_is_bit_exact(encoded: EncodedSequence, pool_fn: _PoolFn) -> None:
    windows = [PoolingWindow(0.25, 2.75), PoolingWindow(0.0, 2.0), PoolingWindow(1.0, 2.0)]

    np.testing.assert_array_equal(
        pool_fn(encoded, windows, frame_active_mask=None), pool_fn(encoded, windows)
    )


@pytest.mark.parametrize("strategy", ["mean_std", "mean_std_q10_q90"])
def test_dispatch_forwards_frame_active_mask(encoded: EncodedSequence, strategy: str) -> None:
    windows = [PoolingWindow(0.0, 3.0)]
    active = np.array([True, False, True])
    expected_pool, _ = pool.POOLING_STRATEGIES[strategy]

    np.testing.assert_array_equal(
        pool.pool_encoded_sequence(encoded, windows, strategy=strategy, frame_active_mask=active),
        expected_pool(encoded, windows, frame_active_mask=active),
    )


def test_speech_active_frame_mask_selects_only_tone_frames() -> None:
    samples, encoded = _silence_sine_silence()

    active = stats_pool.speech_active_frame_mask(
        samples, _SAMPLE_RATE, encoded, threshold_dbfs=-60.0
    )

    assert active.dtype == np.bool_
    expected = (encoded.frame_start_seconds >= 1.0 - 1e-9) & (
        encoded.frame_end_seconds <= 2.0 + 1e-9
    )
    np.testing.assert_array_equal(active, expected)


@pytest.mark.parametrize("pool_fn", [stats_pool.mean_std_pool, stats_pool.mean_std_q10_q90_pool])
def test_silence_gate_is_invariant_to_low_level_dither(pool_fn: _PoolFn) -> None:
    samples, encoded = _silence_sine_silence()
    dither_rms = 10.0 ** (-90.0 / 20.0)
    noise = np.random.default_rng(11).normal(scale=dither_rms, size=samples.size)
    dithered = samples.copy()
    dithered[:_SAMPLE_RATE] += noise[:_SAMPLE_RATE]
    dithered[2 * _SAMPLE_RATE :] += noise[2 * _SAMPLE_RATE :]
    windows = [PoolingWindow(0.0, 3.0)]

    clean_mask = stats_pool.speech_active_frame_mask(samples, _SAMPLE_RATE, encoded)
    dithered_mask = stats_pool.speech_active_frame_mask(dithered, _SAMPLE_RATE, encoded)
    clean = pool_fn(encoded, windows, frame_active_mask=clean_mask)
    gated = pool_fn(encoded, windows, frame_active_mask=dithered_mask)

    np.testing.assert_array_equal(gated, clean)
    tone_only = EncodedSequence(
        embeddings=encoded.embeddings[clean_mask],
        frame_start_seconds=encoded.frame_start_seconds[clean_mask],
        frame_end_seconds=encoded.frame_end_seconds[clean_mask],
        backend_id="test",
    )
    np.testing.assert_array_equal(gated, pool_fn(tone_only, [PoolingWindow(1.0, 2.0)]))


@pytest.mark.parametrize("pool_fn", [stats_pool.mean_std_pool, stats_pool.mean_std_q10_q90_pool])
@pytest.mark.parametrize(
    "window", [PoolingWindow(0.0, 0.5), PoolingWindow(0.5, 1.02)], ids=["silent", "one-active"]
)
def test_silence_gate_falls_back_when_window_lacks_active_frames(
    pool_fn: _PoolFn, window: PoolingWindow
) -> None:
    samples, encoded = _silence_sine_silence()
    active = stats_pool.speech_active_frame_mask(samples, _SAMPLE_RATE, encoded)

    pooled = pool_fn(encoded, [window], frame_active_mask=active)

    assert np.all(np.isfinite(pooled))
    np.testing.assert_array_equal(pooled, pool_fn(encoded, [window]))


@pytest.mark.parametrize(
    "mask",
    [np.array([True, False]), np.array([1, 0, 1], dtype=np.int64)],
    ids=["shape", "dtype"],
)
def test_frame_active_mask_rejects_invalid_mask(
    encoded: EncodedSequence, mask: NDArray[Any]
) -> None:
    with pytest.raises(ValueError, match="frame_active_mask"):
        stats_pool.mean_std_pool(encoded, [PoolingWindow(0.0, 3.0)], frame_active_mask=mask)


@pytest.mark.parametrize(
    ("samples", "sample_rate", "threshold", "match"),
    [
        (np.zeros((2, 2)), 16_000, -60.0, "samples"),
        (np.zeros(0), 16_000, -60.0, "samples"),
        (np.zeros(10), 0, -60.0, "sample_rate"),
        (np.zeros(10), 16_000, float("nan"), "threshold_dbfs"),
    ],
)
def test_speech_active_frame_mask_rejects_invalid_inputs(
    encoded: EncodedSequence,
    samples: np.ndarray,
    sample_rate: int,
    threshold: float,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        stats_pool.speech_active_frame_mask(samples, sample_rate, encoded, threshold_dbfs=threshold)


def test_speech_active_frame_mask_treats_frames_beyond_audio_as_silent(
    encoded: EncodedSequence,
) -> None:
    samples = np.full(10, 0.5)

    active = stats_pool.speech_active_frame_mask(samples, 10, encoded)

    np.testing.assert_array_equal(active, [True, False, False])


@pytest.mark.parametrize("raw", [None, ""])
def test_resolve_silence_gate_disabled_by_default(
    monkeypatch: pytest.MonkeyPatch, raw: str | None
) -> None:
    if raw is None:
        monkeypatch.delenv("SER_POOLING_SILENCE_GATE_DBFS", raising=False)
    else:
        monkeypatch.setenv("SER_POOLING_SILENCE_GATE_DBFS", raw)

    assert stats_pool.resolve_silence_gate_dbfs() is None


def test_resolve_silence_gate_parses_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SER_POOLING_SILENCE_GATE_DBFS", "-60")

    assert stats_pool.resolve_silence_gate_dbfs() == -60.0


@pytest.mark.parametrize("raw", ["loud", "nan", "inf", "10.0", "-200.0"])
def test_resolve_silence_gate_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("SER_POOLING_SILENCE_GATE_DBFS", raw)

    with pytest.raises(ValueError, match="SER_POOLING_SILENCE_GATE_DBFS"):
        stats_pool.resolve_silence_gate_dbfs()
