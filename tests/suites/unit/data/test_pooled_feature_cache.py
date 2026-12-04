"""Pooled medium feature cache: keys, exact round trip and recovery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ser._internal.data.pooled_feature_cache import (
    PooledFeatureCache,
    PooledFeatures,
    pooled_cache_enabled,
)

MODEL_ID = "facebook/wav2vec2-xls-r-300m@rev"


def _pooled(backend_id: str = "hf_xlsr") -> PooledFeatures:
    rng = np.random.default_rng(7)
    return PooledFeatures(
        features=rng.normal(size=(3, 8)),
        window_start_seconds=np.array([0.0, 1.0, 2.0]),
        window_end_seconds=np.array([1.0, 2.0, 3.0]),
        sequence_end_seconds=2.98,
        backend_id=backend_id,
    )


def _lookup(
    cache: PooledFeatureCache, audio: Path, compute: object, size: float = 1.0
) -> tuple[PooledFeatures, bool]:
    return cache.get_or_compute_pooled(
        audio_path=str(audio),
        backend_id="hf_xlsr",
        model_id=MODEL_ID,
        frame_size_seconds=size,
        frame_stride_seconds=size,
        audio_form="canonical",
        compute=compute,  # type: ignore[arg-type]
    )


def test_a_hit_returns_the_computed_features_bit_for_bit(tmp_path: Path) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    cache = PooledFeatureCache(tmp_path / "cache")
    calls: list[int] = []

    def compute() -> PooledFeatures:
        calls.append(1)
        return _pooled()

    first, first_hit = _lookup(cache, audio, compute)
    second, second_hit = _lookup(cache, audio, compute)

    assert (first_hit, second_hit, len(calls)) == (False, True, 1)
    assert second.features.dtype == np.float64
    assert second.features.tobytes() == _pooled().features.tobytes()
    assert second.window_start_seconds.tobytes() == _pooled().window_start_seconds.tobytes()
    assert second.window_end_seconds.tobytes() == _pooled().window_end_seconds.tobytes()
    assert second.sequence_end_seconds == 2.98
    (entry,) = (tmp_path / "cache").rglob("*.npz")
    assert entry.relative_to(tmp_path / "cache").parts[0] == "pooled"


def test_the_window_policy_is_part_of_the_key(tmp_path: Path) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    cache = PooledFeatureCache(tmp_path / "cache")

    _lookup(cache, audio, _pooled, size=1.0)
    _, hit = _lookup(cache, audio, _pooled, size=0.5)

    assert hit is False
    assert len(list((tmp_path / "cache").rglob("*.npz"))) == 2


def test_an_unreadable_entry_is_recomputed(tmp_path: Path) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    cache = PooledFeatureCache(tmp_path / "cache")
    _lookup(cache, audio, _pooled)
    (entry,) = (tmp_path / "cache").rglob("*.npz")
    entry.write_bytes(b"not an archive")

    pooled, hit = _lookup(cache, audio, _pooled)

    assert hit is False
    assert pooled.features.tobytes() == _pooled().features.tobytes()


def test_a_computed_backend_must_match_the_key(tmp_path: Path) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")

    with pytest.raises(ValueError, match="backend"):
        _lookup(PooledFeatureCache(tmp_path / "cache"), audio, lambda: _pooled("other"))


@pytest.mark.parametrize(("value", "enabled"), [("", False), ("false", False), ("true", True)])
def test_the_pooled_cache_is_opt_in(
    monkeypatch: pytest.MonkeyPatch, value: str, enabled: bool
) -> None:
    monkeypatch.setenv("SER_MEDIUM_POOLED_CACHE", value)

    assert pooled_cache_enabled() is enabled
