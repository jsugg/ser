"""Pooled medium cache keys follow the pooling code and runtime; plans hash one cache mode."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from ser._internal.data.pooled_feature_cache import PooledFeatureCache
from ser._internal.models import medium_feature_dataset as medium
from ser._internal.models.medium_training_preparation import medium_embedding_cache
from ser._internal.models.training_orchestration import _cache_keys
from ser._internal.pool import mean_std_pool
from ser._internal.repr import EncodedSequence, PoolingWindow, XLSRBackend
from ser.config import AppConfig, reload_settings


class _Backend:
    backend_id = "hf_xlsr"

    def __init__(self) -> None:
        self.calls = 0

    def encode_sequence(self, audio: np.ndarray, sample_rate: int) -> EncodedSequence:
        self.calls += 1
        return EncodedSequence(
            np.array([[1.0, 2.0], [3.0, 5.0], [4.0, 7.0]], dtype=np.float32),
            np.array([0.0, 0.5, 1.0]),
            np.array([0.5, 1.0, 1.5]),
            self.backend_id,
        )


def _settings() -> AppConfig:
    settings = reload_settings()
    return replace(
        settings,
        medium_runtime=replace(
            settings.medium_runtime, pool_window_size_seconds=1.0, pool_window_stride_seconds=0.5
        ),
    )


def _variance(encoded: EncodedSequence, windows: Sequence[PoolingWindow]) -> np.ndarray:
    matrix = mean_std_pool(encoded, windows)
    middle = matrix.shape[1] // 2
    matrix[:, middle:] **= 2
    return matrix


def test_a_different_pooling_function_misses_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(
        medium, "read_canonical_audio", lambda **_: (np.ones(32, np.float32), 16_000)
    )
    backend = _Backend()
    cache = PooledFeatureCache(tmp_path / "cache")
    settings = _settings()

    plain = medium.pool_medium_sequence(
        audio_path=str(audio),
        backend=cast(XLSRBackend, backend),
        cache=cache,
        model_id="review@fixed",
        settings=settings,
    )
    varied = medium.pool_medium_sequence(
        audio_path=str(audio),
        backend=cast(XLSRBackend, backend),
        cache=cache,
        model_id="review@fixed",
        settings=settings,
        pool_features=_variance,
    )

    assert backend.calls == 2
    assert not np.array_equal(plain.features, varied.features)


def test_the_medium_cache_binds_the_graph_namespace_and_runtime_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SER_MEDIUM_POOLED_CACHE", "true")
    path = tmp_path / ("medium_embeddings_onnx_int8_" + "c" * 64)

    cache = medium_embedding_cache(path, dtype="float16")

    assert isinstance(cache, PooledFeatureCache)
    assert cache.encoder_identity == {"dtype": "float16", "namespace": path.name}


@pytest.mark.parametrize("pooled_mode", [False, True])
def test_a_prepared_plan_hashes_only_its_own_cache_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pooled_mode: bool
) -> None:
    monkeypatch.setenv("SER_MEDIUM_POOLED_CACHE", str(pooled_mode).lower())
    root = tmp_path / "medium_embeddings"
    frame = root / "hf_xlsr" / "model@rev" / "frame.npz"
    pooled = root / "pooled" / "hf_xlsr" / "model@rev" / "pooled.npz"
    for path in (frame, pooled):
        path.parent.mkdir(parents=True)
        path.write_bytes(path.name.encode())

    keys = _cache_keys(cast(AppConfig, SimpleNamespace(tmp_folder=tmp_path)), "medium_embeddings")

    assert [key.split(":")[0] for key in keys] == [
        str((pooled if pooled_mode else frame).relative_to(root))
    ]
