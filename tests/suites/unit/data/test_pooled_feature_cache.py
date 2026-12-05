"""Pooled medium feature cache: keys, exact round trip and recovery."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import ser._internal.data.pooled_feature_cache as pooled_module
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
    cache: PooledFeatureCache,
    audio: Path,
    compute: object,
    size: float = 1.0,
    *,
    stride: float | None = None,
    pooling: str = "mean_std_pool/v1",
    audio_form: str = "canonical",
    start: float | None = None,
    duration: float | None = None,
) -> tuple[PooledFeatures, bool]:
    return cache.get_or_compute_pooled(
        audio_path=str(audio),
        backend_id="hf_xlsr",
        model_id=MODEL_ID,
        frame_size_seconds=size,
        frame_stride_seconds=size if stride is None else stride,
        start_seconds=start,
        duration_seconds=duration,
        audio_form=audio_form,
        pooling=pooling,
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


_BASE_IDENTITY = {"namespace": "medium_embeddings_onnx_int8_" + "a" * 64, "dtype": "float32"}


@pytest.mark.parametrize(
    ("factor", "identity", "options"),
    [
        ("pooling", _BASE_IDENTITY, {"pooling": "mean_variance/v2"}),
        ("window size below rounding", _BASE_IDENTITY, {"size": 1.0000004, "stride": 1.0}),
        ("window stride below rounding", _BASE_IDENTITY, {"size": 1.0, "stride": 1.0000004}),
        ("canonical audio version", _BASE_IDENTITY, {"audio_form": "canonical-8k-mono"}),
        ("encoder dtype", {**_BASE_IDENTITY, "dtype": "float16"}, {}),
        (
            "graph digest",
            {**_BASE_IDENTITY, "namespace": "medium_embeddings_onnx_int8_" + "b" * 64},
            {},
        ),
    ],
)
def test_every_factor_of_the_pooled_features_is_part_of_the_key(
    tmp_path: Path, factor: str, identity: dict[str, str], options: dict[str, object]
) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    _lookup(PooledFeatureCache(tmp_path / "cache", encoder_identity=_BASE_IDENTITY), audio, _pooled)

    _, hit = _lookup(
        PooledFeatureCache(tmp_path / "cache", encoder_identity=identity),
        audio,
        _pooled,
        **options,  # type: ignore[arg-type]
    )

    assert hit is False, factor


@pytest.mark.parametrize(
    "features",
    [np.empty((0, 8)), np.array([[np.nan] * 8, [0.0] * 8]), np.full((2, 8), np.inf)],
    ids=["empty", "nan", "inf"],
)
def test_an_entry_with_empty_or_non_finite_features_is_recomputed(
    tmp_path: Path, features: np.ndarray
) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    cache = PooledFeatureCache(tmp_path / "cache")
    _lookup(cache, audio, _pooled)
    (entry,) = (tmp_path / "cache").rglob("*.npz")
    with np.load(entry) as payload:
        stored = {name: payload[name] for name in payload.files}
    rows = len(features)
    stored.update(
        features=features.astype(np.float64),
        window_start_seconds=np.arange(rows, dtype=np.float64),
        window_end_seconds=np.arange(rows, dtype=np.float64) + 1.0,
    )
    with entry.open("wb") as handle:
        np.savez_compressed(handle, **stored)

    pooled, hit = _lookup(cache, audio, _pooled)

    assert hit is False
    assert pooled.features.tobytes() == _pooled().features.tobytes()


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"start": 0.0000312499}, {"start": 0.0000312501}),
        ({"start": 0.0, "duration": 0.5000312499}, {"start": 0.0, "duration": 0.5000312501}),
        ({"start": None}, {"start": 0.0}),
        ({"duration": None}, {"start": 0.0, "duration": 0.5}),
    ],
    ids=["start", "duration", "start-none", "duration-none"],
)
def test_the_exact_segment_is_part_of_the_key(
    tmp_path: Path, first: dict[str, float | None], second: dict[str, float | None]
) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    cache = PooledFeatureCache(tmp_path / "cache")
    _lookup(cache, audio, _pooled, **first)  # type: ignore[arg-type]

    _, hit = _lookup(cache, audio, _pooled, **second)  # type: ignore[arg-type]

    assert hit is False


def test_a_canonical_audio_revision_bump_misses_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    cache = PooledFeatureCache(tmp_path / "cache")
    _lookup(cache, audio, _pooled)
    monkeypatch.setattr(
        pooled_module, "CANONICAL_AUDIO_REVISION", pooled_module.CANONICAL_AUDIO_REVISION + 1
    )

    _, hit = _lookup(cache, audio, _pooled)

    assert hit is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("features", np.empty((0, 8))),
        ("features", np.empty((3, 0))),
        ("sequence_end_seconds", np.float64(np.nan)),
        ("sequence_end_seconds", np.float64(np.inf)),
        ("sequence_end_seconds", np.float64(-1.0)),
        ("window_start_seconds", np.array([0.0, np.nan, 2.0])),
        ("window_start_seconds", np.array([0.0, np.inf, 2.0])),
        ("window_end_seconds", np.array([1.0, np.nan, 3.0])),
        ("window_end_seconds", np.array([1.0, np.inf, 3.0])),
        ("window_end_seconds", np.array([1.0, 0.5, 3.0])),
        ("window_start_seconds", np.array([0.0, 1.0, 2.0], dtype=np.float32)),
        ("window_end_seconds", np.array([1.0, 2.0, 3.0], dtype=np.float32)),
        ("sequence_end_seconds", np.float32(3.0)),
        pytest.param(
            "sequence_end_seconds",
            np.longdouble(3.0),
            marks=pytest.mark.skipif(
                np.dtype(np.longdouble) == np.dtype(np.float64),
                reason="long double is float64 on this platform",
            ),
        ),
    ],
    ids=[
        "rows-0",
        "width-0",
        "end-nan",
        "end-inf",
        "end-negative",
        "start-nan",
        "start-inf",
        "stop-nan",
        "stop-inf",
        "stop-before-start",
        "start-not-float64",
        "stop-not-float64",
        "end-not-float64",
        "end-wider-than-float64",
    ],
)
def test_an_invalid_stored_field_is_recomputed_and_overwritten(
    tmp_path: Path, field: str, value: np.ndarray
) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    cache = PooledFeatureCache(tmp_path / "cache")
    _lookup(cache, audio, _pooled)
    (entry,) = (tmp_path / "cache").rglob("*.npz")
    with np.load(entry) as payload:
        stored = {name: payload[name] for name in payload.files}
    stored[field] = value
    if field == "features":
        rows = value.shape[0]
        stored["window_start_seconds"] = np.arange(rows, dtype=np.float64)
        stored["window_end_seconds"] = np.arange(rows, dtype=np.float64) + 1.0
    with entry.open("wb") as handle:
        np.savez_compressed(handle, **stored)

    pooled, hit = _lookup(cache, audio, _pooled)
    reread, rehit = _lookup(cache, audio, _pooled)

    assert (hit, rehit) == (False, True)
    assert pooled.features.tobytes() == reread.features.tobytes() == _pooled().features.tobytes()


def test_two_cold_writers_of_one_key_both_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"audio")
    both_writing = threading.Barrier(2, timeout=10)
    savez = np.savez_compressed

    def write_together(*args: Any, **kwargs: Any) -> None:
        savez(*args, **kwargs)
        both_writing.wait()

    monkeypatch.setattr(np, "savez_compressed", write_together)
    outcomes: list[object] = []

    def writer() -> None:
        try:
            outcomes.append(_lookup(PooledFeatureCache(tmp_path / "cache"), audio, _pooled)[1])
        except Exception as error:  # noqa: BLE001
            outcomes.append(error)

    threads = [threading.Thread(target=writer) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    monkeypatch.setattr(np, "savez_compressed", savez)

    assert outcomes == [False, False]
    pooled, hit = _lookup(PooledFeatureCache(tmp_path / "cache"), audio, _pooled)
    assert hit is True
    assert pooled.features.tobytes() == _pooled().features.tobytes()
    assert sorted(path.suffix for path in (tmp_path / "cache").rglob("*.*")) == [".npz"]
