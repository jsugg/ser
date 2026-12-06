"""Disk-backed cache of pooled medium window features, an opt-in alternative to frames."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from ser._internal.data.embedding_cache import EmbeddingCache

POOLED_CACHE_ENV: Final = "SER_MEDIUM_POOLED_CACHE"
POOLING_ID: Final = "mean_std_pool/v1"
# Bump by hand when decoding, channel mixing, sample slicing or resampling changes; see
# docs/training-readiness.md for what this does not cover.
CANONICAL_AUDIO_REVISION: Final = 1


def pooled_cache_enabled() -> bool:
    """Whether ``SER_MEDIUM_POOLED_CACHE`` opts medium training into the pooled cache."""
    value = os.getenv(POOLED_CACHE_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class PooledFeatures:
    """Pooled window features of one clip and the spans they came from."""

    features: NDArray[np.float64]
    window_start_seconds: NDArray[np.float64]
    window_end_seconds: NDArray[np.float64]
    sequence_end_seconds: float
    backend_id: str


class PooledFeatureCache(EmbeddingCache):
    """Stores the pooled windows the medium head consumes instead of encoder frames.

    Entries use the frame cache's key (audio digest, backend, model, window size and
    stride, segment, audio form) extended by the pooling code, the exact window size and
    stride, and ``encoder_identity`` (such as the graph-bound namespace and the runtime
    dtype), under ``pooled/`` in the same namespace.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        encoder_identity: Mapping[str, str] | None = None,
        read_only: bool = False,
    ) -> None:
        if read_only:
            self._cache_dir = cache_dir
        else:
            super().__init__(cache_dir)
        self.read_only = read_only
        self.encoder_identity = dict(sorted((encoder_identity or {}).items()))

    def get_or_compute_pooled(
        self,
        *,
        audio_path: str,
        backend_id: str,
        model_id: str,
        frame_size_seconds: float,
        frame_stride_seconds: float,
        start_seconds: float | None = None,
        duration_seconds: float | None = None,
        audio_form: str | None = None,
        pooling: str,
        compute: Callable[[], PooledFeatures],
    ) -> tuple[PooledFeatures, bool]:
        """Returns cached pooled features and whether they were a cache hit."""
        source_path = Path(audio_path).expanduser()
        if not source_path.exists():
            raise FileNotFoundError(f"Audio file not found for embedding cache: {audio_path}")
        path = self._pooled_entry_path(
            source_path=source_path,
            backend_id=backend_id,
            model_id=model_id,
            frame_size_seconds=frame_size_seconds,
            frame_stride_seconds=frame_stride_seconds,
            start_seconds=start_seconds,
            duration_seconds=duration_seconds,
            audio_form=audio_form,
            pooling=pooling,
        )
        if self.read_only:
            try:
                pooled = _read(path)
            except (BadZipFile, KeyError, ValueError) as error:
                raise ValueError(f"Pooled feature cache entry is invalid: {path}") from error
            if pooled.backend_id != backend_id:
                raise ValueError(f"Pooled feature cache backend mismatch: {path}")
            return pooled, True
        if path.exists():
            try:
                pooled = _read(path)
            except Exception:
                path.unlink(missing_ok=True)
            else:
                if pooled.backend_id == backend_id:
                    return pooled, True
                path.unlink(missing_ok=True)
        pooled = compute()
        if pooled.backend_id != backend_id:
            raise ValueError(
                "Computed embedding backend does not match cache key backend. "
                f"Expected {backend_id!r}, got {pooled.backend_id!r}."
            )
        _write(path, pooled)
        return pooled, False

    def _pooled_entry_path(
        self,
        *,
        source_path: Path,
        backend_id: str,
        model_id: str,
        frame_size_seconds: float,
        frame_stride_seconds: float,
        start_seconds: float | None,
        duration_seconds: float | None,
        audio_form: str | None,
        pooling: str,
    ) -> Path:
        frame_key = self._cache_key(
            source_path=source_path,
            backend_id=backend_id,
            model_id=model_id,
            frame_size_seconds=frame_size_seconds,
            frame_stride_seconds=frame_stride_seconds,
            start_seconds=start_seconds,
            duration_seconds=duration_seconds,
            audio_form=audio_form,
        )
        binding: dict[str, object] = {
            "frame_key": frame_key,
            "pooling": pooling,
            "window": [float(frame_size_seconds).hex(), float(frame_stride_seconds).hex()],
            "segment": [_exact(start_seconds), _exact(duration_seconds)],
            "canonical_audio_revision": CANONICAL_AUDIO_REVISION,
            "encoder": self.encoder_identity,
        }
        key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        return (
            self._cache_dir
            / "pooled"
            / backend_id
            / model_id.replace("/", "__").replace(" ", "_")
            / f"{key}.npz"
        )


def _exact(value: float | None) -> str | None:
    return None if value is None else float(value).hex()


def _read(path: Path) -> PooledFeatures:
    with np.load(path, allow_pickle=False) as payload:
        features = np.asarray(payload["features"])
        starts = np.asarray(payload["window_start_seconds"])
        ends = np.asarray(payload["window_end_seconds"])
        sequence_end = np.asarray(payload["sequence_end_seconds"])
        backend = np.asarray(payload["backend_id"])
    if (
        any(a.dtype != np.float64 for a in (features, starts, ends, sequence_end))
        or features.ndim != 2
        or starts.shape != (features.shape[0],)
        or ends.shape != starts.shape
        or sequence_end.ndim != 0
        or backend.ndim != 0
    ):
        raise ValueError("Pooled feature cache entry is invalid.")
    if (
        features.shape[0] == 0
        or features.shape[1] == 0
        or not np.isfinite(features).all()
        or not np.isfinite(starts).all()
        or not np.isfinite(ends).all()
        or not np.isfinite(sequence_end)
        or float(sequence_end) < 0.0
        or bool((ends < starts).any())
    ):
        raise ValueError("Pooled feature cache entry has no, non-finite or inverted values.")
    return PooledFeatures(
        features=features,
        window_start_seconds=starts,
        window_end_seconds=ends,
        sequence_end_seconds=float(sequence_end),
        backend_id=str(backend.item()),
    )


def _write(path: Path, pooled: PooledFeatures) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp", delete=False
    ) as reserved:
        tmp_path = Path(reserved.name)
    try:
        with tmp_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                features=np.asarray(pooled.features, dtype=np.float64),
                window_start_seconds=np.asarray(pooled.window_start_seconds, dtype=np.float64),
                window_end_seconds=np.asarray(pooled.window_end_seconds, dtype=np.float64),
                sequence_end_seconds=np.asarray(pooled.sequence_end_seconds, dtype=np.float64),
                backend_id=np.asarray(pooled.backend_id, dtype=np.str_),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
