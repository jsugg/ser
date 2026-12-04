"""Feature-runtime selector and cache-encoding helpers for profile training."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from ser._internal.analysis.audio_input import DecodedAudio, canonicalize, decode_file
from ser._internal.data import EmbeddingCache
from ser._internal.data.embedding_cache import EmbeddingCacheEntry
from ser._internal.repr import EncodedSequence, FeatureBackend
from ser._internal.repr.runtime_policy import resolve_feature_runtime_policy
from ser._internal.utils.audio_utils import (
    CANONICAL_SAMPLE_RATE,
    AudioDecodeError,
    read_audio_file,
    reject_git_lfs_pointer,
)
from ser._internal.utils.numerical import import_numerical
from ser.config import AppConfig, ProfileRuntimeConfig

if TYPE_CHECKING:
    import librosa
else:
    librosa = import_numerical("librosa")


class ReadAudioFile(Protocol):
    """Callable contract for loading one audio segment from disk."""

    def __call__(
        self,
        file_path: str,
        *,
        start_seconds: float | None = None,
        duration_seconds: float | None = None,
    ) -> tuple[NDArray[np.float32], int]: ...


MEDIUM_AUDIO_FORM: Final[str] = "canonical-16k-mono"


def _decode_with_fallback(path: Path) -> DecodedAudio:
    """Decodes media the primary decoder cannot read, keeping native channels and rate.

    librosa tries soundfile, then audioread (ffmpeg, GStreamer or Core Audio, whichever is
    installed), as the earlier medium reader did. A RIFF file the primary decoder refused is
    damaged and stays refused.
    """
    with path.open("rb") as stream:
        if stream.read(4) in (b"RIFF", b"RIFX"):
            raise AudioDecodeError(f"Audio file could not be decoded: {path}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            samples, rate = librosa.load(path, sr=None, mono=False)
    except Exception as err:
        raise AudioDecodeError(f"Audio file could not be decoded: {path}") from err
    frames_first = np.asarray(samples, dtype=np.float32).T
    if frames_first.size == 0:
        raise AudioDecodeError(f"Audio file could not be decoded: {path}")
    return DecodedAudio(np.ascontiguousarray(frames_first), int(rate))


def read_canonical_audio(
    file_path: str,
    *,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
) -> tuple[NDArray[np.float32], int]:
    """Decodes a file, cuts the segment at the native rate, then converts it to 16 kHz mono.

    The same steps and converter as fast training and analysis, so every profile sees
    the same samples for the same file.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    if not path.is_file():
        raise OSError(f"Path is not a regular file: {file_path}")
    reject_git_lfs_pointer(path)
    decoded = decode_file(path, max_duration_s=float("inf"))
    if not isinstance(decoded, DecodedAudio):
        decoded = _decode_with_fallback(path)
    rate = decoded.sample_rate_hz
    first = round((start_seconds or 0.0) * rate)
    stop = None if duration_seconds is None else first + round(duration_seconds * rate)
    canonical = canonicalize(DecodedAudio(decoded.samples[first:stop], rate))
    return np.asarray(canonical.samples, dtype=np.float32), CANONICAL_SAMPLE_RATE


class RuntimePolicyLike(Protocol):
    """Resolved runtime-policy contract used by selector helpers."""

    @property
    def device(self) -> str: ...

    @property
    def dtype(self) -> str: ...

    @property
    def reason(self) -> str: ...


def resolve_profile_runtime_selectors(
    *,
    backend_id: str,
    settings: AppConfig,
    logger: logging.Logger,
    resolve_policy: Callable[..., RuntimePolicyLike] = resolve_feature_runtime_policy,
) -> tuple[str, str]:
    """Resolves backend-aware runtime selectors for feature extraction."""
    backend_override_device: str | None = None
    backend_override_dtype: str | None = None
    feature_runtime_policy = getattr(settings, "feature_runtime_policy", None)
    resolve_backend_override = (
        getattr(feature_runtime_policy, "for_backend", None)
        if feature_runtime_policy is not None
        else None
    )
    if callable(resolve_backend_override):
        backend_override = resolve_backend_override(backend_id)
        if backend_override is not None:
            backend_override_device = getattr(backend_override, "device", None)
            backend_override_dtype = getattr(backend_override, "dtype", None)
    runtime_policy = resolve_policy(
        backend_id=backend_id,
        requested_device=settings.torch_runtime.device,
        requested_dtype=settings.torch_runtime.dtype,
        backend_override_device=backend_override_device,
        backend_override_dtype=backend_override_dtype,
    )
    if (
        runtime_policy.device != settings.torch_runtime.device
        or runtime_policy.dtype != settings.torch_runtime.dtype
    ):
        logger.info(
            "Feature runtime policy adjusted selectors for backend=%s "
            "(device=%s, dtype=%s, reason=%s).",
            backend_id,
            runtime_policy.device,
            runtime_policy.dtype,
            runtime_policy.reason,
        )
    return runtime_policy.device, runtime_policy.dtype


def resolve_accurate_runtime_config(
    *,
    settings: AppConfig,
    backend_id: str,
    accurate_backend_id: str,
    accurate_research_backend_id: str,
) -> ProfileRuntimeConfig:
    """Resolves runtime windowing config for one accurate-profile backend id."""
    if backend_id == accurate_backend_id:
        return settings.accurate_runtime
    if backend_id == accurate_research_backend_id:
        return settings.accurate_research_runtime
    raise ValueError(f"Unknown accurate backend id: {backend_id!r}.")


def resolve_effective_model_id(
    model_id: str | None,
    *,
    default_model_id: str,
) -> str:
    """Returns explicit model id or falls back to resolved default id."""
    resolved_model_id = model_id.strip() if isinstance(model_id, str) and model_id.strip() else None
    return default_model_id if resolved_model_id is None else resolved_model_id


def compute_encoded_sequence(
    *,
    audio_path: str,
    start_seconds: float | None,
    duration_seconds: float | None,
    backend: FeatureBackend,
    read_audio: ReadAudioFile = read_audio_file,
) -> EncodedSequence:
    """Reads one audio span and encodes it without any cache."""
    from ser._internal.models.training_orchestration import (  # noqa: TID251
        bounded_retry_local_io,
    )

    audio, sample_rate = bounded_retry_local_io(
        lambda: read_audio(
            file_path=audio_path,
            start_seconds=start_seconds,
            duration_seconds=duration_seconds,
        ),
        identity=audio_path,
    )
    audio_array = np.asarray(audio, dtype=np.float32)
    return backend.encode_sequence(audio_array, sample_rate)


def encode_sequence_with_cache(
    *,
    audio_path: str,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
    backend: FeatureBackend,
    cache: EmbeddingCache,
    backend_id: str,
    model_id: str,
    frame_size_seconds: float,
    frame_stride_seconds: float,
    log_prefix: str,
    logger: logging.Logger,
    read_audio: ReadAudioFile = read_audio_file,
    audio_form: str | None = None,
) -> EncodedSequence:
    """Encodes one audio sequence and caches embeddings with runtime selectors."""
    from ser._internal.models.training_orchestration import (  # noqa: TID251
        record_cache_activity,
    )

    def _compute_sequence() -> EncodedSequence:
        return compute_encoded_sequence(
            audio_path=audio_path,
            start_seconds=start_seconds,
            duration_seconds=duration_seconds,
            backend=backend,
            read_audio=read_audio,
        )

    cache_entry: EmbeddingCacheEntry = cache.get_or_compute(
        audio_path=audio_path,
        backend_id=backend_id,
        model_id=model_id,
        frame_size_seconds=frame_size_seconds,
        frame_stride_seconds=frame_stride_seconds,
        start_seconds=start_seconds,
        duration_seconds=duration_seconds,
        audio_form=audio_form,
        compute=_compute_sequence,
    )
    record_cache_activity(
        cache_hit=cache_entry.cache_hit,
        recomputed=cache_entry.invalidated_stale_entry,
    )
    logger.debug(
        "%s embedding cache %s for %s (%s).",
        log_prefix,
        "hit" if cache_entry.cache_hit else "miss",
        audio_path,
        cache_entry.cache_key[:12],
    )
    return cache_entry.encoded


__all__ = [
    "compute_encoded_sequence",
    "encode_sequence_with_cache",
    "resolve_accurate_runtime_config",
    "resolve_effective_model_id",
    "resolve_profile_runtime_selectors",
]
