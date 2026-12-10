"""Medium-profile encoding and dataset-build orchestration helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TypeVar, cast

import numpy as np

from ser._internal.data import EmbeddingCache, Utterance
from ser._internal.data.pooled_feature_cache import POOLING_ID, PooledFeatureCache, PooledFeatures
from ser._internal.models.feature_runtime_encoding import (
    MEDIUM_AUDIO_FORM,
    compute_encoded_sequence,
    encode_sequence_with_cache,
    read_canonical_audio,
    resolve_effective_model_id,
)
from ser._internal.models.medium_noise_controls import MediumNoiseControlStats
from ser._internal.models.profile_runtime import resolve_medium_model_id
from ser._internal.models.profile_training_preparation import (
    UtteranceLike,
)
from ser._internal.models.profile_training_preparation import (
    build_medium_feature_dataset as _build_prepared_medium_feature_dataset,
)
from ser._internal.models.training_orchestration import handle_sample_encoding_failure
from ser._internal.pool import (
    POOLING_STRATEGIES,
    mean_std_pool,
    resolve_pooling_strategy,
    resolve_silence_gate_dbfs,
    speech_active_frame_mask,
    temporal_pooling_windows,
)
from ser._internal.repr import EncodedSequence, PoolingWindow, XLSRBackend
from ser.config import AppConfig

_UtteranceT = TypeVar("_UtteranceT", bound=UtteranceLike)
_MetaT = TypeVar("_MetaT")


def _build_pooling_windows(
    encoded: EncodedSequence,
    window_size_seconds: float,
    window_stride_seconds: float,
) -> list[PoolingWindow]:
    """Builds temporal pooling windows for one encoded sequence."""
    return temporal_pooling_windows(
        encoded,
        window_size_seconds=window_size_seconds,
        window_stride_seconds=window_stride_seconds,
    )


def encode_medium_sequence(
    *,
    audio_path: str,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
    backend: XLSRBackend,
    cache: EmbeddingCache,
    model_id: str | None,
    settings: AppConfig,
    backend_id: str,
    logger: logging.Logger,
) -> EncodedSequence:
    """Encodes one medium-profile sequence with deterministic cache keys."""
    resolved_model_id = resolve_effective_model_id(
        model_id,
        default_model_id=resolve_medium_model_id(settings),
    )
    return encode_sequence_with_cache(
        audio_path=audio_path,
        start_seconds=start_seconds,
        duration_seconds=duration_seconds,
        backend=backend,
        cache=cache,
        backend_id=backend_id,
        model_id=resolved_model_id,
        frame_size_seconds=settings.medium_runtime.pool_window_size_seconds,
        frame_stride_seconds=settings.medium_runtime.pool_window_stride_seconds,
        log_prefix="Medium",
        logger=logger,
        read_audio=read_canonical_audio,
        audio_form=MEDIUM_AUDIO_FORM,
    )


def _code_id(function: object) -> str:
    return f"{getattr(function, '__module__', '?')}.{getattr(function, '__qualname__', '?')}"


def medium_pooling_id(
    build_pooling_windows: object = _build_pooling_windows,
    pool_features: object = mean_std_pool,
    silence_gate_dbfs: float | None = None,
) -> str:
    """Cache identity for the medium pooling and audio reader."""
    segments = [
        POOLING_ID,
        _code_id(build_pooling_windows),
        _code_id(pool_features),
        _code_id(read_canonical_audio),
    ]
    if silence_gate_dbfs is not None:
        segments.append(f"silence_gate_dbfs={float(silence_gate_dbfs):.6g}")
    return "|".join(segments)


def pool_medium_sequence(
    *,
    audio_path: str,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
    backend: XLSRBackend,
    cache: PooledFeatureCache,
    model_id: str | None,
    settings: AppConfig,
    build_pooling_windows: Callable[
        [EncodedSequence, float, float],
        Sequence[PoolingWindow],
    ] = _build_pooling_windows,
    pool_features: (
        Callable[
            [EncodedSequence, Sequence[PoolingWindow]],
            np.ndarray,
        ]
        | None
    ) = None,
    pooling_strategy: str | None = None,
    silence_gate_dbfs: float | None = None,
) -> PooledFeatures:
    """Returns one clip's pooled medium windows, encoding only on a pooled-cache miss."""
    from ser._internal.models.training_orchestration import (  # noqa: TID251
        bounded_retry_local_io,
        record_cache_activity,
    )

    resolved_pool_features = (
        pool_features
        if pool_features is not None
        else POOLING_STRATEGIES[
            pooling_strategy if pooling_strategy is not None else resolve_pooling_strategy()
        ][0]
    )
    runtime = settings.medium_runtime
    gate_dbfs = silence_gate_dbfs if silence_gate_dbfs is not None else resolve_silence_gate_dbfs()

    def _compute() -> PooledFeatures:
        frame_mask = None
        if gate_dbfs is None:
            encoded = compute_encoded_sequence(
                audio_path=audio_path,
                start_seconds=start_seconds,
                duration_seconds=duration_seconds,
                backend=backend,
                read_audio=read_canonical_audio,
            )
        else:
            samples, sample_rate = bounded_retry_local_io(
                lambda: read_canonical_audio(
                    audio_path, start_seconds=start_seconds, duration_seconds=duration_seconds
                ),
                identity=audio_path,
            )
            encoded = backend.encode_sequence(samples, sample_rate)
            frame_mask = speech_active_frame_mask(
                samples, sample_rate, encoded, threshold_dbfs=gate_dbfs
            )
        windows = build_pooling_windows(
            encoded,
            runtime.pool_window_size_seconds,
            runtime.pool_window_stride_seconds,
        )
        if frame_mask is None:
            features = resolved_pool_features(encoded, windows)
        else:
            pool_with_mask = cast(Callable[..., np.ndarray], resolved_pool_features)
            features = pool_with_mask(encoded, windows, frame_active_mask=frame_mask)
        return PooledFeatures(
            features=np.asarray(features, dtype=np.float64),
            window_start_seconds=np.array([window.start_seconds for window in windows]),
            window_end_seconds=np.array([window.end_seconds for window in windows]),
            sequence_end_seconds=float(encoded.frame_end_seconds[-1]),
            backend_id=encoded.backend_id,
        )

    pooled, cache_hit = cache.get_or_compute_pooled(
        audio_path=audio_path,
        backend_id=backend.backend_id,
        model_id=resolve_effective_model_id(
            model_id,
            default_model_id=resolve_medium_model_id(settings),
        ),
        frame_size_seconds=runtime.pool_window_size_seconds,
        frame_stride_seconds=runtime.pool_window_stride_seconds,
        start_seconds=start_seconds,
        duration_seconds=duration_seconds,
        audio_form=MEDIUM_AUDIO_FORM,
        pooling=medium_pooling_id(
            build_pooling_windows, resolved_pool_features, silence_gate_dbfs=gate_dbfs
        ),
        compute=_compute,
    )
    record_cache_activity(cache_hit=cache_hit, recomputed=False)
    return pooled


def build_medium_feature_dataset(
    *,
    utterances: Sequence[_UtteranceT],
    backend: XLSRBackend,
    cache: EmbeddingCache,
    model_id: str | None,
    settings: AppConfig,
    apply_noise_controls: Callable[
        [np.ndarray],
        tuple[np.ndarray, MediumNoiseControlStats],
    ],
    merge_noise_stats: Callable[
        [MediumNoiseControlStats, MediumNoiseControlStats],
        MediumNoiseControlStats,
    ],
    window_meta_factory: Callable[[str, str, str], _MetaT],
    build_pooling_windows: Callable[
        [EncodedSequence, float, float],
        Sequence[PoolingWindow],
    ] = _build_pooling_windows,
    pool_features: (
        Callable[
            [EncodedSequence, Sequence[PoolingWindow]],
            np.ndarray,
        ]
        | None
    ) = None,
    pooling_strategy: str | None = None,
    encode_sequence: Callable[..., EncodedSequence] = encode_medium_sequence,
) -> tuple[np.ndarray, list[str], list[_MetaT], MediumNoiseControlStats]:
    """Builds a medium-profile pooled feature matrix from utterance inputs."""
    resolved_pool_features = (
        pool_features
        if pool_features is not None
        else POOLING_STRATEGIES[
            pooling_strategy if pooling_strategy is not None else resolve_pooling_strategy()
        ][0]
    )
    runtime_config = settings.medium_runtime
    gate_dbfs = resolve_silence_gate_dbfs()

    def _encode_utterance(utterance: _UtteranceT) -> EncodedSequence:
        return encode_sequence(
            audio_path=str(utterance.audio_path),
            start_seconds=utterance.start_seconds,
            duration_seconds=utterance.duration_seconds,
            backend=backend,
            cache=cache,
            model_id=model_id,
        )

    def _pool_utterance(utterance: _UtteranceT) -> np.ndarray:
        if not isinstance(cache, PooledFeatureCache):
            assert gate_dbfs is not None
            encoded = _encode_utterance(utterance)
            samples, sample_rate = read_canonical_audio(
                str(utterance.audio_path),
                start_seconds=utterance.start_seconds,
                duration_seconds=utterance.duration_seconds,
            )
            frame_mask = speech_active_frame_mask(
                samples, sample_rate, encoded, threshold_dbfs=gate_dbfs
            )
            windows = build_pooling_windows(
                encoded,
                runtime_config.pool_window_size_seconds,
                runtime_config.pool_window_stride_seconds,
            )
            pool_with_mask = cast(Callable[..., np.ndarray], resolved_pool_features)
            return pool_with_mask(encoded, windows, frame_active_mask=frame_mask)
        return pool_medium_sequence(
            audio_path=str(utterance.audio_path),
            start_seconds=utterance.start_seconds,
            duration_seconds=utterance.duration_seconds,
            backend=backend,
            cache=cache,
            model_id=model_id,
            settings=settings,
            build_pooling_windows=build_pooling_windows,
            pool_features=resolved_pool_features,
            silence_gate_dbfs=gate_dbfs,
        ).features

    return _build_prepared_medium_feature_dataset(
        utterances=utterances,
        encode_sequence=_encode_utterance,
        pool_utterance=(
            _pool_utterance
            if isinstance(cache, PooledFeatureCache) or gate_dbfs is not None
            else None
        ),
        window_size_seconds=runtime_config.pool_window_size_seconds,
        window_stride_seconds=runtime_config.pool_window_stride_seconds,
        build_pooling_windows=build_pooling_windows,
        pool_features=resolved_pool_features,
        apply_noise_controls=apply_noise_controls,
        merge_noise_stats=merge_noise_stats,
        initial_noise_stats=MediumNoiseControlStats(),
        window_meta_factory=window_meta_factory,
        handle_sample_failure=lambda utterance, error: handle_sample_encoding_failure(
            settings=settings,
            sample=cast(Utterance, utterance),
            error=error,
        ),
    )


__all__ = [
    "build_medium_feature_dataset",
    "encode_medium_sequence",
    "medium_pooling_id",
    "pool_medium_sequence",
]
