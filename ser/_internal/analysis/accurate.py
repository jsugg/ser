"""Safe classifier and offline Whisper encoder for accurate analysis."""

from __future__ import annotations

from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.analysis.encoder_backend import (
    EncoderBackend,
    compiler_cache,
    configure_worker_runtime,
    default_encoder_cache_dir,
    load_safe_encoder_head,
    require_encoder_dependencies,
)
from ser._internal.analysis.errors import AnalysisModelNotConformingError
from ser._internal.pool import pooled_feature_multiplier
from ser._internal.repr.hf_whisper import WhisperBackend


def load_accurate(request: BackendLoadRequest) -> EncoderBackend:
    """Load the verified classifier and pretrained Whisper encoder once."""
    require_encoder_dependencies("accurate")
    head = load_safe_encoder_head(request, max_chunk_seconds=30.0)
    with compiler_cache(request.compile_cache_root, worker=request.max_threads is not None):
        if request.max_threads is not None:
            configure_worker_runtime(request.max_threads)
        if head.layer_policy != "last":
            encoder = WhisperBackend(
                model_id=head.encoder_model_id,
                max_chunk_seconds=head.max_chunk_seconds,
                cache_dir=default_encoder_cache_dir(),
                local_files_only=True,
                device=request.device,
                dtype=request.dtype,
                layer_policy=head.layer_policy,
            )
        else:
            encoder = WhisperBackend(
                model_id=head.encoder_model_id,
                max_chunk_seconds=head.max_chunk_seconds,
                cache_dir=default_encoder_cache_dir(),
                local_files_only=True,
                device=request.device,
                dtype=request.dtype,
            )
        encoder.prepare_runtime()
        pooled_dim = encoder.feature_dim * pooled_feature_multiplier(head.pooling_strategy)
    if head.expected_feature_size != pooled_dim:
        raise AnalysisModelNotConformingError(
            "Accurate head input width does not match encoder pooled dimension."
        )
    return EncoderBackend(encoder=encoder, head=head)
