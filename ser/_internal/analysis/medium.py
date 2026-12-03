"""Analysis adapter for the ``medium`` (XLS-R encoder + classifier head) backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from ser._internal.analysis import encoder_backend
from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.analysis.encoder_backend import EncoderBackend as MediumBackend
from ser._internal.analysis.errors import AnalysisModelLoadError, AnalysisModelNotConformingError
from ser._internal.analysis.medium_head import DEFAULT_MEDIUM_MAX_CHUNK_S, load_medium_head
from ser._internal.repr.hf_xlsr import XLSRBackend, load_verified_encoder
from ser._internal.utils.numerical import import_numerical

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
else:
    np = import_numerical("numpy")


_clamp_window_spans = encoder_backend.clamp_window_spans
_configure_worker_runtime = encoder_backend.configure_worker_runtime
_default_encoder_cache_dir = encoder_backend.default_encoder_cache_dir


class _ConvolutionConfig(Protocol):
    conv_kernel: Sequence[int]
    conv_stride: Sequence[int]


def _require_medium_dependencies() -> None:
    encoder_backend.require_encoder_dependencies("medium")


def build_offline_xlsr_encoder(
    model_id: str,
    *,
    max_chunk_seconds: float = DEFAULT_MEDIUM_MAX_CHUNK_S,
    cache_dir: Path | None = None,
) -> XLSRBackend:
    """Adapts the shared verified encoder to the analyser's CPU and framing rules."""
    _require_medium_dependencies()
    repo_id, separator, revision = model_id.rpartition("@")
    verified = load_verified_encoder(
        repo_id if separator else model_id,
        revision or None,
        cache_dir=cache_dir if cache_dir is not None else _default_encoder_cache_dir(),
        local_files_only=True,
    )
    config = cast(_ConvolutionConfig, verified.model.config)
    minimum_samples = 1
    for kernel, stride in reversed(tuple(zip(config.conv_kernel, config.conv_stride, strict=True))):
        minimum_samples = (minimum_samples - 1) * stride + kernel

    def extract_features(
        audio: NDArray[np.float32],
        *,
        sampling_rate: int,
        return_tensors: str,
        padding: bool,
    ) -> Mapping[str, object]:
        # Pad only the encoder input; XLSRBackend timestamps the original chunk.
        if audio.size < minimum_samples:
            audio = np.pad(audio, (0, minimum_samples - audio.size))
        return verified.feature_extractor(
            audio, sampling_rate=sampling_rate, return_tensors=return_tensors, padding=padding
        )

    return XLSRBackend(
        model_id=f"{verified.model_id}@{verified.revision}",
        max_chunk_seconds=max_chunk_seconds,
        device="cpu",
        dtype="float32",
        feature_extractor=extract_features,
        model=verified.model,
    )


def load_medium(request: BackendLoadRequest) -> MediumBackend:
    """Loads the medium head and offline XLS-R encoder once for the process."""
    if request.encoder_runtime is not None:
        raise AnalysisModelLoadError(
            "The model declares an ONNX encoder runtime, which is not yet supported for inference."
        )
    _require_medium_dependencies()
    with encoder_backend.compiler_cache(
        request.compile_cache_root, worker=request.max_threads is not None
    ):
        if request.max_threads is not None:
            _configure_worker_runtime(request.max_threads)
        head = load_medium_head(request)
        encoder = build_offline_xlsr_encoder(
            head.encoder_model_id,
            max_chunk_seconds=head.max_chunk_seconds,
        )
        encoder.prepare_runtime()
        pooled_dim = encoder.feature_dim * 2
    if head.expected_feature_size is not None and head.expected_feature_size != pooled_dim:
        raise AnalysisModelNotConformingError(
            "Medium head input width does not match encoder pooled dimension."
        )
    return MediumBackend(encoder=encoder, head=head)


__all__ = [
    "MediumBackend",
    "build_offline_xlsr_encoder",
    "load_medium",
]
