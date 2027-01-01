"""Analysis adapter for the ``medium`` (XLS-R encoder + classifier head) backend."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from ser._internal.analysis import encoder_backend
from ser._internal.analysis.audio_input import DecodedAudio, canonicalize
from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.analysis.errors import AnalysisModelNotConformingError, _MediumOnnxRefused
from ser._internal.analysis.medium_head import DEFAULT_MEDIUM_MAX_CHUNK_S, load_medium_head
from ser._internal.pool import pooled_feature_multiplier
from ser._internal.repr.hf_xlsr import XLSRBackend, load_verified_encoder
from ser._internal.repr.onnx_fastconformer import (
    OnnxFastConformerBackend,
    load_verified_fastconformer_onnx_encoder,
    require_pinned_fastconformer_onnx_graph,
)
from ser._internal.repr.onnx_xlsr import (
    ONNX_MAX_CHUNK_SECONDS,
    OnnxGraphDigestMismatch,
    OnnxGraphNotPinned,
    OnnxXLSRBackend,
    PinnedOnnxGraph,
    load_verified_onnx_encoder,
    require_pinned_onnx_graph,
)
from ser._internal.utils.audio_utils import CanonicalAudio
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
    layer_policy: str = "last",
    device: str = "cpu",
    dtype: str = "float32",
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
        device=device,
        dtype=dtype,
        feature_extractor=extract_features,
        model=verified.model,
        layer_policy=layer_policy,
    )


class MediumBackend(encoder_backend.EncoderBackend):
    def __init__(
        self,
        *,
        encoder: encoder_backend._SequenceEncoder,
        head: encoder_backend.EncoderHead,
        worker: bool = False,
    ) -> None:
        super().__init__(encoder=encoder, head=head)
        self._worker = worker

    def warm_up(self, *, deadline_monotonic_s: float) -> None:
        if not self._worker:
            return
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        canonicalize(DecodedAudio(np.zeros(44_100, dtype=np.float32), 44_100))
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        rate = 48_000
        t = np.arange(3 * rate, dtype=np.float64) / rate
        tone = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        audio = canonicalize(DecodedAudio(tone, rate))
        features = self.extract(audio, deadline_monotonic_s=deadline_monotonic_s)
        self.score(features, language=None, deadline_monotonic_s=deadline_monotonic_s)


class _OnnxMediumBackend(MediumBackend):
    def __init__(
        self,
        *,
        encoder: OnnxXLSRBackend | OnnxFastConformerBackend,
        head: encoder_backend.EncoderHead,
        worker: bool,
    ) -> None:
        super().__init__(encoder=encoder, head=head, worker=worker)
        self._onnx_encoder = encoder

    def extract(
        self, audio: CanonicalAudio, *, deadline_monotonic_s: float
    ) -> encoder_backend._EncoderFeatures:
        if self._worker:
            with suppress(Exception):
                ctypes.CDLL(None).malloc_trim(0)
        return super().extract(audio, deadline_monotonic_s=deadline_monotonic_s)

    def close(self) -> None:
        self._onnx_encoder.close()
        super().close()


def _glibc_heap_trimmer() -> Callable[[], None] | None:
    if sys.platform != "linux":
        return None
    try:
        libc_version = os.confstr("CS_GNU_LIBC_VERSION")
        if not libc_version or not libc_version.startswith("glibc "):
            return None
        malloc_trim = ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError, ValueError):
        return None

    def trim() -> None:
        malloc_trim(0)

    return trim


def _pinned_onnx_graph_for_head(request: BackendLoadRequest) -> PinnedOnnxGraph:
    """Returns the source-pinned graph the head must use, or refuses a head the source does not pin.

    The head's recorded policy decides; ``load_safe_encoder_head`` already refuses a conflicting
    ``SER_ENCODER_LAYER_POLICY`` before this runs.
    """
    spec = request.encoder_spec
    runtime = request.encoder_runtime
    assert spec is not None and runtime is not None
    try:
        if runtime.kind == "onnx-fastconformer-int8":
            pin = require_pinned_fastconformer_onnx_graph(
                spec.model_id,
                layer_policy=spec.layer_policy,
                onnx_sha256=runtime.onnx_sha256,
            )
        else:
            pin = require_pinned_onnx_graph(spec.model_id, layer_policy=spec.layer_policy)
    except OnnxGraphNotPinned:
        raise _MediumOnnxRefused(
            f"No pinned Int8 ONNX graph exists for encoder layer policy {spec.layer_policy!r}."
        ) from None
    if (runtime.onnx_sha256, runtime.onnx_size_bytes) != (pin.sha256, pin.size_bytes):
        raise _MediumOnnxRefused(
            f"The model's ONNX graph is not the pinned Int8 graph for encoder layer policy "
            f"{spec.layer_policy!r}. Only graphs pinned by the installed release load; retrain "
            "the head on the pinned graph (see docs/adr/0009-medium-onnx-runtime.md)."
        )
    return pin


def _load_onnx_encoder(
    request: BackendLoadRequest,
) -> OnnxXLSRBackend | OnnxFastConformerBackend:
    runtime = request.encoder_runtime
    assert runtime is not None
    if (
        runtime.kind not in ("onnx-int8", "onnx-fastconformer-int8")
        or runtime.max_chunk_seconds != ONNX_MAX_CHUNK_SECONDS
        or request.encoder_spec is None
    ):
        raise _MediumOnnxRefused("The model declares an unsupported encoder runtime.")
    pin = _pinned_onnx_graph_for_head(request)
    if request.onnx_path is None or request.onnx_threads is None:
        raise _MediumOnnxRefused("The medium ONNX encoder graph was not located.")
    if importlib.util.find_spec("onnxruntime") is None:
        raise _MediumOnnxRefused("Install `ser[medium-onnx]` to use this medium model.")
    loader = (
        load_verified_fastconformer_onnx_encoder
        if runtime.kind == "onnx-fastconformer-int8"
        else load_verified_onnx_encoder
    )
    try:
        return loader(
            request.onnx_path,
            expected_sha256=pin.sha256,
            expected_size_bytes=pin.size_bytes,
            max_threads=request.onnx_threads,
            staging_dir=request.onnx_staging_dir,
            between_chunks=_glibc_heap_trimmer() if request.max_threads is not None else None,
        )
    except OnnxGraphDigestMismatch:
        raise _MediumOnnxRefused(
            "The medium ONNX encoder graph digest does not match the model's pin."
        ) from None
    except FileNotFoundError:
        raise _MediumOnnxRefused(
            "The medium ONNX encoder graph is missing; provision it at SER_MEDIUM_ONNX_PATH."
        ) from None
    except OSError:
        raise _MediumOnnxRefused(
            "The medium ONNX encoder graph is not a stable readable regular file."
        ) from None
    except ValueError:
        raise _MediumOnnxRefused(
            "The medium ONNX encoder graph size does not match the model's pin."
        ) from None
    except RuntimeError:
        label = "FastConformer" if runtime.kind == "onnx-fastconformer-int8" else "XLS-R"
        raise _MediumOnnxRefused(
            f"The medium ONNX encoder graph is not a compatible {label} graph."
        ) from None


def load_medium(request: BackendLoadRequest) -> MediumBackend:
    """Loads the medium head and offline XLS-R encoder once for the process."""
    worker = request.max_threads is not None
    if request.encoder_runtime is not None:
        head = load_medium_head(request)
        if worker:
            # Warm the scorer's SciPy import while the worker is still small.
            import_numerical("scipy.special")
        onnx_encoder = _load_onnx_encoder(request)
        if worker:
            trim = _glibc_heap_trimmer()
            if trim is not None:
                with suppress(Exception):
                    trim()
        if head.expected_feature_size != onnx_encoder.feature_dim * pooled_feature_multiplier(
            head.pooling_strategy
        ):
            onnx_encoder.close()
            raise ValueError("Medium head input width does not match encoder pooled dimension.")
        return _OnnxMediumBackend(encoder=onnx_encoder, head=head, worker=worker)
    _require_medium_dependencies()
    with encoder_backend.compiler_cache(
        request.compile_cache_root, worker=request.max_threads is not None
    ):
        if request.max_threads is not None:
            _configure_worker_runtime(request.max_threads)
        head = load_medium_head(request)
        if request.device != "cpu" or request.dtype != "float32":
            encoder = build_offline_xlsr_encoder(
                head.encoder_model_id,
                max_chunk_seconds=head.max_chunk_seconds,
                layer_policy=head.layer_policy,
                device=request.device,
                dtype=request.dtype,
            )
        elif head.layer_policy != "last":
            encoder = build_offline_xlsr_encoder(
                head.encoder_model_id,
                max_chunk_seconds=head.max_chunk_seconds,
                layer_policy=head.layer_policy,
            )
        else:
            encoder = build_offline_xlsr_encoder(
                head.encoder_model_id,
                max_chunk_seconds=head.max_chunk_seconds,
            )
        encoder.prepare_runtime()
        pooled_dim = encoder.feature_dim * pooled_feature_multiplier(head.pooling_strategy)
    if head.expected_feature_size is not None and head.expected_feature_size != pooled_dim:
        raise AnalysisModelNotConformingError(
            "Medium head input width does not match encoder pooled dimension."
        )
    return MediumBackend(encoder=encoder, head=head, worker=worker)


__all__ = [
    "MediumBackend",
    "build_offline_xlsr_encoder",
    "load_medium",
]
