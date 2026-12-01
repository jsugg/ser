"""Analysis adapter for the ``medium`` (XLS-R encoder + classifier head) backend."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from ser._internal.analysis.backend import (
    BackendFrame,
    BackendLoadRequest,
    BackendScores,
    coverage_weighted_mean,
)
from ser._internal.analysis.errors import AnalysisModelLoadError
from ser._internal.analysis.medium_head import (
    DEFAULT_MEDIUM_MAX_CHUNK_S,
    LoadedMediumHead,
    load_medium_head,
)
from ser._internal.pool import mean_std_pool, temporal_pooling_windows
from ser._internal.repr.hf_xlsr import XLSRBackend, load_verified_encoder
from ser._internal.utils.audio_utils import CanonicalAudio
from ser._internal.utils.numerical import import_numerical
from ser.runtime.contracts import LanguageHint

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
else:
    np = import_numerical("numpy")


@dataclass(frozen=True)
class _MediumFeatures:
    spans: tuple[tuple[float, float], ...]
    vectors: NDArray[np.float64]
    duration_s: float


class _ConvolutionConfig(Protocol):
    conv_kernel: Sequence[int]
    conv_stride: Sequence[int]


def _default_hf_hub_cache_dir() -> Path:
    """Resolves the active local checkpoint cache directory."""
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        return Path(hub_cache)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _require_medium_dependencies() -> None:
    missing = [name for name in ("torch", "transformers") if importlib.util.find_spec(name) is None]
    if missing:
        raise AnalysisModelLoadError(
            f"Medium analysis requires {', '.join(missing)}. Install `ser[medium]`."
        )


@contextmanager
def _offline_hub_requests() -> Iterator[None]:
    # The shared loader uses the Hub client, whose session is cached per thread.
    # A cache miss must fail even if other host code has already imported the Hub.
    hub = import_numerical("huggingface_hub")
    session = hub.get_session()
    adapters = session.adapters
    session.adapters = type(adapters)()
    try:
        yield
    finally:
        session.adapters = adapters


def build_offline_xlsr_encoder(
    model_id: str,
    *,
    max_chunk_seconds: float = DEFAULT_MEDIUM_MAX_CHUNK_S,
    cache_dir: Path | None = None,
) -> XLSRBackend:
    """Adapts the shared verified encoder to the analyser's CPU and framing rules."""
    _require_medium_dependencies()
    repo_id, separator, revision = model_id.rpartition("@")
    with _offline_hub_requests():
        verified = load_verified_encoder(
            repo_id if separator else model_id,
            revision or None,
            cache_dir=cache_dir if cache_dir is not None else _default_hf_hub_cache_dir(),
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


def _clamp_window_spans(
    raw_spans: list[tuple[float, float]], duration_s: float
) -> tuple[tuple[float, float], ...]:
    """Clamps pooling window bounds to ``[0.0, duration_s]`` with exact endpoints."""
    spans: list[tuple[float, float]] = []
    for index, (start_s, end_s) in enumerate(raw_spans):
        clamped_start = 0.0 if index == 0 else max(0.0, min(start_s, duration_s))
        clamped_end = max(clamped_start, min(end_s, duration_s))
        if clamped_end > clamped_start:
            spans.append((clamped_start, clamped_end))
    if not spans:
        return ((0.0, duration_s),)
    last_start, _ = spans[-1]
    spans[-1] = (last_start, duration_s)
    return tuple(spans)


class MediumBackend:
    """Frozen XLS-R encoder plus pooled-statistics classifier head."""

    def __init__(
        self,
        *,
        encoder: XLSRBackend,
        head: LoadedMediumHead,
    ) -> None:
        self._encoder: XLSRBackend | None = encoder
        self._head: LoadedMediumHead | None = head

    def extract(self, audio: CanonicalAudio, *, deadline_monotonic_s: float) -> _MediumFeatures:
        if self._encoder is None or self._head is None:
            raise ValueError("Medium analysis backend is closed.")
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        encoded = self._encoder.encode_sequence(audio.samples, audio.sample_rate)
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        windows = temporal_pooling_windows(
            encoded,
            window_size_seconds=self._head.window_size_seconds,
            window_stride_seconds=self._head.window_stride_seconds,
        )
        vectors = mean_std_pool(encoded, windows)
        expected_dim = self._head.expected_feature_size
        if expected_dim is not None and int(vectors.shape[1]) != expected_dim:
            raise ValueError("Medium pooled feature dimension does not match head input width.")
        spans = _clamp_window_spans(
            [(window.start_seconds, window.end_seconds) for window in windows],
            audio.duration_seconds,
        )
        if len(spans) != int(vectors.shape[0]):
            vectors = vectors[: len(spans)]
        return _MediumFeatures(spans=spans, vectors=vectors, duration_s=audio.duration_seconds)

    def score(
        self,
        features: object,
        *,
        language: LanguageHint | None,
        deadline_monotonic_s: float,
    ) -> BackendScores:
        del language
        if not isinstance(features, _MediumFeatures) or self._head is None:
            raise ValueError("Invalid medium analysis state.")
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        values = np.asarray(self._head.scorer.predict_proba(features.vectors), dtype=np.float64)
        labels = self._head.labels
        if values.shape != (len(features.spans), len(labels)):
            raise ValueError("Invalid medium probability shape.")
        frames = tuple(
            BackendFrame(start, end, dict(zip(labels, map(float, row), strict=True)))
            for (start, end), row in zip(features.spans, values, strict=True)
        )
        return BackendScores(coverage_weighted_mean(frames, features.duration_s), frames)

    def close(self) -> None:
        self._head = None
        self._encoder = None


def _configure_worker_runtime(max_threads: int) -> None:
    """Applies offline flags and torch thread caps inside the worker process only."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        torch_module = import_numerical("torch")
    except ModuleNotFoundError:
        return
    set_threads = getattr(torch_module, "set_num_threads", None)
    if callable(set_threads):
        set_threads(max_threads)
    set_interop = getattr(torch_module, "set_num_interop_threads", None)
    if callable(set_interop):
        try:
            set_interop(1)
        except RuntimeError:
            pass


@contextmanager
def _compiler_cache(root: str | None, *, worker: bool) -> Iterator[None]:
    if root is None:
        raise RuntimeError("Medium analysis requires a private compiler cache.")
    variable = "TORCHINDUCTOR_CACHE_DIR"
    previous_cache = os.environ.get(variable)
    previous_temp = tempfile.tempdir
    os.environ[variable] = os.path.join(root, "torchinductor")
    # The compiler calls gettempdir() at import even with its cache configured.
    tempfile.tempdir = root
    if worker:
        os.environ["TMPDIR"] = root
    try:
        yield
    finally:
        if not worker:
            tempfile.tempdir = previous_temp
            if previous_cache is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous_cache


def load_medium(request: BackendLoadRequest) -> MediumBackend:
    """Loads the medium head and offline XLS-R encoder once for the process."""
    _require_medium_dependencies()
    with _compiler_cache(request.compile_cache_root, worker=request.max_threads is not None):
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
        raise ValueError("Medium head input width does not match encoder pooled dimension.")
    return MediumBackend(encoder=encoder, head=head)


__all__ = [
    "MediumBackend",
    "build_offline_xlsr_encoder",
    "load_medium",
]
