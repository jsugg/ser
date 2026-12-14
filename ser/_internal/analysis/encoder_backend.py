"""Shared startup and pooled scoring for encoder-based analysis."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from ser._internal.analysis.backend import (
    VAD_DIMENSION_KEYS,
    BackendFrame,
    BackendLoadRequest,
    BackendScores,
    coverage_weighted_dimensions,
    coverage_weighted_mean,
)
from ser._internal.analysis.errors import _BackendExtraRequired
from ser._internal.models.artifact_safe import load_classifier_payload
from ser._internal.pool import (
    pool_encoded_sequence,
    speech_active_frame_mask,
    temporal_pooling_windows,
)
from ser._internal.repr.backend import EncodedSequence
from ser._internal.utils.audio_utils import CanonicalAudio
from ser._internal.utils.numerical import import_numerical
from ser.config import reload_settings
from ser.runtime.contracts import LanguageHint

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
else:
    np = import_numerical("numpy")


class _SequenceEncoder(Protocol):
    def encode_sequence(self, audio: NDArray[np.float32], sample_rate: int) -> EncodedSequence: ...


class _HeadScorer(Protocol):
    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float32 | np.float64]: ...


@dataclass(frozen=True)
class EncoderHead:
    scorer: _HeadScorer
    labels: tuple[str, ...]
    expected_feature_size: int | None
    encoder_model_id: str
    window_size_seconds: float
    window_stride_seconds: float
    max_chunk_seconds: float
    layer_policy: str = "last"
    pooling_strategy: str = "mean_std"
    silence_gate_dbfs: float | None = None


def load_safe_encoder_head(request: BackendLoadRequest, *, max_chunk_seconds: float) -> EncoderHead:
    spec = request.encoder_spec
    if request.artifact_format != "safe" or spec is None:
        raise ValueError("Encoder analysis requires a safe classifier with an encoder spec.")
    from ser._internal.repr.layer_selection import (
        LAYER_POLICY_ENV,
        resolve_layer_selection_policy,
    )

    active_layer_policy = resolve_layer_selection_policy().policy_id
    # An ONNX head's policy is baked into its digest-verified graph, which the loader pins.
    policy_is_baked_in = (
        request.encoder_runtime is not None and not os.environ.get(LAYER_POLICY_ENV, "").strip()
    )
    if active_layer_policy != spec.layer_policy and not policy_is_baked_in:
        raise ValueError(
            f"Model was trained with encoder layer policy {spec.layer_policy!r}, "
            f"but runtime SER_ENCODER_LAYER_POLICY is {active_layer_policy!r}."
        )
    labels = request.manifest.identity.labels
    scorer = load_classifier_payload(
        request.payload,
        labels=labels,
        dimension=spec.expected_feature_dim,
        temperature=request.temperature,
    )
    return EncoderHead(
        scorer,
        labels,
        spec.expected_feature_dim,
        spec.model_id,
        spec.frame_size_seconds,
        spec.frame_stride_seconds,
        max_chunk_seconds,
        layer_policy=spec.layer_policy,
        pooling_strategy=spec.pooling_strategy,
        silence_gate_dbfs=spec.silence_gate_dbfs,
    )


def require_encoder_dependencies(profile: Literal["medium", "accurate"]) -> None:
    missing = [name for name in ("torch", "transformers") if importlib.util.find_spec(name) is None]
    if missing:
        raise _BackendExtraRequired(profile, missing)


@dataclass(frozen=True)
class _EncoderFeatures:
    spans: tuple[tuple[float, float], ...]
    vectors: NDArray[np.float64]
    duration_s: float


def default_encoder_cache_dir() -> Path:
    """Resolves the active local checkpoint cache directory."""
    if os.environ.get("SER_MODEL_CACHE_DIR"):
        return reload_settings().models.huggingface_cache_root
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


def clamp_window_spans(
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


class EncoderBackend:
    """Frozen encoder plus pooled-statistics classifier head."""

    def __init__(
        self,
        *,
        encoder: _SequenceEncoder,
        head: EncoderHead,
    ) -> None:
        self._encoder: _SequenceEncoder | None = encoder
        self._head: EncoderHead | None = head

    def extract(self, audio: CanonicalAudio, *, deadline_monotonic_s: float) -> _EncoderFeatures:
        if self._encoder is None or self._head is None:
            raise ValueError("Encoder analysis backend is closed.")
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        samples = np.asarray(audio.samples, dtype=np.float32)
        encoded = self._encoder.encode_sequence(samples, audio.sample_rate)
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        windows = temporal_pooling_windows(
            encoded,
            window_size_seconds=self._head.window_size_seconds,
            window_stride_seconds=self._head.window_stride_seconds,
        )
        gate_dbfs = self._head.silence_gate_dbfs
        if gate_dbfs is None:
            vectors = pool_encoded_sequence(encoded, windows, strategy=self._head.pooling_strategy)
        else:
            frame_mask = speech_active_frame_mask(
                samples, audio.sample_rate, encoded, threshold_dbfs=gate_dbfs
            )
            vectors = pool_encoded_sequence(
                encoded, windows, strategy=self._head.pooling_strategy, frame_active_mask=frame_mask
            )
        expected_dim = self._head.expected_feature_size
        if expected_dim is not None and int(vectors.shape[1]) != expected_dim:
            raise ValueError("Encoder pooled feature dimension does not match head input width.")
        spans = clamp_window_spans(
            [(window.start_seconds, window.end_seconds) for window in windows],
            audio.duration_seconds,
        )
        if len(spans) != int(vectors.shape[0]):
            vectors = vectors[: len(spans)]
        return _EncoderFeatures(spans=spans, vectors=vectors, duration_s=audio.duration_seconds)

    def score(
        self,
        features: object,
        *,
        language: LanguageHint | None,
        deadline_monotonic_s: float,
        include_dimensions: bool = True,
    ) -> BackendScores:
        del language
        if not isinstance(features, _EncoderFeatures) or self._head is None:
            raise ValueError("Invalid encoder analysis state.")
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        values = np.asarray(self._head.scorer.predict_proba(features.vectors), dtype=np.float64)
        labels = self._head.labels
        if values.shape != (len(features.spans), len(labels)):
            raise ValueError("Invalid encoder probability shape.")
        vad_values: NDArray[np.float64] | None = None
        if include_dimensions:
            predict_bounded_vad = getattr(self._head.scorer, "predict_bounded_vad", None)
            if callable(predict_bounded_vad):
                raw_vad = predict_bounded_vad(features.vectors)
                if raw_vad is not None:
                    vad_values = np.asarray(raw_vad, dtype=np.float64)
                    if vad_values.shape != (len(features.spans), len(VAD_DIMENSION_KEYS)):
                        raise ValueError("Invalid encoder VAD dimension shape.")
        frames = tuple(
            BackendFrame(
                start,
                end,
                dict(zip(labels, map(float, row), strict=True)),
                dimensions=(
                    dict(zip(VAD_DIMENSION_KEYS, map(float, vad_values[idx]), strict=True))
                    if vad_values is not None
                    else None
                ),
            )
            for idx, ((start, end), row) in enumerate(zip(features.spans, values, strict=True))
        )
        return BackendScores(
            coverage_weighted_mean(frames, features.duration_s),
            frames,
            dimensions=coverage_weighted_dimensions(frames, features.duration_s),
        )

    def score_without_dimensions(
        self,
        features: object,
        *,
        language: LanguageHint | None,
        deadline_monotonic_s: float,
    ) -> BackendScores:
        return self.score(
            features,
            language=language,
            deadline_monotonic_s=deadline_monotonic_s,
            include_dimensions=False,
        )

    def close(self) -> None:
        self._head = None
        self._encoder = None


def configure_worker_runtime(max_threads: int) -> None:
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
def compiler_cache(root: str | None, *, worker: bool) -> Iterator[None]:
    if root is None:
        raise RuntimeError("Encoder analysis requires a private compiler cache.")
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
