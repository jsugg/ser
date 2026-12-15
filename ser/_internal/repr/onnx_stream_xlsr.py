"""Verified stateful O(1) chunk-causal ONNX XLS-R streaming encoder and causal norm."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from ser._internal.models.artifact_safe import StreamEncoderRuntime
from ser._internal.repr.onnx_xlsr import (
    _create_onnx_session,
    _staged_verified_onnx_path,
    staging_root,
)
from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE

STREAM_SAMPLE_RATE_HZ: Final[int] = CANONICAL_SAMPLE_RATE
STREAM_FRAME_STRIDE: Final[int] = 320
STREAM_FRAME_RF: Final[int] = 400
STREAM_FRAME_TAIL: Final[int] = STREAM_FRAME_RF - STREAM_FRAME_STRIDE  # 80 samples (5 ms)
STREAM_CHUNK_FRAMES: Final[int] = 16
STREAM_HOP_SAMPLES: Final[int] = STREAM_CHUNK_FRAMES * STREAM_FRAME_STRIDE  # 5120 samples (320 ms)
STREAM_NORM_TAU_S: Final[float] = 1.0
STREAM_NORM_EPS: Final[float] = 1e-7
STREAM_NORM_VAR_FLOOR: Final[float] = 1e-5  # -50 dBFS floor prevents gain explosion on pauses


@dataclass(frozen=True)
class StreamState:
    """Immutable per-stream O(1) state tensors carried between 320 ms ONNX hops."""

    pos_conv_buf: NDArray[np.float32]
    kv_cache: NDArray[np.float32]
    valid_past_len: NDArray[np.int64]


class StatefulStreamEncoder(Protocol):
    """Protocol for one stateful chunk-causal streaming encoder."""

    hidden_size: int
    chunk_frames: int
    left_frames: int

    def init_state(self) -> StreamState:
        """Allocate zeroed initial state for one stream."""
        ...

    def run_hop(
        self, audio_window: NDArray[np.float32], state: StreamState
    ) -> tuple[NDArray[np.float32], StreamState]:
        """Run one hop on normalized ``audio_window (1, hop_samples + 80)``."""
        ...

    def close(self) -> None:
        """Release underlying ONNX sessions."""
        ...


class StreamingCausalNorm:
    """Sample-causal bias-corrected EMA waveform normalizer (chunk-size invariant).

    Exact streaming equivalent of whole-utterance causal EMA normalization with time
    constant ``tau_s`` (default 1.0 s). Lazy-imports ``scipy.signal.lfilter`` on first
    non-empty push so ``import ser.api`` leaves SciPy unloaded.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = STREAM_SAMPLE_RATE_HZ,
        tau_s: float = STREAM_NORM_TAU_S,
        var_floor: float = STREAM_NORM_VAR_FLOOR,
    ) -> None:
        if not math.isfinite(var_floor) or var_floor < 0.0:
            raise ValueError("var_floor must be finite and non-negative.")
        alpha = 1.0 - math.exp(-1.0 / (tau_s * sample_rate_hz))
        self._b = [alpha]
        self._a = [1.0, -(1.0 - alpha)]
        self._log1m = math.log1p(-alpha)
        self._var_floor = float(var_floor)
        self._zm = np.zeros(1, dtype=np.float64)
        self._zv = np.zeros(1, dtype=np.float64)
        self._n = 0

    def reset(self) -> None:
        """Zero running filter state for a new utterance."""
        self._zm = np.zeros(1, dtype=np.float64)
        self._zv = np.zeros(1, dtype=np.float64)
        self._n = 0

    def push(self, samples: NDArray[np.float32]) -> NDArray[np.float32]:
        """Normalize incoming 1D float32 samples causally without future lookahead."""
        if samples.size == 0:
            return np.empty(0, dtype=np.float32)
        from scipy.signal import lfilter

        x64 = np.asarray(samples, dtype=np.float64)
        steps = self._n + np.arange(1, x64.size + 1, dtype=np.float64)
        debias = -np.expm1(steps * self._log1m)
        mean_num, self._zm = lfilter(self._b, self._a, x64, zi=self._zm)
        mean = mean_num / debias
        var_num, self._zv = lfilter(self._b, self._a, (x64 - mean) ** 2, zi=self._zv)
        self._n += int(x64.size)
        var = np.maximum(var_num / debias, self._var_floor)
        return np.asarray((x64 - mean) / np.sqrt(var + STREAM_NORM_EPS), dtype=np.float32)


def _tensor_dims(raw_shape: object, *, name: str) -> tuple[int, ...]:
    if not isinstance(raw_shape, (list, tuple)) or not raw_shape:
        raise RuntimeError(f"Streaming ONNX input {name!r} has invalid shape {raw_shape!r}.")
    dims: list[int] = []
    for dim in raw_shape:
        if type(dim) is not int or dim < 1:
            raise RuntimeError(
                f"Streaming ONNX input {name!r} requires static positive dims, got {raw_shape!r}."
            )
        dims.append(dim)
    return tuple(dims)


class OnnxStreamXLSRBackend:
    """Digest-verified CPU ONNX Runtime stateful ``chunk_causal_0ms`` XLS-R encoder."""

    def __init__(
        self,
        *,
        frontend_path: str | os.PathLike[str],
        step_path: str | os.PathLike[str],
        runtime: StreamEncoderRuntime,
        max_threads: int = 2,
        staging_dir: str | None = None,
    ) -> None:
        root = staging_dir if staging_dir is not None else staging_root()

        with _staged_verified_onnx_path(
            Path(frontend_path),
            expected_sha256=runtime.frontend_onnx_sha256,
            expected_size_bytes=runtime.frontend_onnx_size_bytes,
            staging_dir=root,
            staged_filename="frontend.onnx",
        ) as staged_fe:
            self._fe: Any = _create_onnx_session(staged_fe, max_threads=max_threads)
        try:
            with _staged_verified_onnx_path(
                Path(step_path),
                expected_sha256=runtime.step_onnx_sha256,
                expected_size_bytes=runtime.step_onnx_size_bytes,
                staging_dir=root,
                staged_filename="step_dyn_int8.onnx",
            ) as staged_step:
                self._step: Any = _create_onnx_session(staged_step, max_threads=max_threads)
        except BaseException:
            self._fe = None
            raise

        st_inputs = {arg.name: arg for arg in self._step.get_inputs()}
        fe_inputs = {arg.name: arg for arg in self._fe.get_inputs()}
        if "audio_window" not in fe_inputs:
            self.close()
            raise RuntimeError("Streaming frontend ONNX graph is missing input 'audio_window'.")
        for req in ("cnn_feats", "pos_conv_buf_in", "kv_cache_in", "valid_past_len"):
            if req not in st_inputs:
                self.close()
                raise RuntimeError(f"Streaming step ONNX graph is missing input {req!r}.")

        cnn_shape = _tensor_dims(st_inputs["cnn_feats"].shape, name="cnn_feats")
        self._pos_shape = _tensor_dims(st_inputs["pos_conv_buf_in"].shape, name="pos_conv_buf_in")
        self._kv_shape = _tensor_dims(st_inputs["kv_cache_in"].shape, name="kv_cache_in")
        if len(cnn_shape) != 3 or cnn_shape[0] != 1 or cnn_shape[1] != runtime.chunk_frames:
            self.close()
            raise RuntimeError(f"Unexpected streaming cnn_feats shape: {cnn_shape!r}.")
        if (
            len(self._kv_shape) != 6
            or self._kv_shape[0] != runtime.layer
            or self._kv_shape[4] != runtime.left_frames
        ):
            self.close()
            raise RuntimeError(f"Unexpected streaming kv_cache_in shape: {self._kv_shape!r}.")

        self.hidden_size = cnn_shape[2]
        self.chunk_frames = runtime.chunk_frames
        self.left_frames = runtime.left_frames

    def init_state(self) -> StreamState:
        return StreamState(
            pos_conv_buf=np.zeros(self._pos_shape, dtype=np.float32),
            kv_cache=np.zeros(self._kv_shape, dtype=np.float32),
            valid_past_len=np.zeros((1,), dtype=np.int64),
        )

    def run_hop(
        self, audio_window: NDArray[np.float32], state: StreamState
    ) -> tuple[NDArray[np.float32], StreamState]:
        fe = self._fe
        step = self._step
        if fe is None or step is None:
            raise RuntimeError("Streaming ONNX encoder is closed.")
        feats = np.asarray(
            fe.run(["cnn_feats"], {"audio_window": audio_window})[0], dtype=np.float32
        )
        outs = step.run(
            None,
            {
                "cnn_feats": feats,
                "pos_conv_buf_in": state.pos_conv_buf,
                "kv_cache_in": state.kv_cache,
                "valid_past_len": state.valid_past_len,
            },
        )
        hidden_out = np.asarray(outs[0][0], dtype=np.float32)
        next_valid = min(int(state.valid_past_len[0]) + self.chunk_frames, self.left_frames)
        next_state = StreamState(
            pos_conv_buf=np.asarray(outs[1], dtype=np.float32),
            kv_cache=np.asarray(outs[2], dtype=np.float32),
            valid_past_len=np.array([next_valid], dtype=np.int64),
        )
        return hidden_out, next_state

    def close(self) -> None:
        self._fe = None
        self._step = None


__all__ = [
    "OnnxStreamXLSRBackend",
    "STREAM_CHUNK_FRAMES",
    "STREAM_FRAME_RF",
    "STREAM_FRAME_STRIDE",
    "STREAM_FRAME_TAIL",
    "STREAM_HOP_SAMPLES",
    "STREAM_NORM_EPS",
    "STREAM_NORM_TAU_S",
    "STREAM_SAMPLE_RATE_HZ",
    "StatefulStreamEncoder",
    "StreamState",
    "StreamingCausalNorm",
]
