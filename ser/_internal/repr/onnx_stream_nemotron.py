"""Verified stateful O(1) strictly causal (la=0) ONNX FastConformer streaming encoder (Nemotron)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from ser._internal.models.artifact_safe import StreamEncoderRuntime
from ser._internal.repr.mel_frontend import (
    FASTCONFORMER_LOG_GUARD,
    FASTCONFORMER_MEL_BINS,
    StreamingCausalMelFrontend,
)
from ser._internal.repr.onnx_stream_xlsr import _tensor_dims
from ser._internal.repr.onnx_xlsr import (
    _create_onnx_session,
    _staged_verified_onnx_path,
    staging_root,
)

NEMOTRON_SUBSAMPLING_FACTOR: Final[int] = 8
NEMOTRON_HOP_MEL_FRAMES: Final[int] = 32  # 320 ms -> 4 subsampled 12.5 Hz frames
NEMOTRON_INIT_MEL_FRAMES: Final[int] = 25  # 1 + 8 * 3 -> exact 4 subsampled frames on Hop 0
NEMOTRON_HOP_SAMPLES: Final[int] = 5_120  # 320 ms @ 16 kHz (matches ser.stream/v1 hop cadence)
_MEL_LOG_FLOOR: Final[float] = float(math.log(FASTCONFORMER_LOG_GUARD))  # digital silence floor
_SUB0_FREQ_DIM: Final[int] = 131  # 128 + freq_pad(2, 1)
_SUB1_FREQ_DIM: Final[int] = 68  # 65 + freq_pad(2, 1)
_SUB2_FREQ_DIM: Final[int] = 36  # 33 + freq_pad(2, 1)
_SUB_CHANNELS: Final[int] = 256


@dataclass
class NemotronStreamState:
    """Mutable per-stream O(1) cache state for causal FastConformer streaming hops."""

    mel_frontend: StreamingCausalMelFrontend
    mel_buf: NDArray[np.float32]
    sub0: NDArray[np.float32]
    sub1: NDArray[np.float32]
    sub2: NDArray[np.float32]
    kv_cache: NDArray[np.float32]
    conv_cache: NDArray[np.float32]
    valid_past_len: NDArray[np.int64]
    is_first_hop: bool


class OnnxStreamNemotronBackend:
    """Digest-verified CPU ONNX Runtime stateful ``la=0`` FastConformer streaming encoder."""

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

        fe_inputs = {arg.name: arg for arg in self._fe.get_inputs()}
        st_inputs = {arg.name: arg for arg in self._step.get_inputs()}
        for req in ("mel", "sub0_in", "sub1_in", "sub2_in"):
            if req not in fe_inputs:
                self.close()
                raise RuntimeError(
                    f"FastConformer streaming frontend ONNX graph is missing input {req!r}."
                )
        for req in ("embeds", "kv_cache_in", "conv_cache_in", "valid_past_len"):
            if req not in st_inputs:
                self.close()
                raise RuntimeError(
                    f"FastConformer streaming step ONNX graph is missing input {req!r}."
                )

        emb_shape = _tensor_dims(st_inputs["embeds"].shape, name="embeds")
        self._kv_shape = _tensor_dims(st_inputs["kv_cache_in"].shape, name="kv_cache_in")
        self._conv_shape = _tensor_dims(st_inputs["conv_cache_in"].shape, name="conv_cache_in")

        if len(emb_shape) != 3 or emb_shape[0] != 1 or emb_shape[1] != runtime.chunk_frames:
            self.close()
            raise RuntimeError(f"Unexpected FastConformer embeds shape: {emb_shape!r}.")
        if (
            len(self._kv_shape) != 6
            or self._kv_shape[0] != runtime.layer
            or self._kv_shape[1] != 2
            or self._kv_shape[2] != 1
            or self._kv_shape[4] != runtime.left_frames
        ):
            self.close()
            raise RuntimeError(f"Unexpected FastConformer kv_cache_in shape: {self._kv_shape!r}.")
        expected_conv_left = runtime.conv_left_frames if runtime.conv_left_frames is not None else 8
        if (
            len(self._conv_shape) != 4
            or self._conv_shape[0] != runtime.layer
            or self._conv_shape[1] != 1
            or self._conv_shape[2] != emb_shape[2]
            or self._conv_shape[3] != expected_conv_left
        ):
            self.close()
            raise RuntimeError(
                f"Unexpected FastConformer conv_cache_in shape: {self._conv_shape!r}."
            )

        self.hidden_size: int = emb_shape[2]
        self.chunk_frames: int = runtime.chunk_frames
        self.left_frames: int = runtime.left_frames
        self.hop_samples: int = self.chunk_frames * NEMOTRON_SUBSAMPLING_FACTOR * 160
        self._init_mel_frames: int = 1 + NEMOTRON_SUBSAMPLING_FACTOR * (self.chunk_frames - 1)
        self._hop_mel_frames: int = NEMOTRON_SUBSAMPLING_FACTOR * self.chunk_frames

    def init_state(self) -> NemotronStreamState:
        """Allocates zeroed O(1) subsampling, KV, conv, and causal mel state for one stream."""
        return NemotronStreamState(
            mel_frontend=StreamingCausalMelFrontend(),
            mel_buf=np.zeros((0, FASTCONFORMER_MEL_BINS), dtype=np.float32),
            sub0=np.zeros((1, 1, 2, _SUB0_FREQ_DIM), dtype=np.float32),
            sub1=np.zeros((1, _SUB_CHANNELS, 2, _SUB1_FREQ_DIM), dtype=np.float32),
            sub2=np.zeros((1, _SUB_CHANNELS, 2, _SUB2_FREQ_DIM), dtype=np.float32),
            kv_cache=np.zeros(self._kv_shape, dtype=np.float32),
            conv_cache=np.zeros(self._conv_shape, dtype=np.float32),
            valid_past_len=np.zeros((1,), dtype=np.int64),
            is_first_hop=True,
        )

    def _step_mel_chunk(
        self,
        mel_chunk: NDArray[np.float32],
        state: NemotronStreamState,
    ) -> NDArray[np.float32]:
        fe = self._fe
        step = self._step
        if fe is None or step is None:
            raise RuntimeError("FastConformer streaming ONNX encoder is closed.")
        embeds, sub0_out, sub1_out, sub2_out = fe.run(
            ["embeds", "sub0_out", "sub1_out", "sub2_out"],
            {
                "mel": np.ascontiguousarray(mel_chunk[None, :, :], dtype=np.float32),
                "sub0_in": state.sub0,
                "sub1_in": state.sub1,
                "sub2_in": state.sub2,
            },
        )
        hidden, kv_out, conv_out = step.run(
            ["hidden", "kv_cache_out", "conv_cache_out"],
            {
                "embeds": embeds,
                "kv_cache_in": state.kv_cache,
                "conv_cache_in": state.conv_cache,
                "valid_past_len": state.valid_past_len,
            },
        )
        state.sub0 = np.asarray(sub0_out, dtype=np.float32)
        state.sub1 = np.asarray(sub1_out, dtype=np.float32)
        state.sub2 = np.asarray(sub2_out, dtype=np.float32)
        state.kv_cache = np.asarray(kv_out, dtype=np.float32)
        state.conv_cache = np.asarray(conv_out, dtype=np.float32)
        next_valid = min(int(state.valid_past_len[0]) + self.chunk_frames, self.left_frames)
        state.valid_past_len = np.array([next_valid], dtype=np.int64)
        state.is_first_hop = False
        return np.asarray(hidden[0], dtype=np.float32)

    def run_raw_hop(
        self,
        raw_hop: NDArray[np.float32],
        state: NemotronStreamState,
    ) -> tuple[NDArray[np.float32], NemotronStreamState]:
        """Runs one 320 ms raw PCM hop through causal mel + subsampling + Conformer step."""
        new_mel = state.mel_frontend.push(raw_hop)
        if new_mel.shape[0] > 0:
            state.mel_buf = (
                new_mel if state.mel_buf.shape[0] == 0 else np.vstack([state.mel_buf, new_mel])
            )
        need = self._init_mel_frames if state.is_first_hop else self._hop_mel_frames
        if state.mel_buf.shape[0] < need:
            pad_rows = need - int(state.mel_buf.shape[0])
            mel_chunk = np.pad(
                state.mel_buf,
                ((0, pad_rows), (0, 0)),
                mode="constant",
                constant_values=_MEL_LOG_FLOOR,
            )
            state.mel_buf = np.zeros((0, FASTCONFORMER_MEL_BINS), dtype=np.float32)
        else:
            mel_chunk = state.mel_buf[:need]
            state.mel_buf = state.mel_buf[need:]
        hidden = self._step_mel_chunk(mel_chunk, state)
        return hidden, state

    def flush_raw_tail(
        self,
        pending_raw: NDArray[np.float32],
        state: NemotronStreamState,
        *,
        force_run: bool,
    ) -> tuple[NDArray[np.float32] | None, NemotronStreamState]:
        """Flushes remaining raw PCM and causal mel tail into exact non-padded final frames."""
        if pending_raw.size > 0:
            pushed = state.mel_frontend.push(pending_raw)
            if pushed.shape[0] > 0:
                state.mel_buf = (
                    pushed if state.mel_buf.shape[0] == 0 else np.vstack([state.mel_buf, pushed])
                )
        flushed = state.mel_frontend.flush()
        if flushed.shape[0] > 0:
            state.mel_buf = (
                flushed if state.mel_buf.shape[0] == 0 else np.vstack([state.mel_buf, flushed])
            )

        collected: list[NDArray[np.float32]] = []
        while True:
            need = self._init_mel_frames if state.is_first_hop else self._hop_mel_frames
            if state.mel_buf.shape[0] < need:
                break
            chunk = state.mel_buf[:need]
            state.mel_buf = state.mel_buf[need:]
            collected.append(self._step_mel_chunk(chunk, state))

        rem = int(state.mel_buf.shape[0])
        if rem > 0 and (rem >= NEMOTRON_SUBSAMPLING_FACTOR or (state.is_first_hop and force_run)):
            need = self._init_mel_frames if state.is_first_hop else self._hop_mel_frames
            was_first = state.is_first_hop
            pad_rows = need - rem
            chunk = np.pad(
                state.mel_buf,
                ((0, pad_rows), (0, 0)),
                mode="constant",
                constant_values=_MEL_LOG_FLOOR,
            )
            state.mel_buf = np.zeros((0, FASTCONFORMER_MEL_BINS), dtype=np.float32)
            full_h = self._step_mel_chunk(chunk, state)
            # Matches exact 8x stride-2 subsampling count 1 + (T - 1) // 8 across hops
            # (Hop 0 consumes 25 mel frames -> 4 frames; each subsequent 8 mel frames -> 1).
            valid_frames = (
                1 + max(0, rem - 1) // NEMOTRON_SUBSAMPLING_FACTOR
                if was_first
                else rem // NEMOTRON_SUBSAMPLING_FACTOR
            )
            collected.append(full_h[: min(valid_frames, self.chunk_frames)])

        if not collected:
            return None, state
        return np.vstack(collected), state

    def close(self) -> None:
        """Releases ONNX Runtime sessions idempotently."""
        self._fe = None
        self._step = None


__all__ = [
    "NEMOTRON_HOP_MEL_FRAMES",
    "NEMOTRON_HOP_SAMPLES",
    "NEMOTRON_INIT_MEL_FRAMES",
    "NEMOTRON_SUBSAMPLING_FACTOR",
    "NemotronStreamState",
    "OnnxStreamNemotronBackend",
]
