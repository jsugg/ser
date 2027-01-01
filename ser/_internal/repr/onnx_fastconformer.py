"""Verified single-read ONNX Runtime Int8 FastConformer offline encoder (Parakeet-TDT-v3)."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from ser._internal.repr.backend import (
    EncodedSequence,
    FeatureMatrix,
    FeatureVector,
    PoolingWindow,
    overlap_frame_mask,
)
from ser._internal.repr.mel_frontend import (
    FASTCONFORMER_MEL_BINS,
    FASTCONFORMER_NORM_EPS,
    extract_fastconformer_log_mel,
)
from ser._internal.repr.onnx_xlsr import (
    _DIGEST,
    ONNX_MAX_CHUNK_SECONDS,
    OnnxGraphNotPinned,
    PinnedOnnxGraph,
    _create_onnx_session,
    _staged_verified_onnx_path,
    staging_root,
)
from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE
from ser.runtime.contracts import LicenceRecord

FASTCONFORMER_ONNX_INPUT_NAME: Final[str] = "input_features"
FASTCONFORMER_ONNX_OUTPUT_NAME: Final[str] = "last_hidden_state"
FASTCONFORMER_MIN_SAMPLES: Final[int] = 800  # >= 5 mel frames -> >= 1 8x-subsampled frame
FASTCONFORMER_HIDDEN_SIZE: Final[int] = 1024

# Explicit per-repo licence provenance for supported FastConformer checkpoints.
PINNED_FASTCONFORMER_LICENCES: Final[Mapping[str, LicenceRecord]] = MappingProxyType(
    {
        "nvidia/parakeet-tdt-0.6b-v3": LicenceRecord(
            name="nvidia/parakeet-tdt-0.6b-v3",
            licence="cc-by-4.0",
            licence_class="open",
            source="https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3",
        ),
        "nvidia/nemotron-3.5-asr-streaming-0.6b": LicenceRecord(
            name="nvidia/nemotron-3.5-asr-streaming-0.6b",
            licence="openmdw-1.1",
            licence_class="open",
            source="https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b",
        ),
    }
)

# Pinned HF source file digests (config.json, model.safetensors, processor_config.json).
PINNED_FASTCONFORMER_SOURCE_SHA256: Final[Mapping[tuple[str, str], Mapping[str, str]]] = (
    MappingProxyType(
        {
            (
                "nvidia/parakeet-tdt-0.6b-v3",
                "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
            ): MappingProxyType(
                {
                    "config.json": (
                        "e747b85e1bdfd300c8b8ac63bac8dd5221f8fe9bc275b48d06c735fcd6971b6e"
                    ),
                    "model.safetensors": (
                        "3a2026366188c8c68598edbbff92f8d11590a08e0ae2e6775544e7b07d6a5e11"
                    ),
                    "processor_config.json": (
                        "8346a93a3b987fa1dec57a78f045cd0817d21786589a5a096b41a57a446fd1d7"
                    ),
                }
            ),
            (
                "nvidia/nemotron-3.5-asr-streaming-0.6b",
                "ea30d66debe3740a08b573244286791d423d6b3e",
            ): MappingProxyType(
                {
                    "config.json": (
                        "62d186fd91f518e00e7867500f1f5819225e8ee95ea3e21b546514bf2048e845"
                    ),
                    "model.safetensors": (
                        "9eebdd6590289cb3030f310858f3df93256600a800a3e8200c5993d5f967e174"
                    ),
                    "processor_config.json": (
                        "ec47870f1091ea4f25539208387b45b902c92d0e3f997a30061ef88f73437ab0"
                    ),
                }
            ),
        }
    )
)

# Approved FastConformer Int8 ONNX graphs keyed by (repo_id, revision, layer_policy).
# Static A16W8 QDQ (opset 21, QUInt16 activations + QInt8 weights, per_channel=False) passes the
# 420-clip perturbation invariance gate (gain p95=0.0002, pcm16 p95=0.0012, 0/236 margin flips).
PINNED_FASTCONFORMER_ONNX_GRAPHS: Final[Mapping[tuple[str, str, str], PinnedOnnxGraph]] = (
    MappingProxyType(
        {
            (
                "nvidia/parakeet-tdt-0.6b-v3",
                "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
                "layers:10,11,12,13,14,15,16,17,18,19,20,21",
            ): PinnedOnnxGraph(
                sha256="3d720deb430c8976a41e01410f1449e1a23f4aad2b44d4a92b584568cafc03cb",
                size_bytes=536_312_230,
                opset_version=21,
                quantization_options=(
                    ("activation_type", "QUInt16"),
                    ("calibration_clip_count", 48),
                    (
                        "calibration_digest",
                        "1514c37d191ce37107ad248f3225482fb0e25294e3e6a4065fa48493f2cfbf51",
                    ),
                    ("calibration_method", "minmax"),
                    ("op_types_to_quantize", ("MatMul", "Gemm")),
                    ("per_channel", False),
                    ("pointwise_conv1d_folded_to_linear", True),
                    ("quant_format", "QDQ"),
                    ("quantization_mode", "static"),
                    ("reduce_range", False),
                    ("use_external_data_format", False),
                    ("weight_type", "QInt8"),
                ),
                layer_policy="layers:10,11,12,13,14,15,16,17,18,19,20,21",
            ),
        }
    )
)


# Additional approved FastConformer Int8 ONNX graphs keyed by (repo_id, revision, layer_policy).
# Dynamic QInt8 (opset 17, folded 1x1 convs) matches Static A16W8 (~0.999 cosine, 100% CREMA-D 42
# top-1 agreement) at ~5.8x faster CPU phrase latency (~46-96 ms for 2-6.4 s phrases on Zen 5 2T).
PINNED_FASTCONFORMER_ONNX_ALTERNATES: Final[
    Mapping[tuple[str, str, str], tuple[PinnedOnnxGraph, ...]]
] = MappingProxyType(
    {
        (
            "nvidia/parakeet-tdt-0.6b-v3",
            "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
            "layers:10,11,12,13,14,15,16,17,18,19,20,21",
        ): (
            PinnedOnnxGraph(
                sha256="4e20e4f7d6f038672a797f7e900189bc6fe7cbc91d2d52d87b8b80d56eceb741",
                size_bytes=535_817_845,
                opset_version=17,
                quantization_options=(
                    ("op_types_to_quantize", ("MatMul", "Gemm")),
                    ("per_channel", False),
                    ("pointwise_conv1d_folded_to_linear", True),
                    ("quantization_mode", "dynamic"),
                    ("reduce_range", False),
                    ("use_external_data_format", False),
                    ("weight_type", "QInt8"),
                ),
                layer_policy="layers:10,11,12,13,14,15,16,17,18,19,20,21",
            ),
        ),
    }
)


def pinned_fastconformer_onnx_graph(
    repo_id: str,
    revision: str,
    *,
    layer_policy: str = "last",
    onnx_sha256: str | None = None,
) -> PinnedOnnxGraph | None:
    """Returns the approved FastConformer Int8 graph for one checkpoint and layer policy, if any.

    When ``onnx_sha256`` is supplied, matches the primary pin or any approved alternate pin for
    the same ``(repo_id, revision, layer_policy)`` tuple.
    """
    key = (repo_id, revision, layer_policy)
    primary = PINNED_FASTCONFORMER_ONNX_GRAPHS.get(key)
    if primary is not None and primary.layer_policy != layer_policy:
        primary = None
    if onnx_sha256 is not None:
        if primary is not None and primary.sha256 == onnx_sha256:
            return primary
        for alternate in PINNED_FASTCONFORMER_ONNX_ALTERNATES.get(key, ()):
            if alternate.layer_policy == layer_policy and alternate.sha256 == onnx_sha256:
                return alternate
    return primary


def require_pinned_fastconformer_onnx_graph(
    model_id: str,
    *,
    layer_policy: str = "last",
    onnx_sha256: str | None = None,
) -> PinnedOnnxGraph:
    """Returns the source-pinned FastConformer Int8 ONNX graph for ``model_id`` and ``layer_policy``."""
    repo_id, separator, revision = model_id.rpartition("@")
    if not separator or not repo_id or not revision:
        raise OnnxGraphNotPinned(
            f"ONNX FastConformer encoder requires a revision-pinned model_id, got {model_id!r}."
        )
    graph = pinned_fastconformer_onnx_graph(
        repo_id, revision, layer_policy=layer_policy, onnx_sha256=onnx_sha256
    )
    if graph is None:
        raise OnnxGraphNotPinned(
            f"No pinned Int8 FastConformer ONNX graph exists for {model_id!r} "
            f"(layer_policy={layer_policy!r})."
        )
    return graph


def _validate_fastconformer_session_io(session: Any) -> int:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or inputs[0].name != FASTCONFORMER_ONNX_INPUT_NAME:
        raise RuntimeError(
            "ONNX FastConformer graph must declare a single input named "
            f"{FASTCONFORMER_ONNX_INPUT_NAME!r}."
        )
    if len(outputs) != 1 or outputs[0].name != FASTCONFORMER_ONNX_OUTPUT_NAME:
        raise RuntimeError(
            "ONNX FastConformer graph must declare a single output named "
            f"{FASTCONFORMER_ONNX_OUTPUT_NAME!r}."
        )
    in_shape = inputs[0].shape
    if (
        not isinstance(in_shape, (list, tuple))
        or len(in_shape) != 3
        or (isinstance(in_shape[2], int) and in_shape[2] != FASTCONFORMER_MEL_BINS)
    ):
        raise RuntimeError(
            f"ONNX FastConformer input must have rank-3 shape (batch, time, 128), got {in_shape!r}."
        )
    out_shape = outputs[0].shape
    if not isinstance(out_shape, (list, tuple)) or len(out_shape) != 3:
        raise RuntimeError(
            "ONNX FastConformer output must have rank-3 shape (batch, frames, hidden), "
            f"got {out_shape!r}."
        )
    hidden = out_shape[2]
    if isinstance(hidden, int) and hidden > 0:
        return hidden
    return FASTCONFORMER_HIDDEN_SIZE


class OnnxFastConformerBackend:
    """Offline CPU ONNX Runtime Int8 FastConformer sequence encoder (e.g. Parakeet-TDT-v3)."""

    def __init__(
        self,
        *,
        session: Any,
        hidden_size: int,
        onnx_sha256: str,
        onnx_size_bytes: int,
        max_chunk_seconds: int = ONNX_MAX_CHUNK_SECONDS,
        normalize_mel_per_feature: bool = True,
        between_chunks: Callable[[], None] | None = None,
    ) -> None:
        self._session: Any = session
        self._hidden_size = hidden_size
        self._onnx_sha256 = onnx_sha256
        self._onnx_size_bytes = onnx_size_bytes
        self._max_chunk_seconds = max_chunk_seconds
        self._normalize_mel_per_feature = normalize_mel_per_feature
        self._between_chunks = between_chunks

    @property
    def backend_id(self) -> str:
        """Identifier recorded on encoded sequences."""
        return "onnx_fastconformer"

    @property
    def feature_dim(self) -> int:
        """Hidden-state width emitted per 12.5 Hz frame."""
        return self._hidden_size

    @property
    def onnx_sha256(self) -> str:
        """Verified SHA-256 digest of the loaded ONNX graph."""
        return self._onnx_sha256

    @property
    def onnx_size_bytes(self) -> int:
        """Verified byte length of the loaded ONNX graph."""
        return self._onnx_size_bytes

    @property
    def max_chunk_seconds(self) -> int:
        """Maximum chunk duration in seconds (10 s at 16 kHz)."""
        return self._max_chunk_seconds

    def close(self) -> None:
        """Releases the underlying ONNX Runtime session."""
        self._session = None

    def encode_sequence(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
    ) -> EncodedSequence:
        """Encodes canonical 16 kHz mono audio in bounded 10 s chunks via pure-NumPy 128-mel."""
        if self._session is None:
            raise RuntimeError("ONNX FastConformer encoder session is closed.")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer.")
        if sample_rate != CANONICAL_SAMPLE_RATE:
            raise ValueError(
                f"FastConformer expects audio sampled at {CANONICAL_SAMPLE_RATE} Hz, not "
                f"{sample_rate} Hz; convert it with audio_utils.to_canonical_audio."
            )
        if audio.ndim != 1:
            raise ValueError("audio must be mono (1D array).")
        if audio.size == 0:
            raise ValueError("audio must contain at least one sample.")

        normalized_audio = np.asarray(audio, dtype=np.float32)
        chunk_size_samples = self._max_chunk_seconds * sample_rate
        multi_chunk = int(normalized_audio.size) > chunk_size_samples
        global_norm: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
        if multi_chunk and self._normalize_mel_per_feature:
            # Compute streaming utterance-wide per-feature mean/std so short trailing
            # chunks (e.g. 0.05 s past 10 s) are not amplified by self-normalization.
            count = 0
            mean = np.zeros((1, FASTCONFORMER_MEL_BINS), dtype=np.float64)
            m2 = np.zeros((1, FASTCONFORMER_MEL_BINS), dtype=np.float64)
            for start_index in range(0, int(normalized_audio.size), chunk_size_samples):
                end_index = min(start_index + chunk_size_samples, int(normalized_audio.size))
                seg = normalized_audio[start_index:end_index]
                if seg.size == 0:
                    continue
                if seg.size < FASTCONFORMER_MIN_SAMPLES:
                    seg = np.pad(seg, (0, FASTCONFORMER_MIN_SAMPLES - seg.size))
                raw_mel = extract_fastconformer_log_mel(seg, normalize_per_feature=False).astype(
                    np.float64, copy=False
                )
                n_b = int(raw_mel.shape[0])
                if n_b == 0:
                    continue
                mean_b = raw_mel.mean(axis=0, keepdims=True)
                m2_b = ((raw_mel - mean_b) ** 2).sum(axis=0, keepdims=True)
                if count == 0:
                    mean, m2, count = mean_b, m2_b, n_b
                else:
                    total = count + n_b
                    delta = mean_b - mean
                    mean = mean + delta * (float(n_b) / float(total))
                    m2 = m2 + m2_b + (delta**2) * (float(count * n_b) / float(total))
                    count = total
            if count > 1:
                denom = np.sqrt(m2 / float(count - 1)) + FASTCONFORMER_NORM_EPS
                global_norm = (mean, denom)

        chunk_embeddings: list[NDArray[np.float32]] = []
        chunk_starts: list[NDArray[np.float64]] = []
        chunk_ends: list[NDArray[np.float64]] = []

        for start_index in range(0, int(normalized_audio.size), chunk_size_samples):
            if start_index and self._between_chunks is not None:
                self._between_chunks()
            end_index = min(start_index + chunk_size_samples, int(normalized_audio.size))
            audio_chunk = normalized_audio[start_index:end_index]
            if audio_chunk.size == 0:
                continue
            if audio_chunk.size < FASTCONFORMER_MIN_SAMPLES:
                audio_chunk = np.pad(audio_chunk, (0, FASTCONFORMER_MIN_SAMPLES - audio_chunk.size))

            if global_norm is not None:
                chunk_mel = extract_fastconformer_log_mel(audio_chunk, normalize_per_feature=False)
                g_mean, g_denom = global_norm
                mel = np.ascontiguousarray(
                    (chunk_mel.astype(np.float64, copy=False) - g_mean) / g_denom,
                    dtype=np.float32,
                )
            else:
                mel = extract_fastconformer_log_mel(
                    audio_chunk, normalize_per_feature=self._normalize_mel_per_feature
                )
            input_features = np.ascontiguousarray(mel[None, :, :], dtype=np.float32)
            raw_outputs = self._session.run(
                [FASTCONFORMER_ONNX_OUTPUT_NAME],
                {FASTCONFORMER_ONNX_INPUT_NAME: input_features},
            )
            if len(raw_outputs) != 1:
                raise RuntimeError("ONNX FastConformer encoder returned unexpected output count.")
            embeddings = self._normalize_hidden_state(raw_outputs[0])

            chunk_start_seconds = float(start_index) / float(sample_rate)
            chunk_duration_seconds = float(end_index - start_index) / float(sample_rate)
            starts, ends = self._build_chunk_timestamps(
                chunk_start_seconds=chunk_start_seconds,
                chunk_duration_seconds=chunk_duration_seconds,
                frame_count=int(embeddings.shape[0]),
            )
            chunk_embeddings.append(embeddings)
            chunk_starts.append(starts)
            chunk_ends.append(ends)

        if not chunk_embeddings:
            raise RuntimeError("ONNX FastConformer encoder did not produce frame embeddings.")

        return EncodedSequence(
            embeddings=np.vstack(chunk_embeddings).astype(np.float32, copy=False),
            frame_start_seconds=np.concatenate(chunk_starts).astype(np.float64, copy=False),
            frame_end_seconds=np.concatenate(chunk_ends).astype(np.float64, copy=False),
            backend_id=self.backend_id,
        )

    def pool(
        self,
        encoded: EncodedSequence,
        windows: Sequence[PoolingWindow],
    ) -> FeatureMatrix:
        """Mean-pools frame embeddings for every overlapping pooling window."""
        if not windows:
            return np.empty((0, encoded.embeddings.shape[1]), dtype=np.float64)
        pooled_rows: list[FeatureVector] = []
        for window in windows:
            mask = overlap_frame_mask(encoded, window)
            pooled_rows.append(np.asarray(encoded.embeddings[mask].mean(axis=0), dtype=np.float64))
        return np.vstack(pooled_rows).astype(np.float64, copy=False)

    def _normalize_hidden_state(self, hidden_state: object) -> NDArray[np.float32]:
        embeddings = np.asarray(hidden_state, dtype=np.float32)
        if embeddings.ndim == 3:
            if embeddings.shape[0] != 1:
                raise RuntimeError("ONNX FastConformer encoder expects batch size 1 per chunk.")
            embeddings = embeddings[0]
        if embeddings.ndim != 2:
            raise RuntimeError(
                "ONNX FastConformer encoder produced invalid hidden-state rank; expected 2D or 3D."
            )
        if embeddings.shape[0] <= 0:
            raise RuntimeError("ONNX FastConformer encoder produced zero frame embeddings.")
        if embeddings.shape[1] != self._hidden_size:
            raise RuntimeError(
                "ONNX FastConformer encoder output width does not match graph hidden_size."
            )
        if not np.all(np.isfinite(embeddings)):
            raise RuntimeError("ONNX FastConformer encoder produced non-finite embeddings.")
        return np.ascontiguousarray(embeddings, dtype=np.float32)

    @staticmethod
    def _build_chunk_timestamps(
        *,
        chunk_start_seconds: float,
        chunk_duration_seconds: float,
        frame_count: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        frame_duration = chunk_duration_seconds / float(frame_count)
        starts = chunk_start_seconds + (np.arange(frame_count, dtype=np.float64) * frame_duration)
        ends = starts + frame_duration
        ends[-1] = chunk_start_seconds + chunk_duration_seconds
        return starts, ends


def load_verified_fastconformer_onnx_encoder(
    onnx_path: Path | str,
    *,
    expected_sha256: str,
    expected_size_bytes: int,
    max_threads: int,
    staging_dir: Path | str | None = None,
    between_chunks: Callable[[], None] | None = None,
) -> OnnxFastConformerBackend:
    """Loads a local FastConformer ONNX Int8 graph after single-read size and SHA-256 verification."""
    if not isinstance(expected_sha256, str) or _DIGEST.fullmatch(expected_sha256) is None:
        raise ValueError("expected_sha256 must be a 64-character lowercase hex SHA-256 digest.")
    if type(expected_size_bytes) is not int or expected_size_bytes <= 0:
        raise ValueError("expected_size_bytes must be a positive integer.")
    if type(max_threads) is not int or max_threads <= 0:
        raise ValueError("max_threads must be a positive integer.")

    path = Path(onnx_path)
    with _staged_verified_onnx_path(
        path,
        expected_sha256=expected_sha256,
        expected_size_bytes=expected_size_bytes,
        staging_dir=os.fspath(staging_dir) if staging_dir is not None else staging_root(),
    ) as staged_path:
        session = _create_onnx_session(staged_path, max_threads=max_threads)

    hidden_size = _validate_fastconformer_session_io(session)
    return OnnxFastConformerBackend(
        session=session,
        hidden_size=hidden_size,
        onnx_sha256=expected_sha256,
        onnx_size_bytes=expected_size_bytes,
        between_chunks=between_chunks,
    )


__all__ = [
    "FASTCONFORMER_HIDDEN_SIZE",
    "FASTCONFORMER_MIN_SAMPLES",
    "FASTCONFORMER_ONNX_INPUT_NAME",
    "FASTCONFORMER_ONNX_OUTPUT_NAME",
    "OnnxFastConformerBackend",
    "PINNED_FASTCONFORMER_LICENCES",
    "PINNED_FASTCONFORMER_ONNX_ALTERNATES",
    "PINNED_FASTCONFORMER_ONNX_GRAPHS",
    "PINNED_FASTCONFORMER_SOURCE_SHA256",
    "load_verified_fastconformer_onnx_encoder",
    "pinned_fastconformer_onnx_graph",
    "require_pinned_fastconformer_onnx_graph",
]
