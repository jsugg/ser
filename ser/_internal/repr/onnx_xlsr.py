"""Verified single-read ONNX Runtime Int8 XLS-R encoder loader and NumPy adapter."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from ser._internal.repr.backend import (
    EncodedSequence,
    FeatureMatrix,
    FeatureVector,
    PoolingWindow,
    overlap_frame_mask,
)
from ser._internal.runtime.onnx_runtime import import_onnxruntime
from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE

ONNX_MAX_CHUNK_SECONDS: Final[int] = 10
ONNX_MAX_CHUNK_SAMPLES: Final[int] = ONNX_MAX_CHUNK_SECONDS * CANONICAL_SAMPLE_RATE
# Pinned XLS-R 300M convolutional minimum: kernels (10,3,3,3,3,2,2), strides (5,2,2,2,2,2,2).
XLSR_CONV_MIN_SAMPLES: Final[int] = 400
XLSR_HIDDEN_SIZE: Final[int] = 1024
ONNX_INPUT_NAME: Final[str] = "input_values"
ONNX_OUTPUT_NAME: Final[str] = "last_hidden_state"
_READ_CHUNK_BYTES: Final[int] = 4 * 1024 * 1024
_DIGEST: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_STAGED_FILENAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.onnx")


@dataclass(frozen=True)
class PinnedOnnxGraph:
    """Approved Int8 graph exported from one pinned XLS-R checkpoint."""

    sha256: str
    size_bytes: int
    opset_version: int
    quantization_options: tuple[tuple[str, object], ...]
    layer_policy: str = "last"


# scripts/export_medium_onnx.py output for the ADR 0008 checkpoint; two independent exports
# on lex produced these bytes.
PINNED_ONNX_GRAPHS: Final[Mapping[tuple[str, str], PinnedOnnxGraph]] = MappingProxyType(
    {
        ("facebook/wav2vec2-xls-r-300m", "13c621bf60edceade45b15915ef17bfbe73e4979"): (
            PinnedOnnxGraph(
                sha256="fe9137fac2d62dc0bf17ba54e932b162fd621f9133ab3795821472c07326ba35",
                size_bytes=354_940_738,
                opset_version=17,
                quantization_options=(
                    ("op_types_to_quantize", ("MatMul", "Gemm")),
                    ("per_channel", False),
                    ("reduce_range", False),
                    ("use_external_data_format", False),
                    ("weight_type", "QInt8"),
                ),
            )
        ),
    }
)


# Approved graphs exported with a non-default ``--layer-policy``, keyed by
# ``(repo_id, revision, layer_policy)``; the ``last`` graphs stay in ``PINNED_ONNX_GRAPHS``.
PINNED_ONNX_LAYER_GRAPHS: Final[Mapping[tuple[str, str, str], PinnedOnnxGraph]] = MappingProxyType(
    {
        (
            "facebook/wav2vec2-xls-r-300m",
            "13c621bf60edceade45b15915ef17bfbe73e4979",
            "layers:18,19,20,21",
        ): PinnedOnnxGraph(
            sha256="a3018885d51d36edeed16c2c3774d2f19fc2078f7b67536194300862d30c237b",
            size_bytes=318_100_896,
            opset_version=21,
            quantization_options=(
                ("activation_type", "QUInt16"),
                ("calibration_clip_count", 320),
                (
                    "calibration_digest",
                    "13fd10f97cccb14478e160a9d08bf3bee726c8c3b8f42d7728124a001593ab61",
                ),
                ("calibration_method", "minmax"),
                ("op_types_to_quantize", ("MatMul", "Gemm")),
                ("per_channel", True),
                ("quant_format", "QDQ"),
                ("quantization_mode", "static"),
                ("reduce_range", False),
                ("use_external_data_format", False),
                ("weight_type", "QInt8"),
            ),
            layer_policy="layers:18,19,20,21",
        ),
    }
)


def pinned_onnx_graph(
    repo_id: str, revision: str, *, layer_policy: str = "last"
) -> PinnedOnnxGraph | None:
    """Returns the approved graph for one checkpoint and layer policy, if any."""
    if layer_policy == "last":
        graph = PINNED_ONNX_GRAPHS.get((repo_id, revision))
    else:
        graph = PINNED_ONNX_LAYER_GRAPHS.get((repo_id, revision, layer_policy))
    if graph is None or graph.layer_policy != layer_policy:
        return None
    return graph


class OnnxGraphNotPinned(ValueError):
    """The source pins no Int8 graph for this checkpoint and encoder layer policy."""


def require_pinned_onnx_graph(model_id: str, *, layer_policy: str) -> PinnedOnnxGraph:
    """Returns the source-pinned graph for ``model_id`` (``repo@revision``) and layer policy.

    Every path that opens an ONNX session, for training or analysis, takes the expected digest
    and size from this pin and never from a caller-supplied record.
    """
    repo_id, _, revision = model_id.rpartition("@")
    graph = pinned_onnx_graph(repo_id, revision, layer_policy=layer_policy)
    if graph is None:
        raise OnnxGraphNotPinned(
            f"No pinned Int8 ONNX graph exists for encoder layer policy {layer_policy!r} "
            f"and {model_id}."
        )
    return graph


class OnnxGraphDigestMismatch(RuntimeError):
    """The graph bytes do not hash to the pinned SHA-256."""


class _NodeArg(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def shape(self) -> Sequence[object]: ...

    @property
    def type(self) -> str: ...


class _OnnxSession(Protocol):
    def get_inputs(self) -> Sequence[_NodeArg]: ...

    def get_outputs(self) -> Sequence[_NodeArg]: ...

    def run(
        self,
        output_names: list[str] | None,
        input_feed: Mapping[str, NDArray[np.float32]],
    ) -> Sequence[object]: ...


def staging_root() -> str:
    """The temporary directory, chosen as ``tempfile`` would but never written to its cache."""
    cached: str | bytes | None = tempfile.tempdir
    if cached is not None:
        return os.path.abspath(os.fsdecode(cached))
    candidates = [os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP")]
    if os.name == "nt":
        candidates += [os.path.expandvars(r"%SYSTEMROOT%\Temp"), r"c:\temp", r"c:\tmp", r"\temp"]
    else:
        candidates += ["/tmp", "/var/tmp", "/usr/tmp"]
    candidates.append(os.getcwd())
    for candidate in candidates:
        if candidate and os.path.isdir(candidate) and os.access(candidate, os.W_OK | os.X_OK):
            return os.path.abspath(candidate)
    raise FileNotFoundError("No usable temporary directory for ONNX graph staging.")


@contextmanager
def _staged_verified_onnx_path(
    path: Path,
    *,
    expected_sha256: str,
    expected_size_bytes: int,
    staging_dir: str,
    staged_filename: str = "model.onnx",
) -> Iterator[Path]:
    """Reads a regular ONNX file once into a private verified temp file and removes it on exit.

    Opens ``path`` once with ``O_NONBLOCK`` and checks ``fstat`` before reading so FIFOs,
    directories, devices, and mismatched file sizes are refused immediately. Streams in fixed
    4 MiB chunks into a private ``0600`` file inside a ``0700`` temporary directory while
    computing SHA-256, avoiding a full-graph Python bytes buffer during ORT session creation
    and preventing TOCTOU swaps between verification and session loading.
    """
    if _STAGED_FILENAME.fullmatch(staged_filename) is None:
        raise ValueError(f"Invalid ONNX staging filename {staged_filename!r}.")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"{path.name} is not a regular file.")
        if info.st_size != expected_size_bytes:
            raise ValueError(
                f"{path.name} has size {info.st_size} bytes, "
                f"not the pinned {expected_size_bytes} bytes."
            )
    except BaseException:
        os.close(descriptor)
        raise

    with ExitStack() as outer_stack:
        with ExitStack() as io_stack:
            src = io_stack.enter_context(open(descriptor, "rb", buffering=0))
            tmpdir = outer_stack.enter_context(
                tempfile.TemporaryDirectory(prefix="ser-onnx-", dir=staging_dir)
            )
            os.chmod(tmpdir, 0o700)
            staged_path = Path(tmpdir) / staged_filename
            staged_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            out_fd = os.open(staged_path, staged_flags, 0o600)
            try:
                dst = io_stack.enter_context(open(out_fd, "wb"))
            except BaseException:
                os.close(out_fd)
                raise

            hasher = hashlib.sha256()
            total_bytes = 0
            buffer = bytearray(min(_READ_CHUNK_BYTES, expected_size_bytes))
            view = memoryview(buffer)
            io_stack.callback(view.release)
            remaining = expected_size_bytes
            while remaining > 0:
                target = view[: min(len(buffer), remaining)]
                count = src.readinto(target)
                if not count:
                    raise OSError(f"{path.name} became shorter while it was read.")
                chunk = target[:count]
                total_bytes += count
                remaining -= count
                hasher.update(chunk)
                dst.write(chunk)
            if src.read(1):
                raise OSError(f"{path.name} grew while it was read.")
            dst.flush()

        if total_bytes != expected_size_bytes:
            raise OSError(f"{path.name} became shorter while it was read.")

        actual_sha256 = hasher.hexdigest()
        if actual_sha256 != expected_sha256:
            raise OnnxGraphDigestMismatch(
                f"{path.name} has SHA-256 digest {actual_sha256}, not the pinned {expected_sha256}."
            )
        yield staged_path


def _create_onnx_session(model_path: Path, *, max_threads: int) -> _OnnxSession:
    """Creates a CPU-only ORT session from a verified file path with arena/pattern disabled."""
    try:
        ort = import_onnxruntime()
    except ModuleNotFoundError as err:
        raise RuntimeError(
            "Medium ONNX encoder requires optional dependency `onnxruntime`. "
            "Install `ser[medium-onnx]` and retry."
        ) from err

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = max_threads
    sess_options.inter_op_num_threads = 1
    sess_options.enable_cpu_mem_arena = False
    sess_options.enable_mem_pattern = False
    sess_options.add_session_config_entry("session.disable_prepacking", "1")
    session = ort.InferenceSession(
        str(model_path),
        sess_options,
        providers=["CPUExecutionProvider"],
    )
    if hasattr(session, "_model_bytes"):
        session._model_bytes = None
    return cast(_OnnxSession, session)


def _is_dynamic_dim(dim: object) -> bool:
    return dim is None or isinstance(dim, str)


def _is_batch_one_or_dynamic(dim: object) -> bool:
    return _is_dynamic_dim(dim) or (type(dim) is int and dim == 1)


def _validate_session_io(session: _OnnxSession) -> int:
    """Validates the pinned XLS-R ONNX input/output contract and returns hidden size."""
    inputs = list(session.get_inputs())
    if len(inputs) != 1 or inputs[0].name != ONNX_INPUT_NAME:
        raise RuntimeError(
            f"ONNX XLS-R graph must declare a single input named {ONNX_INPUT_NAME!r}."
        )
    input_shape = inputs[0].shape
    if len(input_shape) != 2:
        raise RuntimeError(
            "ONNX XLS-R graph input `input_values` must have rank-2 shape [1, samples]."
        )
    if not _is_batch_one_or_dynamic(input_shape[0]):
        raise RuntimeError(
            "ONNX XLS-R graph input `input_values` must have batch dimension 1 or dynamic, "
            f"not {input_shape[0]!r}."
        )
    if not _is_dynamic_dim(input_shape[1]):
        raise RuntimeError(
            "ONNX XLS-R graph input `input_values` must have a dynamic variable sample length, "
            f"not {input_shape[1]!r}."
        )
    if inputs[0].type != "tensor(float)":
        raise RuntimeError(
            f"ONNX XLS-R graph input `input_values` must be tensor(float), not {inputs[0].type!r}."
        )

    outputs = list(session.get_outputs())
    if len(outputs) != 1 or outputs[0].name != ONNX_OUTPUT_NAME:
        raise RuntimeError(
            f"ONNX XLS-R graph must declare a single output named {ONNX_OUTPUT_NAME!r}."
        )
    output_shape = outputs[0].shape
    if len(output_shape) != 3:
        raise RuntimeError(
            "ONNX XLS-R graph output `last_hidden_state` must have rank-3 shape [1, frames, 1024]."
        )
    if not _is_batch_one_or_dynamic(output_shape[0]):
        raise RuntimeError(
            "ONNX XLS-R graph output `last_hidden_state` must have batch dimension 1 or dynamic, "
            f"not {output_shape[0]!r}."
        )
    if not _is_dynamic_dim(output_shape[1]):
        raise RuntimeError(
            "ONNX XLS-R graph output `last_hidden_state` must have a dynamic frame dimension, "
            f"not {output_shape[1]!r}."
        )
    if outputs[0].type != "tensor(float)":
        raise RuntimeError(
            "ONNX XLS-R graph output `last_hidden_state` must be tensor(float), "
            f"not {outputs[0].type!r}."
        )

    hidden_dim = output_shape[2]
    if type(hidden_dim) is not int or hidden_dim != XLSR_HIDDEN_SIZE:
        raise RuntimeError(
            "ONNX XLS-R graph output `last_hidden_state` must have static hidden width "
            f"{XLSR_HIDDEN_SIZE}, not {hidden_dim!r}."
        )
    return hidden_dim


def prepare_onnx_chunk_input(
    audio_chunk: NDArray[np.float32],
    *,
    min_samples: int = XLSR_CONV_MIN_SAMPLES,
) -> NDArray[np.float32]:
    """Pads short chunks to the conv minimum and applies XLS-R zero-mean unit-variance norm."""
    chunk = np.asarray(audio_chunk, dtype=np.float32)
    if chunk.ndim != 1 or chunk.size == 0:
        raise ValueError("audio_chunk must be a non-empty 1D array.")
    if min_samples <= 0:
        raise ValueError("min_samples must be a positive integer.")
    if chunk.size < min_samples:
        chunk = np.pad(chunk, (0, min_samples - chunk.size), mode="constant")
    mean = chunk.mean()
    variance = chunk.var()
    normalized = (chunk - mean) / np.sqrt(variance + 1e-7)
    return np.ascontiguousarray(normalized.astype(np.float32, copy=False)[np.newaxis, :])


class OnnxXLSRBackend:
    """CPU-only ONNX Runtime Int8 XLS-R backend with 10 s chunking and NumPy preprocessing."""

    def __init__(
        self,
        *,
        session: _OnnxSession,
        hidden_size: int,
        onnx_sha256: str,
        onnx_size_bytes: int,
        max_chunk_seconds: int = ONNX_MAX_CHUNK_SECONDS,
        between_chunks: Callable[[], None] | None = None,
    ) -> None:
        if max_chunk_seconds <= 0:
            raise ValueError("max_chunk_seconds must be a positive integer.")
        if hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer.")
        self._session: _OnnxSession | None = session
        self._hidden_size = hidden_size
        self._onnx_sha256 = onnx_sha256
        self._onnx_size_bytes = onnx_size_bytes
        self._max_chunk_seconds = max_chunk_seconds
        self._between_chunks = between_chunks

    @property
    def backend_id(self) -> str:
        """Stable backend identifier shared with the medium XLS-R contract."""
        return "hf_xlsr"

    @property
    def feature_dim(self) -> int:
        """Hidden-state embedding dimension returned per encoded frame."""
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
        """Maximum chunk duration in seconds (10 s / 160,000 samples at 16 kHz)."""
        return self._max_chunk_seconds

    def close(self) -> None:
        """Releases the underlying ONNX Runtime session."""
        self._session = None

    def encode_sequence(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
    ) -> EncodedSequence:
        """Encodes canonical 16 kHz mono audio in 10 s chunks with short-tail padding."""
        if self._session is None:
            raise RuntimeError("ONNX XLS-R encoder session is closed.")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer.")
        if sample_rate != CANONICAL_SAMPLE_RATE:
            raise ValueError(
                f"XLS-R expects audio sampled at {CANONICAL_SAMPLE_RATE} Hz, not {sample_rate} Hz; "
                "convert it with audio_utils.to_canonical_audio."
            )
        if audio.ndim != 1:
            raise ValueError("audio must be mono (1D array).")
        if audio.size == 0:
            raise ValueError("audio must contain at least one sample.")

        normalized_audio = np.asarray(audio, dtype=np.float32)
        chunk_size_samples = self._max_chunk_seconds * sample_rate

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

            input_values = prepare_onnx_chunk_input(audio_chunk)
            raw_outputs = self._session.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: input_values})
            if len(raw_outputs) != 1:
                raise RuntimeError("ONNX XLS-R encoder returned an unexpected number of outputs.")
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
            raise RuntimeError("ONNX XLS-R encoder did not produce frame embeddings.")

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
                raise RuntimeError("ONNX XLS-R encoder expects batch size 1 per chunk.")
            embeddings = embeddings[0]
        if embeddings.ndim != 2:
            raise RuntimeError(
                "ONNX XLS-R encoder produced invalid hidden-state rank; expected 2D or 3D output."
            )
        if embeddings.shape[0] <= 0:
            raise RuntimeError("ONNX XLS-R encoder produced zero frame embeddings.")
        if embeddings.shape[1] != self._hidden_size:
            raise RuntimeError(
                "ONNX XLS-R encoder output dimension does not match graph hidden_size."
            )
        if not np.all(np.isfinite(embeddings)):
            raise RuntimeError("ONNX XLS-R encoder produced non-finite embeddings.")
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


def load_verified_onnx_encoder(
    onnx_path: Path | str,
    *,
    expected_sha256: str,
    expected_size_bytes: int,
    max_threads: int,
    staging_dir: Path | str | None = None,
    between_chunks: Callable[[], None] | None = None,
) -> OnnxXLSRBackend:
    """Loads a local ONNX Int8 XLS-R graph after single-read size and SHA-256 verification."""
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

    hidden_size = _validate_session_io(session)
    return OnnxXLSRBackend(
        session=session,
        hidden_size=hidden_size,
        onnx_sha256=expected_sha256,
        onnx_size_bytes=expected_size_bytes,
        between_chunks=between_chunks,
    )
