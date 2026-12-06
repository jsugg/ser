"""XLS-R representation backend with encode-once/pool-many contracts."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import stat
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from io import FileIO
from pathlib import Path
from types import ModuleType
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
from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE
from ser._internal.utils.logger import get_logger
from ser._internal.utils.torch_inference import (
    TorchRuntime,
    inference_context,
    maybe_resolve_torch_runtime,
    move_inputs_to_runtime,
    move_model_to_runtime,
    runtime_with_dtype,
)

logger = get_logger(__name__)

WEIGHTS_FILE: Final[str] = "model.safetensors"
_FULL_COMMIT: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{40}")
PINNED_FILE_SHA256: Final[dict[tuple[str, str], dict[str, str]]] = {
    ("facebook/wav2vec2-xls-r-300m", "13c621bf60edceade45b15915ef17bfbe73e4979"): {
        "config.json": "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac",
        "preprocessor_config.json": (
            "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335"
        ),
        WEIGHTS_FILE: "683ca455157e8c9da75a67eb0c7737768f3db9f0876e3ca1fec53320babdfe6b",
    },
}
# The fields of the pinned XLS-R files; any other field is refused, so no field can name
# a second checkpoint, backbone, repository or path.
CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "activation_dropout",
        "apply_spec_augment",
        "architectures",
        "attention_dropout",
        "bos_token_id",
        "codevector_dim",
        "contrastive_logits_temperature",
        "conv_bias",
        "conv_dim",
        "conv_kernel",
        "conv_stride",
        "ctc_loss_reduction",
        "ctc_zero_infinity",
        "diversity_loss_weight",
        "do_stable_layer_norm",
        "eos_token_id",
        "feat_extract_activation",
        "feat_extract_dropout",
        "feat_extract_norm",
        "feat_proj_dropout",
        "feat_quantizer_dropout",
        "final_dropout",
        "gradient_checkpointing",
        "hidden_act",
        "hidden_dropout",
        "hidden_size",
        "initializer_range",
        "intermediate_size",
        "layer_norm_eps",
        "layerdrop",
        "mask_feature_length",
        "mask_feature_prob",
        "mask_time_length",
        "mask_time_prob",
        "model_type",
        "num_attention_heads",
        "num_codevector_groups",
        "num_codevectors_per_group",
        "num_conv_pos_embedding_groups",
        "num_conv_pos_embeddings",
        "num_feat_extract_layers",
        "num_hidden_layers",
        "num_negatives",
        "pad_token_id",
        "proj_codevector_dim",
        "torch_dtype",
        "transformers_version",
        "use_weighted_layer_sum",
    }
)
PREPROCESSOR_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "do_normalize",
        "feature_extractor_type",
        "feature_size",
        "padding_side",
        "padding_value",
        "return_attention_mask",
        "sampling_rate",
    }
)
_PRETRAINING_HEADS: Final[tuple[str, ...]] = ("project_hid.", "project_q.", "quantizer.")
_WEIGHT_NORM_KEYS: Final[dict[str, str]] = {
    "encoder.pos_conv_embed.conv.weight_g": (
        "encoder.pos_conv_embed.conv.parametrizations.weight.original0"
    ),
    "encoder.pos_conv_embed.conv.weight_v": (
        "encoder.pos_conv_embed.conv.parametrizations.weight.original1"
    ),
}


def _resolve_hub_file(
    repo_id: str,
    filename: str,
    *,
    revision: str | None,
    cache_dir: Path | None,
    local_files_only: bool,
) -> Path:
    hub = importlib.import_module("huggingface_hub")
    return Path(
        hub.hf_hub_download(
            repo_id,
            filename,
            revision=revision,
            cache_dir=None if cache_dir is None else str(cache_dir),
            local_files_only=local_files_only,
        )
    )


def _check_digest(label: str, filename: str, digest: str, expected: str | None) -> None:
    if expected is not None and digest != expected:
        raise RuntimeError(
            f"{label}: {filename} has SHA-256 digest {digest}, not the pinned {expected}."
        )


@contextmanager
def _open_regular_file(path: Path) -> Iterator[tuple[FileIO, int]]:
    """Opens a regular file and returns its stream and size.

    A final symbolic link is followed, because the hub cache links each snapshot file to
    its blob. The open does not block, so a FIFO or device is refused instead of waited on.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"{path.name} is not a regular file.")
    except BaseException:
        os.close(descriptor)
        raise
    with open(descriptor, "rb", buffering=0) as stream:
        yield stream, info.st_size


def _read_once(path: Path) -> bytearray:
    """Reads a regular file once, refusing changes to its size."""
    with _open_regular_file(path) as (stream, size):
        data = bytearray(size)
        view = memoryview(data)
        filled = 0
        while filled < len(data):
            count = stream.readinto(view[filled:])
            if not count:
                raise OSError(f"{path.name} became shorter while it was read.")
            filled += count
        view.release()
        if stream.read(1):
            raise OSError(f"{path.name} grew while it was read.")
    return data


def read_verified_weights(
    repo_id: str,
    revision: str | None,
    *,
    cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> tuple[bytearray, str, str]:
    """Reads an encoder's safetensors weights once and checks them against the pinned digest.

    Returns the bytes, their SHA-256 and the commit they came from. The caller must build
    the model from this buffer, never from the file again.
    """
    label = f"{repo_id}@{revision or 'main'}"
    try:
        path = _resolve_hub_file(
            repo_id,
            WEIGHTS_FILE,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        data = _read_once(path)
    except Exception as err:
        raise RuntimeError(
            f"{label}: {WEIGHTS_FILE} is not available at this commit ({type(err).__name__})."
        ) from err
    digest = hashlib.sha256(data).hexdigest()
    pinned = PINNED_FILE_SHA256.get((repo_id, revision or ""), {})
    _check_digest(label, WEIGHTS_FILE, digest, pinned.get(WEIGHTS_FILE))
    return data, digest, path.parent.name


# Safetensors stores tensor data little-endian; bfloat16 is read as its 16-bit pattern.
_SAFETENSORS_DTYPES: Final[dict[str, tuple[str, str]]] = {
    "F64": ("<f8", "float64"),
    "F32": ("<f4", "float32"),
    "F16": ("<f2", "float16"),
    "BF16": ("<i2", "bfloat16"),
}
_HOST_IS_LITTLE_ENDIAN: Final[bool] = sys.byteorder == "little"


_MAX_DIMENSION: Final[int] = 2**63 - 1
# The reference reader (safetensors 0.7.0) refuses a header longer than 100,000,000 bytes.
_MAX_HEADER_SIZE: Final[int] = 100_000_000


def _object_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"model.safetensors header repeats the key {key!r}.")
        result[key] = value
    return result


def _refuse_constant(token: str) -> object:
    raise ValueError(f"model.safetensors header uses the non-JSON token {token}.")


def _strict_int(token: str) -> int:
    if token == "-0":
        raise ValueError("model.safetensors header has the number -0.")
    return int(token)


@dataclass(frozen=True)
class _SafetensorEntry:
    name: str
    code: str
    dtype_name: str
    count: int
    shape: list[int]
    begin: int
    end: int


def _safetensors_header_size(length: bytearray, file_size: int) -> int:
    header_size = int.from_bytes(length, "little")
    if header_size > _MAX_HEADER_SIZE:
        raise ValueError("model.safetensors header is larger than the format allows.")
    if len(length) != 8 or header_size > file_size - 8:
        raise ValueError("model.safetensors header extends past the end of the file.")
    return header_size


def _safetensors_entries(raw_header: bytearray, data_size: int) -> list[_SafetensorEntry]:
    """Validates the header and returns tensor ranges in on-disk order."""
    base = 8 + len(raw_header)
    header = json.loads(
        raw_header.decode("utf-8"),
        object_pairs_hook=_object_without_duplicate_keys,
        parse_constant=_refuse_constant,
        parse_int=_strict_int,
    )
    json.dumps(header, ensure_ascii=False).encode("utf-8")
    if not isinstance(header, dict):
        raise ValueError("model.safetensors header is not a JSON object.")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(
        isinstance(value, str) for value in metadata.values()
    ):
        raise ValueError("model.safetensors metadata is not an object of strings.")
    entries: list[_SafetensorEntry] = []
    for name, entry in header.items():
        dtype = entry.get("dtype") if isinstance(entry, dict) else None
        if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPES:
            raise ValueError(f"model.safetensors tensor {name!r} has no supported dtype.")
        code, dtype_name = _SAFETENSORS_DTYPES[dtype]
        itemsize = np.dtype(code).itemsize
        shape, offsets = entry.get("shape"), entry.get("data_offsets")
        if not isinstance(shape, list) or not all(
            type(size) is int and 0 <= size <= _MAX_DIMENSION for size in shape
        ):
            raise ValueError(f"model.safetensors tensor {name!r} has an invalid shape.")
        if not (
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(type(offset) is int for offset in offsets)
        ):
            raise ValueError(f"model.safetensors tensor {name!r} has invalid offsets.")
        count = math.prod(shape)
        if offsets[1] - offsets[0] != count * itemsize or (base + offsets[0]) % itemsize:
            raise ValueError(f"model.safetensors tensor {name!r} does not match its offsets.")
        entries.append(
            _SafetensorEntry(name, code, dtype_name, count, shape, offsets[0], offsets[1])
        )
    entries.sort(key=lambda entry: (entry.begin, entry.end))
    position = 0
    for entry in entries:
        if entry.begin != position:
            raise ValueError("model.safetensors tensors overlap or leave a gap.")
        position = entry.end
    if position != data_size:
        raise ValueError("model.safetensors data section does not end with its last tensor.")
    return entries


def _tensor_from_safetensors(
    torch: ModuleType, entry: _SafetensorEntry, buffer: bytearray, *, offset: int = 0
) -> object:
    """Builds a view over verified bytes, copying only for big-endian hosts."""
    dtype = getattr(torch, entry.dtype_name)
    if not entry.count:
        tensor: object = torch.empty(entry.shape, dtype=dtype)
        return tensor
    array = np.frombuffer(buffer, dtype=np.dtype(entry.code), count=entry.count, offset=offset)
    if not _HOST_IS_LITTLE_ENDIAN:
        array = array.astype(array.dtype.newbyteorder("="))
    tensor = torch.from_numpy(array).view(dtype).reshape(entry.shape)
    return tensor


def _tensors_from_safetensors(buffer: bytearray) -> dict[str, object]:
    """Tensors over one safetensors buffer, every offset and length checked."""
    torch = importlib.import_module("torch")
    base = 8 + _safetensors_header_size(buffer[:8], len(buffer))
    return {
        entry.name: _tensor_from_safetensors(torch, entry, buffer, offset=base + entry.begin)
        for entry in _safetensors_entries(buffer[8:base], len(buffer) - base)
    }


def _encoder_state_dict(tensors: Mapping[str, object]) -> dict[str, object]:
    state: dict[str, object] = {}
    for name, tensor in tensors.items():
        key = name.removeprefix("wav2vec2.")
        if key.startswith(_PRETRAINING_HEADS):
            continue
        key = _WEIGHT_NORM_KEYS.get(key, key)
        if key in state:
            raise ValueError(f"model.safetensors names the encoder tensor {key!r} twice.")
        state[key] = tensor
    return state


def _model_from_weights(
    transformers_module: ModuleType, config: object, weights: bytearray
) -> _EncoderModel:
    torch = importlib.import_module("torch")
    state = _encoder_state_dict(_tensors_from_safetensors(weights))
    with torch.device("meta"):
        model = transformers_module.Wav2Vec2Model(config)
    model.load_state_dict(state, strict=True, assign=True)
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise ValueError("the weights do not cover every encoder tensor.")
    return cast(_EncoderModel, model)


class _FeatureExtractor(Protocol):
    """Runtime protocol for Hugging Face feature extractor callables."""

    def __call__(
        self,
        audio: NDArray[np.float32],
        *,
        sampling_rate: int,
        return_tensors: str,
        padding: bool,
    ) -> Mapping[str, object]:
        """Produces model-ready tensors from raw audio."""
        ...


class _ModelConfig(Protocol):
    """Runtime protocol for model configuration metadata."""

    @property
    def hidden_size(self) -> int:
        """Returns hidden-state embedding size."""
        ...


class _ModelOutput(Protocol):
    """Runtime protocol for model forward outputs."""

    @property
    def last_hidden_state(self) -> object:
        """Returns hidden-state tensor-like output."""
        ...


class _EncoderModel(Protocol):
    """Runtime protocol for sequence encoder models."""

    @property
    def config(self) -> _ModelConfig:
        """Returns model configuration metadata."""
        ...

    def eval(self) -> object:
        """Switches model to eval mode."""
        ...

    def __call__(self, **kwargs: object) -> _ModelOutput:
        """Runs forward pass and returns hidden-state outputs."""
        ...


@dataclass(frozen=True)
class VerifiedEncoder:
    """An encoder and its preprocessor, built from weights whose digest was checked."""

    feature_extractor: _FeatureExtractor
    model: _EncoderModel
    model_id: str
    revision: str
    file_digests: Mapping[str, str]


def _read_json_file(
    repo_id: str,
    revision: str,
    filename: str,
    cache_dir: Path | None,
    expected: str | None,
    *,
    local_files_only: bool,
) -> tuple[dict[str, object], str]:
    path = _resolve_hub_file(
        repo_id,
        filename,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    raw = bytes(_read_once(path))
    digest = hashlib.sha256(raw).hexdigest()
    _check_digest(f"{repo_id}@{revision}", filename, digest, expected)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"{repo_id}@{revision}: {filename} does not hold a JSON object.")
    return cast(dict[str, object], data), digest


def _allowed_fields(
    label: str,
    filename: str,
    data: Mapping[str, object],
    allowed: frozenset[str],
    kind: tuple[str, str],
) -> dict[str, object]:
    key, value = kind
    if data.get(key) != value:
        raise ValueError(f"{label}: {filename} {key} is {data.get(key)!r}, not {value!r}.")
    extra = sorted(set(data) - allowed)
    if extra:
        raise ValueError(f"{label}: {filename} field {extra[0]!r} is not allowed for XLS-R.")
    return {name: field for name, field in data.items() if name != key}


def load_verified_encoder(
    repo_id: str,
    revision: str | None,
    *,
    cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> VerifiedEncoder:
    """Loads an XLS-R encoder pinned to a full commit from its digest-checked files.

    The weights are read once, checked, and the model is built from those bytes. Only the
    wav2vec2 configuration, model and feature-extractor classes are built, from allow-listed
    fields; nothing but ``model.safetensors`` is loaded, and every failure is one
    ``RuntimeError`` line. A pair without pinned digests is trusted by whoever configured it.
    With ``local_files_only``, every file must already be in the local cache.
    """
    if revision is None or not _FULL_COMMIT.fullmatch(revision):
        raise RuntimeError(
            f"{repo_id}@{revision or ''}: the encoder is not pinned to a commit; "
            f"set it as {repo_id}@<40-character commit hash>."
        )
    transformers_module = importlib.import_module("transformers")
    pinned = PINNED_FILE_SHA256.get((repo_id, revision), {})
    weights, weights_digest, weights_revision = read_verified_weights(
        repo_id, revision, cache_dir=cache_dir, local_files_only=local_files_only
    )
    label = f"{repo_id}@{weights_revision}"
    try:
        config_data, config_digest = _read_json_file(
            repo_id,
            weights_revision,
            "config.json",
            cache_dir,
            pinned.get("config.json"),
            local_files_only=local_files_only,
        )
        extractor_data, extractor_digest = _read_json_file(
            repo_id,
            weights_revision,
            "preprocessor_config.json",
            cache_dir,
            pinned.get("preprocessor_config.json"),
            local_files_only=local_files_only,
        )
        config_fields = _allowed_fields(
            label, "config.json", config_data, CONFIG_FIELDS, ("model_type", "wav2vec2")
        )
        extractor_fields = _allowed_fields(
            label,
            "preprocessor_config.json",
            extractor_data,
            PREPROCESSOR_FIELDS,
            ("feature_extractor_type", "Wav2Vec2FeatureExtractor"),
        )
    except Exception as err:
        del weights
        message = str(err)
        if not message.startswith(f"{label}:"):
            message = (
                f"{label}: the encoder configuration could not be read ({type(err).__name__})."
            )
        raise RuntimeError(message) from err
    try:
        config = transformers_module.Wav2Vec2Config(**config_fields)
        feature_extractor = cast(
            _FeatureExtractor, transformers_module.Wav2Vec2FeatureExtractor(**extractor_fields)
        )
        model = _model_from_weights(transformers_module, config, weights)
    except Exception as err:
        raise RuntimeError(
            f"{label}: the encoder could not be loaded from "
            f"{WEIGHTS_FILE} ({type(err).__name__}); no other weight file is tried."
        ) from err
    finally:
        del weights
    model.eval()
    return VerifiedEncoder(
        feature_extractor=feature_extractor,
        model=model,
        model_id=repo_id,
        revision=weights_revision,
        file_digests={
            "config.json": config_digest,
            "preprocessor_config.json": extractor_digest,
            WEIGHTS_FILE: weights_digest,
        },
    )


class XLSRBackend:
    """XLS-R backend with bounded chunked encoding and deterministic pooling."""

    def __init__(
        self,
        *,
        model_id: str = "facebook/wav2vec2-xls-r-300m@13c621bf60edceade45b15915ef17bfbe73e4979",
        max_chunk_seconds: float = 30.0,
        cache_dir: Path | None = None,
        device: str = "auto",
        dtype: str = "auto",
        feature_extractor: _FeatureExtractor | None = None,
        model: _EncoderModel | None = None,
        layer_policy: str | None = None,
    ) -> None:
        """Initializes backend and optional injected test doubles.

        Args:
            model_id: Hugging Face model id for XLS-R backbone loading.
            max_chunk_seconds: Maximum chunk duration for bounded-memory encoding.
            cache_dir: Optional Hugging Face cache root for model/processor downloads.
            feature_extractor: Optional injected feature extractor for deterministic tests.
            model: Optional injected model for deterministic tests.

        Raises:
            ValueError: If any configuration values are invalid.
        """
        if not model_id:
            raise ValueError("model_id must be a non-empty string.")
        if not np.isfinite(max_chunk_seconds) or max_chunk_seconds <= 0.0:
            raise ValueError("max_chunk_seconds must be greater than zero.")
        if (feature_extractor is None) ^ (model is None):
            raise ValueError(
                "feature_extractor and model must be provided together or omitted together."
            )
        self._model_id, separator, requested_revision = model_id.rpartition("@")
        if not separator:
            self._model_id = model_id
            requested_revision = ""
        if not self._model_id:
            raise ValueError("model_id repository must be non-empty.")
        self._requested_revision = requested_revision or None
        self._max_chunk_seconds = max_chunk_seconds
        self._cache_dir = cache_dir
        self._device = device
        self._dtype = dtype
        self._feature_extractor = feature_extractor
        self._model = model
        self._uses_injected_components = feature_extractor is not None and model is not None
        self._torch_runtime: TorchRuntime | None = None
        self._weights_revision: str | None = None
        self._file_digests: dict[str, str] = {}
        from ser._internal.repr.layer_selection import (
            parse_layer_selection_policy,
            resolve_layer_selection_policy,
        )

        self._layer_policy = (
            parse_layer_selection_policy(layer_policy)
            if layer_policy is not None
            else resolve_layer_selection_policy()
        )

    @property
    def backend_id(self) -> str:
        """Stable backend identifier used by runtime capability registry."""
        return "hf_xlsr"

    @property
    def model_revision(self) -> str | None:
        """Returns the exact Hugging Face commit resolved by the loaded model."""
        _, model = self._ensure_runtime_components()
        if self._weights_revision is not None:
            return self._weights_revision
        revision = getattr(model.config, "_commit_hash", None)
        return revision.strip() if isinstance(revision, str) and revision.strip() else None

    @property
    def encoder_provenance(self) -> dict[str, object]:
        """Returns the loaded encoder's repository, weights commit and file digests."""
        _ = self.model_revision
        return {
            "model_id": self._model_id,
            "revision": self.model_revision,
            "files": dict(sorted(self._file_digests.items())),
        }

    @property
    def feature_dim(self) -> int:
        """Returns dynamic embedding size from model configuration."""
        _, model = self._ensure_runtime_components()
        hidden_size = getattr(model.config, "hidden_size", None)
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise RuntimeError("XLSR model configuration is missing a valid positive hidden_size.")
        return hidden_size

    def prepare_runtime(self) -> None:
        """Preloads model runtime components before timed inference compute."""
        self._ensure_runtime_components()

    def encode_sequence(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
    ) -> EncodedSequence:
        """Encodes audio to frame embeddings with explicit chunk-aware timestamps.

        Args:
            audio: Mono waveform samples.
            sample_rate: Sample rate in Hz.

        Returns:
            Encoded sequence with frame embeddings and timestamp arrays.

        Raises:
            ValueError: If input audio/sample-rate invariants are violated.
            RuntimeError: If dependencies or model outputs are invalid.
        """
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
        chunk_size_samples = max(
            1,
            int(round(self._max_chunk_seconds * float(sample_rate))),
        )

        chunk_embeddings: list[NDArray[np.float32]] = []
        chunk_starts: list[NDArray[np.float64]] = []
        chunk_ends: list[NDArray[np.float64]] = []

        for start_index in range(0, int(normalized_audio.size), chunk_size_samples):
            end_index = min(start_index + chunk_size_samples, int(normalized_audio.size))
            audio_chunk = normalized_audio[start_index:end_index]
            if audio_chunk.size == 0:
                continue

            embeddings = self._encode_chunk(audio_chunk, sample_rate)
            if embeddings.shape[1] != self.feature_dim:
                raise RuntimeError(
                    "XLSR encoder output dimension does not match model hidden_size."
                )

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
            raise RuntimeError("XLSR backend did not produce frame embeddings.")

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

    def _encode_chunk(
        self,
        audio_chunk: NDArray[np.float32],
        sample_rate: int,
    ) -> NDArray[np.float32]:
        """Encodes a single chunk and normalizes output to 2D frame matrix."""
        feature_extractor, model = self._ensure_runtime_components()
        inputs = feature_extractor(
            audio_chunk,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=False,
        )
        runtime = self._get_torch_runtime()
        if runtime is not None:
            inputs = move_inputs_to_runtime(
                inputs,
                runtime,
                dtype_keys=frozenset({"input_values"}),
            )
        embeddings = self._encode_with_model(model=model, inputs=inputs)
        if runtime is None or runtime.dtype_name == "float32":
            return embeddings
        if np.all(np.isfinite(embeddings)):
            return embeddings

        fallback_runtime = runtime_with_dtype(runtime, dtype="float32")
        if fallback_runtime is None:
            raise RuntimeError(
                "XLSR backend produced non-finite embeddings and torch is unavailable "
                "for float32 fallback."
            )
        logger.warning(
            "XLSR backend produced non-finite embeddings with dtype=%s. "
            "Retrying chunk with float32 fallback.",
            runtime.dtype_name,
        )
        try:
            move_model_to_runtime(model, fallback_runtime)
            self._torch_runtime = fallback_runtime
            fallback_inputs = move_inputs_to_runtime(
                inputs,
                fallback_runtime,
                dtype_keys=frozenset({"input_values"}),
            )
            fallback_embeddings = self._encode_with_model(
                model=model,
                inputs=fallback_inputs,
            )
        except Exception as err:
            self._invalidate_runtime_components()
            raise RuntimeError(
                "XLSR backend float32 fallback failed and runtime state was reset. "
                f"Original error: {err}"
            ) from err
        if not np.all(np.isfinite(fallback_embeddings)):
            self._invalidate_runtime_components()
            raise RuntimeError(
                "XLSR backend produced non-finite embeddings after float32 fallback."
            )
        return fallback_embeddings

    def _ensure_runtime_components(self) -> tuple[_FeatureExtractor, _EncoderModel]:
        """Loads runtime components lazily or returns injected test doubles."""
        if self._feature_extractor is not None and self._model is not None:
            return self._feature_extractor, self._model

        self._ensure_dependencies_available()
        encoder = load_verified_encoder(
            self._model_id, self._requested_revision, cache_dir=self._cache_dir
        )
        feature_extractor, model = encoder.feature_extractor, encoder.model
        self._weights_revision = encoder.revision
        self._file_digests = dict(encoder.file_digests)
        runtime = self._get_torch_runtime()
        if runtime is not None:
            move_model_to_runtime(model, runtime)
        self._feature_extractor = feature_extractor
        self._model = model
        return feature_extractor, model

    def _get_torch_runtime(self) -> TorchRuntime | None:
        """Lazily resolves optional torch runtime selectors."""
        if self._torch_runtime is None:
            self._torch_runtime = maybe_resolve_torch_runtime(
                device=self._device,
                dtype=self._dtype,
            )
        return self._torch_runtime

    def _invalidate_runtime_components(self) -> None:
        """Drops cached runtime objects so retries rebuild from a clean state."""
        self._torch_runtime = None
        if self._uses_injected_components:
            return
        self._feature_extractor = None
        self._model = None

    def _ensure_dependencies_available(self) -> None:
        """Validates optional backend dependencies and raises actionable errors."""
        missing: list[str] = []
        for module_name in ("torch", "transformers"):
            if importlib.util.find_spec(module_name) is None:
                missing.append(module_name)
        if missing:
            modules = ", ".join(missing)
            raise RuntimeError(
                "XLSR backend requires optional dependencies that are not installed: "
                f"{modules}. Install medium-profile dependencies and retry."
            )

    def _no_grad_context(self) -> AbstractContextManager[object]:
        """Returns best-available inference context when torch is present."""
        return inference_context()

    def _encode_with_model(
        self,
        *,
        model: _EncoderModel,
        inputs: Mapping[str, object],
    ) -> NDArray[np.float32]:
        """Runs model forward pass and normalizes hidden-state outputs."""
        from ser._internal.repr.layer_selection import (
            extract_selected_hidden_state,
            with_hidden_states_kwarg,
        )

        call_inputs = with_hidden_states_kwarg(inputs, self._layer_policy)
        with self._no_grad_context():
            outputs = model(**call_inputs)
        return extract_selected_hidden_state(
            outputs=outputs,
            policy=self._layer_policy,
            normalize=self._normalize_hidden_state,
        )

    def _normalize_hidden_state(self, hidden_state: object) -> NDArray[np.float32]:
        """Normalizes model hidden state output into `(frames, hidden)` matrix."""
        current = hidden_state
        detach = getattr(current, "detach", None)
        if callable(detach):
            current = detach()
        cpu = getattr(current, "cpu", None)
        if callable(cpu):
            current = cpu()
        to_numpy = getattr(current, "numpy", None)
        if callable(to_numpy):
            current = to_numpy()

        embeddings = np.asarray(current, dtype=np.float32)
        if embeddings.ndim == 3:
            if embeddings.shape[0] != 1:
                raise RuntimeError("XLSR backend expects batch size 1 per chunk during encoding.")
            embeddings = embeddings[0]
        if embeddings.ndim != 2:
            raise RuntimeError(
                "XLSR backend produced invalid hidden-state rank; expected 2D or 3D output."
            )
        if embeddings.shape[0] <= 0:
            raise RuntimeError("XLSR backend produced zero frame embeddings.")
        return np.ascontiguousarray(embeddings, dtype=np.float32)

    def _build_chunk_timestamps(
        self,
        *,
        chunk_start_seconds: float,
        chunk_duration_seconds: float,
        frame_count: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Builds monotonic frame start/end timestamps for one encoded chunk."""
        if frame_count <= 0:
            raise RuntimeError("XLSR backend cannot map timestamps for zero frames.")
        if not np.isfinite(chunk_duration_seconds) or chunk_duration_seconds <= 0.0:
            raise RuntimeError("XLSR backend received non-positive chunk duration.")

        frame_duration = chunk_duration_seconds / float(frame_count)
        starts = chunk_start_seconds + (np.arange(frame_count, dtype=np.float64) * frame_duration)
        ends = starts + frame_duration
        ends[-1] = chunk_start_seconds + chunk_duration_seconds
        return starts, ends
