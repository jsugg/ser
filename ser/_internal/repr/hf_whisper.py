"""Whisper representation backend with encode-once/pool-many contracts."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
import re
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from ser._internal.repr.backend import (
    EncodedSequence,
    FeatureMatrix,
    FeatureVector,
    PoolingWindow,
    overlap_frame_mask,
)
from ser._internal.repr.hf_xlsr import (
    _open_regular_file,
    _read_json_file,
    _resolve_hub_file,
    _SafetensorEntry,
    _safetensors_entries,
    _safetensors_header_size,
    _tensor_from_safetensors,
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


class _FeatureExtractor(Protocol):
    """Runtime protocol for Hugging Face feature extractor callables."""

    def __call__(
        self,
        audio: NDArray[np.float32],
        *,
        sampling_rate: int,
        return_tensors: str,
        padding: str | bool,
    ) -> Mapping[str, object]:
        """Produces model-ready tensors from raw audio."""
        ...


class _ModelConfig(Protocol):
    """Runtime protocol for model configuration metadata."""

    @property
    def hidden_size(self) -> int | None:
        """Returns hidden-state embedding size when available."""
        ...

    @property
    def d_model(self) -> int | None:
        """Returns model dimension used by some Whisper variants."""
        ...


class _EncoderOutput(Protocol):
    """Runtime protocol for encoder forward outputs."""

    @property
    def last_hidden_state(self) -> object:
        """Returns hidden-state tensor-like output."""
        ...


class _EncoderModule(Protocol):
    """Runtime protocol for encoder modules."""

    def __call__(self, **kwargs: object) -> _EncoderOutput:
        """Runs encoder forward pass and returns hidden states."""
        ...


class _EncoderModel(Protocol):
    """Runtime protocol for whisper sequence encoder models."""

    @property
    def config(self) -> _ModelConfig:
        """Returns model configuration metadata."""
        ...

    def eval(self) -> object:
        """Switches model to eval mode."""
        ...


_DEFAULT_MODEL = "openai/whisper-large-v3@06f233fe06e710322aca913c1bc4249a0d71fce1"
_DEFAULT_DIGESTS = {
    "model.safetensors": "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95",
    "config.json": "ad0e8d1e46f4d01f7861a21509e5d0f977d6cc1f367a370603c92541d819807b",
    "preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
}
_WEIGHT_READ_CHUNK_BYTES = 4 * 1024 * 1024


def _read_whisper_weights(
    repo: str,
    revision: str,
    cache_dir: Path | None,
    pinned: Mapping[str, str],
    *,
    local_files_only: bool,
) -> list[tuple[str, _SafetensorEntry, bytearray]]:
    """Hashes the checkpoint once, keeping only private encoder tensor buffers."""
    label = f"{repo}@{revision}"
    filename = "model.safetensors"
    try:
        expected = pinned.get(filename)
        if expected is None:
            hub = importlib.import_module("huggingface_hub")
            metadata = hub.get_hf_file_metadata(hub.hf_hub_url(repo, filename, revision=revision))
            expected = metadata.etag
            if (
                metadata.commit_hash != revision
                or not isinstance(expected, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected)
            ):
                raise ValueError("the pinned commit has no SHA-256 for the weights")
        path = _resolve_hub_file(
            repo,
            filename,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        digest = hashlib.sha256()
        weights: list[tuple[str, _SafetensorEntry, bytearray]] = []
        header_error: ValueError | RecursionError | None = None
        with _open_regular_file(path) as (stream, file_size):

            def read(target: memoryview) -> None:
                while target:
                    count = stream.readinto(target[:_WEIGHT_READ_CHUNK_BYTES])
                    if not count:
                        raise OSError(f"{filename} became shorter while it was read.")
                    digest.update(target[:count])
                    target = target[count:]

            scratch = memoryview(bytearray(min(_WEIGHT_READ_CHUNK_BYTES, file_size)))

            def discard(size: int) -> None:
                while size:
                    chunk = scratch[:size]
                    read(chunk)
                    size -= len(chunk)

            try:
                if file_size < 8:
                    raise ValueError(f"{filename} header extends past the end of the file.")
                length = bytearray(8)
                read(memoryview(length))
                header_size = _safetensors_header_size(length, file_size)
                header = bytearray(header_size)
                read(memoryview(header))
                entries = _safetensors_entries(header, file_size - 8 - header_size)
            except (ValueError, RecursionError) as err:
                # Preserve the digest refusal for a malformed, unverified file.
                header_error = err
                discard(file_size - stream.tell())
                entries = []
            for entry in entries:
                prefix, separator, key = entry.name.removeprefix("model.").partition(".")
                size = entry.end - entry.begin
                if separator and prefix == "encoder":
                    data = bytearray(size)
                    read(memoryview(data))
                    weights.append((key, entry, data))
                else:
                    discard(size)
            if stream.read(1):
                raise OSError(f"{filename} grew while it was read.")
    except Exception as err:
        raise RuntimeError(
            f"{label}: verified {filename} is unavailable ({type(err).__name__})."
        ) from err
    if digest.hexdigest() != expected:
        raise RuntimeError(f"{label}: {filename} SHA-256 does not match the pinned digest.")
    if header_error is not None:
        raise RuntimeError(
            f"{label}: could not load the verified Whisper encoder: {header_error}"
        ) from header_error
    return weights


def _load_verified_encoder(
    repo: str, revision: str, cache_dir: Path | None, *, local_files_only: bool = False
) -> tuple[_FeatureExtractor, _EncoderModel]:
    label = f"{repo}@{revision}"
    pinned = _DEFAULT_DIGESTS if label == _DEFAULT_MODEL else {}
    if (
        local_files_only
        and not {"model.safetensors", "config.json", "preprocessor_config.json"} <= pinned.keys()
    ):
        raise RuntimeError(f"{label}: offline Whisper loading requires pinned SHA-256 digests.")
    weights = _read_whisper_weights(
        repo, revision, cache_dir, pinned, local_files_only=local_files_only
    )
    try:
        config_data, _ = _read_json_file(
            repo,
            revision,
            "config.json",
            cache_dir,
            pinned.get("config.json"),
            local_files_only=local_files_only,
        )
        extractor_data, _ = _read_json_file(
            repo,
            revision,
            "preprocessor_config.json",
            cache_dir,
            pinned.get("preprocessor_config.json"),
            local_files_only=local_files_only,
        )
        if (
            config_data.get("model_type") != "whisper"
            or extractor_data.get("feature_extractor_type") != "WhisperFeatureExtractor"
        ):
            raise ValueError("the pinned files do not describe a Whisper encoder")
        transformers = importlib.import_module("transformers")
        config_fields = (
            "activation_dropout",
            "activation_function",
            "attention_dropout",
            "d_model",
            "dropout",
            "encoder_attention_heads",
            "encoder_ffn_dim",
            "encoder_layerdrop",
            "encoder_layers",
            "max_source_positions",
            "num_mel_bins",
            "pad_token_id",
            "scale_embedding",
        )
        config = transformers.WhisperConfig(
            **{key: config_data[key] for key in config_fields if key in config_data}
        )
        config._commit_hash = revision
        extractor_fields = (
            "chunk_length",
            "feature_size",
            "hop_length",
            "n_fft",
            "padding_side",
            "padding_value",
            "return_attention_mask",
            "sampling_rate",
        )
        feature_extractor = transformers.WhisperFeatureExtractor(
            **{key: extractor_data[key] for key in extractor_fields if key in extractor_data}
        )
        torch = importlib.import_module("torch")
        whisper = importlib.import_module("transformers.models.whisper.modeling_whisper")
        with torch.device("meta"):
            model = whisper.WhisperEncoder(config)
        state: dict[str, object] = {}
        for key, entry, data in weights:
            if key in state:
                raise ValueError(f"duplicate encoder tensor {key!r}")
            state[key] = _tensor_from_safetensors(torch, entry, data)
        model.load_state_dict(state, strict=True, assign=True)
        if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
            raise ValueError("verified Whisper encoder still has uninitialized meta tensors")
        model.eval()
    except Exception as err:
        raise RuntimeError(f"{label}: could not load the verified Whisper encoder: {err}") from err
    return feature_extractor, model


class WhisperBackend:
    """Whisper backend with bounded chunked encoding and deterministic pooling."""

    def __init__(
        self,
        *,
        model_id: str = _DEFAULT_MODEL,
        max_chunk_seconds: float = 30.0,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
        device: str = "auto",
        dtype: str = "auto",
        feature_extractor: _FeatureExtractor | None = None,
        model: _EncoderModel | None = None,
        layer_policy: str | None = None,
    ) -> None:
        """Initializes backend and optional injected test doubles.

        Args:
            model_id: Hugging Face model id for Whisper backbone loading.
            max_chunk_seconds: Maximum chunk duration for bounded-memory encoding.
            cache_dir: Optional Hugging Face cache root for model/processor files.
            local_files_only: Require locally cached files and built-in SHA-256 digests.
            feature_extractor: Optional injected feature extractor for deterministic tests.
            model: Optional injected model for deterministic tests.

        Raises:
            ValueError: If configuration values are invalid.
        """
        if not model_id:
            raise ValueError("model_id must be a non-empty string.")
        if not np.isfinite(max_chunk_seconds) or max_chunk_seconds <= 0.0:
            raise ValueError("max_chunk_seconds must be greater than zero.")
        if (feature_extractor is None) ^ (model is None):
            raise ValueError(
                "feature_extractor and model must be provided together or omitted together."
            )
        repo, _, revision = model_id.rpartition("@")
        if (
            not re.fullmatch(r"[a-zA-Z0-9_][\w.-]*(?:/[a-zA-Z0-9_][\w.-]*)?", repo)
            or not re.fullmatch(r"[0-9a-f]{40}", revision)
            or Path(repo).is_dir()
            or Path(model_id).is_dir()
        ):
            raise RuntimeError("Set the accurate encoder to repository@<40-character commit hash>.")
        self._model_id = repo
        self._requested_revision = revision
        self._max_chunk_seconds = max_chunk_seconds
        self._cache_dir = cache_dir
        self._local_files_only = local_files_only
        self._device = device
        self._dtype = dtype
        self._feature_extractor = feature_extractor
        self._model = model
        self._torch_runtime: TorchRuntime | None = None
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
        return "hf_whisper"

    @property
    def model_revision(self) -> str | None:
        """Returns the exact Hugging Face commit resolved by the loaded model."""
        _, model = self._ensure_runtime_components()
        revision = getattr(model.config, "_commit_hash", None)
        return revision.strip() if isinstance(revision, str) and revision.strip() else None

    @property
    def feature_dim(self) -> int:
        """Returns dynamic embedding size from model configuration."""
        _, model = self._ensure_runtime_components()
        hidden_size = self._resolve_hidden_size(model.config)
        if hidden_size <= 0:
            raise RuntimeError(
                "Whisper model configuration is missing a valid positive hidden size."
            )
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
            ValueError: If input invariants are violated.
            RuntimeError: If dependencies or model outputs are invalid.
        """
        if sample_rate != CANONICAL_SAMPLE_RATE:
            raise ValueError(
                f"Whisper requires sample_rate={CANONICAL_SAMPLE_RATE} and mono audio."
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
                    "Whisper encoder output dimension does not match model hidden size."
                )

            chunk_start_seconds = float(start_index) / float(sample_rate)
            chunk_duration_seconds = float(end_index - start_index) / float(sample_rate)
            padded_duration_seconds = self._resolve_padded_chunk_duration_seconds(sample_rate)
            if (
                padded_duration_seconds is not None
                and padded_duration_seconds > chunk_duration_seconds
            ):
                active_frames = max(
                    1,
                    min(
                        int(embeddings.shape[0]),
                        int(
                            math.ceil(
                                float(embeddings.shape[0])
                                * (chunk_duration_seconds / padded_duration_seconds)
                            )
                        ),
                    ),
                )
                embeddings = np.ascontiguousarray(embeddings[:active_frames], dtype=np.float32)
            starts, ends = self._build_chunk_timestamps(
                chunk_start_seconds=chunk_start_seconds,
                chunk_duration_seconds=chunk_duration_seconds,
                frame_count=int(embeddings.shape[0]),
            )
            chunk_embeddings.append(embeddings)
            chunk_starts.append(starts)
            chunk_ends.append(ends)

        if not chunk_embeddings:
            raise RuntimeError("Whisper backend did not produce frame embeddings.")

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
        """Encodes one chunk and normalizes output to a 2D frame matrix."""
        feature_extractor, model = self._ensure_runtime_components()
        inputs = feature_extractor(
            audio_chunk,
            sampling_rate=sample_rate,
            return_tensors="pt",
            # Whisper encoders expect fixed-length mel features; max-length padding
            # keeps short/final chunks compatible with encoder forward contracts.
            padding="max_length",
        )
        runtime = self._get_torch_runtime()
        if runtime is not None:
            inputs = move_inputs_to_runtime(
                inputs,
                runtime,
                dtype_keys=frozenset({"input_features"}),
            )
        encoder = self._resolve_encoder(model)
        embeddings = self._encode_with_encoder(encoder=encoder, inputs=inputs)
        if runtime is None or runtime.dtype_name == "float32":
            return embeddings
        if np.all(np.isfinite(embeddings)):
            return embeddings

        fallback_runtime = runtime_with_dtype(runtime, dtype="float32")
        if fallback_runtime is None:
            raise RuntimeError(
                "Whisper backend produced non-finite embeddings and torch is "
                "unavailable for float32 fallback."
            )
        logger.warning(
            "Whisper backend produced non-finite embeddings with dtype=%s. "
            "Retrying chunk with float32 fallback.",
            runtime.dtype_name,
        )
        move_model_to_runtime(model, fallback_runtime)
        self._torch_runtime = fallback_runtime
        fallback_inputs = move_inputs_to_runtime(
            inputs,
            fallback_runtime,
            dtype_keys=frozenset({"input_features"}),
        )
        fallback_embeddings = self._encode_with_encoder(
            encoder=encoder,
            inputs=fallback_inputs,
        )
        if not np.all(np.isfinite(fallback_embeddings)):
            raise RuntimeError(
                "Whisper backend produced non-finite embeddings after float32 fallback."
            )
        return fallback_embeddings

    def _ensure_runtime_components(self) -> tuple[_FeatureExtractor, _EncoderModel]:
        """Loads runtime components lazily or returns injected test doubles."""
        if self._feature_extractor is not None and self._model is not None:
            return self._feature_extractor, self._model

        self._ensure_dependencies_available()
        feature_extractor, model = _load_verified_encoder(
            self._model_id,
            self._requested_revision,
            self._cache_dir,
            local_files_only=self._local_files_only,
        )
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

    def _resolve_hidden_size(self, config: _ModelConfig) -> int:
        """Resolves hidden size from either hidden_size or d_model config fields."""
        hidden_size = getattr(config, "hidden_size", None)
        if isinstance(hidden_size, int) and hidden_size > 0:
            return hidden_size
        d_model = getattr(config, "d_model", None)
        if isinstance(d_model, int) and d_model > 0:
            return d_model
        return 0

    def _resolve_encoder(self, model: _EncoderModel) -> _EncoderModule:
        """Resolves encoder module across Whisper model wrapper variants."""
        direct_encoder = getattr(model, "encoder", None)
        if callable(direct_encoder):
            return cast(_EncoderModule, direct_encoder)

        nested_model = getattr(model, "model", None)
        nested_encoder = getattr(nested_model, "encoder", None)
        if callable(nested_encoder):
            return cast(_EncoderModule, nested_encoder)

        if callable(model):
            return cast(_EncoderModule, model)

        raise RuntimeError("Whisper model does not expose an encoder module for sequence encoding.")

    def _ensure_dependencies_available(self) -> None:
        """Validates optional backend dependencies and raises actionable errors."""
        missing: list[str] = []
        for module_name in ("torch", "transformers"):
            if importlib.util.find_spec(module_name) is None:
                missing.append(module_name)
        if missing:
            modules = ", ".join(missing)
            raise RuntimeError(
                "Whisper backend requires optional dependencies that are not installed: "
                f"{modules}. Install accurate-profile dependencies and retry."
            )

    def _no_grad_context(self) -> AbstractContextManager[object]:
        """Returns best-available inference context when torch is present."""
        return inference_context()

    def _encode_with_encoder(
        self,
        *,
        encoder: _EncoderModule,
        inputs: Mapping[str, object],
    ) -> NDArray[np.float32]:
        """Runs encoder forward pass and normalizes hidden-state outputs."""
        from ser._internal.repr.layer_selection import (
            extract_selected_hidden_state,
            with_hidden_states_kwarg,
        )

        call_inputs = with_hidden_states_kwarg(inputs, self._layer_policy)
        with self._no_grad_context():
            outputs = encoder(**call_inputs)
        return extract_selected_hidden_state(
            outputs=outputs,
            policy=self._layer_policy,
            normalize=self._normalize_hidden_state,
        )

    def _normalize_hidden_state(self, hidden_state: object) -> NDArray[np.float32]:
        """Normalizes hidden-state outputs into `(frames, hidden)` matrix."""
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
                raise RuntimeError(
                    "Whisper backend expects batch size 1 per chunk during encoding."
                )
            embeddings = embeddings[0]
        if embeddings.ndim != 2:
            raise RuntimeError(
                "Whisper backend produced invalid hidden-state rank; expected 2D " "or 3D output."
            )
        if embeddings.shape[0] <= 0:
            raise RuntimeError("Whisper backend produced zero frame embeddings.")
        return np.ascontiguousarray(embeddings, dtype=np.float32)

    def _resolve_padded_chunk_duration_seconds(self, sample_rate: int) -> float | None:
        """Returns the fixed max-length duration emitted when ``padding='max_length'``."""
        feature_extractor = self._feature_extractor
        if feature_extractor is None:
            return None
        chunk_length = getattr(feature_extractor, "chunk_length", None)
        if (
            isinstance(chunk_length, int | float)
            and not isinstance(chunk_length, bool)
            and math.isfinite(float(chunk_length))
            and float(chunk_length) > 0.0
        ):
            return float(chunk_length)
        n_samples = getattr(feature_extractor, "n_samples", None)
        if isinstance(n_samples, int) and not isinstance(n_samples, bool) and n_samples > 0:
            return float(n_samples) / float(sample_rate)
        return None

    def _build_chunk_timestamps(
        self,
        *,
        chunk_start_seconds: float,
        chunk_duration_seconds: float,
        frame_count: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Builds monotonic frame start/end timestamps for one encoded chunk."""
        if frame_count <= 0:
            raise RuntimeError("Whisper backend cannot map timestamps for zero frames.")
        if not np.isfinite(chunk_duration_seconds) or chunk_duration_seconds <= 0.0:
            raise RuntimeError("Whisper backend received non-positive chunk duration.")

        frame_duration = chunk_duration_seconds / float(frame_count)
        starts = chunk_start_seconds + (np.arange(frame_count, dtype=np.float64) * frame_duration)
        ends = starts + frame_duration
        ends[-1] = chunk_start_seconds + chunk_duration_seconds
        return starts, ends
