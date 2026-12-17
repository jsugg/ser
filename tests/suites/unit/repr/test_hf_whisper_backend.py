"""Contract tests for Whisper accurate-profile backend behavior."""

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import io
import json
import os
from collections.abc import Buffer
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

import ser._internal.repr.hf_whisper as hf_whisper_module
from ser._internal.repr import EncodedSequence, PoolingWindow, WhisperBackend
from ser._internal.utils.torch_inference import TorchRuntime


@dataclass(frozen=True)
class _FakeModelConfig:
    """Minimal model config stub exposing hidden-size metadata."""

    hidden_size: int | None = None
    d_model: int | None = None


@dataclass(frozen=True)
class _FakeEncoderOutput:
    """Minimal encoder output stub exposing hidden-state payload."""

    last_hidden_state: NDArray[np.float32]


class _FakeFeatureExtractor:
    """Deterministic extractor stub that returns chunk input for encoder calls."""

    def __init__(self) -> None:
        self.paddings: list[str | bool] = []

    def __call__(
        self,
        audio: NDArray[np.float32],
        *,
        sampling_rate: int,
        return_tensors: str,
        padding: str | bool,
    ) -> dict[str, object]:
        del sampling_rate, return_tensors
        self.paddings.append(padding)
        return {"input_features": np.asarray(audio, dtype=np.float32)}


class _FakeEncoder:
    """Deterministic encoder stub producing chunk-size dependent frame outputs."""

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self.config = _FakeModelConfig(hidden_size=hidden_size)
        self.call_sizes: list[int] = []

    def __call__(self, **kwargs: object) -> _FakeEncoderOutput:
        input_features = np.asarray(kwargs["input_features"], dtype=np.float32)
        self.call_sizes.append(int(input_features.size))
        frame_count = max(1, int(np.ceil(input_features.size / 4.0)))
        base = np.arange(
            frame_count * self.hidden_size,
            dtype=np.float32,
        ).reshape(frame_count, self.hidden_size)
        offset = float(len(self.call_sizes) - 1) * 100.0
        return _FakeEncoderOutput(last_hidden_state=np.expand_dims(base + offset, axis=0))


class _NaNThenFiniteEncoder(_FakeEncoder):
    """Encoder stub that returns NaN output once, then finite output."""

    def __call__(self, **kwargs: object) -> _FakeEncoderOutput:
        output = super().__call__(**kwargs)
        if len(self.call_sizes) == 1:
            hidden = np.asarray(output.last_hidden_state, dtype=np.float32)
            hidden.fill(np.nan)
            return _FakeEncoderOutput(last_hidden_state=hidden)
        return output


class _FakeModel:
    """Deterministic whisper model stub exposing a nested encoder module."""

    def __init__(self, hidden_size: int) -> None:
        self.config = _FakeModelConfig(hidden_size=hidden_size)
        self.model = self
        self.encoder = _FakeEncoder(hidden_size=hidden_size)

    def eval(self) -> None:
        """No-op eval mode for protocol compatibility."""


class _FakeEncoderOnlyModel:
    """Deterministic encoder-only model stub with callable forward contract."""

    def __init__(self, hidden_size: int) -> None:
        self.config = _FakeModelConfig(hidden_size=hidden_size)
        self._encoder = _FakeEncoder(hidden_size=hidden_size)

    def __call__(self, **kwargs: object) -> _FakeEncoderOutput:
        return self._encoder(**kwargs)

    def eval(self) -> None:
        """No-op eval mode for protocol compatibility."""


def test_whisper_backend_feature_dim_is_resolved_from_model_config() -> None:
    """feature_dim should come from config.hidden_size when present."""
    backend = WhisperBackend(
        feature_extractor=_FakeFeatureExtractor(),
        model=_FakeModel(hidden_size=11),
    )
    assert backend.backend_id == "hf_whisper"
    assert backend.feature_dim == 11


def test_whisper_backend_feature_dim_falls_back_to_d_model() -> None:
    """feature_dim should fall back to d_model when hidden_size is unavailable."""

    class _DModelOnlyModel(_FakeModel):
        def __init__(self, d_model: int) -> None:
            super().__init__(hidden_size=1)
            self.config = _FakeModelConfig(hidden_size=None, d_model=d_model)

    backend = WhisperBackend(
        feature_extractor=_FakeFeatureExtractor(),
        model=_DModelOnlyModel(d_model=13),
    )
    assert backend.feature_dim == 13


def test_whisper_backend_encode_sequence_preserves_shape_and_chunk_timestamps() -> None:
    """Encoding should concatenate chunk outputs with monotonic frame timestamps."""
    backend = WhisperBackend(
        max_chunk_seconds=6 / 16_000,
        feature_extractor=_FakeFeatureExtractor(),
        model=_FakeModel(hidden_size=3),
    )
    audio = np.arange(12, dtype=np.float32)

    encoded = backend.encode_sequence(audio, sample_rate=16_000)

    assert encoded.embeddings.shape == (4, 3)
    np.testing.assert_allclose(
        encoded.frame_start_seconds,
        np.asarray([0.0, 3, 6, 9], dtype=np.float64) / 16_000,
    )
    np.testing.assert_allclose(
        encoded.frame_end_seconds,
        np.asarray([3, 6, 9, 12], dtype=np.float64) / 16_000,
    )
    assert encoded.backend_id == "hf_whisper"


def test_whisper_backend_pool_is_deterministic_for_overlap_windows() -> None:
    """Pooling should compute stable means over overlapping frame windows."""
    backend = WhisperBackend(
        feature_extractor=_FakeFeatureExtractor(),
        model=_FakeModel(hidden_size=2),
    )
    encoded = EncodedSequence(
        embeddings=np.asarray(
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
            ],
            dtype=np.float32,
        ),
        frame_start_seconds=np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
        frame_end_seconds=np.asarray([1.0, 2.0, 3.0], dtype=np.float64),
        backend_id=backend.backend_id,
    )

    pooled = backend.pool(
        encoded,
        [
            PoolingWindow(start_seconds=0.0, end_seconds=2.0),
            PoolingWindow(start_seconds=1.0, end_seconds=3.0),
        ],
    )

    np.testing.assert_allclose(
        pooled,
        np.asarray([[2.0, 3.0], [4.0, 5.0]], dtype=np.float64),
    )


def test_whisper_backend_accepts_callable_encoder_only_model() -> None:
    """Encoder-only callable models should be supported by encoder resolution."""
    backend = WhisperBackend(
        feature_extractor=_FakeFeatureExtractor(),
        model=_FakeEncoderOnlyModel(hidden_size=3),
    )

    encoded = backend.encode_sequence(np.arange(8, dtype=np.float32), sample_rate=16_000)

    assert encoded.embeddings.shape[1] == 3
    assert np.all(np.diff(encoded.frame_start_seconds) >= 0.0)


@pytest.mark.parametrize("suffix", ["", "@main", "@1234567"])
def test_whisper_requires_commit(suffix: str) -> None:
    with pytest.raises(RuntimeError, match="repository@<40"):
        WhisperBackend(model_id="unit/encoder" + suffix)


def test_whisper_refuses_pinned_local_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("unit/encoder").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="repository@<40"):
        WhisperBackend(model_id="unit/encoder@" + "a" * 40)


@pytest.mark.parametrize("missing", [False, True])
def test_whisper_refuses_unverified_weights_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    hub = pytest.importorskip("huggingface_hub")
    files: list[str] = []

    def download(repo_id: str, filename: str, **kwargs: object) -> str:
        files.append(filename)
        assert kwargs["revision"] == "06f233fe06e710322aca913c1bc4249a0d71fce1"
        if missing:
            raise FileNotFoundError(filename)
        path = tmp_path / filename
        path.write_bytes(b"wrong weights")
        return str(path)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="model.safetensors" if missing else "SHA-256"):
        WhisperBackend().prepare_runtime()
    assert files == ["model.safetensors"]


def test_whisper_backend_missing_dependency_error_is_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing torch/transformers should fail with explicit dependency message."""
    original_find_spec = importlib.util.find_spec

    def fake_find_spec(module_name: str, package: str | None = None) -> object | None:
        if module_name in {"torch", "transformers"}:
            return None
        return original_find_spec(module_name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    backend = WhisperBackend()
    with pytest.raises(RuntimeError, match="optional dependencies"):
        _ = backend.feature_dim


def test_whisper_backend_chunked_encoding_is_bounded_and_monotonic() -> None:
    """Long audio should be chunked while preserving monotonic global timestamps."""
    model = _FakeModel(hidden_size=4)
    feature_extractor = _FakeFeatureExtractor()
    backend = WhisperBackend(
        max_chunk_seconds=4 / 16_000,
        feature_extractor=feature_extractor,
        model=model,
    )
    audio = np.linspace(0.0, 1.0, 12, dtype=np.float32)

    encoded = backend.encode_sequence(audio, sample_rate=16_000)

    assert model.encoder.call_sizes == [4, 4, 4]
    assert np.all(np.diff(encoded.frame_start_seconds) >= 0.0)
    assert np.all(np.diff(encoded.frame_end_seconds) >= 0.0)
    assert float(encoded.frame_start_seconds[0]) == pytest.approx(0.0)
    assert float(encoded.frame_end_seconds[-1]) == pytest.approx(12 / 16_000)
    assert np.all(encoded.frame_end_seconds > encoded.frame_start_seconds)
    assert feature_extractor.paddings == ["max_length", "max_length", "max_length"]


def test_whisper_backend_rejects_invalid_audio_contracts() -> None:
    """Encoder should enforce mono/positive-rate/non-empty input contracts."""
    backend = WhisperBackend(
        feature_extractor=_FakeFeatureExtractor(),
        model=_FakeModel(hidden_size=2),
    )
    with pytest.raises(ValueError, match="sample_rate"):
        backend.encode_sequence(np.ones(4, dtype=np.float32), sample_rate=0)
    with pytest.raises(ValueError, match="16000"):
        backend.encode_sequence(np.ones(4, dtype=np.float32), sample_rate=48_000)
    with pytest.raises(ValueError, match="mono"):
        backend.encode_sequence(np.ones((2, 2), dtype=np.float32), sample_rate=16_000)
    with pytest.raises(ValueError, match="at least one sample"):
        backend.encode_sequence(np.asarray([], dtype=np.float32), sample_rate=16_000)


def test_whisper_backend_retries_non_finite_chunk_in_float32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backend should rerun one chunk in float32 when half precision returns NaN/Inf."""
    fp16_runtime = TorchRuntime(
        device=object(),
        dtype=object(),
        device_spec="cuda:0",
        device_type="cuda",
        dtype_name="float16",
    )
    fp32_runtime = TorchRuntime(
        device=object(),
        dtype=object(),
        device_spec="cuda:0",
        device_type="cuda",
        dtype_name="float32",
    )
    model_move_dtypes: list[str] = []

    monkeypatch.setattr(
        hf_whisper_module,
        "maybe_resolve_torch_runtime",
        lambda *, device, dtype: fp16_runtime,
    )
    monkeypatch.setattr(
        hf_whisper_module,
        "runtime_with_dtype",
        lambda runtime, *, dtype: fp32_runtime,
    )
    monkeypatch.setattr(
        hf_whisper_module,
        "move_inputs_to_runtime",
        lambda inputs, runtime, *, dtype_keys: dict(inputs),
    )
    monkeypatch.setattr(
        hf_whisper_module,
        "move_model_to_runtime",
        lambda model, runtime: model_move_dtypes.append(runtime.dtype_name),
    )

    model = _FakeModel(hidden_size=2)
    model.encoder = _NaNThenFiniteEncoder(hidden_size=2)
    backend = WhisperBackend(
        device="auto",
        dtype="auto",
        feature_extractor=_FakeFeatureExtractor(),
        model=model,
    )

    encoded = backend.encode_sequence(np.ones(4, dtype=np.float32), sample_rate=16_000)

    assert np.all(np.isfinite(encoded.embeddings))
    assert model_move_dtypes == ["float32"]


@pytest.mark.parametrize(
    ("prefix", "complete"),
    [("model.encoder.", True), ("encoder.", True), ("model.encoder.", False)],
)
def test_whisper_loads_only_complete_encoder_from_pinned_custom_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str, complete: bool
) -> None:
    import hashlib
    import json
    from types import SimpleNamespace

    hub = pytest.importorskip("huggingface_hub")
    whisper = pytest.importorskip("transformers.models.whisper.modeling_whisper")
    safetensors = pytest.importorskip("safetensors.torch")
    config = whisper.WhisperConfig(
        d_model=8,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        max_source_positions=50,
    )
    encoder = whisper.WhisperEncoder(config).eval()
    state = {prefix + name: tensor for name, tensor in encoder.state_dict().items()}
    if not complete:
        del state[prefix + "conv1.weight"]
    weights = tmp_path / "model.safetensors"
    safetensors.save_file(state, weights)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    (tmp_path / "config.json").write_text(config.to_json_string(use_diff=False))
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps({"feature_extractor_type": "WhisperFeatureExtractor", "chunk_length": 1})
    )
    revision = "a" * 40
    monkeypatch.setattr(
        hub, "get_hf_file_metadata", lambda _: SimpleNamespace(commit_hash=revision, etag=digest)
    )
    monkeypatch.setattr(
        hub, "hf_hub_download", lambda repo, filename, **kwargs: str(tmp_path / filename)
    )
    backend = WhisperBackend(model_id="unit/encoder@" + revision, device="cpu", dtype="float32")
    if not complete:
        with pytest.raises(RuntimeError, match="conv1.weight"):
            backend.prepare_runtime()
        return
    audio = np.linspace(-0.1, 0.1, 16_000, dtype=np.float32)
    result = backend.encode_sequence(audio, 16_000)
    extractor = pytest.importorskip("transformers").WhisperFeatureExtractor(chunk_length=1)
    reference = encoder(**extractor(audio, sampling_rate=16_000, return_tensors="pt"))
    np.testing.assert_allclose(
        result.embeddings, reference.last_hidden_state[0].detach().numpy(), atol=1e-5
    )
    assert backend.model_revision == revision


@pytest.fixture
def pinned_whisper_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[WhisperBackend, Path]:
    hub = pytest.importorskip("huggingface_hub")
    torch = pytest.importorskip("torch")
    whisper = pytest.importorskip("transformers.models.whisper.modeling_whisper")
    safetensors = pytest.importorskip("safetensors.torch")
    config = whisper.WhisperConfig(
        d_model=8,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        max_source_positions=50,
    )
    encoder = whisper.WhisperEncoder(config)
    state = {"model.encoder." + name: tensor for name, tensor in encoder.state_dict().items()}
    state["model.encoder.conv1.bias"].fill_(0.25)
    state["model.decoder.weight"] = torch.zeros(2 * 1024 * 1024, dtype=torch.float32)
    weights = tmp_path / "model.safetensors"
    safetensors.save_file(state, weights)
    (tmp_path / "config.json").write_text(config.to_json_string(use_diff=False))
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps({"feature_extractor_type": "WhisperFeatureExtractor", "chunk_length": 1})
    )
    repo = "unit/encoder"
    revision = "b" * 40
    model_id = f"{repo}@{revision}"
    digests = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in tmp_path.iterdir()
    }

    def download(repo_id: str, filename: str, **kwargs: object) -> str:
        assert repo_id == repo
        assert kwargs["revision"] == revision
        assert kwargs["local_files_only"] is True
        return str(tmp_path / filename)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    monkeypatch.setattr(hf_whisper_module, "_DEFAULT_MODEL", model_id)
    monkeypatch.setattr(hf_whisper_module, "_DEFAULT_DIGESTS", digests)
    return WhisperBackend(model_id=model_id, local_files_only=True, device="cpu"), weights


def test_whisper_reads_checkpoint_once_in_bounded_buffers(
    pinned_whisper_weights: tuple[WhisperBackend, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, weights = pinned_whisper_weights
    info = weights.stat()
    requested: list[int] = []
    bytes_read = 0
    opens = 0
    real_open = builtins.open

    class CountingFile(io.FileIO):
        def readinto(self, buffer: Buffer, /) -> int | None:
            nonlocal bytes_read
            requested.append(memoryview(buffer).nbytes)
            count = super().readinto(buffer)
            bytes_read += count or 0
            return count

        def read(self, size: int | None = -1, /) -> bytes:
            nonlocal bytes_read
            data = super().read(size)
            assert data is not None
            bytes_read += len(data)
            return data

    def counting_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal opens
        if isinstance(file, int) and os.path.samestat(os.fstat(file), info):
            opens += 1
            return CountingFile(file, "rb")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting_open)

    backend.prepare_runtime()

    assert opens == 1
    assert bytes_read == info.st_size
    assert max(requested) <= 4 * 1024 * 1024


def test_whisper_uses_verified_tensor_bytes_after_source_overwrite(
    pinned_whisper_weights: tuple[WhisperBackend, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, weights = pinned_whisper_weights
    whisper = pytest.importorskip("transformers.models.whisper.modeling_whisper")
    load_state_dict = whisper.WhisperEncoder.load_state_dict
    with weights.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(header_size))
    offset = 8 + header_size + header["model.encoder.conv1.bias"]["data_offsets"][0]
    overwritten = np.full(8, 0.75, dtype="<f4").tobytes()

    def overwrite_after_verification(self: Any, *args: Any, **kwargs: Any) -> Any:
        with weights.open("r+b") as stream:
            stream.seek(offset)
            stream.write(overwritten)
        return load_state_dict(self, *args, **kwargs)

    monkeypatch.setattr(whisper.WhisperEncoder, "load_state_dict", overwrite_after_verification)

    _, model = backend._ensure_runtime_components()  # pyright: ignore[reportPrivateUsage]

    with weights.open("rb") as stream:
        stream.seek(offset)
        assert stream.read(len(overwritten)) == overwritten
    bias = cast(Any, model).conv1.bias.detach().numpy()
    np.testing.assert_array_equal(bias, np.full(8, 0.25))


@pytest.mark.parametrize(
    ("size_change", "message"),
    [(4, "became shorter"), (-4, "grew")],
    ids=["shorter", "grew"],
)
def test_whisper_refuses_changed_checkpoint_size(
    pinned_whisper_weights: tuple[WhisperBackend, Path],
    monkeypatch: pytest.MonkeyPatch,
    size_change: int,
    message: str,
) -> None:
    backend, weights = pinned_whisper_weights
    info = weights.stat()
    fstat = os.fstat

    def fstat_with_another_size(fd: int) -> os.stat_result:
        opened = fstat(fd)
        if not os.path.samestat(opened, info):
            return opened
        values = list(opened)
        values[6] = opened.st_size + size_change
        return os.stat_result(values)

    monkeypatch.setattr(os, "fstat", fstat_with_another_size)

    with pytest.raises(RuntimeError, match=r"unavailable \(OSError\)") as exc:
        backend.prepare_runtime()

    assert isinstance(exc.value.__cause__, OSError)
    assert message in str(exc.value.__cause__)


@pytest.mark.parametrize("prefix_size", [3, 8], ids=["incomplete-length", "header-past-eof"])
def test_whisper_refuses_header_beyond_file_before_allocation(
    pinned_whisper_weights: tuple[WhisperBackend, Path],
    monkeypatch: pytest.MonkeyPatch,
    prefix_size: int,
) -> None:
    backend, weights = pinned_whisper_weights
    weights.write_bytes((100_000_000).to_bytes(8, "little")[:prefix_size])

    def bounded_buffer(size: int) -> bytearray:
        if size > prefix_size:
            pytest.fail(f"requested {size} bytes for a {prefix_size}-byte file")
        return bytearray(size)

    monkeypatch.setattr(hf_whisper_module, "bytearray", bounded_buffer, raising=False)
    if prefix_size < 8:
        monkeypatch.setattr(
            hf_whisper_module,
            "_safetensors_header_size",
            lambda *_: pytest.fail("attempted to decode an incomplete length prefix"),
        )

    with pytest.raises(RuntimeError, match="SHA-256 does not match"):
        backend.prepare_runtime()


def test_whisper_refuses_non_string_dtype_with_digest_error(
    pinned_whisper_weights: tuple[WhisperBackend, Path],
) -> None:
    backend, weights = pinned_whisper_weights
    header = b'{"model.encoder.conv1.bias":{"dtype":[],"shape":[0],"data_offsets":[0,0]}}'
    weights.write_bytes(len(header).to_bytes(8, "little") + header)

    with pytest.raises(RuntimeError, match="SHA-256 does not match"):
        backend.prepare_runtime()


def test_whisper_backend_trims_max_length_padding_frames() -> None:
    """Short clips padded to Whisper's 30 s window must slice to active frames before timestamps."""

    class _PaddedWhisperFE:
        chunk_length = 30
        n_samples = 480_000
        nb_max_frames = 3000
        hop_length = 160

        def __call__(
            self,
            audio: NDArray[np.float32],
            *,
            sampling_rate: int,
            return_tensors: str,
            padding: str | bool,
        ) -> dict[str, object]:
            del audio, sampling_rate, return_tensors
            assert padding == "max_length"
            return {"input_features": np.zeros((1, 80, 3000), dtype=np.float32)}

    class _PaddedWhisperModel:
        def __init__(self) -> None:
            self.config = _FakeModelConfig(d_model=4)
            self.model = self
            self.encoder = self._encode

        def _encode(self, **kwargs: object) -> _FakeEncoderOutput:
            del kwargs
            out = np.ones((1, 1500, 4), dtype=np.float32)
            out[:, 150:, :] = 999.0
            return _FakeEncoderOutput(last_hidden_state=out)

        def eval(self) -> None:
            pass

    backend = WhisperBackend(
        max_chunk_seconds=30.0,
        feature_extractor=_PaddedWhisperFE(),
        model=_PaddedWhisperModel(),
    )
    encoded = backend.encode_sequence(np.zeros(48_000, dtype=np.float32), sample_rate=16_000)

    assert encoded.embeddings.shape == (150, 4)
    assert float(encoded.embeddings.max()) == pytest.approx(1.0)
    assert float(encoded.frame_start_seconds[0]) == pytest.approx(0.0)
    assert float(encoded.frame_end_seconds[-1]) == pytest.approx(3.0)
    assert float(encoded.frame_end_seconds[0] - encoded.frame_start_seconds[0]) == pytest.approx(
        0.02
    )
