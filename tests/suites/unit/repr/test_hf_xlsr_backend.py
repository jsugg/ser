"""Contract tests for XLS-R medium-profile backend behavior."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import socket
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

import ser._internal.repr.hf_xlsr as hf_xlsr_module
from ser._internal.repr import EncodedSequence, PoolingWindow, XLSRBackend
from ser._internal.utils.torch_inference import TorchRuntime


@dataclass(frozen=True)
class _FakeModelConfig:
    """Minimal model config stub exposing hidden-size metadata."""

    hidden_size: int


@dataclass(frozen=True)
class _FakeModelOutput:
    """Minimal model output stub exposing hidden-state payload."""

    last_hidden_state: NDArray[np.float32]


class _FakeFeatureExtractor:
    """Deterministic 16 kHz extractor stub that returns the raw chunk as model input.

    Like the hub preprocessor, it rejects any other sampling rate.
    """

    sampling_rate = 16_000

    def __call__(
        self,
        audio: NDArray[np.float32],
        *,
        sampling_rate: int,
        return_tensors: str,
        padding: bool,
    ) -> dict[str, object]:
        del return_tensors, padding
        if sampling_rate != self.sampling_rate:
            raise ValueError(
                "Please make sure that the provided `raw_speech` input was sampled with "
                f"{self.sampling_rate} and not {sampling_rate}."
            )
        return {"input_values": np.asarray(audio, dtype=np.float32)}


class _FakeModel:
    """Deterministic encoder stub producing chunk-size dependent frame outputs."""

    def __init__(self, hidden_size: int, samples_per_frame: int = 4) -> None:
        self.config = _FakeModelConfig(hidden_size=hidden_size)
        self.call_sizes: list[int] = []
        self._samples_per_frame = samples_per_frame

    def eval(self) -> None:
        """No-op eval mode for protocol compatibility."""

    def __call__(self, **kwargs: object) -> _FakeModelOutput:
        input_values = np.asarray(kwargs["input_values"], dtype=np.float32)
        self.call_sizes.append(int(input_values.size))
        frame_count = max(1, int(np.ceil(input_values.size / self._samples_per_frame)))
        base = np.arange(
            frame_count * self.config.hidden_size,
            dtype=np.float32,
        ).reshape(frame_count, self.config.hidden_size)
        offset = float(len(self.call_sizes) - 1) * 100.0
        return _FakeModelOutput(last_hidden_state=np.expand_dims(base + offset, axis=0))


class _NaNThenFiniteModel(_FakeModel):
    """Model stub that returns NaN output once, then finite output."""

    def __call__(self, **kwargs: object) -> _FakeModelOutput:
        output = super().__call__(**kwargs)
        if len(self.call_sizes) == 1:
            hidden = np.asarray(output.last_hidden_state, dtype=np.float32)
            hidden.fill(np.nan)
            return _FakeModelOutput(last_hidden_state=hidden)
        return output


class _NaNThenErrorModel(_FakeModel):
    """Model stub that returns NaN output once, then raises runtime error."""

    def __call__(self, **kwargs: object) -> _FakeModelOutput:
        output = super().__call__(**kwargs)
        if len(self.call_sizes) == 1:
            hidden = np.asarray(output.last_hidden_state, dtype=np.float32)
            hidden.fill(np.nan)
            return _FakeModelOutput(last_hidden_state=hidden)
        raise RuntimeError("Input type (c10::Half) and bias type (float) should be the same")


def test_xlsr_backend_feature_dim_is_resolved_from_model_config() -> None:
    """feature_dim should always come from model config hidden_size."""
    backend = XLSRBackend(
        feature_extractor=_FakeFeatureExtractor(),
        model=_FakeModel(hidden_size=7),
    )
    assert backend.backend_id == "hf_xlsr"
    assert backend.feature_dim == 7


def test_xlsr_backend_encode_sequence_preserves_shape_and_chunk_timestamps() -> None:
    """Encoding should concatenate chunk outputs with monotonic frame timestamps."""
    backend = XLSRBackend(
        max_chunk_seconds=1.5,
        feature_extractor=_FakeFeatureExtractor(),
        model=_FakeModel(hidden_size=3, samples_per_frame=12_000),
    )
    audio = np.arange(48_000, dtype=np.float32)  # 3.0s at 16 kHz

    encoded = backend.encode_sequence(audio, sample_rate=16_000)

    assert encoded.embeddings.shape == (4, 3)
    np.testing.assert_allclose(
        encoded.frame_start_seconds,
        np.asarray([0.0, 0.75, 1.5, 2.25], dtype=np.float64),
    )
    np.testing.assert_allclose(
        encoded.frame_end_seconds,
        np.asarray([0.75, 1.5, 2.25, 3.0], dtype=np.float64),
    )
    assert encoded.backend_id == "hf_xlsr"


def test_xlsr_backend_pool_is_deterministic_for_overlap_windows() -> None:
    """Pooling should compute stable means over overlapping frame windows."""
    backend = XLSRBackend(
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


def test_xlsr_backend_missing_dependency_error_is_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing torch/transformers should fail with explicit dependency message."""
    original_find_spec = importlib.util.find_spec

    def fake_find_spec(module_name: str, package: str | None = None) -> object | None:
        if module_name in {"torch", "transformers"}:
            return None
        return original_find_spec(module_name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    backend = XLSRBackend(model_id="unit-test/xlsr")
    with pytest.raises(RuntimeError, match="optional dependencies"):
        _ = backend.feature_dim


def test_xlsr_backend_chunked_encoding_is_bounded_and_monotonic() -> None:
    """Long audio should be chunked while preserving monotonic global timestamps."""
    model = _FakeModel(hidden_size=4)
    backend = XLSRBackend(
        max_chunk_seconds=1.0,
        feature_extractor=_FakeFeatureExtractor(),
        model=model,
    )
    audio = np.linspace(0.0, 1.0, 48_000, dtype=np.float32)  # 3 chunks at 16 kHz

    encoded = backend.encode_sequence(audio, sample_rate=16_000)

    assert model.call_sizes == [16_000, 16_000, 16_000]
    assert np.all(np.diff(encoded.frame_start_seconds) >= 0.0)
    assert np.all(np.diff(encoded.frame_end_seconds) >= 0.0)
    assert float(encoded.frame_start_seconds[0]) == pytest.approx(0.0)
    assert float(encoded.frame_end_seconds[-1]) == pytest.approx(3.0)
    assert np.all(encoded.frame_end_seconds > encoded.frame_start_seconds)


def test_xlsr_backend_rejects_invalid_audio_contracts() -> None:
    """Encoder should enforce mono/positive-rate/non-empty input contracts."""
    backend = XLSRBackend(
        feature_extractor=_FakeFeatureExtractor(),
        model=_FakeModel(hidden_size=2),
    )
    with pytest.raises(ValueError, match="sample_rate"):
        backend.encode_sequence(np.ones(4, dtype=np.float32), sample_rate=0)
    with pytest.raises(ValueError, match="mono"):
        backend.encode_sequence(np.ones((2, 2), dtype=np.float32), sample_rate=16_000)
    with pytest.raises(ValueError, match="at least one sample"):
        backend.encode_sequence(np.asarray([], dtype=np.float32), sample_rate=16_000)


def test_xlsr_backend_retries_non_finite_chunk_in_float32(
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
        hf_xlsr_module,
        "maybe_resolve_torch_runtime",
        lambda *, device, dtype: fp16_runtime,
    )
    monkeypatch.setattr(
        hf_xlsr_module,
        "runtime_with_dtype",
        lambda runtime, *, dtype: fp32_runtime,
    )
    monkeypatch.setattr(
        hf_xlsr_module,
        "move_inputs_to_runtime",
        lambda inputs, runtime, *, dtype_keys: dict(inputs),
    )
    monkeypatch.setattr(
        hf_xlsr_module,
        "move_model_to_runtime",
        lambda model, runtime: model_move_dtypes.append(runtime.dtype_name),
    )

    backend = XLSRBackend(
        model_id="unit-test/xlsr",
        device="auto",
        dtype="auto",
        feature_extractor=_FakeFeatureExtractor(),
        model=_NaNThenFiniteModel(hidden_size=2),
    )

    encoded = backend.encode_sequence(np.ones(4, dtype=np.float32), sample_rate=16_000)

    assert np.all(np.isfinite(encoded.embeddings))
    assert model_move_dtypes == ["float32"]


def test_xlsr_backend_resets_runtime_state_when_float32_fallback_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback failures should invalidate runtime caches before propagating errors."""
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
    monkeypatch.setattr(
        hf_xlsr_module,
        "maybe_resolve_torch_runtime",
        lambda *, device, dtype: fp16_runtime,
    )
    monkeypatch.setattr(
        hf_xlsr_module,
        "runtime_with_dtype",
        lambda runtime, *, dtype: fp32_runtime,
    )
    monkeypatch.setattr(
        hf_xlsr_module,
        "move_inputs_to_runtime",
        lambda inputs, runtime, *, dtype_keys: dict(inputs),
    )
    monkeypatch.setattr(
        hf_xlsr_module,
        "move_model_to_runtime",
        lambda model, runtime: None,
    )

    backend = XLSRBackend(
        model_id="unit-test/xlsr",
        device="auto",
        dtype="auto",
        feature_extractor=_FakeFeatureExtractor(),
        model=_NaNThenErrorModel(hidden_size=2),
    )
    backend._uses_injected_components = False  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(RuntimeError, match="runtime state was reset"):
        backend.encode_sequence(np.ones(4, dtype=np.float32), sample_rate=16_000)

    assert backend._torch_runtime is None  # pyright: ignore[reportPrivateUsage]
    assert backend._feature_extractor is None  # pyright: ignore[reportPrivateUsage]
    assert backend._model is None  # pyright: ignore[reportPrivateUsage]


TINY_REPO = "unit-test/xlsr-tiny"
TINY_COMMIT = "0123456789abcdef0123456789abcdef01234567"
TINY_MODEL_ID = f"{TINY_REPO}@{TINY_COMMIT}"


def tiny_encoder_files() -> dict[str, bytes]:
    """Config, 16 kHz preprocessor and safetensors weights of a real, tiny Wav2Vec2 encoder."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    torch.manual_seed(0)
    config = transformers.Wav2Vec2Config(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        conv_dim=(8,),
        conv_stride=(320,),
        conv_kernel=(400,),
        num_feat_extract_layers=1,
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2,
    )
    model = transformers.Wav2Vec2Model(config)
    extractor = transformers.Wav2Vec2FeatureExtractor(sampling_rate=16_000)
    config_fields = {
        key: value for key, value in config.to_dict().items() if key in hf_xlsr_module.CONFIG_FIELDS
    }
    extractor_fields = {
        key: value
        for key, value in extractor.to_dict().items()
        if key in hf_xlsr_module.PREPROCESSOR_FIELDS
    }
    return {
        "config.json": json.dumps(config_fields).encode(),
        "preprocessor_config.json": json.dumps(extractor_fields).encode(),
        "model.safetensors": safetensors_torch.save(
            {name: tensor.contiguous() for name, tensor in model.state_dict().items()}
        ),
    }


@dataclass
class HubStandIn:
    """Serves files from a snapshot layout like the hub client's cache, with its errors."""

    root: Path
    requests: list[tuple[str, str, str | None]] = field(default_factory=list)

    def publish(
        self, repo_id: str, commit: str, files: dict[str, bytes], *, refs: tuple[str, ...] = ()
    ) -> None:
        snapshot = self.root / repo_id / "snapshots" / commit
        snapshot.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (snapshot / name).write_bytes(data)
        for ref in refs:
            ref_path = self.root / repo_id / "refs" / ref
            ref_path.parent.mkdir(parents=True, exist_ok=True)
            ref_path.write_text(commit)

    def resolve(
        self,
        repo_id: str,
        filename: str,
        *,
        revision: str | None,
        cache_dir: Path | None,
        local_files_only: bool,
    ) -> Path:
        del cache_dir, local_files_only
        errors = pytest.importorskip("huggingface_hub.errors")
        self.requests.append((repo_id, filename, revision))
        ref_path = self.root / repo_id / "refs" / (revision or "main")
        commit = ref_path.read_text() if ref_path.is_file() else (revision or "main")
        snapshot = self.root / repo_id / "snapshots" / commit
        if not snapshot.is_dir():
            raise errors.RevisionNotFoundError(f"Revision Not Found for {repo_id}@{revision}.")
        if not (snapshot / filename).is_file():
            raise errors.EntryNotFoundError(f"{filename} not found in {repo_id}@{revision}.")
        return snapshot / filename


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[HubStandIn]:
    """Replaces the hub download with a local stand-in and forbids network access."""

    def refuse_connection(*args: object, **kwargs: object) -> None:
        raise OSError("network access is not allowed in unit tests")

    monkeypatch.setattr(socket.socket, "connect", refuse_connection)
    stand_in = HubStandIn(tmp_path / "hub")
    monkeypatch.setattr(hf_xlsr_module, "_resolve_hub_file", stand_in.resolve)
    yield stand_in


def _pin(monkeypatch: pytest.MonkeyPatch, repo_id: str, commit: str, digest: str) -> None:
    monkeypatch.setitem(
        hf_xlsr_module.PINNED_FILE_SHA256, (repo_id, commit), {"model.safetensors": digest}
    )


def _pin_all(monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes]) -> None:
    monkeypatch.setitem(
        hf_xlsr_module.PINNED_FILE_SHA256,
        (TINY_REPO, TINY_COMMIT),
        {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    )


@dataclass
class LoaderSpies:
    """Records class construction and any pickle-based load during one encoder load."""

    constructed: list[str] = field(default_factory=list)
    pickle_calls: list[str] = field(default_factory=list)


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch) -> LoaderSpies:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import pickle

    recorded = LoaderSpies()
    for owner in (transformers.PretrainedConfig, transformers.PreTrainedModel):
        original = owner.__init__

        def recording_init(
            self: object, *args: object, _original: object = original, **kwargs: object
        ) -> None:
            recorded.constructed.append(type(self).__name__)
            _original(self, *args, **kwargs)  # type: ignore[operator]

        monkeypatch.setattr(owner, "__init__", recording_init)

    def refuse(name: str) -> object:
        def call(*args: object, **kwargs: object) -> object:
            recorded.pickle_calls.append(name)
            raise AssertionError(f"{name} must not be called")

        return call

    monkeypatch.setattr(torch, "load", refuse("torch.load"))
    for name in ("load", "loads", "Unpickler"):
        monkeypatch.setattr(pickle, name, refuse(f"pickle.{name}"))
    return recorded


def test_medium_default_encoder_weights_digest_is_recorded() -> None:
    assert hf_xlsr_module.PINNED_FILE_SHA256[
        ("facebook/wav2vec2-xls-r-300m", "13c621bf60edceade45b15915ef17bfbe73e4979")
    ] == {
        "config.json": "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac",
        "preprocessor_config.json": (
            "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335"
        ),
        "model.safetensors": "683ca455157e8c9da75a67eb0c7737768f3db9f0876e3ca1fec53320babdfe6b",
    }


def test_xlsr_backend_loads_weights_with_the_recorded_digest(
    hub: HubStandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = tiny_encoder_files()
    hub.publish(TINY_REPO, TINY_COMMIT, files)
    digest = hashlib.sha256(files["model.safetensors"]).hexdigest()
    _pin(monkeypatch, TINY_REPO, TINY_COMMIT, digest)
    loaded_digests: list[str] = []
    original_parse = hf_xlsr_module._tensors_from_safetensors  # pyright: ignore[reportPrivateUsage]

    def recording_parse(data: bytearray) -> dict[str, object]:
        loaded_digests.append(hashlib.sha256(data).hexdigest())
        return original_parse(data)

    monkeypatch.setattr(hf_xlsr_module, "_tensors_from_safetensors", recording_parse)
    backend = XLSRBackend(model_id=TINY_MODEL_ID, device="cpu", dtype="float32")

    encoded = backend.encode_sequence(np.zeros(16_000, dtype=np.float32), sample_rate=16_000)

    assert loaded_digests == [digest]
    assert backend.feature_dim == 8
    assert backend.model_revision == TINY_COMMIT
    assert encoded.embeddings.shape == (49, 8)
    assert [(repo, name) for repo, name, _ in hub.requests if name == "model.safetensors"] == [
        (TINY_REPO, "model.safetensors")
    ]


def test_xlsr_backend_refuses_weights_whose_digest_differs(
    hub: HubStandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = tiny_encoder_files()
    pinned_digest = hashlib.sha256(files["model.safetensors"]).hexdigest()
    tampered = bytearray(files["model.safetensors"])
    tampered[-1] ^= 0x01
    hub.publish(TINY_REPO, TINY_COMMIT, {**files, "model.safetensors": bytes(tampered)})
    _pin(monkeypatch, TINY_REPO, TINY_COMMIT, pinned_digest)
    built: list[object] = []
    monkeypatch.setattr(
        hf_xlsr_module, "_model_from_weights", lambda *args, **kwargs: built.append(args)
    )

    backend = XLSRBackend(model_id=TINY_MODEL_ID, device="cpu", dtype="float32")
    with pytest.raises(RuntimeError, match="digest") as raised:
        backend.prepare_runtime()

    assert "\n" not in str(raised.value)
    assert built == []


def test_xlsr_backend_fails_closed_when_the_pinned_commit_is_unavailable(
    hub: HubStandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch, TINY_REPO, TINY_COMMIT, "0" * 64)

    backend = XLSRBackend(model_id=TINY_MODEL_ID, device="cpu", dtype="float32")
    with pytest.raises(RuntimeError, match=TINY_COMMIT) as raised:
        backend.prepare_runtime()

    assert "\n" not in str(raised.value)
    assert hub.requests == [(TINY_REPO, "model.safetensors", TINY_COMMIT)]


def test_xlsr_backend_does_not_retry_a_failed_weights_load(
    hub: HubStandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed safetensors load must fail closed instead of loading other weight files."""
    files = tiny_encoder_files()
    hub.publish(TINY_REPO, TINY_COMMIT, files)
    _pin(
        monkeypatch, TINY_REPO, TINY_COMMIT, hashlib.sha256(files["model.safetensors"]).hexdigest()
    )
    attempts: list[object] = []

    def failing_build(*args: object, **kwargs: object) -> object:
        attempts.append(args)
        raise TypeError("unexpected keyword argument")

    monkeypatch.setattr(hf_xlsr_module, "_model_from_weights", failing_build)
    transformers = pytest.importorskip("transformers")
    other_loads: list[object] = []

    def recording_from_pretrained(*args: object, **kwargs: object) -> object:
        other_loads.append(args)
        raise OSError("no other weight file may be loaded")

    for loader in (transformers.AutoModel, transformers.PreTrainedModel):
        monkeypatch.setattr(loader, "from_pretrained", recording_from_pretrained)

    backend = XLSRBackend(model_id=TINY_MODEL_ID, device="cpu", dtype="float32")
    with pytest.raises(RuntimeError, match="no other weight file is tried"):
        backend.prepare_runtime()

    assert len(attempts) == 1
    assert other_loads == []
    assert {name for _, name, _ in hub.requests} == {
        "model.safetensors",
        "config.json",
        "preprocessor_config.json",
    }


@pytest.mark.parametrize(
    "model_id", [TINY_REPO, f"{TINY_REPO}@main", f"{TINY_REPO}@{TINY_COMMIT[:7]}"]
)
def test_xlsr_backend_refuses_an_encoder_id_without_a_full_commit(
    hub: HubStandIn, model_id: str
) -> None:
    backend = XLSRBackend(model_id=model_id, device="cpu", dtype="float32")

    with pytest.raises(RuntimeError, match=f"{TINY_REPO}@<") as raised:
        backend.prepare_runtime()

    assert "\n" not in str(raised.value)
    assert hub.requests == []


def test_xlsr_backend_records_the_digest_of_every_file_it_loads(hub: HubStandIn) -> None:
    files = tiny_encoder_files()
    hub.publish(TINY_REPO, TINY_COMMIT, files)

    backend = XLSRBackend(model_id=TINY_MODEL_ID, device="cpu", dtype="float32")

    assert backend.encoder_provenance == {
        "model_id": TINY_REPO,
        "revision": TINY_COMMIT,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }


def test_xlsr_backend_refuses_a_pinned_encoder_without_safetensors_weights(
    hub: HubStandIn,
) -> None:
    files = tiny_encoder_files()
    hub.publish(
        TINY_REPO,
        TINY_COMMIT,
        {
            "config.json": files["config.json"],
            "preprocessor_config.json": files["preprocessor_config.json"],
            "pytorch_model.bin": b"not loaded",
        },
    )

    backend = XLSRBackend(model_id=TINY_MODEL_ID, device="cpu", dtype="float32")
    with pytest.raises(RuntimeError, match="model.safetensors"):
        backend.prepare_runtime()

    assert hub.requests == [(TINY_REPO, "model.safetensors", TINY_COMMIT)]


def test_load_verified_encoder_returns_the_encoder_only_after_its_digest_matched(
    hub: HubStandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = tiny_encoder_files()
    hub.publish(TINY_REPO, TINY_COMMIT, files)
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    _pin(monkeypatch, TINY_REPO, TINY_COMMIT, digests["model.safetensors"])

    encoder = hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)

    assert encoder.revision == TINY_COMMIT
    assert dict(encoder.file_digests) == digests
    assert encoder.model.config.hidden_size == 8
    with pytest.raises(ValueError, match="sampled with 16000 and not 48000"):
        encoder.feature_extractor(
            np.zeros(48_000, dtype=np.float32),
            sampling_rate=48_000,
            return_tensors="pt",
            padding=False,
        )
    _pin(monkeypatch, TINY_REPO, TINY_COMMIT, "0" * 64)
    with pytest.raises(RuntimeError, match="not the pinned") as raised:
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)
    assert "\n" not in str(raised.value)


def test_load_verified_encoder_reads_an_offline_cache_without_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    constants = pytest.importorskip("huggingface_hub.constants")
    files = tiny_encoder_files()
    snapshot = tmp_path / "models--unit-test--xlsr-tiny" / "snapshots" / TINY_COMMIT
    snapshot.mkdir(parents=True)
    for name, data in files.items():
        (snapshot / name).write_bytes(data)
    _pin(
        monkeypatch, TINY_REPO, TINY_COMMIT, hashlib.sha256(files["model.safetensors"]).hexdigest()
    )
    connections: list[object] = []

    def refuse_connection(*args: object, **kwargs: object) -> None:
        connections.append(args)
        raise OSError("network access is not allowed in unit tests")

    monkeypatch.setattr(socket.socket, "connect", refuse_connection)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)

    encoder = hf_xlsr_module.load_verified_encoder(
        TINY_REPO, TINY_COMMIT, cache_dir=tmp_path, local_files_only=True
    )

    assert encoder.revision == TINY_COMMIT
    assert connections == []
    other = "f" * 40
    with pytest.raises(RuntimeError, match=f"{TINY_REPO}@{other}: model.safetensors"):
        hf_xlsr_module.load_verified_encoder(
            TINY_REPO, other, cache_dir=tmp_path, local_files_only=True
        )
    for name in ("config.json", "preprocessor_config.json"):
        (snapshot / name).unlink()
        try:
            with pytest.raises(RuntimeError, match="the encoder configuration could not be read"):
                hf_xlsr_module.load_verified_encoder(
                    TINY_REPO, TINY_COMMIT, cache_dir=tmp_path, local_files_only=True
                )
        finally:
            (snapshot / name).write_bytes(files[name])
    assert connections == []


def _with_json(files: dict[str, bytes], name: str, **changes: object) -> dict[str, bytes]:
    data = json.loads(files[name])
    data.update(changes)
    return {**files, name: json.dumps(data).encode()}


def test_load_verified_encoder_builds_only_the_xls_r_classes_without_pickle(
    hub: HubStandIn, spies: LoaderSpies
) -> None:
    hub.publish(TINY_REPO, TINY_COMMIT, tiny_encoder_files())
    spies.constructed.clear()

    encoder = hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)

    assert type(encoder.model).__name__ == "Wav2Vec2Model"
    assert type(encoder.feature_extractor).__name__ == "Wav2Vec2FeatureExtractor"
    assert set(spies.constructed) == {"Wav2Vec2Config", "Wav2Vec2Model"}
    assert spies.pickle_calls == []


def test_load_verified_encoder_refuses_a_config_for_another_model_type(
    hub: HubStandIn, spies: LoaderSpies
) -> None:
    hub.publish(
        TINY_REPO, TINY_COMMIT, _with_json(tiny_encoder_files(), "config.json", model_type="detr")
    )
    spies.constructed.clear()

    with pytest.raises(RuntimeError, match="model_type") as raised:
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)

    assert "\n" not in str(raised.value)
    assert spies.constructed == []
    assert spies.pickle_calls == []


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("config.json", {"backbone": "org/backbone", "use_pretrained_backbone": True}),
        ("config.json", {"backbone_config": {"model_type": "resnet"}}),
        ("preprocessor_config.json", {"feature_extractor_type": "WhisperFeatureExtractor"}),
        ("preprocessor_config.json", {"processor_class": "Wav2Vec2Processor"}),
    ],
)
def test_load_verified_encoder_refuses_fields_outside_the_allow_list(
    hub: HubStandIn, spies: LoaderSpies, name: str, changes: dict[str, object]
) -> None:
    hub.publish(TINY_REPO, TINY_COMMIT, _with_json(tiny_encoder_files(), name, **changes))
    spies.constructed.clear()

    with pytest.raises(RuntimeError, match=name) as raised:
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)

    assert "\n" not in str(raised.value)
    assert spies.constructed == []
    assert spies.pickle_calls == []


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("config.json", {"layer_norm_eps": 0.002}),
        ("preprocessor_config.json", {"do_normalize": False}),
    ],
)
def test_pinned_encoder_refuses_a_changed_config_file(
    hub: HubStandIn, monkeypatch: pytest.MonkeyPatch, name: str, changes: dict[str, object]
) -> None:
    files = tiny_encoder_files()
    _pin_all(monkeypatch, files)
    hub.publish(TINY_REPO, TINY_COMMIT, _with_json(files, name, **changes))

    with pytest.raises(RuntimeError, match=f"{name} has SHA-256 digest") as raised:
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)

    assert "\n" not in str(raised.value)


def test_encoder_tensors_are_views_over_the_verified_buffer(
    hub: HubStandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = tiny_encoder_files()
    hub.publish(TINY_REPO, TINY_COMMIT, files)
    _pin_all(monkeypatch, files)
    parsed: list[tuple[bytearray, dict[str, object]]] = []
    original = hf_xlsr_module._tensors_from_safetensors  # pyright: ignore[reportPrivateUsage]

    def recording(buffer: bytearray) -> dict[str, object]:
        tensors = original(buffer)
        parsed.append((buffer, tensors))
        return tensors

    monkeypatch.setattr(hf_xlsr_module, "_tensors_from_safetensors", recording)

    encoder = hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)

    [(buffer, _)] = parsed
    assert hashlib.sha256(buffer).hexdigest() == encoder.file_digests["model.safetensors"]
    start = np.frombuffer(buffer, dtype=np.uint8).ctypes.data
    model = cast(Any, encoder.model)
    for tensor in (*model.parameters(), *model.buffers()):
        address = tensor.data_ptr()
        assert start <= address < start + len(buffer)


def _safetensors(header: dict[str, object], data: bytes) -> bytearray:
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    return bytearray(len(encoded).to_bytes(8, "little") + encoded + data)


def test_safetensors_parser_reads_what_the_reference_writer_wrote() -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    tensors = {"a": torch.arange(6, dtype=torch.float32).reshape(2, 3), "b": torch.ones(4)}

    parsed = hf_xlsr_module._tensors_from_safetensors(  # pyright: ignore[reportPrivateUsage]
        bytearray(safetensors_torch.save(tensors))
    )

    assert set(parsed) == {"a", "b"}
    assert all(torch.equal(cast(Any, parsed[name]), tensors[name]) for name in tensors)


def test_load_verified_encoder_creates_nothing_in_the_cache_root_it_only_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    files = tiny_encoder_files()
    populated = tmp_path / "populated"
    snapshot = populated / "models--unit-test--xlsr-tiny" / "snapshots" / TINY_COMMIT
    snapshot.mkdir(parents=True)
    for name, data in files.items():
        (snapshot / name).write_bytes(data)
    before = sorted(populated.rglob("*"))
    missing = tmp_path / "missing"

    hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT, cache_dir=populated)
    with pytest.raises(RuntimeError, match="not available"):
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT, cache_dir=missing)

    assert sorted(populated.rglob("*")) == before
    assert not missing.exists()


def _header_and_data(blob: bytes) -> tuple[dict[str, Any], bytes]:
    size = int.from_bytes(blob[:8], "little")
    return json.loads(blob[8 : 8 + size]), blob[8 + size :]


def _raw_safetensors(header_text: str, data: bytes, *, pad: bool = True) -> bytearray:
    encoded = header_text.encode()
    if pad:
        encoded += b" " * (-len(encoded) % 8)
    return bytearray(len(encoded).to_bytes(8, "little") + encoded + data)


def _tiny_weights_rewritten(rewrite: Any) -> dict[str, bytes]:
    """The tiny encoder with its weights header rewritten; the data section is unchanged."""
    files = tiny_encoder_files()
    header, data = _header_and_data(files["model.safetensors"])
    same_shape = next(
        name
        for name, entry in header.items()
        if name not in ("__metadata__", "masked_spec_embed")
        and entry["shape"] == header["masked_spec_embed"]["shape"]
    )
    return {
        **files,
        "model.safetensors": bytes(_raw_safetensors(rewrite(header, same_shape), data)),
    }


def _alias_masked_spec_embed(header: dict[str, Any], same_shape: str) -> str:
    header["masked_spec_embed"] = dict(header[same_shape])
    return json.dumps(header)


def _masked_spec_embed_twice(header: dict[str, Any], same_shape: str) -> str:
    second = json.dumps({"masked_spec_embed": header[same_shape]})[1:-1]
    return "{" + json.dumps(header)[1:-1] + ", " + second + "}"


def _prefixed_masked_spec_embed(header: dict[str, Any], same_shape: str) -> str:
    header["wav2vec2.masked_spec_embed"] = dict(header[same_shape])
    return json.dumps(header)


@pytest.mark.parametrize(
    "rewrite",
    [_alias_masked_spec_embed, _masked_spec_embed_twice, _prefixed_masked_spec_embed],
    ids=["two-names-one-range", "same-name-twice", "prefix-collision"],
)
def test_load_verified_encoder_refuses_weights_that_would_load_another_tensors_values(
    hub: HubStandIn, rewrite: Any
) -> None:
    hub.publish(TINY_REPO, TINY_COMMIT, _tiny_weights_rewritten(rewrite))

    with pytest.raises(RuntimeError, match="model.safetensors") as raised:
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)

    assert "\n" not in str(raised.value)


def _f32(begin: int, end: int, count: int | None = None) -> dict[str, object]:
    size = (end - begin) // 4 if count is None else count
    return {"dtype": "F32", "shape": [size], "data_offsets": [begin, end]}


_W = json.dumps({"w": _f32(0, 8)})[1:-1]
LAYOUT_CASES: dict[str, bytearray] = {
    "overlap": _safetensors({"a": _f32(0, 8), "b": _f32(4, 12)}, b"\x00" * 12),
    "alias": _safetensors({"a": _f32(0, 8), "b": _f32(0, 8)}, b"\x00" * 8),
    "gap": _safetensors({"a": _f32(0, 4), "b": _f32(8, 12)}, b"\x00" * 12),
    "leading-gap": _safetensors({"a": _f32(4, 8)}, b"\x00" * 8),
    "trailing-bytes": _safetensors({"a": _f32(0, 8)}, b"\x00" * 16),
    "no-tensors-but-data": _safetensors({}, b"\x00" * 8),
    "duplicate-key": _raw_safetensors("{" + _W + ", " + _W + "}", b"\x00" * 8),
    "duplicate-nested-key": _raw_safetensors(
        '{"w": {"dtype": "F32", "dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}',
        b"\x00" * 8,
    ),
    "metadata-not-object": _safetensors({"__metadata__": ["pt"], "w": _f32(0, 8)}, b"\x00" * 8),
    "metadata-not-string": _safetensors(
        {"__metadata__": {"format": "pt", "n": 3}, "w": _f32(0, 8)}, b"\x00" * 8
    ),
}


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs need a POSIX system")
@pytest.mark.parametrize("name", ["model.safetensors", "config.json"])
def test_load_verified_encoder_refuses_a_fifo_without_waiting_for_a_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    snapshot = tmp_path / "models--unit-test--xlsr-tiny" / "snapshots" / TINY_COMMIT
    snapshot.mkdir(parents=True)
    for file_name, data in tiny_encoder_files().items():
        if file_name != name:
            (snapshot / file_name).write_bytes(data)
    os.mkfifo(snapshot / name)
    outcome: list[BaseException] = []

    def load() -> None:
        try:
            hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT, cache_dir=tmp_path)
        except BaseException as err:
            outcome.append(err)

    worker = threading.Thread(target=load, daemon=True)
    worker.start()
    worker.join(30)

    assert not worker.is_alive(), "the loader blocked on a FIFO"
    [error] = outcome
    assert isinstance(error, RuntimeError)
    assert "\n" not in str(error)


@pytest.mark.parametrize(("size_change", "message"), [(4, "became shorter"), (-4, "grew")])
def test_read_once_refuses_a_file_whose_size_changes_while_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size_change: int, message: str
) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"x" * 64)
    inode = path.stat().st_ino
    original_fstat = os.fstat

    def fstat_with_another_size(fd: int) -> os.stat_result:
        info = original_fstat(fd)
        if info.st_ino != inode:
            return info
        values = list(info)
        values[6] = info.st_size + size_change
        return os.stat_result(values)

    monkeypatch.setattr(os, "fstat", fstat_with_another_size)

    with pytest.raises(OSError, match=message):
        hf_xlsr_module._read_once(path)  # pyright: ignore[reportPrivateUsage]


def test_safetensors_parser_refuses_a_header_above_the_reference_limit() -> None:
    pytest.importorskip("torch")
    header_size = 100_000_001
    buffer = bytearray(8 + header_size)
    buffer[:8] = header_size.to_bytes(8, "little")
    buffer[8:10] = b"{}"
    buffer[10:] = b" " * (header_size - 2)

    with pytest.raises(ValueError, match="header"):
        hf_xlsr_module._tensors_from_safetensors(buffer)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "shape",
    [[3, 6148914691236517206], [2**64, 0], [2**63, 0]],
    ids=["product-wraps-to-match", "dimension-beyond-64-bits", "dimension-beyond-int64"],
)
def test_safetensors_parser_counts_elements_without_overflow(shape: list[int]) -> None:
    pytest.importorskip("torch")
    data = b"\x00" * 8 if shape[-1] else b""
    end = len(data)
    buffer = _safetensors({"w": {"dtype": "F32", "shape": shape, "data_offsets": [0, end]}}, data)

    with pytest.raises(ValueError):
        hf_xlsr_module._tensors_from_safetensors(buffer)  # pyright: ignore[reportPrivateUsage]


def test_safetensors_dtypes_are_read_as_explicit_little_endian() -> None:
    codes = [
        code for code, _ in hf_xlsr_module._SAFETENSORS_DTYPES.values()
    ]  # pyright: ignore[reportPrivateUsage]
    assert codes and all(code.startswith("<") for code in codes)


@pytest.mark.parametrize("little_endian_host", [True, False])
def test_safetensors_parser_reads_every_dtype_in_file_order(
    monkeypatch: pytest.MonkeyPatch, little_endian_host: bool
) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    monkeypatch.setattr(hf_xlsr_module, "_HOST_IS_LITTLE_ENDIAN", little_endian_host)
    values = torch.tensor([1.5, -2.25, 3.0, 0.125])
    tensors = {
        "f64": values.to(torch.float64),
        "f32": values.reshape(2, 2),
        "f16": values.to(torch.float16),
        "bf16": values.to(torch.bfloat16),
        "empty": torch.zeros(0, 3),
    }

    parsed = hf_xlsr_module._tensors_from_safetensors(  # pyright: ignore[reportPrivateUsage]
        bytearray(safetensors_torch.save(tensors))
    )

    assert set(parsed) == set(tensors)
    for name, expected in tensors.items():
        actual = cast(Any, parsed[name])
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)


def _one_tensor(entry: dict[str, object], data: bytes = b"\x00" * 8) -> bytearray:
    return _safetensors({"w": entry}, data)


def _length_field_only(header_size: int, rest: bytes = b"") -> bytearray:
    return bytearray(header_size.to_bytes(8, "little") + rest)


_VALID = bytes(_one_tensor(_f32(0, 8)))
_VALID_HEADER_END = 8 + int.from_bytes(_VALID[:8], "little")
MALFORMED: dict[str, bytearray] = {
    **LAYOUT_CASES,
    # the header length field
    "length-zero": _length_field_only(0),
    "length-past-end": _length_field_only(1_000, b"{}"),
    "length-2^63": _length_field_only(2**63, b"{}"),
    "length-2^64-1": _length_field_only(2**64 - 1, b"{}"),
    "length-without-header": _length_field_only(16),
    # the header JSON
    "not-json": _raw_safetensors("{not json", b""),
    "not-utf-8": bytearray(b"\x08\x00\x00\x00\x00\x00\x00\x00" + b'{"\xff": 1}'),
    "utf8-bom": bytearray((3 + len(b"{}")).to_bytes(8, "little") + b"\xef\xbb\xbf{}"),
    "utf16-le": bytearray(len("{}".encode("utf-16")).to_bytes(8, "little") + "{}".encode("utf-16")),
    "escaped-lone-surrogate-key": _raw_safetensors(
        '{"\\ud800": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}',
        b"\x00" * 8,
    ),
    "escaped-lone-surrogate-metadata": _raw_safetensors(
        '{"__metadata__": {"k": "\\ud800"}, "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}',
        b"\x00" * 8,
    ),
    "raw-lone-surrogate": bytearray(
        len(b'{"__metadata__": {"k": "\xed\xa0\x80"}}').to_bytes(8, "little")
        + b'{"__metadata__": {"k": "\xed\xa0\x80"}}'
    ),
    "non-json-nan": _raw_safetensors(
        '{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8], "extra": NaN}}',
        b"\x00" * 8,
    ),
    "non-json-infinity": _raw_safetensors(
        '{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8], "extra": Infinity}}',
        b"\x00" * 8,
    ),
    "non-json-neg-infinity": _raw_safetensors(
        '{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8], "extra": -Infinity}}',
        b"\x00" * 8,
    ),
    "negative-zero-shape": _raw_safetensors(
        '{"w": {"dtype": "F32", "shape": [-0], "data_offsets": [0, 0]}}',
        b"",
    ),
    "negative-zero-offset": _raw_safetensors(
        '{"w": {"dtype": "F32", "shape": [2], "data_offsets": [-0, 8]}}',
        b"\x00" * 8,
    ),
    "not-an-object": _raw_safetensors("[]", b""),
    "entry-not-an-object": _safetensors({"w": [1]}, b""),
    "dtype-missing": _one_tensor({"shape": [2], "data_offsets": [0, 8]}),
    "dtype-unknown": _one_tensor({"dtype": "I64", "shape": [1], "data_offsets": [0, 8]}),
    "dtype-pickle": _one_tensor({"dtype": "PICKLE", "shape": [8], "data_offsets": [0, 8]}),
    "shape-missing": _one_tensor({"dtype": "F32", "data_offsets": [0, 8]}),
    "shape-not-a-list": _one_tensor(
        {"dtype": "F32", "shape": {}, "data_offsets": [0, 4]}, b"\x00" * 4
    ),
    "shape-negative": _one_tensor({"dtype": "F32", "shape": [-1, -2], "data_offsets": [0, 8]}),
    "shape-boolean": _one_tensor({"dtype": "F32", "shape": [True, 2], "data_offsets": [0, 8]}),
    "shape-float": _one_tensor({"dtype": "F32", "shape": [2.0], "data_offsets": [0, 8]}),
    "shape-beyond-int64": _one_tensor(
        {"dtype": "F32", "shape": [2**63, 0], "data_offsets": [0, 0]}, b""
    ),
    "shape-product-wraps": _one_tensor(
        {"dtype": "F32", "shape": [3, 6148914691236517206], "data_offsets": [0, 8]}
    ),
    "shape-disagrees-with-bytes": _one_tensor(_f32(0, 8, count=1)),
    "dtype-size-does-not-divide": _one_tensor(_f32(0, 6, count=1), b"\x00" * 6),
    "offsets-missing": _one_tensor({"dtype": "F32", "shape": [2]}),
    "offsets-three": _one_tensor({"dtype": "F32", "shape": [2], "data_offsets": [0, 8, 9]}),
    "offsets-boolean": _one_tensor({"dtype": "F32", "shape": [2], "data_offsets": [False, 8]}),
    "offsets-float": _one_tensor({"dtype": "F32", "shape": [2], "data_offsets": [0.0, 8.0]}),
    "offsets-string": _one_tensor({"dtype": "F32", "shape": [2], "data_offsets": ["0", "8"]}),
    "offsets-negative": _one_tensor({"dtype": "F32", "shape": [2], "data_offsets": [-8, 0]}),
    "offsets-huge": _one_tensor({"dtype": "F32", "shape": [2], "data_offsets": [0, 2**70]}),
    "offsets-reversed": _one_tensor({"dtype": "F32", "shape": [], "data_offsets": [8, 4]}),
    "range-past-end": _one_tensor(_f32(0, 16)),
    "misaligned": _raw_safetensors(json.dumps({"w": _f32(0, 4)}) + " ", b"\x00" * 4, pad=False),
    # the file itself
    "empty": bytearray(),
    "truncated-in-length": bytearray(_VALID[:4]),
    "truncated-after-length": bytearray(_VALID[:8]),
    "truncated-in-header": bytearray(_VALID[: _VALID_HEADER_END - 5]),
    "truncated-after-header": bytearray(_VALID[:_VALID_HEADER_END]),
    "truncated-in-data": bytearray(_VALID[:-4]),
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_safetensors_parser_refuses_a_malformed_buffer(case: str) -> None:
    pytest.importorskip("torch")
    with pytest.raises(ValueError):
        hf_xlsr_module._tensors_from_safetensors(  # pyright: ignore[reportPrivateUsage]
            bytearray(MALFORMED[case])
        )


def test_safetensors_parser_reads_a_very_long_name_and_a_zero_size_tensor() -> None:
    torch = pytest.importorskip("torch")
    name = "x" * 1_000_000
    buffer = _safetensors(
        {name: _f32(0, 8), "empty": {"dtype": "F32", "shape": [0, 3], "data_offsets": [8, 8]}},
        np.asarray([1.5, -2.0], dtype="<f4").tobytes(),
    )

    parsed = hf_xlsr_module._tensors_from_safetensors(buffer)  # pyright: ignore[reportPrivateUsage]

    assert torch.equal(cast(Any, parsed[name]), torch.tensor([1.5, -2.0]))
    assert cast(Any, parsed["empty"]).shape == (0, 3)


def _tiny_weights_with(extra: dict[str, Any], drop: str | None = None) -> dict[str, bytes]:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    files = tiny_encoder_files()
    tensors = dict(safetensors_torch.load(files["model.safetensors"]))
    if drop is not None:
        del tensors[drop]
    tensors.update({name: torch.as_tensor(value) for name, value in extra.items()})
    return {**files, "model.safetensors": safetensors_torch.save(tensors)}


def test_load_verified_encoder_refuses_a_tensor_the_encoder_does_not_have(
    hub: HubStandIn,
) -> None:
    hub.publish(TINY_REPO, TINY_COMMIT, _tiny_weights_with({"encoder.unexpected": [1.0]}))

    with pytest.raises(RuntimeError, match="model.safetensors"):
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)


def test_load_verified_encoder_refuses_weights_missing_an_encoder_tensor(
    hub: HubStandIn,
) -> None:
    hub.publish(TINY_REPO, TINY_COMMIT, _tiny_weights_with({}, drop="masked_spec_embed"))

    with pytest.raises(RuntimeError, match="model.safetensors"):
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)


def test_load_verified_encoder_ignores_the_pretraining_heads(hub: HubStandIn) -> None:
    hub.publish(
        TINY_REPO,
        TINY_COMMIT,
        _tiny_weights_with({"quantizer.codevectors": [[0.5, 0.25]], "project_q.bias": [1.0]}),
    )

    encoder = hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)

    assert type(encoder.model).__name__ == "Wav2Vec2Model"


def test_load_verified_encoder_refuses_a_weight_norm_name_given_twice(hub: HubStandIn) -> None:
    files = tiny_encoder_files()
    header, data = _header_and_data(files["model.safetensors"])
    original0 = "encoder.pos_conv_embed.conv.parametrizations.weight.original0"
    header["encoder.pos_conv_embed.conv.weight_g"] = dict(header[original0])
    hub.publish(
        TINY_REPO,
        TINY_COMMIT,
        {**files, "model.safetensors": bytes(_raw_safetensors(json.dumps(header), data))},
    )

    with pytest.raises(RuntimeError, match="model.safetensors"):
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)


def test_load_verified_encoder_refuses_an_encoder_tensor_the_weights_cannot_fill(
    hub: HubStandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    class EncoderWithUnsavedBuffer(transformers.Wav2Vec2Model):  # type: ignore[name-defined]
        def __init__(self, config: object) -> None:
            super().__init__(config)
            self.register_buffer("unsaved", torch.zeros(1), persistent=False)

    monkeypatch.setattr(transformers, "Wav2Vec2Model", EncoderWithUnsavedBuffer)
    hub.publish(TINY_REPO, TINY_COMMIT, tiny_encoder_files())

    with pytest.raises(RuntimeError, match="model.safetensors") as raised:
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)

    assert isinstance(raised.value.__cause__, ValueError)


def test_load_verified_encoder_follows_the_cache_link_to_its_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    repository = tmp_path / "models--unit-test--xlsr-tiny"
    snapshot = repository / "snapshots" / TINY_COMMIT
    (repository / "blobs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    for name, data in tiny_encoder_files().items():
        blob = repository / "blobs" / hashlib.sha256(data).hexdigest()
        blob.write_bytes(data)
        (snapshot / name).symlink_to(Path("..") / ".." / "blobs" / blob.name)

    encoder = hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT, cache_dir=tmp_path)

    assert encoder.revision == TINY_COMMIT


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs and devices need a POSIX system")
@pytest.mark.parametrize("kind", ["fifo", "directory", "device"])
def test_read_once_refuses_anything_but_a_regular_file_before_reading(
    tmp_path: Path, kind: str
) -> None:
    path = tmp_path / "model.safetensors"
    if kind == "fifo":
        os.mkfifo(path)
    elif kind == "directory":
        path.mkdir()
    else:
        path.symlink_to("/dev/null")
    with pytest.raises(OSError, match="is not a regular file"):
        hf_xlsr_module._read_once(path)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "extra_name",
    ["wav2vec2.masked_spec_embed", "encoder.pos_conv_embed.conv.weight_g"],
    ids=["prefixed-name", "weight-norm-name"],
)
def test_load_verified_encoder_refuses_two_tensors_for_one_encoder_name(
    hub: HubStandIn, extra_name: str
) -> None:
    safetensors_torch = pytest.importorskip("safetensors.torch")
    files = tiny_encoder_files()
    tensors = safetensors_torch.load(files["model.safetensors"])
    target = (
        "masked_spec_embed"
        if extra_name.endswith("masked_spec_embed")
        else "encoder.pos_conv_embed.conv.parametrizations.weight.original0"
    )
    hub.publish(
        TINY_REPO,
        TINY_COMMIT,
        _tiny_weights_with({extra_name: tensors[target] + 1.0}),
    )

    with pytest.raises(RuntimeError, match="model.safetensors"):
        hf_xlsr_module.load_verified_encoder(TINY_REPO, TINY_COMMIT)
