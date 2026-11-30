"""Contract tests for XLS-R medium-profile backend behavior."""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass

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
    """Deterministic extractor stub that returns the raw chunk as model input."""

    def __call__(
        self,
        audio: NDArray[np.float32],
        *,
        sampling_rate: int,
        return_tensors: str,
        padding: bool,
    ) -> dict[str, object]:
        del sampling_rate, return_tensors, padding
        return {"input_values": np.asarray(audio, dtype=np.float32)}


class _FakeModel:
    """Deterministic encoder stub producing chunk-size dependent frame outputs."""

    def __init__(self, hidden_size: int) -> None:
        self.config = _FakeModelConfig(hidden_size=hidden_size)
        self.call_sizes: list[int] = []

    def eval(self) -> None:
        """No-op eval mode for protocol compatibility."""

    def __call__(self, **kwargs: object) -> _FakeModelOutput:
        input_values = np.asarray(kwargs["input_values"], dtype=np.float32)
        self.call_sizes.append(int(input_values.size))
        frame_count = max(1, int(np.ceil(input_values.size / 4.0)))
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
        model=_FakeModel(hidden_size=3),
    )
    audio = np.arange(12, dtype=np.float32)  # 3.0s at 4 Hz

    encoded = backend.encode_sequence(audio, sample_rate=4)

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
    audio = np.linspace(0.0, 1.0, 12, dtype=np.float32)  # 3 chunks at 4 Hz

    encoded = backend.encode_sequence(audio, sample_rate=4)

    assert model.call_sizes == [4, 4, 4]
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
        backend.encode_sequence(np.ones((2, 2), dtype=np.float32), sample_rate=4)
    with pytest.raises(ValueError, match="at least one sample"):
        backend.encode_sequence(np.asarray([], dtype=np.float32), sample_rate=4)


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

    encoded = backend.encode_sequence(np.ones(4, dtype=np.float32), sample_rate=4)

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
        backend.encode_sequence(np.ones(4, dtype=np.float32), sample_rate=4)

    assert backend._torch_runtime is None  # pyright: ignore[reportPrivateUsage]
    assert backend._feature_extractor is None  # pyright: ignore[reportPrivateUsage]
    assert backend._model is None  # pyright: ignore[reportPrivateUsage]


def test_xlsr_backend_does_not_retry_without_safetensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed safetensors load must fail closed instead of loading other weight files."""
    calls: list[dict[str, object]] = []

    class _AutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> object:
            calls.append(kwargs)
            raise TypeError("unexpected keyword argument 'use_safetensors'")

    class _AutoFeatureExtractor:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> object:
            return _FakeFeatureExtractor()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModel=_AutoModel, AutoFeatureExtractor=_AutoFeatureExtractor),
    )
    monkeypatch.setattr(hf_xlsr_module.importlib.util, "find_spec", lambda name: object())

    backend = XLSRBackend(model_id="unit-test/xlsr")
    with pytest.raises(RuntimeError, match="safetensors"):
        backend.prepare_runtime()

    assert len(calls) == 1
    assert calls[0].get("use_safetensors") is True
