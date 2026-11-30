"""How the medium XLS-R encoder handles audio that is not at 16 kHz."""

import importlib
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray
from tests.suites.unit.repr.test_hf_xlsr_backend import _FakeFeatureExtractor, _FakeModel

from ser._internal.models.feature_runtime_encoding import read_canonical_audio
from ser._internal.repr import XLSRBackend


def test_xlsr_backend_rejects_48khz_before_preprocessing() -> None:
    calls: list[int] = []

    class RecordingFeatureExtractor(_FakeFeatureExtractor):
        def __call__(
            self,
            audio: NDArray[np.float32],
            *,
            sampling_rate: int,
            return_tensors: str,
            padding: bool,
        ) -> dict[str, object]:
            calls.append(sampling_rate)
            return super().__call__(
                audio, sampling_rate=sampling_rate, return_tensors=return_tensors, padding=padding
            )

    backend = XLSRBackend(
        feature_extractor=RecordingFeatureExtractor(), model=_FakeModel(hidden_size=2), device="cpu"
    )

    with pytest.raises(ValueError, match="16000") as raised:
        backend.encode_sequence(
            np.linspace(-0.5, 0.5, 48_000, dtype=np.float32), sample_rate=48_000
        )

    assert "48000" in str(raised.value)
    assert calls == []


@pytest.mark.skipif(find_spec("transformers") is None, reason="transformers is not installed")
def test_stand_in_preprocessor_rejects_rates_as_the_real_one_does() -> None:
    transformers = importlib.import_module("transformers")
    audio = np.zeros(48_000, dtype=np.float32)
    for extractor in (
        transformers.Wav2Vec2FeatureExtractor(sampling_rate=16_000),
        _FakeFeatureExtractor(),
    ):
        with pytest.raises(ValueError, match="sampled with 16000 and not 48000"):
            extractor(audio, sampling_rate=48_000, return_tensors="np", padding=False)


@pytest.mark.skipif(find_spec("transformers") is None, reason="transformers is not installed")
def test_medium_encodes_48khz_audio_with_real_preprocessor(tmp_path: Path) -> None:
    transformers = importlib.import_module("transformers")
    extractor = transformers.Wav2Vec2FeatureExtractor(sampling_rate=16_000)
    model = _FakeModel(hidden_size=2)
    backend = XLSRBackend(feature_extractor=extractor, model=model, device="cpu")
    path = tmp_path / "clip.wav"
    sf.write(path, np.linspace(-0.5, 0.5, 48_000, dtype=np.float32), 48_000)

    audio, sample_rate = read_canonical_audio(str(path))
    encoded = backend.encode_sequence(audio, sample_rate=sample_rate)

    assert sample_rate == 16_000
    assert model.call_sizes == [16_000]
    assert encoded.frame_end_seconds[-1] == pytest.approx(1.0)
