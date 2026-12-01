"""Contracts for medium feature-dataset extraction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

import ser._internal.models.emotion_model as emotion_model
import ser._internal.models.medium_feature_dataset as mfd
from ser._internal.data import EmbeddingCache
from ser._internal.models.medium_noise_controls import (
    MediumNoiseControlStats,
)
from ser._internal.repr import EncodedSequence, XLSRBackend
from ser._internal.utils import audio_utils
from ser.config import AppConfig, AudioReadConfig


@dataclass(frozen=True)
class _Utterance:
    sample_id: str
    corpus: str
    audio_path: Path
    label: str
    language: str | None = None
    start_seconds: float | None = None
    duration_seconds: float | None = None


def _settings_stub() -> AppConfig:
    return cast(
        AppConfig,
        SimpleNamespace(
            audio_read=AudioReadConfig(),
            medium_runtime=SimpleNamespace(
                pool_window_size_seconds=1.25,
                pool_window_stride_seconds=0.5,
            ),
        ),
    )


def test_build_medium_feature_dataset_wires_encode_with_runtime_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dataset builder should wire medium encode/runtime settings deterministically."""
    settings = _settings_stub()
    utterances = [
        _Utterance(
            sample_id="sample-1",
            corpus="ravdess",
            audio_path=Path("clip.wav"),
            label="happy",
            language="en",
            start_seconds=0.1,
            duration_seconds=1.0,
        )
    ]
    captured: dict[str, object] = {}

    def _fake_encode_sequence(**kwargs: object) -> EncodedSequence:
        captured["encode_kwargs"] = kwargs
        return cast(EncodedSequence, object())

    def _apply_noise_controls(
        pooled_features: np.ndarray,
    ) -> tuple[np.ndarray, MediumNoiseControlStats]:
        return pooled_features, MediumNoiseControlStats(total_windows=1, kept_windows=1)

    def _merge_noise_stats(
        base: MediumNoiseControlStats,
        incoming: MediumNoiseControlStats,
    ) -> MediumNoiseControlStats:
        return MediumNoiseControlStats(
            total_windows=base.total_windows + incoming.total_windows,
            kept_windows=base.kept_windows + incoming.kept_windows,
            dropped_low_std_windows=(
                base.dropped_low_std_windows + incoming.dropped_low_std_windows
            ),
            dropped_cap_windows=base.dropped_cap_windows + incoming.dropped_cap_windows,
            forced_keep_windows=base.forced_keep_windows + incoming.forced_keep_windows,
        )

    def _fake_build_prepared(
        **kwargs: object,
    ) -> tuple[np.ndarray, list[str], list[str], MediumNoiseControlStats]:
        captured["window_size_seconds"] = kwargs["window_size_seconds"]
        captured["window_stride_seconds"] = kwargs["window_stride_seconds"]
        assert kwargs["apply_noise_controls"] is _apply_noise_controls
        assert kwargs["merge_noise_stats"] is _merge_noise_stats
        assert kwargs["initial_noise_stats"] == MediumNoiseControlStats()
        encode_callable = kwargs["encode_sequence"]
        assert callable(encode_callable)
        encode_callable(utterances[0])
        window_meta_factory = kwargs["window_meta_factory"]
        assert callable(window_meta_factory)
        meta = cast(list[str], [window_meta_factory("sample-1", "ravdess", "en")])
        return (
            np.asarray([[0.1, 0.2]], dtype=np.float64),
            ["happy"],
            meta,
            MediumNoiseControlStats(total_windows=1, kept_windows=1),
        )

    monkeypatch.setattr(
        mfd,
        "_build_prepared_medium_feature_dataset",
        _fake_build_prepared,
    )

    matrix, labels, meta, stats = mfd.build_medium_feature_dataset(
        utterances=utterances,
        backend=cast(XLSRBackend, object()),
        cache=cast(EmbeddingCache, object()),
        model_id="facebook/wav2vec2-xls-r-300m",
        settings=settings,
        encode_sequence=_fake_encode_sequence,
        apply_noise_controls=_apply_noise_controls,
        merge_noise_stats=_merge_noise_stats,
        window_meta_factory=lambda sample_id, corpus, language: (
            f"{sample_id}:{corpus}:{language}"
        ),
    )

    assert matrix.shape == (1, 2)
    assert labels == ["happy"]
    assert meta == ["sample-1:ravdess:en"]
    assert stats.total_windows == 1
    assert stats.kept_windows == 1
    assert captured["window_size_seconds"] == 1.25
    assert captured["window_stride_seconds"] == 0.5
    encode_kwargs = captured["encode_kwargs"]
    assert isinstance(encode_kwargs, dict)
    assert encode_kwargs["audio_path"] == "clip.wav"
    assert encode_kwargs["model_id"] == "facebook/wav2vec2-xls-r-300m"
    assert encode_kwargs["start_seconds"] == 0.1
    assert encode_kwargs["duration_seconds"] == 1.0


def test_encode_medium_sequence_uses_profile_specific_default_model_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Medium encoder should resolve the settings-derived default model id."""
    settings = _settings_stub()
    captured: dict[str, object] = {}
    expected_encoded = cast(EncodedSequence, object())

    def _fake_encode_sequence_with_cache(**kwargs: object) -> EncodedSequence:
        captured.update(kwargs)
        return expected_encoded

    monkeypatch.setattr(mfd, "encode_sequence_with_cache", _fake_encode_sequence_with_cache)
    monkeypatch.setattr(mfd, "resolve_medium_model_id", lambda _settings: "resolved/xlsr")

    encoded = mfd.encode_medium_sequence(
        audio_path="clip.wav",
        start_seconds=0.1,
        duration_seconds=1.0,
        backend=cast(XLSRBackend, object()),
        cache=cast(EmbeddingCache, object()),
        model_id=None,
        settings=settings,
        backend_id=emotion_model.MEDIUM_BACKEND_ID,
        logger=emotion_model.logger,
    )

    assert encoded is expected_encoded
    assert captured["model_id"] == "resolved/xlsr"
    assert captured["backend_id"] == emotion_model.MEDIUM_BACKEND_ID
    assert captured["frame_size_seconds"] == 1.25
    assert captured["frame_stride_seconds"] == 0.5


class _RecordingBackend:
    backend_id = "hf_xlsr"
    feature_dim = 2

    def __init__(self) -> None:
        self.inputs: list[tuple[NDArray[np.float32], int]] = []

    def encode_sequence(self, audio: NDArray[np.float32], sample_rate: int) -> EncodedSequence:
        self.inputs.append((np.array(audio, copy=True), sample_rate))
        return EncodedSequence(
            embeddings=np.zeros((2, 2), dtype=np.float32),
            frame_start_seconds=np.asarray([0.0, 0.5], dtype=np.float64),
            frame_end_seconds=np.asarray([0.5, 1.0], dtype=np.float64),
            backend_id=self.backend_id,
        )


def _write_48khz_stereo(path: Path) -> NDArray[np.float32]:
    t = np.arange(48_000, dtype=np.float32) / 48_000
    stereo = np.column_stack((0.6 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 330 * t)))
    sf.write(path, stereo.astype(np.float32), 48_000, subtype="FLOAT")
    decoded, _ = sf.read(path, dtype="float32")
    return np.asarray(decoded, dtype=np.float32)


def _encode_file(
    path: Path, tmp_path: Path, *, start: float | None = None, duration: float | None = None
) -> _RecordingBackend:
    backend = _RecordingBackend()
    mfd.encode_medium_sequence(
        audio_path=str(path),
        start_seconds=start,
        duration_seconds=duration,
        backend=cast(XLSRBackend, backend),
        cache=EmbeddingCache(tmp_path / "cache"),
        model_id="unit/xlsr@" + "a" * 40,
        settings=_settings_stub(),
        backend_id=emotion_model.MEDIUM_BACKEND_ID,
        logger=emotion_model.logger,
    )
    return backend


def test_encode_medium_sequence_feeds_canonical_16khz_audio_from_a_48khz_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "clip.wav"
    decoded = _write_48khz_stereo(path)
    conversions: list[int] = []
    convert = audio_utils.to_canonical_audio

    def counting_convert(
        samples: NDArray[np.generic], sample_rate: int, *, channel_axis: int = 1
    ) -> audio_utils.CanonicalAudio:
        conversions.append(sample_rate)
        return convert(samples, sample_rate, channel_axis=channel_axis)

    monkeypatch.setattr(audio_utils, "to_canonical_audio", counting_convert)

    backend = _encode_file(path, tmp_path)

    [(samples, rate)] = backend.inputs
    assert rate == 16_000
    assert conversions == [48_000]
    np.testing.assert_array_equal(samples, convert(decoded, 48_000).samples)


def test_medium_segment_is_cut_before_canonical_conversion(tmp_path: Path) -> None:
    path = tmp_path / "clip.wav"
    decoded = _write_48khz_stereo(path)

    backend = _encode_file(path, tmp_path, start=0.25, duration=0.5)

    [(samples, rate)] = backend.inputs
    assert rate == 16_000
    assert samples.size == 8_000
    np.testing.assert_array_equal(
        samples, audio_utils.to_canonical_audio(decoded[12_000:36_000], 48_000).samples
    )


def test_encode_medium_sequence_keys_its_cache_by_the_canonical_audio_form(
    tmp_path: Path,
) -> None:
    path = tmp_path / "clip.wav"
    _write_48khz_stereo(path)

    _encode_file(path, tmp_path)
    native = EmbeddingCache(tmp_path / "cache").get_or_compute(
        audio_path=str(path),
        backend_id=emotion_model.MEDIUM_BACKEND_ID,
        model_id="unit/xlsr@" + "a" * 40,
        frame_size_seconds=1.25,
        frame_stride_seconds=0.5,
        compute=lambda: _RecordingBackend().encode_sequence(np.zeros(4, np.float32), 16_000),
    )
    canonical = EmbeddingCache(tmp_path / "cache").get_or_compute(
        audio_path=str(path),
        backend_id=emotion_model.MEDIUM_BACKEND_ID,
        model_id="unit/xlsr@" + "a" * 40,
        frame_size_seconds=1.25,
        frame_stride_seconds=0.5,
        audio_form=mfd.MEDIUM_AUDIO_FORM,
        compute=lambda: _RecordingBackend().encode_sequence(np.zeros(4, np.float32), 16_000),
    )

    assert mfd.MEDIUM_AUDIO_FORM == "canonical-16k-mono"
    assert native.cache_hit is False
    assert canonical.cache_hit is True
