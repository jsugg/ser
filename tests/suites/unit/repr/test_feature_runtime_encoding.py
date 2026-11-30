"""Contract tests for feature runtime selector and cache-encoding helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import soundfile as sf

import ser._internal.models.feature_runtime_encoding as helpers
from ser._internal.data.embedding_cache import EmbeddingCacheEntry
from ser._internal.repr import EncodedSequence, PoolingWindow
from ser._internal.utils.audio_utils import AudioDecodeError, AudioIntegrityError


class _RuntimePolicyStub:
    def __init__(self, *, device: str, dtype: str, reason: str) -> None:
        self.device = device
        self.dtype = dtype
        self.reason = reason


def _encoded_sequence(backend_id: str) -> EncodedSequence:
    return EncodedSequence(
        embeddings=np.asarray([[0.1, 0.2], [0.2, 0.3]], dtype=np.float32),
        frame_start_seconds=np.asarray([0.0, 0.5], dtype=np.float64),
        frame_end_seconds=np.asarray([0.5, 1.0], dtype=np.float64),
        backend_id=backend_id,
    )


def test_resolve_profile_runtime_selectors_uses_injected_policy() -> None:
    """Runtime selector helper should honor injected policy resolver output."""
    settings = cast(
        Any,
        SimpleNamespace(
            torch_runtime=SimpleNamespace(device="auto", dtype="auto"),
            feature_runtime_policy=SimpleNamespace(
                for_backend=lambda _backend_id: SimpleNamespace(
                    device="cuda",
                    dtype="float16",
                )
            ),
        ),
    )

    def _resolve_policy(**_kwargs: object) -> _RuntimePolicyStub:
        return _RuntimePolicyStub(
            device="cuda",
            dtype="float16",
            reason="unit_test",
        )

    device, dtype = helpers.resolve_profile_runtime_selectors(
        backend_id="hf_whisper",
        settings=settings,
        logger=logging.getLogger("tests.feature_runtime_encoding"),
        resolve_policy=_resolve_policy,
    )

    assert device == "cuda"
    assert dtype == "float16"


def test_resolve_accurate_runtime_config_rejects_unknown_backend() -> None:
    """Unknown accurate backend ids should fail fast."""
    settings = cast(
        Any,
        SimpleNamespace(
            accurate_runtime=SimpleNamespace(
                pool_window_size_seconds=2.0,
                pool_window_stride_seconds=0.5,
            ),
            accurate_research_runtime=SimpleNamespace(
                pool_window_size_seconds=2.5,
                pool_window_stride_seconds=0.75,
            ),
        ),
    )

    with pytest.raises(ValueError, match="Unknown accurate backend id"):
        _ = helpers.resolve_accurate_runtime_config(
            settings=settings,
            backend_id="unknown-backend",
            accurate_backend_id="hf_whisper",
            accurate_research_backend_id="emotion2vec",
        )


def test_encode_sequence_with_cache_uses_compute_callback() -> None:
    """Cache encoder should compute sequence and return cache entry payload."""
    captured: dict[str, object] = {}

    class _BackendStub:
        backend_id = "hf_xlsr"
        feature_dim = 2

        def encode_sequence(
            self,
            audio: np.ndarray[Any, np.dtype[np.float32]],
            sample_rate: int,
        ) -> EncodedSequence:
            captured["audio_dtype"] = audio.dtype
            captured["sample_rate"] = sample_rate
            return _encoded_sequence("hf_xlsr")

        def pool(
            self,
            encoded: EncodedSequence,
            windows: list[PoolingWindow],
        ) -> np.ndarray[Any, np.dtype[np.float64]]:
            del encoded, windows
            return np.asarray([[0.1, 0.2]], dtype=np.float64)

    class _CacheStub:
        def get_or_compute(self, **kwargs: object) -> EmbeddingCacheEntry:
            captured["cache_kwargs"] = kwargs
            compute = cast(Any, kwargs.get("compute"))
            assert callable(compute)
            encoded = cast(EncodedSequence, compute())
            return EmbeddingCacheEntry(
                encoded=encoded,
                cache_key="cache-key",
                cache_path=Path("cache-file.npz"),
                cache_hit=False,
            )

    def _read_audio(
        file_path: str,
        *,
        start_seconds: float | None = None,
        duration_seconds: float | None = None,
    ) -> tuple[np.ndarray[Any, np.dtype[np.float32]], int]:
        captured["audio_path"] = file_path
        captured["start_seconds"] = start_seconds
        captured["duration_seconds"] = duration_seconds
        return np.asarray([0.1, 0.2], dtype=np.float32), 16_000

    encoded = helpers.encode_sequence_with_cache(
        audio_path="sample.wav",
        start_seconds=0.5,
        duration_seconds=1.0,
        backend=cast(Any, _BackendStub()),
        cache=cast(Any, _CacheStub()),
        backend_id="hf_xlsr",
        model_id="facebook/wav2vec2-xls-r-300m",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        log_prefix="Medium",
        logger=logging.getLogger("tests.feature_runtime_encoding"),
        read_audio=_read_audio,
    )

    assert encoded.backend_id == "hf_xlsr"
    assert captured["audio_path"] == "sample.wav"
    assert captured["start_seconds"] == 0.5
    assert captured["duration_seconds"] == 1.0
    assert captured["sample_rate"] == 16_000
    assert captured["audio_dtype"] == np.float32


def test_read_canonical_audio_keeps_the_failure_classes_of_the_native_reader(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        helpers.read_canonical_audio(str(tmp_path / "missing.wav"))
    pointer = tmp_path / "pointer.wav"
    pointer.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:00\n")
    with pytest.raises(AudioIntegrityError):
        helpers.read_canonical_audio(str(pointer))
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"not audio at all")
    with pytest.raises(AudioDecodeError):
        helpers.read_canonical_audio(str(garbage))


def test_read_canonical_audio_returns_16khz_mono(tmp_path: Path) -> None:
    path = tmp_path / "clip.wav"
    sf.write(path, np.zeros((24_000, 2), dtype=np.float32), 48_000)

    samples, rate = helpers.read_canonical_audio(str(path))

    assert rate == 16_000
    assert samples.dtype == np.float32
    assert samples.shape == (8_000,)


def test_read_canonical_audio_falls_back_with_native_channels_and_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.analysis.audio_input import UnreadableAudio
    from ser._internal.utils import audio_utils

    path = tmp_path / "clip.flac"
    t = np.arange(44_100, dtype=np.float32) / 44_100
    stereo = np.column_stack((0.5 * np.sin(2 * np.pi * 220 * t), 0.1 * np.sin(2 * np.pi * 440 * t)))
    sf.write(path, stereo, 44_100)
    decoded, _ = sf.read(path, dtype="float32")
    monkeypatch.setattr(helpers, "decode_file", lambda *_args, **_kwargs: UnreadableAudio())
    seen: list[tuple[tuple[int, ...], int]] = []
    convert = audio_utils.to_canonical_audio

    def recording_convert(
        samples: np.ndarray, sample_rate: int, *, channel_axis: int = 1
    ) -> audio_utils.CanonicalAudio:
        seen.append((samples.shape, sample_rate))
        return convert(samples, sample_rate, channel_axis=channel_axis)

    monkeypatch.setattr(audio_utils, "to_canonical_audio", recording_convert)

    samples, rate = helpers.read_canonical_audio(
        str(path), start_seconds=0.25, duration_seconds=0.5
    )

    assert rate == 16_000
    assert seen == [((22_050, 2), 44_100)]
    np.testing.assert_allclose(samples, convert(decoded[11_025:33_075], 44_100).samples, atol=1e-6)


def test_read_canonical_audio_does_not_fall_back_for_a_damaged_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.analysis.audio_input import UnreadableAudio

    path = tmp_path / "clip.wav"
    sf.write(path, np.zeros(1_600, dtype=np.float32), 16_000)
    monkeypatch.setattr(helpers, "decode_file", lambda *_args, **_kwargs: UnreadableAudio())

    with pytest.raises(AudioDecodeError):
        helpers.read_canonical_audio(str(path))
