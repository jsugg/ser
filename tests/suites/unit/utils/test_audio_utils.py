"""Behavior tests for audio normalization and decoding guards."""

import hashlib
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

import ser._internal.utils.audio_utils as au
from ser.config import AudioReadConfig

pytestmark = pytest.mark.filterwarnings("ignore:path is deprecated.*:DeprecationWarning")


def _previous_canonical_mono(
    samples: NDArray[np.generic], rate: int, feature_version: int
) -> NDArray[np.generic]:
    if samples.dtype == np.int16:
        scaled = samples.astype(np.float64) / 32768.0
    else:
        scaled = np.clip(samples, -1.0, 1.0)
    portable = feature_version == 3
    dtype = np.float64 if portable else np.float32
    mono = np.asarray(scaled, dtype=dtype)
    if rate != 16_000:
        length = (len(samples) * 16_000 + rate - 1) // rate
        resampled = au.librosa.resample(
            mono,
            orig_sr=rate,
            target_sr=16_000,
            res_type="soxr_vhq" if portable else "soxr_hq",
            fix=False,
        )
        mono = np.asarray(au.librosa.util.fix_length(resampled, size=length), dtype=dtype)
        np.clip(mono, -1.0, 1.0, out=mono)
    return mono


def _resampling_signal(name: str, length: int, rate: int) -> NDArray[np.float64]:
    t = np.arange(length, dtype=np.float64) / rate
    match name:
        case "tone":
            samples = 0.8 * np.sin(2 * np.pi * 440 * t)
        case "noise":
            samples = np.random.default_rng(141).uniform(-0.8, 0.8, length)
        case "chirp":
            samples = 0.7 * np.sin(2 * np.pi * (40 * t + 1200 * t**2 / (length / rate)))
        case "silence":
            samples = np.zeros(length, dtype=np.float64)
        case "clipped":
            samples = 1.6 * np.cos(2 * np.pi * 513 * t)
        case "dc_offset":
            samples = 0.36 + 0.2 * np.sin(2 * np.pi * 233 * t)
        case _:
            raise AssertionError(name)
    return np.asarray(samples, dtype=np.float64)


@pytest.mark.parametrize("feature_version", [1, 2, 3])
@pytest.mark.parametrize("signal", ["tone", "noise", "chirp", "silence", "clipped", "dc_offset"])
@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
@pytest.mark.parametrize("rate", [8_000, 11_025, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000])
@pytest.mark.parametrize(
    "length", [1, 100, 0.5, 3.0, 30.3], ids=["1", "100", "0.5s", "3s", "30.3s"]
)
def test_canonical_audio_matches_previous_resampler_bytes(
    signal: str,
    dtype: type[np.int16] | type[np.float32] | type[np.float64],
    rate: int,
    length: int | float,
    feature_version: int,
) -> None:
    frames = length if isinstance(length, int) else round(length * rate)
    waveform = _resampling_signal(signal, frames, rate)
    if dtype is np.int16:
        waveform = np.clip(np.rint(waveform * 32768), -32768, 32767)
    samples = waveform.astype(dtype)

    expected = _previous_canonical_mono(samples, rate, feature_version)
    actual = au.to_canonical_audio(samples, rate, feature_version=feature_version).samples

    assert actual.dtype == expected.dtype
    assert len(actual) == len(expected)
    assert actual.tobytes() == expected.tobytes()


def test_canonical_audio_resamples_without_librosa(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Canonical audio must not call the librosa resampling wrapper")

    monkeypatch.setattr(au.librosa, "resample", fail)
    monkeypatch.setattr(au.librosa.util, "fix_length", fail)
    canonical = au.to_canonical_audio(np.zeros(100, dtype=np.float32), 44_100)
    assert canonical.samples.size == 37


@pytest.mark.parametrize("rate", [8_000, 16_000, 44_100, 48_000])
def test_canonical_audio_preserves_band_limited_signal(rate: int) -> None:
    def signal(sample_rate: int) -> NDArray[np.float64]:
        time = np.arange(sample_rate) / sample_rate
        envelope = np.sin(np.pi * time) ** 2
        return np.asarray(
            envelope
            * (0.4 * np.sin(2 * np.pi * 440 * time) + 0.25 * np.sin(2 * np.pi * 3_200 * time)),
            dtype=np.float64,
        )

    canonical = au.to_canonical_audio(signal(rate), rate)

    assert canonical.sample_rate == 16_000
    assert canonical.original_sample_rate == rate
    assert canonical.duration_seconds == 1.0
    assert canonical.samples.shape == (16_000,)
    assert canonical.samples.dtype == np.float32
    np.testing.assert_allclose(canonical.samples, signal(16_000), atol=2e-5, rtol=0)


def test_canonical_audio_preserves_16khz_mono_float32_samples() -> None:
    samples = np.asarray([-0.5, -0.0, 0.25, 0.75], dtype=np.float32)

    canonical = au.to_canonical_audio(samples, 16_000)

    assert canonical.samples.dtype == np.float32
    assert canonical.samples.tobytes() == samples.tobytes()
    assert not np.shares_memory(canonical.samples, samples)
    assert canonical.duration_seconds == 4 / 16_000


def test_canonical_audio_averages_channels_without_changing_input() -> None:
    stereo = np.asarray([[0.5, 0.0], [1.0, -0.5], [2.0, 0.0]], dtype=np.float64)
    original = stereo.copy()

    canonical = au.to_canonical_audio(stereo, 16_000)

    np.testing.assert_array_equal(canonical.samples, [0.25, 0.25, 0.5])
    np.testing.assert_array_equal(stereo, original)
    assert canonical.duration_seconds == 3 / 16_000


def test_canonical_audio_accepts_explicit_channels_first_layout() -> None:
    stereo = np.asarray([[0.5, 1.0, 0.0], [0.0, -0.5, 0.75]], dtype=np.float32)

    canonical = au.to_canonical_audio(stereo, 16_000, channel_axis=0)

    np.testing.assert_array_equal(canonical.samples, [0.25, 0.25, 0.375])
    assert canonical.duration_seconds == 3 / 16_000


def test_canonical_audio_rejects_invalid_channel_axis() -> None:
    with pytest.raises(ValueError, match="channel_axis"):
        au.to_canonical_audio(np.ones((3, 2)), 16_000, channel_axis=2)


def test_canonical_audio_rejects_lists_with_value_error() -> None:
    samples = cast(NDArray[np.generic], [0.1, 0.2])

    with pytest.raises(ValueError, match="NumPy array"):
        au.to_canonical_audio(samples, 16_000)


def test_canonical_audio_has_identical_bytes_in_fresh_interpreter() -> None:
    frames = np.arange(48_000, dtype=np.int32)
    samples = np.stack((frames % 31 - 15, frames % 13 - 6), axis=1).astype(np.int16)
    canonical = au.to_canonical_audio(samples, 48_000)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            dedent("""\
                import hashlib
                import sys

                import numpy as np

                from ser._internal.utils.audio_utils import to_canonical_audio

                samples = np.frombuffer(sys.stdin.buffer.read(), dtype=np.int16).reshape(-1, 2)
                canonical = to_canonical_audio(samples, 48_000)
                print(hashlib.sha256(canonical.samples.tobytes()).hexdigest())
                """),
        ],
        input=samples.tobytes(),
        capture_output=True,
        check=True,
        timeout=30,
    )

    assert (
        child.stdout.decode("ascii").strip()
        == hashlib.sha256(canonical.samples.tobytes()).hexdigest()
    )


@pytest.mark.parametrize("scale", [2**15, 2**31])
def test_canonical_audio_scales_signed_pcm_to_full_scale(scale: int) -> None:
    dtype = np.int16 if scale == 2**15 else np.int32
    samples = np.asarray([-scale, -scale // 2, 0, scale // 2, scale - 1], dtype=dtype)

    canonical = au.to_canonical_audio(samples, 16_000)

    expected = np.asarray([-1, -0.5, 0, 0.5, (scale - 1) / scale], dtype=np.float32)
    np.testing.assert_array_equal(canonical.samples, expected)


def test_canonical_audio_centers_unsigned_pcm() -> None:
    samples = np.asarray([0, 64, 128, 192, 255], dtype=np.uint8)

    canonical = au.to_canonical_audio(samples, 16_000)

    np.testing.assert_array_equal(canonical.samples, [-1.0, -0.5, 0.0, 0.5, 127 / 128])


@pytest.mark.parametrize(
    ("samples", "rate", "match"),
    [
        (np.empty(0), 16_000, "at least one sample"),
        (np.empty((3, 0)), 16_000, "at least one sample"),
        (np.asarray([np.nan]), 16_000, "finite"),
        (np.asarray([[0.0, np.inf]]), 16_000, "finite"),
        (np.asarray([-np.inf]), 16_000, "finite"),
        (np.ones(1), 0, "sample_rate"),
        (np.ones(1), -1, "sample_rate"),
        (np.ones(1), 16_000.5, "sample_rate"),
        (np.ones((1, 1, 1)), 16_000, "shape"),
        (np.asarray(0.5), 16_000, "shape"),
        (np.asarray([1j]), 16_000, "dtype"),
    ],
)
def test_canonical_audio_rejects_invalid_input(
    samples: NDArray[np.generic], rate: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        au.to_canonical_audio(samples, rate)


@given(
    values=st.lists(st.floats(-2, 2, width=32), min_size=1, max_size=100),
    rate=st.integers(1_000, 192_000),
)
def test_canonical_audio_has_deterministic_length_and_range(values: list[float], rate: int) -> None:
    samples = np.asarray(values, dtype=np.float32)

    canonical = au.to_canonical_audio(samples, rate)

    assert canonical.samples.shape == ((len(values) * 16_000 + rate - 1) // rate,)
    assert canonical.duration_seconds == len(values) / rate
    assert np.all(np.abs(canonical.samples) <= 1.0)
    assert canonical.samples.tobytes() == au.to_canonical_audio(samples, rate).samples.tobytes()


def test_prepare_audio_buffer_converts_stereo_to_mono() -> None:
    """Stereo buffers should be down-mixed before normalization."""
    stereo = np.asarray([[0.2, 0.0], [0.4, 0.0]], dtype=np.float32)

    prepared = au._prepare_audio_buffer(stereo)

    assert prepared.ndim == 1
    assert prepared.tolist() == pytest.approx([0.5, 1.0])


def test_prepare_audio_buffer_rejects_empty_audio() -> None:
    """Empty decoded buffers should fail fast with a clear error."""
    with pytest.raises(OSError, match="contains no samples"):
        au._prepare_audio_buffer(np.asarray([], dtype=np.float32))


def test_read_audio_file_uses_soundfile_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When librosa fails, soundfile should be used on the same retry cycle."""
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"fake-audio")

    monkeypatch.setattr(
        au.librosa,
        "load",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("decode failure")),
    )

    class DummySoundFile:
        """Minimal context manager for soundfile fallback tests."""

        samplerate = 16000

        def __init__(self, _path: str) -> None:
            pass

        def __enter__(self) -> "DummySoundFile":
            return self

        def __exit__(
            self,
            _exc_type: type[BaseException] | None,
            _exc: BaseException | None,
            _tb: object,
        ) -> None:
            return None

        def read(self, dtype: str = "float32") -> np.ndarray:
            assert dtype == "float32"
            return np.asarray([[0.2, 0.0], [0.4, 0.0]], dtype=np.float32)

    monkeypatch.setattr(au.sf, "SoundFile", DummySoundFile)

    audio, sample_rate = au.read_audio_file(
        str(audio_path),
        audio_read_config=AudioReadConfig(max_retries=2, retry_delay_seconds=0.0),
    )

    assert sample_rate == 16000
    assert audio.tolist() == pytest.approx([0.5, 1.0])


def test_read_audio_file_rejects_invalid_segment_bounds(tmp_path: Path) -> None:
    """Segment arguments should be validated before decode attempts."""
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"fake-audio")

    with pytest.raises(ValueError, match="start_seconds"):
        au.read_audio_file(str(audio_path), start_seconds=-0.1)
    with pytest.raises(ValueError, match="duration_seconds"):
        au.read_audio_file(str(audio_path), duration_seconds=0.0)


def test_read_audio_file_segment_uses_librosa_offset_duration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Segment reads should pass offset/duration to librosa."""
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"fake-audio")
    captured: dict[str, object] = {}

    def _fake_librosa_load(
        path: str, *, sr: None, offset: float, duration: float
    ) -> tuple[np.ndarray, int]:
        captured["path"] = path
        captured["sr"] = sr
        captured["offset"] = offset
        captured["duration"] = duration
        return np.asarray([0.2, 0.4], dtype=np.float32), 22050

    monkeypatch.setattr(au.librosa, "load", _fake_librosa_load)
    audio, sample_rate = au.read_audio_file(
        str(audio_path),
        start_seconds=1.5,
        duration_seconds=0.75,
        audio_read_config=AudioReadConfig(max_retries=1, retry_delay_seconds=0.0),
    )

    assert sample_rate == 22050
    assert audio.tolist() == pytest.approx([0.5, 1.0])
    assert captured["path"] == str(audio_path)
    assert captured["sr"] is None
    assert captured["offset"] == pytest.approx(1.5)
    assert captured["duration"] == pytest.approx(0.75)


def test_read_audio_file_rejects_lfs_pointer_without_decoder_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LFS pointers should produce an actionable permanent integrity failure immediately."""
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:0123456789abcdef\nsize 1234\n"
    )

    def _unexpected(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("decoder or retry invoked")

    monkeypatch.setattr(au.librosa, "load", _unexpected)
    monkeypatch.setattr(au.sf, "SoundFile", _unexpected)
    monkeypatch.setattr(au.time, "sleep", _unexpected)

    with pytest.raises(au.AudioIntegrityError, match="git lfs pull"):
        au.read_audio_file(
            str(audio_path),
            audio_read_config=AudioReadConfig(max_retries=3, retry_delay_seconds=1.0),
        )


def test_read_audio_file_chains_the_terminal_decoder_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Generic read errors should retain the decoder cause for diagnostics."""
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"not-audio")
    terminal_error = RuntimeError("soundfile decoder failed")
    monkeypatch.setattr(
        au.librosa,
        "load",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("librosa failed")),
    )
    monkeypatch.setattr(
        au.sf,
        "SoundFile",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(terminal_error),
    )

    with pytest.raises(OSError, match="Error reading") as exc_info:
        au.read_audio_file(
            str(audio_path),
            audio_read_config=AudioReadConfig(max_retries=1, retry_delay_seconds=0.0),
        )

    assert exc_info.value.__cause__ is terminal_error


@pytest.mark.parametrize("rate", [8_000, 16_000, 22_050, 44_100, 48_000])
def test_v3_canonical_audio_uses_float64_and_vhq(
    rate: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    offset = 2.0**-30
    samples = np.asarray([[2, -0.5 + offset], [-2, 0.5], [0.5, 0.5]])
    mixed = np.asarray([0.25 + offset / 2, -0.25, 0.5])
    calls = []

    def resample(
        mono: NDArray[np.float64], in_rate: int, out_rate: int, *, quality: str
    ) -> NDArray[np.float64]:
        calls.append(in_rate)
        assert mono.dtype == np.float64
        np.testing.assert_array_equal(mono, mixed)
        assert (in_rate, out_rate, quality) == (rate, 16_000, "VHQ")
        return np.asarray([1.1, -1.1, 0.75, 0.25, 0.5])

    monkeypatch.setattr(au.soxr, "resample", resample)
    audio = au.to_canonical_audio(samples, rate, feature_version=3)

    assert audio.samples.dtype == np.float64
    assert audio.sample_rate == 16_000
    assert audio.original_sample_rate == rate
    assert audio.duration_seconds == 3 / rate
    assert not np.shares_memory(audio.samples, samples)
    np.testing.assert_array_equal(samples, [[2, -0.5 + offset], [-2, 0.5], [0.5, 0.5]])
    length = (3 * 16_000 + rate - 1) // rate
    assert audio.samples.shape == (length,)
    if rate == 16_000:
        assert calls == []
        np.testing.assert_array_equal(audio.samples, mixed)
    else:
        assert calls == [rate]
        np.testing.assert_array_equal(audio.samples, [1, -1, 0.75, 0.25, 0.5, 0][:length])

    with pytest.raises(ValueError, match="finite"):
        au.to_canonical_audio(np.asarray([[np.inf, 0.0]]), rate, feature_version=3)


@pytest.mark.parametrize("rate", [8_000, 16_000, 22_050, 44_100, 48_000])
def test_v1_v2_and_default_canonical_bytes_match(rate: int) -> None:
    stereo = np.asarray([[2, -0.3], [-2, 0.5], [0.6, 0.5], [0.5, 0.1], [0.2, 0.1]])
    pcm = (stereo * 7500).astype(np.int16)
    for samples in (stereo, stereo[:, 1], pcm, pcm[:, 1]):
        if samples.dtype == np.int16:
            expected = (samples.astype(np.float64) / 32768).astype(np.float32)
        else:
            expected = np.clip(samples, -1, 1).astype(np.float32)
        if expected.ndim == 2:
            expected = expected.mean(axis=1, dtype=np.float32)
        if rate != 16_000:
            length = (len(samples) * 16_000 + rate - 1) // rate
            resampled = au.librosa.resample(
                expected, orig_sr=rate, target_sr=16_000, res_type="soxr_hq", fix=False
            )
            expected = np.asarray(au.librosa.util.fix_length(resampled, size=length), np.float32)
            np.clip(expected, -1, 1, out=expected)
        assert au.to_canonical_audio(samples, rate).samples.tobytes() == expected.tobytes()
        for version in (1, 2):
            audio = au.to_canonical_audio(samples, rate, feature_version=version)
            assert audio.samples.tobytes() == expected.tobytes()


def test_v3_file_decode_preserves_double_samples(tmp_path: Path) -> None:
    import soundfile as sf

    from ser._internal.analysis.audio_input import DecodedAudio, canonicalize, decode_file

    samples = np.asarray([0.5, 0.5 + 2.0**-30, -0.5])
    path = tmp_path / "double.wav"
    sf.write(path, samples, 16_000, subtype="DOUBLE")

    legacy = decode_file(path, max_duration_s=1)
    decoded = decode_file(path, max_duration_s=1, feature_version=3)
    assert isinstance(legacy, DecodedAudio)
    assert isinstance(decoded, DecodedAudio)
    assert legacy.samples.dtype == np.float32
    assert decoded.samples.dtype == np.float64
    assert legacy.samples[0] == legacy.samples[1]
    np.testing.assert_array_equal(decoded.samples, samples)
    np.testing.assert_array_equal(canonicalize(decoded, feature_version=3).samples, samples)
