"""Preprocessing ``ser-preproc-v1`` and the audio hash ``pcm16k-s16le-v1`` (protocol 2.1, 2.3)."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pytest
import soundfile
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench.bundle import audio_bytes, load_bundle
from ser._internal.bench.contracts import Decoder, Preprocessing, Resampler, Segment
from ser._internal.bench.errors import EnvironmentMismatchError
from ser._internal.bench.preprocess import (
    DecodedAudio,
    check_environment,
    decode_mono,
    installed_codecs,
    pcm16k_sha256,
    resample_16k,
)


def _preprocessing() -> Preprocessing:
    return synth.installed_preprocessing()  # type: ignore[return-value]


def _decoder() -> Decoder:
    return _preprocessing()["decoder"]


def _resampler() -> Resampler:
    return _preprocessing()["resampler"]


def _wav(tmp_path: Path, data: bytes, name: str = "clip.wav") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_the_installed_codecs_are_reported_with_their_native_libraries() -> None:
    pinned = _preprocessing()
    expected = tuple(
        {k: v for k, v in pinned[side].items() if k != "options"}
        for side in ("decoder", "resampler")
    )
    assert installed_codecs() == expected


def test_the_installed_environment_passes() -> None:
    check_environment(_preprocessing())


def _set(path: tuple[str, ...], value: Any) -> Preprocessing:
    preprocessing: Any = copy.deepcopy(_preprocessing())
    target = preprocessing
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return preprocessing  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("decoder", "name"), "audioread"),
        (("decoder", "version"), "0.0.1"),
        (("decoder", "components", "libsndfile"), "0.0.1"),
        (("decoder", "components"), {}),
        (("decoder", "options", "dtype"), "float32"),
        (("decoder", "options", "always_2d"), 1),
        (("decoder", "options", "fill_value"), None),
        (("resampler", "name"), "resampy"),
        (("resampler", "version"), "0.0.1"),
        (("resampler", "components", "soxr"), "0.0.1"),
        (("resampler", "components", "samplerate"), "0.0.1"),
        (("resampler", "options", "res_type"), "soxr_vhq"),
        (("resampler", "options", "fix"), 1),
        (("resampler", "options", "scale"), True),
    ],
    ids=lambda v: "/".join(v) if isinstance(v, tuple) else repr(v),
)
def test_any_difference_from_the_pinned_codecs_is_refused(
    path: tuple[str, ...], value: Any
) -> None:
    with pytest.raises(EnvironmentMismatchError) as caught:
        check_environment(_set(path, value))
    assert caught.value.code == "environment_mismatch"


def test_integer_pcm_is_divided_by_two_to_the_bits_minus_one(tmp_path: Path) -> None:
    path = tmp_path / "ints.wav"
    values = np.array([-32768, -1, 0, 1, 12345, 32767], dtype="<i2")
    soundfile.write(path, values, 22_050, subtype="PCM_16")
    decoded = decode_mono(path, None, _decoder())
    assert decoded.sample_rate_hz == 22_050
    assert decoded.samples.dtype == np.float64
    assert decoded.samples.tolist() == [v / 32768 for v in values.tolist()]


def test_channels_are_averaged_in_float64_and_match_the_reference(tmp_path: Path) -> None:
    left, right = synth.tone(440.0, rate=48_000), synth.tone(660.0, rate=48_000, amplitude=0.5)
    data = synth.wav_bytes([left, right], rate=48_000)
    decoded = decode_mono(_wav(tmp_path, data), None, _decoder())
    reference, rate = synth.decode_mono(data)
    assert (decoded.sample_rate_hz, rate) == (48_000, 48_000)
    assert decoded.samples.dtype == np.float64
    assert np.array_equal(decoded.samples, reference)
    raw, _ = soundfile.read(_wav(tmp_path, data), always_2d=True, dtype="float64")
    assert np.array_equal(decoded.samples, (raw[:, 0] + raw[:, 1]) / 2)


def test_a_segment_keeps_start_up_to_but_excluding_end(tmp_path: Path) -> None:
    data = synth.wav_bytes([synth.noise(5, seconds=1.0)])
    path = _wav(tmp_path, data)
    whole = decode_mono(path, None, _decoder()).samples
    cut = decode_mono(path, {"start": 8000, "end": 12000}, _decoder())
    assert np.array_equal(cut.samples, whole[8000:12000])
    assert np.array_equal(cut.samples, synth.decode_mono(data, (8000, 12000))[0])
    last = decode_mono(path, {"start": 15999, "end": 16000}, _decoder())
    assert last.samples.tolist() == [whole[-1]]


@pytest.mark.parametrize(
    ("start", "end"), [(-1, 10), (10, 10), (11, 10), (0, 16001), (16000, 16001)]
)
def test_bounds_outside_the_decoded_frames_are_refused(
    tmp_path: Path, start: int, end: int
) -> None:
    path = _wav(tmp_path, synth.wav_bytes([synth.noise(5, seconds=1.0)]))
    with pytest.raises(ValueError):
        decode_mono(path, {"start": start, "end": end}, _decoder())


def test_an_undecodable_or_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        decode_mono(_wav(tmp_path, b"RIFF....WAVEnot audio"), None, _decoder())
    with pytest.raises(ValueError):
        decode_mono(tmp_path / "absent.wav", None, _decoder())


def test_a_file_without_frames_is_refused(tmp_path: Path) -> None:
    path = _wav(tmp_path, synth.wav_bytes([np.zeros(0)]))
    with pytest.raises(ValueError):
        decode_mono(path, None, _decoder())


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_sample_is_refused(tmp_path: Path, bad: float) -> None:
    path = tmp_path / "float.wav"
    samples = synth.tone(440.0)
    samples[100] = bad
    soundfile.write(path, samples, synth.RATE, subtype="DOUBLE")
    with pytest.raises(ValueError):
        decode_mono(path, None, _decoder())
    assert decode_mono(path, {"start": 101, "end": 200}, _decoder()).samples.size == 99


def test_16k_audio_is_returned_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    samples = synth.noise(7)
    monkeypatch.setattr(librosa, "resample", _no_call)
    assert resample_16k(DecodedAudio(samples, 16_000), _resampler()) is samples


def _no_call(*args: object, **kwargs: object) -> None:
    raise AssertionError("a 16 kHz input must not be resampled")


def test_the_resampler_gets_float64_and_every_pinned_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[np.dtype[Any], dict[str, object]]] = []
    real: Any = librosa.resample

    def spy(y: np.ndarray, **kwargs: object) -> Any:
        seen.append((y.dtype, kwargs))
        return real(y, **kwargs)

    monkeypatch.setattr(librosa, "resample", spy)
    out = resample_16k(DecodedAudio(synth.noise(7, seconds=0.25), 44_100), _resampler())
    assert seen == [
        (
            np.dtype(np.float64),
            {
                "orig_sr": 44_100,
                "target_sr": 16_000,
                "axis": -1,
                "res_type": "soxr_hq",
                "fix": True,
                "scale": False,
            },
        )
    ]
    assert out.dtype == np.float64


@pytest.mark.parametrize("rate", [8_000, 22_050, 44_100, 48_000])
def test_resampled_audio_stays_float64_and_matches_the_reference(tmp_path: Path, rate: int) -> None:
    data = synth.wav_bytes([synth.tone(440.0, rate=rate), synth.tone(220.0, rate=rate)], rate=rate)
    decoded = decode_mono(_wav(tmp_path, data), None, _decoder())
    resampled = resample_16k(decoded, _resampler())
    assert resampled.dtype == np.float64
    assert len(resampled) == int(np.ceil(len(decoded.samples) * 16_000 / rate))
    assert np.array_equal(resampled, synth.pcm16k(data))


@pytest.mark.parametrize(
    ("channels", "rate", "segment"),
    [
        (1, 16_000, None),
        (2, 48_000, None),
        (1, 16_000, (8000, 16000)),
        (2, 44_100, (1000, 12000)),
        (1, 22_050, None),
    ],
)
def test_the_hash_matches_the_independent_reference(
    tmp_path: Path, channels: int, rate: int, segment: tuple[int, int] | None
) -> None:
    signals = [synth.noise(11 + c, seconds=1.0) * 9 for c in range(channels)]
    data = synth.wav_bytes(signals, rate=rate)
    bounds: Segment | None = None if segment is None else {"start": segment[0], "end": segment[1]}
    decoded = decode_mono(_wav(tmp_path, data), bounds, _decoder())
    assert pcm16k_sha256(resample_16k(decoded, _resampler())) == synth.pcm16k_sha256(data, segment)


def test_the_hash_clips_scales_rounds_half_to_even_and_packs_little_endian() -> None:
    samples = np.array(
        [-2.0, 2.0, 1.0, -1.0, 0.0, 0.5 / 32767, 1.5 / 32767, 2.5 / 32767, -2.5 / 32767],
        dtype=np.float64,
    )
    packed = struct.pack("<9h", -32767, 32767, 32767, -32767, 0, 0, 2, 2, -2)
    assert pcm16k_sha256(samples) == hashlib.sha256(packed).hexdigest()


@pytest.mark.parametrize("token", [int, float], ids=["integer", "integral-float"])
def test_segment_bounds_the_loader_accepts_decode_to_the_ledger_hash(
    tmp_path: Path, token: type
) -> None:
    def bounds_as(files: dict[str, bytes]) -> None:
        rows = [json.loads(line) for line in files["manifest-rows.jsonl"].splitlines()]
        for row in rows:
            if row["segment"]:
                row["segment"] = {k: token(v) for k, v in row["segment"].items()}
        files["manifest-rows.jsonl"] = b"".join(synth.dumps_line(r) for r in rows)
        synth.rehash(files)

    spec = synth.clean_spec()
    spec.tamper.append(bounds_as)
    loaded = load_bundle(synth.write_bundle(spec, tmp_path / "bundle").root)
    row = next(r for r in loaded.rows if r["sample_id"] == synth.SEGMENT_SAMPLE_ID)
    segment = row["segment"]
    assert segment is not None
    assert all(type(v) is token for v in segment.values())
    ledger = next(e for e in loaded.split_ledger if e["sample_id"] == row["sample_id"])
    clip = _wav(tmp_path, audio_bytes(loaded, row))
    decoded = decode_mono(clip, segment, _decoder())
    assert pcm16k_sha256(resample_16k(decoded, _resampler())) == ledger["audio_sha256"]


def test_a_bound_with_a_fraction_is_refused(tmp_path: Path) -> None:
    path = _wav(tmp_path, synth.wav_bytes([synth.noise(5, seconds=1.0)]))
    segment: Any = {"start": 8000.5, "end": 12000}
    with pytest.raises(ValueError):
        decode_mono(path, segment, _decoder())


def test_the_channel_mean_of_finite_samples_does_not_overflow(tmp_path: Path) -> None:
    path = tmp_path / "large.wav"
    big = np.finfo(np.float64).max
    frames = np.array(
        [[1e308, 1e308, -1e308, -1e308], [big, big, big, big], [0.25, 0.5, -0.25, 0.1]]
    )
    soundfile.write(path, frames, synth.RATE, subtype="DOUBLE")
    mono = decode_mono(path, None, _decoder()).samples
    assert mono.tolist() == [0.0, big, frames[2].mean()]


@pytest.mark.parametrize("bound", [True, False, "8000"], ids=repr)
def test_a_boolean_or_non_numeric_bound_is_refused(tmp_path: Path, bound: object) -> None:
    path = _wav(tmp_path, synth.wav_bytes([synth.noise(5, seconds=1.0)]))
    segment: Any = {"start": bound, "end": 12000}
    with pytest.raises(ValueError):
        decode_mono(path, segment, _decoder())


def _exact_mean(frame: np.ndarray) -> float:
    return float(sum(Fraction(float(v)) for v in frame) / len(frame))


def test_an_overflowing_frame_takes_its_exact_mean(tmp_path: Path) -> None:
    big = np.finfo(np.float64).max
    frames = np.array([[big, big, 1.0, -big, -big], [big, big, 0.0, -big, -big]])
    path = tmp_path / "cancel.wav"
    soundfile.write(path, frames, synth.RATE, subtype="DOUBLE")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mono = decode_mono(path, None, _decoder()).samples
    assert mono.tolist() == [0.2, 0.0]
    opposed = tmp_path / "opposed.wav"
    soundfile.write(opposed, np.array([[big] * 4 + [-big] * 4]), synth.RATE, subtype="DOUBLE")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert decode_mono(opposed, None, _decoder()).samples.tolist() == [0.0]


def test_overflowing_frames_match_exact_rational_arithmetic(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(2026))
    big = np.finfo(np.float64).max
    rows: list[np.ndarray] = []
    for channels in range(2, 9):
        count = 20_000 // 7 + (1 if channels == 2 else 0)
        magnitude = big * rng.uniform(0.5, 1.0, (count, channels))
        signs = rng.choice([-1.0, 1.0], (count, channels))
        small = rng.uniform(-1.0, 1.0, (count, channels)) * 10.0 ** rng.integers(
            -300, 300, (count, channels)
        )
        values = np.where(rng.random((count, channels)) < 0.7, magnitude * signs, small)
        rows.extend(values)
    assert len(rows) >= 20_000
    checked = 0
    for channels in range(2, 9):
        group = np.array([r for r in rows if len(r) == channels])
        with np.errstate(over="ignore", invalid="ignore"):
            overflowing = group[~np.isfinite(group.mean(axis=1))]
        path = tmp_path / f"fuzz-{channels}.wav"
        soundfile.write(path, overflowing, synth.RATE, subtype="DOUBLE")
        mono = decode_mono(path, None, _decoder()).samples
        assert mono.tolist() == [_exact_mean(frame) for frame in overflowing]
        checked += len(overflowing)
    assert checked > 5_000
