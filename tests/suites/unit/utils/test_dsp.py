"""Unit tests for DSP-level handcrafted feature extraction helpers."""

from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

import ser._internal.utils.dsp as dsp
from ser.config import FeatureFlags

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings(
        r"ignore:path is deprecated\. Use files\(\) instead\..*:DeprecationWarning"
    ),
]


def _patch_common_feature_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Installs deterministic librosa stubs shared by DSP tests."""
    monkeypatch.setattr(
        dsp.librosa,
        "power_to_db",
        lambda array, ref=None: np.asarray(array, dtype=np.float32),
    )
    monkeypatch.setattr(dsp, "_harmonic_component", lambda audio: audio)
    monkeypatch.setattr(
        dsp.librosa.feature,
        "tonnetz",
        lambda **_kwargs: np.ones((6, 2), dtype=np.float32),
    )
    monkeypatch.setattr(
        dsp.librosa.feature,
        "spectral_contrast",
        lambda **_kwargs: np.ones((7, 2), dtype=np.float32),
    )
    monkeypatch.setattr(
        dsp.librosa.feature,
        "melspectrogram",
        lambda **_kwargs: np.ones((128, 2), dtype=np.float32),
    )
    monkeypatch.setattr(
        dsp.librosa.feature,
        "mfcc",
        lambda **_kwargs: np.ones((40, 2), dtype=np.float32),
    )


def test_configure_feature_extraction_warning_filters_ignores_known_short_signal_warning() -> None:
    """Global helper should ignore the known non-actionable short-signal warning."""
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        dsp.configure_feature_extraction_warning_filters()
        warnings.warn_explicit(
            "n_fft=512 is too large for input signal of length=93",
            category=UserWarning,
            filename="spectrum.py",
            lineno=1,
            module="librosa.core.spectrum",
        )

    assert captured == []


def test_extract_feature_from_signal_suppresses_known_librosa_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scoped extraction should suppress the known librosa warning families."""
    _patch_common_feature_dependencies(monkeypatch)

    def _warn_stft(_audio: np.ndarray, *, n_fft: int) -> np.ndarray:
        warnings.warn_explicit(
            "n_fft=512 is too large for input signal of length=93",
            category=UserWarning,
            filename="spectrum.py",
            lineno=1,
            module="librosa.core.spectrum",
        )
        return np.ones((n_fft // 2 + 1, 2), dtype=np.float32)

    def _warn_chroma_stft(**_kwargs: object) -> np.ndarray:
        warnings.warn_explicit(
            "Trying to estimate tuning from empty frequency set.",
            category=UserWarning,
            filename="pitch.py",
            lineno=1,
            module="librosa.core.pitch",
        )
        return np.ones((12, 2), dtype=np.float32)

    monkeypatch.setattr(dsp.librosa, "stft", _warn_stft)
    monkeypatch.setattr(dsp.librosa.feature, "chroma_stft", _warn_chroma_stft)

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        feature_vector = dsp.extract_feature_from_signal(
            np.ones(256, dtype=np.float32),
            sample_rate=16_000,
            feature_flags=FeatureFlags(
                mfcc=False,
                chroma=True,
                mel=False,
                contrast=False,
                tonnetz=False,
            ),
        )

    assert feature_vector.shape == (12,)
    assert captured == []


def test_extract_feature_from_signal_preserves_unexpected_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected warnings should remain visible to callers."""
    _patch_common_feature_dependencies(monkeypatch)
    monkeypatch.setattr(
        dsp.librosa,
        "stft",
        lambda _audio, *, n_fft: np.ones((n_fft // 2 + 1, 2), dtype=np.float32),
    )

    def _unexpected_chroma(**_kwargs: object) -> np.ndarray:
        warnings.warn_explicit(
            "unexpected feature warning",
            category=UserWarning,
            filename="pitch.py",
            lineno=1,
            module="librosa.core.pitch",
        )
        return np.ones((12, 2), dtype=np.float32)

    monkeypatch.setattr(dsp.librosa.feature, "chroma_stft", _unexpected_chroma)

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        feature_vector = dsp.extract_feature_from_signal(
            np.ones(256, dtype=np.float32),
            sample_rate=16_000,
            feature_flags=FeatureFlags(
                mfcc=False,
                chroma=True,
                mel=False,
                contrast=False,
                tonnetz=False,
            ),
        )

    assert feature_vector.shape == (12,)
    assert [str(item.message) for item in captured] == ["unexpected feature warning"]


def _versioned_test_signal(seed: int) -> NDArray[np.float32]:
    time = np.arange(8000, dtype=np.float64) / 16000
    noise = np.random.default_rng(seed).normal(0, 0.01, time.size)
    return np.asarray(0.3 * np.sin(2 * np.pi * (180 + seed * 30) * time) + noise, dtype=np.float32)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v1_feature_vectors(seed: int) -> None:
    from threadpoolctl import threadpool_limits

    major = np.__version__.split(".", 1)[0]
    if (platform.system(), platform.machine()) != ("Linux", "x86_64") or major not in {"1", "2"}:
        pytest.skip(
            "Version 1 retains platform-specific rounding; references are Linux x86_64, NumPy 1 and 2."
        )
    reference = Path(__file__).with_name("handcrafted_vectors.json")
    expected = json.loads(reference.read_text(encoding="utf-8"))
    with threadpool_limits(limits=1, user_api="blas"):
        actual = dsp.extract_feature_from_signal(
            _versioned_test_signal(seed), 16000, feature_version=1
        )
    golden = np.asarray(expected[f"1-numpy{major}"][seed])
    # MFCC, chroma and mel go through single-precision BLAS kernels chosen per CPU.
    np.testing.assert_allclose(actual[:180], golden[:180], atol=1e-5, rtol=1e-6)
    # Contrast (180:187) is rounding residue that differs per CPU; its input is pinned below.
    np.testing.assert_allclose(actual[187:], golden[187:], atol=1e-6, rtol=0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v1_contrast_uses_the_decibel_spectrogram(seed: int) -> None:
    audio = _versioned_test_signal(seed)
    magnitude = np.abs(dsp.librosa.stft(audio, n_fft=2048))
    decibels = dsp.librosa.power_to_db(np.square(magnitude), ref=np.max)
    expected = dsp.librosa.feature.spectral_contrast(S=decibels, sr=16000, n_fft=2048)
    actual = dsp.extract_feature_from_signal(audio, 16000, feature_version=1)
    np.testing.assert_allclose(actual[180:187], expected.mean(axis=1), atol=1e-9, rtol=0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v2_feature_vectors(seed: int) -> None:
    reference = Path(__file__).with_name("handcrafted_vectors.json")
    expected = json.loads(reference.read_text(encoding="utf-8"))
    actual = dsp.extract_feature_from_signal(_versioned_test_signal(seed), 16000, feature_version=2)
    np.testing.assert_allclose(actual, expected["2"][seed], atol=1e-9, rtol=0)


def test_v2_mfcc_and_harmonic_use_float64(monkeypatch: pytest.MonkeyPatch) -> None:
    power_to_db = dsp.librosa.power_to_db
    mfcc = dsp.librosa.feature.mfcc
    harmonic = dsp._harmonic_component

    def checked_power_to_db(mel: NDArray[np.float64]) -> NDArray[np.float64]:
        assert mel.dtype == np.float64
        return np.asarray(power_to_db(mel), dtype=np.float64)

    def checked_mfcc(*, S: NDArray[np.float64], n_mfcc: int) -> NDArray[np.float64]:
        assert S.dtype == np.float64
        return np.asarray(mfcc(S=S, n_mfcc=n_mfcc), dtype=np.float64)

    def checked_harmonic(audio: NDArray[np.float64]) -> NDArray[np.float64]:
        assert audio.dtype == np.float64
        return np.asarray(harmonic(audio), dtype=np.float64)

    monkeypatch.setattr(dsp.librosa, "power_to_db", checked_power_to_db)
    monkeypatch.setattr(dsp.librosa.feature, "mfcc", checked_mfcc)
    monkeypatch.setattr(dsp, "_harmonic_component", checked_harmonic)
    dsp.extract_feature_from_signal(_versioned_test_signal(0), 16000, feature_version=2)


def test_v2_tonnetz_uses_double_precision_resampling() -> None:
    audio = _versioned_test_signal(0)
    harmonic = dsp.librosa.effects.harmonic(audio.astype(np.float64))
    cqt = dsp.librosa.cqt(
        harmonic, sr=16000, n_bins=252, bins_per_octave=36, tuning=None, res_type="soxr_vhq"
    )
    chroma = dsp.librosa.feature.chroma_cqt(C=np.abs(cqt), sr=16000)
    expected = dsp.librosa.feature.tonnetz(chroma=chroma).mean(axis=1)
    actual = dsp.extract_feature_from_signal(audio, 16000, feature_version=2)
    np.testing.assert_array_equal(actual[187:], expected)


def test_v2_contrast_uses_magnitude() -> None:
    audio = _versioned_test_signal(0)
    magnitude = np.abs(dsp.librosa.stft(audio, n_fft=2048))
    expected = dsp.librosa.feature.spectral_contrast(S=magnitude, sr=16000, n_fft=2048)
    actual = dsp.extract_feature_from_signal(audio, 16000, feature_version=2)
    np.testing.assert_allclose(actual[180:187], expected.mean(axis=1), atol=1e-9, rtol=0)


def test_v2_refuses_short_tonnetz_inputs() -> None:
    audio = _versioned_test_signal(0)[:320]
    for _ in range(3):
        with pytest.raises(ValueError, match="too short for version 2"):
            dsp.extract_feature_from_signal(audio, 16000, feature_version=2)


@pytest.mark.parametrize("threads", range(1, 17))
def test_v2_vectors_are_thread_independent(threads: int) -> None:
    from threadpoolctl import threadpool_limits

    audio = _versioned_test_signal(1)
    with threadpool_limits(limits=1, user_api="blas"):
        expected = dsp.extract_feature_from_signal(audio, 16000, feature_version=2)
    with threadpool_limits(limits=threads, user_api="blas"):
        actual = dsp.extract_feature_from_signal(audio, 16000, feature_version=2)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)


def test_v2_tonnetz_length_boundary() -> None:
    audio = _versioned_test_signal(1)
    for _ in range(20):
        with pytest.raises(ValueError, match=r"too short for version 2\. Need 1536 samples"):
            dsp.extract_feature_from_signal(audio[:1535], 16000, feature_version=2)
    expected = dsp.extract_feature_from_signal(audio[:1536], 16000, feature_version=2)
    assert np.isfinite(expected).all()
    for _ in range(19):
        actual = dsp.extract_feature_from_signal(audio[:1536], 16000, feature_version=2)
        np.testing.assert_array_equal(actual, expected)


def test_v2_minimum_applies_when_tonnetz_is_disabled() -> None:
    with pytest.raises(ValueError, match="too short"):
        dsp.extract_feature_from_signal(
            _versioned_test_signal(1)[:1535],
            16000,
            feature_version=2,
            feature_flags=FeatureFlags(tonnetz=False),
        )


def test_v3_all_groups_use_the_double_waveform(monkeypatch: pytest.MonkeyPatch) -> None:
    audio = _versioned_test_signal(0).astype(np.float64) + 2.0**-40
    stft = dsp.librosa.stft
    harmonic = dsp._harmonic_component
    mfcc = dsp.librosa.feature.mfcc
    normalize = dsp.librosa.util.normalize
    used_input = []

    def observe_stft(y: NDArray[np.float64], **kwargs: Any) -> NDArray[np.complex128]:
        spectrum = stft(y, **kwargs)
        if y.shape == audio.shape:
            used_input.append(y.dtype)
            np.testing.assert_array_equal(y, audio)
            assert spectrum.dtype == np.complex128
        return spectrum

    def observe_harmonic(y: NDArray[np.float64]) -> NDArray[np.float64]:
        np.testing.assert_array_equal(y, audio)
        assert y.dtype == np.float64
        return cast(NDArray[np.float64], harmonic(y))

    def observe_mfcc(*, S: NDArray[np.float64], n_mfcc: int) -> NDArray[np.float64]:
        assert S.dtype == np.float64
        return mfcc(S=S, n_mfcc=n_mfcc)

    def observe_normalize(values: NDArray[np.float64], **kwargs: Any) -> NDArray[np.float64]:
        if values.shape[0] == 12:
            assert values.dtype == np.float64
        return normalize(values, **kwargs)

    monkeypatch.setattr(dsp.librosa, "stft", observe_stft)
    monkeypatch.setattr(dsp, "_harmonic_component", observe_harmonic)
    monkeypatch.setattr(dsp.librosa.feature, "mfcc", observe_mfcc)
    monkeypatch.setattr(dsp.librosa.util, "normalize", observe_normalize)
    vector = dsp.extract_feature_from_signal(audio, 16_000, feature_version=3)
    groups = {"mfcc": 40, "chroma": 12, "mel": 128, "contrast": 7, "tonnetz": 6}
    start = 0
    for name, size in groups.items():
        flags = FeatureFlags(**{group: group == name for group in groups})
        isolated = dsp.extract_feature_from_signal(
            audio, 16_000, feature_flags=flags, feature_version=3
        )
        np.testing.assert_array_equal(isolated, vector[start : start + size])
        start += size
    assert used_input == [np.dtype(np.float64)] * 8


def test_v3_mfcc_statistics_append_to_the_base_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = np.arange(200, dtype=np.float64).reshape(40, 5) ** 1.2
    monkeypatch.setattr(dsp.librosa.feature, "mfcc", lambda **kwargs: frames)
    audio = _versioned_test_signal(1).astype(np.float64)
    flags = FeatureFlags(
        chroma=False,
        mel=False,
        contrast=False,
        tonnetz=False,
        mfcc_stats=True,
    )
    actual = dsp.extract_feature_from_signal(audio, 16_000, feature_flags=flags, feature_version=3)
    low = frames[:10]
    expected = np.concatenate(
        (
            frames.mean(axis=1),
            low.std(axis=1),
            np.percentile(low, 10, axis=1),
            np.percentile(low, 90, axis=1),
        )
    )
    np.testing.assert_array_equal(actual, expected)


def test_v3_contrast_matches_band_edges_and_frame_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    # Include clear peaks around both ends of slot seven and nonuniform tails.
    rng = np.random.default_rng(3)
    magnitude = rng.choice([0.0, 0.00002, 0.0001, 0.01, 0.1], size=(1025, 3))
    magnitude[:, 2] = 0.0
    magnitude[[25, 26, 49, 50, 51, 422, 423, 460, 461, 819, 820, 1024], :2] = np.asarray(
        [5, 6, 7, 8, 9, 60, 1, 2, 70, 80, 90, 100]
    )[:, None] * [1.0, 0.004]
    # These ranges exclude the last nominal bin in each octave band.
    ranges = [(0, 25), (25, 51), (51, 102), (102, 204), (204, 409), (409, 819), (423, 461)]
    counts = [1, 1, 1, 2, 4, 8, 1]
    expected_peaks = np.empty((7, 3))
    expected_valleys = np.empty((7, 3))
    for frame, floor in enumerate((0.001, 0.000004, 0.0)):
        for band, ((first, stop), count) in enumerate(zip(ranges, counts, strict=True)):
            ordered = sorted(max(floor, value) for value in magnitude[first:stop, frame])
            expected_peaks[band, frame] = sum(ordered[-count:]) / count
            expected_valleys[band, frame] = sum(ordered[:count]) / count

    def db(values: NDArray[np.float64]) -> NDArray[np.float64]:
        logged = 10 * np.log10(np.maximum(1e-10, values))
        return np.asarray(np.maximum(logged, logged.max() - 80), dtype=np.float64)

    expected = (db(expected_peaks) - db(expected_valleys)).mean(axis=1)
    spectrum = magnitude.astype(np.complex128)
    monkeypatch.setattr(dsp.librosa, "stft", lambda *_args, **_kwargs: spectrum)
    flags = FeatureFlags(mfcc=False, chroma=False, mel=False, contrast=True, tonnetz=False)
    actual = dsp.extract_feature_from_signal(
        np.ones(2048), 16_000, feature_flags=flags, feature_version=3
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(spectrum.real, magnitude)
    spectrum.fill(0)
    silent = dsp.extract_feature_from_signal(
        np.zeros(2048), 16_000, feature_flags=flags, feature_version=3
    )
    np.testing.assert_array_equal(silent, np.zeros(7))


def test_v3_tonnetz_minimum_is_1536() -> None:
    audio = _versioned_test_signal(1).astype(np.float64)
    with pytest.raises(ValueError, match=r"too short for version 3\. Need 1536 samples"):
        dsp.extract_feature_from_signal(audio[:1535], 16_000, feature_version=3)
    assert np.isfinite(
        dsp.extract_feature_from_signal(audio[:1536], 16_000, feature_version=3)
    ).all()


def test_v3_feature_vectors() -> None:
    from tests.suites.unit.utils._handcrafted_v3_signals import pcm_sha256, signals
    from threadpoolctl import threadpool_limits

    from ser._internal.utils.audio_utils import to_canonical_audio

    reference = Path(__file__).with_name("handcrafted_vectors_v3.json")
    fixture = json.loads(reference.read_text(encoding="utf-8"))["signals"]
    maxima = {name: 0.0 for name in ("mfcc", "chroma", "mel", "contrast", "tonnetz")}
    bounds = (0, 40, 52, 180, 187, 193)
    observed = set()
    with threadpool_limits(limits=1, user_api="blas"):
        for key, rate, seed, pcm in signals():
            observed.add(key)
            row = fixture[key]
            assert (row["rate"], row["seed"], row["pcm_sha256"]) == (rate, seed, pcm_sha256(pcm))
            audio = to_canonical_audio(pcm, rate, feature_version=3)
            actual = dsp.extract_feature_from_signal(
                audio.samples, audio.sample_rate, feature_version=3
            )
            expected = np.asarray(row["features"], dtype=np.float64)
            assert actual.shape == expected.shape == (193,)
            assert np.isfinite(expected).all()
            differences = np.abs(actual - expected)
            for index, name in enumerate(maxima):
                delta = float(differences[bounds[index] : bounds[index + 1]].max())
                maxima[name] = max(maxima[name], delta)
    assert observed == set(fixture)
    assert all(delta <= 1e-9 for delta in maxima.values()), maxima


def test_v3_seventh_contrast_band_includes_only_3300_to_below_3600_hz() -> None:
    n_fft = 1600
    magnitude = np.ones((n_fft // 2 + 1, 1), dtype=np.float64)
    magnitude[:330, 0] = 40.0
    magnitude[330, 0] = 20.0
    magnitude[360, 0] = 80.0

    seventh = dsp._portable_contrast(magnitude, n_fft)[6, 0]

    assert seventh == pytest.approx(10 * np.log10(20.0), abs=1e-12, rel=0)
