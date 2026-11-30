"""Unit tests for DSP-level handcrafted feature extraction helpers."""

from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path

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
    monkeypatch.setattr(dsp.librosa.effects, "harmonic", lambda audio: audio)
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
    harmonic = dsp.librosa.effects.harmonic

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
    monkeypatch.setattr(dsp.librosa.effects, "harmonic", checked_harmonic)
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
    np.testing.assert_allclose(actual[187:], expected, atol=1e-9, rtol=0)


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
