"""Unit tests pinning feature-version 3 cross-sample-rate invariance."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ser._internal.repr import HandcraftedBackend
from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE, to_canonical_audio
from ser._internal.utils.dsp import defer_unused_fast_kernels, extract_feature_from_signal
from ser._internal.utils.feature_version import CURRENT_FEATURE_VERSION, PORTABLE_FEATURE_VERSION
from ser._internal.utils.numerical import import_numerical

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings(
        r"ignore:path is deprecated\. Use files\(\) instead\..*:DeprecationWarning"
    ),
]

_WIDEBAND_RATES: tuple[int, ...] = (16_000, 22_050, 44_100, 48_000)
_FEATURE_GROUPS: dict[str, slice] = {
    "mfcc": slice(0, 40),
    "chroma": slice(40, 52),
    "mel": slice(52, 180),
    "contrast": slice(180, 187),
    "tonnetz": slice(187, 193),
}
_SPEECH_HARMONICS_HZ: tuple[tuple[float, float], ...] = (
    (150.0, 0.22),
    (300.0, 0.16),
    (620.0, 0.12),
    (1240.0, 0.09),
    (2450.0, 0.06),
    (3450.0, 0.04),
    (4800.0, 0.025),
)
_NARROWBAND_HARMONICS_HZ: tuple[tuple[float, float], ...] = (
    (150.0, 0.22),
    (300.0, 0.16),
    (620.0, 0.12),
    (1240.0, 0.09),
    (2450.0, 0.06),
    (3450.0, 0.04),
)


def _passthrough_jit(*args: Any, **_kwargs: Any) -> Any:
    """Bypass Numba JIT compilation for pure-Python-compatible librosa kernels."""
    if args and callable(args[0]):
        return args[0]

    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        return function

    return decorate


def _parabolic_interpolation_numpy(
    x: NDArray[np.floating[Any]],
    y: NDArray[np.floating[Any]],
) -> None:
    """Pure-NumPy equivalent of librosa.core.pitch._pi_wrapper."""
    y[..., 0] = 0
    y[..., -1] = 0
    a = x[..., 2:] + x[..., :-2] - 2 * x[..., 1:-1]
    b = (x[..., 2:] - x[..., :-2]) / 2
    valid = np.abs(b) < np.abs(a)
    y[..., 1:-1] = np.where(valid, np.divide(-b, a, out=np.zeros_like(b), where=valid), 0)


def _defer_unused_guvectorize(
    original_guvectorize: Callable[..., Any],
) -> Callable[..., Any]:
    """Use pure NumPy for librosa's parabolic interpolation stencil during cold test startup."""

    def configure(*args: Any, **kwargs: Any) -> Any:
        if args and callable(args[0]):
            return original_guvectorize(*args, **kwargs)

        def decorate(function: Callable[..., Any]) -> Any:
            if (function.__module__, function.__name__) == ("librosa.core.pitch", "_pi_wrapper"):
                return _parabolic_interpolation_numpy
            return original_guvectorize(*args, **kwargs)(function)

        return decorate

    return configure


@pytest.fixture(scope="module", autouse=True)
def _fast_librosa_import() -> Iterator[None]:
    """Avoid cold-cache Numba compilation of unused/pure-Python librosa kernels."""
    if "librosa.core.spectrum" in sys.modules:
        yield
        return

    numba: Any = import_numerical("numba")
    original_jit = numba.jit
    numba.jit = _passthrough_jit
    try:
        with defer_unused_fast_kernels():
            wrapped_guvectorize = numba.guvectorize
            numba.guvectorize = _defer_unused_guvectorize(wrapped_guvectorize)
            try:
                # Trigger lazy librosa submodule imports while fast kernel deferral is active.
                extract_feature_from_signal(
                    np.zeros(1536, dtype=np.float64),
                    CANONICAL_SAMPLE_RATE,
                    feature_version=PORTABLE_FEATURE_VERSION,
                )
            finally:
                numba.guvectorize = wrapped_guvectorize
    finally:
        numba.jit = original_jit
    yield


def _synthesize_bandlimited_speech(
    sample_rate: int,
    *,
    duration_seconds: float = 3.0,
    harmonics: tuple[tuple[float, float], ...] = _SPEECH_HARMONICS_HZ,
) -> NDArray[np.float64]:
    """Generate a deterministic, smoothly windowed band-limited speech-like waveform."""
    num_samples = int(round(duration_seconds * sample_rate))
    time = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    envelope = (0.6 + 0.4 * np.sin(2.0 * np.pi * 3.5 * time)) * np.hanning(num_samples)
    waveform = np.zeros(num_samples, dtype=np.float64)
    for index, (frequency_hz, amplitude) in enumerate(harmonics):
        waveform += amplitude * np.sin(2.0 * np.pi * frequency_hz * time + 0.3 * index)
    return np.asarray(envelope * waveform, dtype=np.float64)


def _extract_canonical_vector(
    samples: NDArray[np.float64],
    sample_rate: int,
    *,
    feature_version: int,
) -> NDArray[np.float64]:
    canonical = to_canonical_audio(samples, sample_rate, feature_version=feature_version)
    return extract_feature_from_signal(
        canonical.samples,
        canonical.sample_rate,
        feature_version=feature_version,
    )


def _cosine_similarity(left: NDArray[np.float64], right: NDArray[np.float64]) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    assert denom > 0.0
    return float(np.dot(left, right) / denom)


@pytest.fixture(scope="module")
def wideband_signals() -> dict[int, NDArray[np.float64]]:
    """Shared synthetic <6 kHz speech-like waveforms at all four wideband rates."""
    return {rate: _synthesize_bandlimited_speech(rate) for rate in _WIDEBAND_RATES}


@pytest.fixture(scope="module")
def wideband_v3_vectors(
    wideband_signals: dict[int, NDArray[np.float64]],
) -> dict[int, NDArray[np.float64]]:
    """Shared v3 feature vectors extracted from the four wideband sample rates."""
    return {
        rate: _extract_canonical_vector(samples, rate, feature_version=PORTABLE_FEATURE_VERSION)
        for rate, samples in wideband_signals.items()
    }


def test_v3_feature_vectors_are_invariant_across_wideband_sample_rates(
    wideband_v3_vectors: dict[int, NDArray[np.float64]],
) -> None:
    """Feature v3 agrees tightly across 16, 22.05, 44.1, and 48 kHz for <6 kHz signals."""
    reference = wideband_v3_vectors[CANONICAL_SAMPLE_RATE]
    assert reference.shape == (193,)
    assert reference.dtype == np.float64
    assert np.isfinite(reference).all()

    group_limits = {
        "mfcc": 5e-3,
        "chroma": 1e-4,
        "mel": 5e-3,
        "contrast": 1e-3,
        "tonnetz": 1e-4,
    }
    for rate in _WIDEBAND_RATES:
        vector = wideband_v3_vectors[rate]
        assert vector.shape == (193,)
        assert vector.dtype == np.float64
        assert np.isfinite(vector).all()

        diff = np.abs(vector - reference)
        assert float(diff.max()) < 5e-3, f"v3 L_inf exceeded at {rate} Hz: {diff.max():.3e}"
        assert _cosine_similarity(vector, reference) > 0.999999
        for group_name, group_slice in _FEATURE_GROUPS.items():
            group_diff = float(diff[group_slice].max())
            assert (
                group_diff < group_limits[group_name]
            ), f"v3 {group_name} diff exceeded at {rate} Hz: {group_diff:.3e}"


def test_v3_eliminates_v2_spectral_contrast_sample_rate_divergence(
    wideband_signals: dict[int, NDArray[np.float64]],
    wideband_v3_vectors: dict[int, NDArray[np.float64]],
) -> None:
    """Feature v3 removes the >1 dB spectral-contrast sample-rate tell present in v2."""
    v2_ref = _extract_canonical_vector(
        wideband_signals[CANONICAL_SAMPLE_RATE],
        CANONICAL_SAMPLE_RATE,
        feature_version=CURRENT_FEATURE_VERSION,
    )
    v3_ref = wideband_v3_vectors[CANONICAL_SAMPLE_RATE]
    contrast_slice = _FEATURE_GROUPS["contrast"]

    for rate in (22_050, 44_100, 48_000):
        v2_vec = _extract_canonical_vector(
            wideband_signals[rate], rate, feature_version=CURRENT_FEATURE_VERSION
        )
        v3_vec = wideband_v3_vectors[rate]
        v2_contrast_diff = float(np.abs(v2_vec[contrast_slice] - v2_ref[contrast_slice]).max())
        v3_contrast_diff = float(np.abs(v3_vec[contrast_slice] - v3_ref[contrast_slice]).max())

        assert v2_contrast_diff > 1.0, (
            f"Expected v2 spectral contrast sample-rate tell > 1.0 dB at {rate} Hz, "
            f"got {v2_contrast_diff:.3e}"
        )
        assert v3_contrast_diff < 1e-3, (
            f"Expected v3 spectral contrast diff < 1e-3 dB at {rate} Hz, "
            f"got {v3_contrast_diff:.3e}"
        )
        assert v3_contrast_diff * 1000.0 < v2_contrast_diff


def test_v3_handles_8khz_narrowband_input_after_canonicalization() -> None:
    """Canonicalized 8 kHz narrowband (<3.6 kHz) audio yields finite vectors matching 16 kHz."""
    narrow_8k = _extract_canonical_vector(
        _synthesize_bandlimited_speech(8_000, harmonics=_NARROWBAND_HARMONICS_HZ),
        8_000,
        feature_version=PORTABLE_FEATURE_VERSION,
    )
    narrow_16k = _extract_canonical_vector(
        _synthesize_bandlimited_speech(CANONICAL_SAMPLE_RATE, harmonics=_NARROWBAND_HARMONICS_HZ),
        CANONICAL_SAMPLE_RATE,
        feature_version=PORTABLE_FEATURE_VERSION,
    )

    assert narrow_8k.shape == (193,)
    assert np.isfinite(narrow_8k).all()
    diff = np.abs(narrow_8k - narrow_16k)
    assert float(diff.max()) < 5e-3
    assert float(diff[_FEATURE_GROUPS["contrast"]].max()) < 2e-3
    assert _cosine_similarity(narrow_8k, narrow_16k) > 0.999999


@pytest.mark.parametrize("sample_rate", [8_000, 22_050, 44_100, 48_000])
def test_v3_rejects_non_canonical_sample_rate_without_resampling(sample_rate: int) -> None:
    """Direct feature_version=3 extraction rejects non-16 kHz sample rates."""
    samples = _synthesize_bandlimited_speech(sample_rate, duration_seconds=0.2)
    with pytest.raises(ValueError, match="Version 3 requires canonical 16000 Hz audio"):
        extract_feature_from_signal(
            samples,
            sample_rate,
            feature_version=PORTABLE_FEATURE_VERSION,
        )


@pytest.mark.parametrize("sample_count", [1, 512, 1535])
def test_v3_rejects_short_canonical_frames(sample_count: int) -> None:
    """Frames shorter than 1536 canonical samples fail cleanly under version 3."""
    samples = _synthesize_bandlimited_speech(CANONICAL_SAMPLE_RATE, duration_seconds=0.2)[
        :sample_count
    ]
    with pytest.raises(ValueError, match=r"too short for version 3\. Need 1536 samples"):
        extract_feature_from_signal(
            samples,
            CANONICAL_SAMPLE_RATE,
            feature_version=PORTABLE_FEATURE_VERSION,
        )


@pytest.mark.parametrize("source_rate", [8_000, 22_050, 44_100, 48_000])
def test_v3_rejects_short_resampled_frames_and_accepts_exact_minimum(source_rate: int) -> None:
    """Resampled inputs shorter than 1536 canonical samples fail; exact 1536 succeeds."""
    harmonics = _NARROWBAND_HARMONICS_HZ if source_rate == 8_000 else _SPEECH_HARMONICS_HZ
    full_signal = _synthesize_bandlimited_speech(
        source_rate, duration_seconds=0.2, harmonics=harmonics
    )
    too_short_samples = (1535 * source_rate) // CANONICAL_SAMPLE_RATE
    short_canonical = to_canonical_audio(
        full_signal[:too_short_samples],
        source_rate,
        feature_version=PORTABLE_FEATURE_VERSION,
    )
    assert short_canonical.samples.size < 1536
    with pytest.raises(ValueError, match=r"too short for version 3\. Need 1536 samples"):
        extract_feature_from_signal(
            short_canonical.samples,
            short_canonical.sample_rate,
            feature_version=PORTABLE_FEATURE_VERSION,
        )

    exact_min_samples = too_short_samples + 1
    exact_min_canonical = to_canonical_audio(
        full_signal[:exact_min_samples],
        source_rate,
        feature_version=PORTABLE_FEATURE_VERSION,
    )
    assert exact_min_canonical.samples.size == 1536
    vector = extract_feature_from_signal(
        exact_min_canonical.samples,
        exact_min_canonical.sample_rate,
        feature_version=PORTABLE_FEATURE_VERSION,
    )
    assert vector.shape == (193,)
    assert np.isfinite(vector).all()


@pytest.mark.parametrize("rate", [8_000, 16_000, 22_050, 44_100, 48_000])
def test_v3_extraction_is_deterministically_repeatable(rate: int) -> None:
    """Repeated v3 extraction produces bit-identical vectors via DSP and HandcraftedBackend."""
    harmonics = _NARROWBAND_HARMONICS_HZ if rate == 8_000 else _SPEECH_HARMONICS_HZ
    signal = _synthesize_bandlimited_speech(rate, duration_seconds=0.5, harmonics=harmonics)

    first = _extract_canonical_vector(signal, rate, feature_version=PORTABLE_FEATURE_VERSION)
    second = _extract_canonical_vector(signal, rate, feature_version=PORTABLE_FEATURE_VERSION)
    np.testing.assert_array_equal(first, second)

    canonical = to_canonical_audio(signal, rate, feature_version=PORTABLE_FEATURE_VERSION)
    backend = HandcraftedBackend(feature_version=PORTABLE_FEATURE_VERSION)
    via_backend = backend.extract_vector(canonical.samples, canonical.sample_rate)
    np.testing.assert_array_equal(first, via_backend)
