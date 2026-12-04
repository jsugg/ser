"""DSP-level handcrafted feature extraction helpers."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache, wraps
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE, CanonicalSamples
from ser._internal.utils.feature_version import (
    LEGACY_FEATURE_VERSION,
    PORTABLE_FEATURE_VERSION,
    require_feature_version,
)
from ser._internal.utils.logger import get_logger
from ser._internal.utils.numerical import fnv_hashing_warning_ignored, import_numerical
from ser.config import FeatureFlags

if TYPE_CHECKING:
    import librosa
else:
    librosa = import_numerical("librosa")

logger: logging.Logger = get_logger(__name__)

type FeatureVector = NDArray[np.float64]
type _WarningFilterDefinition = tuple[str, type[Warning], str]

# Shorter signals give harmonic median filtering fewer than four STFT frames.
_MIN_TONNETZ_SAMPLES = 1536
_UNUSED_FAST_KERNELS = {
    ("librosa.core.audio", "_zc_wrapper"),
    ("librosa.util.utils", "__peak_pick"),
    ("librosa.util.utils", "_cabs2"),
    ("librosa.util.utils", "_localmin"),
}

_SHORT_SIGNAL_WARNING_MESSAGE_REGEX = r"n_fft=\d+ is too large for input signal of length=.*"
_EMPTY_TUNING_WARNING_MESSAGE_REGEX = r"Trying to estimate tuning from empty frequency set\."
_FEATURE_EXTRACTION_WARNING_FILTERS: tuple[_WarningFilterDefinition, ...] = (
    (
        _SHORT_SIGNAL_WARNING_MESSAGE_REGEX,
        UserWarning,
        r"librosa\.core\.spectrum",
    ),
    (
        _EMPTY_TUNING_WARNING_MESSAGE_REGEX,
        UserWarning,
        r"librosa\.core\.pitch",
    ),
)


def _local_maxima(x: CanonicalSamples, out: NDArray[np.bool_]) -> None:
    # librosa's public localmax handles the last bin after this stencil runs.
    out[..., 0] = out[..., -1] = False
    center = x[..., 1:-1]
    out[..., 1:-1] = (center > x[..., :-2]) & (center >= x[..., 2:])


def _fast_kernel_decorator(decorator: Callable[..., Any]) -> Callable[..., Any]:
    def configure(*args: Any, **kwargs: Any) -> Any:
        if args and callable(args[0]):
            return decorator(*args, **kwargs)

        def decorate(function: Callable[..., Any]) -> Any:
            kernel = (function.__module__, function.__name__)
            if kernel == ("librosa.util.utils", "_localmax"):
                return _local_maxima
            if kernel not in _UNUSED_FAST_KERNELS:
                return decorator(*args, **kwargs)(function)

            @cache
            def compiled() -> Callable[..., Any]:
                # A fallback call after ready must leave the worker's cache untouched.
                return cast(
                    Callable[..., Any], decorator(*args, **{**kwargs, "cache": False})(function)
                )

            @wraps(function)
            def first_use(*call_args: Any, **call_kwargs: Any) -> Any:
                return compiled()(*call_args, **call_kwargs)

            return first_use

        return decorate

    return configure


@contextmanager
def defer_unused_fast_kernels() -> Iterator[None]:
    """Scope import-time kernel selection to a data-only fast worker's warm-up."""
    numba = cast(Any, import_numerical("numba"))
    guvectorize, vectorize = numba.guvectorize, numba.vectorize
    numba.guvectorize = _fast_kernel_decorator(guvectorize)
    numba.vectorize = _fast_kernel_decorator(vectorize)
    try:
        yield
    finally:
        numba.guvectorize, numba.vectorize = guvectorize, vectorize


def _pad_audio_for_fft(audio: CanonicalSamples, minimum_window: int = 512) -> CanonicalSamples:
    """Pads short clips so spectral features can be computed safely."""
    if audio.size >= minimum_window:
        return audio
    pad_width: int = minimum_window - audio.size
    return cast(CanonicalSamples, np.pad(audio, (0, pad_width), mode="constant"))


def configure_feature_extraction_warning_filters() -> None:
    """Applies global warning filters for known non-actionable `librosa` noise."""
    for message_regex, category, module_regex in _FEATURE_EXTRACTION_WARNING_FILTERS:
        warnings.filterwarnings(
            "ignore",
            message=message_regex,
            category=category,
            module=module_regex,
        )


@contextmanager
def _scoped_feature_extraction_warning_filters() -> Iterator[None]:
    """Suppresses known warnings for one feature extraction."""
    with fnv_hashing_warning_ignored():
        configure_feature_extraction_warning_filters()
        yield


def _stable_chroma(
    magnitude: CanonicalSamples, *, sample_rate: int, n_fft: int
) -> CanonicalSamples:
    tuning = librosa.estimate_tuning(S=magnitude, sr=sample_rate, bins_per_octave=12)
    filters = librosa.filters.chroma(sr=sample_rate, n_fft=n_fft, tuning=tuning, n_chroma=12)
    chroma = np.einsum("cf,ft->ct", filters, magnitude, optimize=False)
    return cast(
        CanonicalSamples,
        np.asarray(librosa.util.normalize(chroma, norm=np.inf, axis=-2), dtype=magnitude.dtype),
    )


def _portable_contrast(magnitude: NDArray[np.float64], n_fft: int) -> NDArray[np.float64]:
    contrast_input = np.maximum(magnitude, 1e-5 * magnitude.max(axis=0))
    frequencies = librosa.fft_frequencies(sr=CANONICAL_SAMPLE_RATE, n_fft=n_fft)
    edges = (0, 200, 400, 800, 1600, 3200, 6400)
    peaks: list[NDArray[np.float64]] = []
    valleys: list[NDArray[np.float64]] = []
    for low, high in zip(edges, edges[1:], strict=False):
        bins = np.flatnonzero((frequencies >= low) & (frequencies <= high))
        if low:
            bins = np.r_[bins[0] - 1, bins]
        count = max(1, int(np.rint(0.02 * bins.size)))
        ordered = np.sort(contrast_input[bins[:-1]], axis=0)
        valleys.append(ordered[:count].mean(axis=0))
        peaks.append(ordered[-count:].mean(axis=0))

    shared_band = contrast_input[(frequencies >= 3300) & (frequencies < 3600)]
    count = max(1, int(np.rint(0.02 * len(shared_band))))
    ordered = np.sort(shared_band, axis=0)
    valleys.append(ordered[:count].mean(axis=0))
    peaks.append(ordered[-count:].mean(axis=0))
    return np.asarray(
        librosa.power_to_db(np.stack(peaks)) - librosa.power_to_db(np.stack(valleys)),
        dtype=np.float64,
    )


def _harmonic_component(audio: CanonicalSamples) -> CanonicalSamples:
    from scipy.ndimage import median_filter

    # The harmonic half of HPSS with librosa's default window, power and margin.
    n_fft = 2048
    magnitude, phase = librosa.magphase(librosa.stft(audio, n_fft=n_fft))
    harmonic, percussive = np.empty_like(magnitude), np.empty_like(magnitude)
    median_filter(magnitude, size=(1, 31), output=harmonic)
    median_filter(magnitude, size=(31, 1), output=percussive)
    mask = librosa.util.softmask(harmonic, percussive, power=2, split_zeros=True)
    return cast(
        CanonicalSamples,
        librosa.istft(
            (magnitude * mask) * phase, dtype=audio.dtype, n_fft=n_fft, length=audio.size
        ),
    )


def extract_feature_from_signal(
    audio: CanonicalSamples,
    sample_rate: int,
    *,
    feature_flags: FeatureFlags | None = None,
    feature_version: int = LEGACY_FEATURE_VERSION,
) -> FeatureVector:
    """Extracts configured features from an in-memory mono signal.

    Args:
        audio: Mono samples in single or double precision.
        sample_rate: Audio sample rate in Hz.

    Returns:
        A one-dimensional feature vector combining all enabled feature groups.

    Raises:
        ValueError: If the audio buffer or sample rate is invalid.
    """
    if sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer.")
    if audio.ndim != 1:
        raise ValueError("Audio must be mono (1D array).")
    if audio.size == 0:
        raise ValueError("Audio contains no samples.")

    version = require_feature_version(feature_version)
    legacy = version == LEGACY_FEATURE_VERSION
    portable = version == PORTABLE_FEATURE_VERSION
    if portable and sample_rate != CANONICAL_SAMPLE_RATE:
        raise ValueError("Version 3 requires canonical 16000 Hz audio.")
    active_feature_flags = feature_flags if feature_flags is not None else FeatureFlags()
    include_mfcc_stats = getattr(active_feature_flags, "mfcc_stats", False)
    if include_mfcc_stats and (not portable or not active_feature_flags.mfcc):
        raise ValueError("MFCC statistics require version 3 and enabled MFCCs.")
    if not legacy and audio.size < _MIN_TONNETZ_SAMPLES:
        raise ValueError(
            f"Audio is too short for version {version}. Need {_MIN_TONNETZ_SAMPLES} samples."
        )
    prepared_audio = _pad_audio_for_fft(
        np.asarray(audio, dtype=np.float64) if portable else np.asarray(audio, dtype=np.float32)
    )
    if not bool(np.all(np.isfinite(prepared_audio))):
        raise ValueError("Audio buffer is not finite everywhere.")
    n_fft: int = min(prepared_audio.size, 2048)
    feature_parts: list[NDArray[np.float64]] = []
    mfcc_stats: NDArray[np.float64] | None = None
    try:
        with _scoped_feature_extraction_warning_filters():
            stft_magnitude: CanonicalSamples = np.abs(librosa.stft(prepared_audio, n_fft=n_fft))
            contrast_input = stft_magnitude
            if legacy:
                contrast_input = librosa.power_to_db(np.square(stft_magnitude), ref=np.max)

            mel_spectrogram = None
            if not legacy and (active_feature_flags.mfcc or active_feature_flags.mel):
                mel_filters = librosa.filters.mel(sr=sample_rate, n_fft=n_fft)
                # Use a fixed reduction order independently of the BLAS thread pool.
                mel_spectrogram = np.einsum(
                    "mf,ft->mt", mel_filters, np.square(stft_magnitude), optimize=False
                )

            if active_feature_flags.mfcc:
                mfcc_frames = (
                    librosa.feature.mfcc(y=prepared_audio, sr=sample_rate, n_mfcc=40, n_fft=n_fft)
                    if mel_spectrogram is None
                    else librosa.feature.mfcc(
                        S=librosa.power_to_db(mel_spectrogram.astype(np.float64, copy=False)),
                        n_mfcc=40,
                    )
                )
                feature_parts.append(np.asarray(mfcc_frames.mean(axis=1), dtype=np.float64))
                if include_mfcc_stats:
                    low = mfcc_frames[:10]
                    lower, upper = np.quantile(low, (0.1, 0.9), axis=1)
                    mfcc_stats = np.concatenate((low.std(axis=1), lower, upper))

            if active_feature_flags.chroma:
                chroma: NDArray[np.float64] = np.mean(
                    (
                        librosa.feature.chroma_stft(S=stft_magnitude, sr=sample_rate, n_fft=n_fft)
                        if legacy
                        else _stable_chroma(stft_magnitude, sample_rate=sample_rate, n_fft=n_fft)
                    ),
                    axis=1,
                )
                feature_parts.append(np.asarray(chroma, dtype=np.float64))

            if active_feature_flags.mel:
                mel: NDArray[np.float64] = np.mean(
                    (
                        librosa.feature.melspectrogram(
                            y=prepared_audio, sr=sample_rate, n_fft=n_fft
                        )
                        if mel_spectrogram is None
                        else mel_spectrogram
                    ),
                    axis=1,
                )
                feature_parts.append(np.asarray(mel, dtype=np.float64))

            if active_feature_flags.contrast:
                contrast_frames = (
                    _portable_contrast(stft_magnitude.astype(np.float64, copy=False), n_fft)
                    if portable
                    else librosa.feature.spectral_contrast(
                        S=contrast_input,
                        sr=sample_rate,
                        n_fft=n_fft,
                    )
                )
                spectral_contrast: NDArray[np.float64] = contrast_frames.mean(axis=1)
                feature_parts.append(np.asarray(spectral_contrast, dtype=np.float64))

            if active_feature_flags.tonnetz:
                tonnetz_audio = (
                    prepared_audio if legacy or portable else prepared_audio.astype(np.float64)
                )
                harmonic = _harmonic_component(tonnetz_audio)
                if legacy:
                    tonnetz_frames = librosa.feature.tonnetz(y=harmonic, sr=sample_rate)
                else:
                    # SoXR HQ can filter in single precision even with float64 input.
                    # Use VHQ and keep chroma_cqt's seven octaves and tuning estimate.
                    bins_per_octave = 36
                    cqt = librosa.cqt(
                        harmonic,
                        sr=sample_rate,
                        n_bins=7 * bins_per_octave,
                        bins_per_octave=bins_per_octave,
                        tuning=None,
                        res_type="soxr_vhq",
                    )
                    chroma_cqt = librosa.feature.chroma_cqt(
                        C=np.abs(cqt), sr=sample_rate, bins_per_octave=bins_per_octave
                    )
                    tonnetz_frames = librosa.feature.tonnetz(chroma=chroma_cqt)
                tonnetz: NDArray[np.float64] = np.mean(tonnetz_frames, axis=1)
                feature_parts.append(np.asarray(tonnetz, dtype=np.float64))
    except Exception:
        logger.debug("Feature extraction failed.")
        raise

    if mfcc_stats is not None:
        feature_parts.append(mfcc_stats)
    if not feature_parts:
        return np.empty(0, dtype=np.float64)
    vector = np.concatenate(feature_parts).astype(np.float64, copy=False)
    if not legacy and not bool(np.all(np.isfinite(vector))):
        raise ValueError("Handcrafted features are not finite everywhere.")
    return vector
