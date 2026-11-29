"""DSP-level handcrafted feature extraction helpers."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import librosa
import numpy as np
from numpy.typing import NDArray

from ser._internal.utils.feature_version import LEGACY_FEATURE_VERSION, require_feature_version
from ser._internal.utils.logger import get_logger
from ser.config import FeatureFlags

logger: logging.Logger = get_logger(__name__)

type FeatureVector = NDArray[np.float64]
type _WarningFilterDefinition = tuple[str, type[Warning], str]

# Shorter signals give harmonic median filtering at most two STFT frames.
_MIN_TONNETZ_SAMPLES = 1024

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


def _pad_audio_for_fft(
    audio: NDArray[np.float32], minimum_window: int = 512
) -> NDArray[np.float32]:
    """Pads short clips so spectral features can be computed safely."""
    if audio.size >= minimum_window:
        return audio
    pad_width: int = minimum_window - audio.size
    return np.pad(audio, (0, pad_width), mode="constant")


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
    """Suppresses known non-actionable `librosa` warnings for one extraction scope."""
    with warnings.catch_warnings():
        configure_feature_extraction_warning_filters()
        yield


def extract_feature_from_signal(
    audio: NDArray[np.float32],
    sample_rate: int,
    *,
    feature_flags: FeatureFlags | None = None,
    feature_version: int = LEGACY_FEATURE_VERSION,
) -> FeatureVector:
    """Extracts configured features from an in-memory mono signal.

    Args:
        audio: Mono PCM samples in `float32`.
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
    active_feature_flags = feature_flags if feature_flags is not None else FeatureFlags()
    if not legacy and active_feature_flags.tonnetz and audio.size < _MIN_TONNETZ_SAMPLES:
        raise ValueError(f"Audio is too short for tonnetz. Need {_MIN_TONNETZ_SAMPLES} samples.")
    prepared_audio: NDArray[np.float32] = _pad_audio_for_fft(np.asarray(audio, dtype=np.float32))
    if not bool(np.all(np.isfinite(prepared_audio))):
        raise ValueError("Audio buffer is not finite everywhere.")
    n_fft: int = min(prepared_audio.size, 2048)
    feature_parts: list[NDArray[np.float64]] = []
    try:
        with _scoped_feature_extraction_warning_filters():
            stft_magnitude: NDArray[np.float32] = np.abs(librosa.stft(prepared_audio, n_fft=n_fft))
            contrast_input = stft_magnitude
            if legacy:
                contrast_input = librosa.power_to_db(np.square(stft_magnitude), ref=np.max)

            if active_feature_flags.mfcc:
                mfccs: NDArray[np.float64] = np.mean(
                    librosa.feature.mfcc(y=prepared_audio, sr=sample_rate, n_mfcc=40, n_fft=n_fft),
                    axis=1,
                )
                feature_parts.append(np.asarray(mfccs, dtype=np.float64))

            if active_feature_flags.chroma:
                chroma: NDArray[np.float64] = np.mean(
                    librosa.feature.chroma_stft(S=stft_magnitude, sr=sample_rate, n_fft=n_fft),
                    axis=1,
                )
                feature_parts.append(np.asarray(chroma, dtype=np.float64))

            if active_feature_flags.mel:
                mel: NDArray[np.float64] = np.mean(
                    librosa.feature.melspectrogram(y=prepared_audio, sr=sample_rate, n_fft=n_fft),
                    axis=1,
                )
                feature_parts.append(np.asarray(mel, dtype=np.float64))

            if active_feature_flags.contrast:
                spectral_contrast: NDArray[np.float64] = np.mean(
                    librosa.feature.spectral_contrast(
                        S=contrast_input,
                        sr=sample_rate,
                        n_fft=n_fft,
                    ),
                    axis=1,
                )
                feature_parts.append(np.asarray(spectral_contrast, dtype=np.float64))

            if active_feature_flags.tonnetz:
                harmonic: NDArray[np.float32] = librosa.effects.harmonic(prepared_audio)
                # The CQT rescales audio and filters by float64 scalars.
                tonnetz_audio = harmonic if legacy else harmonic.astype(np.float64)
                tonnetz: NDArray[np.float64] = np.mean(
                    librosa.feature.tonnetz(y=tonnetz_audio, sr=sample_rate),
                    axis=1,
                )
                feature_parts.append(np.asarray(tonnetz, dtype=np.float64))
    except Exception:
        logger.debug("Feature extraction failed.")
        raise

    if not feature_parts:
        return np.empty(0, dtype=np.float64)
    vector = np.concatenate(feature_parts).astype(np.float64, copy=False)
    if not legacy and not bool(np.all(np.isfinite(vector))):
        raise ValueError("Handcrafted features are not finite everywhere.")
    return vector
