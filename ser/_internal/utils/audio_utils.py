"""Audio loading and canonical waveform conversion utilities."""

import logging
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from ser._internal.utils.feature_version import (
    LEGACY_FEATURE_VERSION,
    PORTABLE_FEATURE_VERSION,
    require_feature_version,
)
from ser._internal.utils.logger import get_logger
from ser._internal.utils.numerical import import_numerical
from ser.config import AudioReadConfig

if TYPE_CHECKING:
    import librosa
else:
    librosa = import_numerical("librosa")

CANONICAL_SAMPLE_RATE = 16_000
type CanonicalSamples = NDArray[np.float32] | NDArray[np.float64]

logger: logging.Logger = get_logger(__name__)
_GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


@dataclass(frozen=True)
class CanonicalAudio:
    """Canonical waveform with the source rate and unrounded duration."""

    samples: CanonicalSamples
    sample_rate: int
    original_sample_rate: int
    duration_seconds: float


def to_canonical_audio(
    samples: NDArray[np.generic],
    sample_rate: int,
    *,
    channel_axis: int = 1,
    feature_version: int = LEGACY_FEATURE_VERSION,
) -> CanonicalAudio:
    """Convert a NumPy waveform to 16 kHz mono in the feature version's precision.

    For 2D input, ``channel_axis=1`` means frames first (soundfile's layout);
    pass ``channel_axis=0`` for channels first (librosa's layout). The layout
    is not inferred from the shape. Either axis setting is valid for 1D mono.

    PCM integers are scaled around digital silence. Float samples are clipped
    to [-1, 1] before averaging channels, and resampler overshoot is clipped.
    The output length rounds up to the next whole sample; duration is measured
    from the input frame count and rate. The result is always a new array,
    never a view of the input, including for 16 kHz mono float32.
    Identical inputs produce bit-identical samples across calls and processes
    on the same platform and dependency builds. Bit identity across platforms
    or dependency builds is not guaranteed.

    Raises:
        ValueError: If the rate is not a positive integer, the channel axis is
            not 0 or 1, or the waveform is not a NumPy array, is empty, is not
            1D or 2D, contains non-finite values, or has an unsupported dtype.
    """
    portable = require_feature_version(feature_version) == PORTABLE_FEATURE_VERSION
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise ValueError("sample_rate must be a positive integer.")
    source_rate = int(sample_rate)
    if source_rate <= 0:
        raise ValueError("sample_rate must be a positive integer.")
    if (
        isinstance(channel_axis, bool)
        or not isinstance(channel_axis, (int, np.integer))
        or channel_axis not in (0, 1)
    ):
        raise ValueError("channel_axis must be 0 (channels first) or 1 (frames first).")
    if not isinstance(samples, np.ndarray):
        raise ValueError("Audio samples must be a NumPy array.")
    if samples.ndim not in (1, 2):
        raise ValueError(f"Unsupported audio shape: {samples.shape}.")
    if samples.size == 0:
        raise ValueError("Audio must contain at least one sample.")
    if samples.ndim == 2 and channel_axis == 0:
        samples = samples.T

    kind = samples.dtype.kind
    if kind in ("i", "u"):
        midpoint = 1 << (samples.dtype.itemsize * 8 - 1)
        offset = midpoint if kind == "u" else 0
        scaled = (samples.astype(np.float64) - float(offset)) / float(midpoint)
    elif kind == "f":
        if not np.all(np.isfinite(samples)):
            raise ValueError("Audio samples must be finite.")
        scaled = np.clip(samples, -1.0, 1.0)
    else:
        raise ValueError(f"Unsupported audio dtype: {samples.dtype}.")

    dtype = np.float64 if portable else np.float32
    mono: CanonicalSamples = (
        _to_mono(np.asarray(scaled, dtype=np.float64))
        if portable
        else _to_mono(np.asarray(scaled, dtype=np.float32))
    )
    frame_count = samples.shape[0]
    if source_rate != CANONICAL_SAMPLE_RATE:
        from soxr import resample

        length = (frame_count * CANONICAL_SAMPLE_RATE + source_rate - 1) // source_rate
        resampled = resample(
            mono,
            source_rate,
            CANONICAL_SAMPLE_RATE,
            quality="soxr_vhq" if portable else "soxr_hq",
        )
        if resampled.size < length:
            resampled = np.pad(resampled, (0, length - resampled.size))
        mono = cast(CanonicalSamples, np.asarray(resampled[:length], dtype=dtype))
        np.clip(mono, -1.0, 1.0, out=mono)

    return CanonicalAudio(mono, CANONICAL_SAMPLE_RATE, source_rate, frame_count / source_rate)


class AudioIntegrityError(OSError):
    """Raised when a path contains metadata in place of audio bytes."""


class AudioDecodeError(OSError):
    """Raised when one otherwise regular media file cannot be decoded locally."""


def _normalize_audio(audiofile: NDArray[np.float32]) -> NDArray[np.float32]:
    """Normalizes an audio buffer to the range [-1, 1]."""
    if audiofile.size == 0:
        return audiofile
    max_abs_value = float(np.max(np.abs(audiofile)))
    if max_abs_value == 0:
        return np.zeros_like(audiofile)
    return audiofile / max_abs_value


def _to_mono[Precision: (np.float32, np.float64)](
    audiofile: NDArray[Precision],
) -> NDArray[Precision]:
    """Converts multi-channel audio to mono while preserving sample order."""
    if audiofile.ndim == 1:
        return audiofile

    if audiofile.ndim == 2:
        # `soundfile` returns shape `(frames, channels)`.
        if audiofile.shape[1] == 0:
            return np.array([], dtype=audiofile.dtype)
        mixed = np.mean(audiofile, axis=1, dtype=audiofile.dtype)
        return np.asarray(mixed, dtype=audiofile.dtype)

    raise OSError(f"Unsupported audio shape: {audiofile.shape}")


def _prepare_audio_buffer(raw_audio: NDArray[np.float32]) -> NDArray[np.float32]:
    """Normalizes and validates decoded audio samples for downstream DSP."""
    prepared = np.asarray(raw_audio, dtype=np.float32)
    prepared = np.nan_to_num(prepared, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    prepared = _to_mono(prepared)
    if prepared.size == 0:
        raise OSError("Audio file contains no samples.")
    return _normalize_audio(prepared)


def reject_git_lfs_pointer(path: Path) -> None:
    """Raises AudioIntegrityError when the file holds a Git LFS pointer instead of audio."""
    with path.open("rb") as audio_file:
        if audio_file.read(len(_GIT_LFS_POINTER_PREFIX)) == _GIT_LFS_POINTER_PREFIX:
            raise AudioIntegrityError(
                f"Audio file is an unmaterialized Git LFS pointer: {path}. "
                "Install Git LFS, then run `git lfs pull` and `git lfs checkout` "
                "in the dataset checkout."
            )


def read_audio_file(
    file_path: str,
    *,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
    audio_read_config: AudioReadConfig | None = None,
) -> tuple[NDArray[np.float32], int]:
    """Reads an audio file (or segment) and normalizes amplitude to [-1, 1].

    Args:
        file_path: Path to the audio file.

    Returns:
        A tuple of `(audio_samples, sample_rate)`.
    """
    if start_seconds is not None and start_seconds < 0.0:
        raise ValueError("start_seconds must be >= 0")
    if duration_seconds is not None and duration_seconds <= 0.0:
        raise ValueError("duration_seconds must be > 0")

    active_config = audio_read_config if audio_read_config is not None else AudioReadConfig()
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    if not path.is_file():
        raise OSError(f"Path is not a regular file: {file_path}")
    reject_git_lfs_pointer(path)

    logger.debug("Starting to read audio file.")
    last_error: Exception | None = None
    for attempt in range(active_config.max_retries):
        logger.debug(msg=f"Attempt {attempt + 1} to read audio file using librosa.")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module="librosa")
                audiofile, current_sample_rate = librosa.load(
                    str(path),
                    sr=None,
                    offset=float(start_seconds or 0.0),
                    duration=(float(duration_seconds) if duration_seconds is not None else None),
                )
            normalized_audio = _prepare_audio_buffer(np.asarray(audiofile, dtype=np.float32))

            logger.debug("Successfully read audio file using librosa.")
            return normalized_audio, int(current_sample_rate)

        except Exception as err:
            last_error = err
            logger.warning("Librosa failed to read audio file (%s).", type(err).__name__)

            # Segment reads rely on librosa offset/duration.
            if start_seconds is not None or duration_seconds is not None:
                if attempt < active_config.max_retries - 1:
                    logger.info(
                        msg=(
                            "Retrying with librosa in "
                            f"{active_config.retry_delay_seconds} seconds..."
                        )
                    )
                    time.sleep(active_config.retry_delay_seconds)
                    continue
                raise

            logger.warning(msg="Falling back to soundfile...")
            try:
                with sf.SoundFile(str(path)) as sound_file:
                    raw_audio = np.asarray(sound_file.read(dtype="float32"), dtype=np.float32)
                    current_sample_rate = int(sound_file.samplerate)
                normalized_audio = _prepare_audio_buffer(raw_audio)

                logger.debug("Successfully read audio file using soundfile.")
                return normalized_audio, current_sample_rate

            except Exception as err:
                last_error = err
                logger.warning("Soundfile also failed (%s).", type(err).__name__)
                if attempt < active_config.max_retries - 1:
                    logger.info(
                        msg=(
                            "Retrying with librosa in "
                            f"{active_config.retry_delay_seconds} seconds..."
                        )
                    )
                    time.sleep(active_config.retry_delay_seconds)

    logger.error("Failed to read audio file after %d retries.", active_config.max_retries)
    error = AudioDecodeError(f"Error reading {file_path}")
    if last_error is None:
        raise error
    raise error from last_error
