"""Preprocessing contract ``ser-preproc-v1`` (protocol 2.1) and ``pcm16k-s16le-v1`` (2.3).

The only module that decodes or resamples audio. It does not use SER's
``to_canonical_audio``, which works in float32 and clips before mixing; 2.1 requires
float64, a channel mean and no clipping until the hash.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ser._internal.bench.contracts import Codec, Decoder, Preprocessing, Resampler, Segment
from ser._internal.bench.errors import NOT_IMPLEMENTED


@dataclass(frozen=True, slots=True)
class DecodedAudio:
    """Steps 1 to 3: mono float64 at the file's own rate."""

    samples: NDArray[np.float64]
    sample_rate_hz: int


def installed_codecs() -> tuple[Codec, Codec]:
    """Name, version and native library versions of the installed decoder and resampler.

    Decoder: ``soundfile`` with ``soundfile.__version__`` and component ``libsndfile``
    from ``soundfile.__libsndfile_version__``. Resampler: ``librosa`` with
    ``librosa.__version__`` and component ``soxr`` from ``soxr.__version__``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def check_environment(preprocessing: Preprocessing) -> None:
    """Installed decoder and resampler equal the pinned ones, components included.

    The decoder and resampler ``options`` must equal ``DECODER_OPTIONS`` and
    ``RESAMPLER_OPTIONS``. The platform is not pinned: the per-row 16 kHz hash check
    guards any platform difference that changes audio.

    Raises:
        EnvironmentMismatchError: Any difference.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def decode_mono(path: Path, segment: Segment | None, decoder: Decoder) -> DecodedAudio:
    """Steps 1 to 3: decode, cut ``[start, end)``, mean of channels, all in float64.

    Decodes with ``soundfile.read(path, **decoder["options"])``, i.e. ``always_2d=True``
    and ``dtype="float64"``; frames are the first axis and the mean is over axis 1.

    Raises:
        ValueError: Decode fails, bounds are outside ``0 ≤ start < end ≤ frames``, no
            frames, or a non-finite sample (the bundle builder marks it
            ``decode_invalid``; the harness never sees such a scored row).
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def resample_16k(audio: DecodedAudio, resampler: Resampler) -> NDArray[np.float64]:
    """Step 4 with every pinned option; a 16 kHz input is returned unchanged."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def pcm16k_sha256(samples_16k: NDArray[np.float64]) -> str:
    """Clip to [-1, 1], times 32767, round half to even, int16 little-endian, SHA-256."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "DecodedAudio",
    "check_environment",
    "decode_mono",
    "installed_codecs",
    "pcm16k_sha256",
    "resample_16k",
]
