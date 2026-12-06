"""Preprocessing contract ``ser-preproc-v1`` (protocol 2.1) and ``pcm16k-s16le-v1`` (2.3).

The only module that decodes or resamples audio. It does not use SER's
``to_canonical_audio``, which works in float32 and clips before mixing; 2.1 requires
float64, a channel mean and no clipping until the hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

from ser._internal.bench.contracts import (
    DECODER_NAME,
    DECODER_OPTIONS,
    RESAMPLER_NAME,
    RESAMPLER_OPTIONS,
    TARGET_SAMPLE_RATE_HZ,
    Codec,
    Decoder,
    Preprocessing,
    Resampler,
    Segment,
)
from ser._internal.bench.errors import EnvironmentMismatchError
from ser._internal.utils.numerical import import_numerical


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
    import soundfile
    import soxr

    librosa = import_numerical("librosa")
    return (
        {
            "name": DECODER_NAME,
            "version": soundfile.__version__,
            "components": {"libsndfile": soundfile.__libsndfile_version__},
        },
        {
            "name": RESAMPLER_NAME,
            "version": librosa.__version__,
            "components": {"soxr": soxr.__version__},
        },
    )


def _exact(value: object) -> str:
    """Equality that tells ``true`` from ``1`` and ``1`` from ``1.0``."""
    return json.dumps(value, sort_keys=True)


def check_environment(preprocessing: Preprocessing) -> None:
    """Installed decoder and resampler equal the pinned ones, components included.

    The decoder and resampler ``options`` must equal ``DECODER_OPTIONS`` and
    ``RESAMPLER_OPTIONS``. The platform is not pinned: the per-row 16 kHz hash check
    guards any platform difference that changes audio.

    Raises:
        EnvironmentMismatchError: Any difference.
    """
    decoder, resampler = installed_codecs()
    for pinned, installed, options in (
        (preprocessing["decoder"], decoder, DECODER_OPTIONS),
        (preprocessing["resampler"], resampler, RESAMPLER_OPTIONS),
    ):
        stated = {key: value for key, value in pinned.items() if key != "options"}
        if _exact(stated) != _exact(installed) or _exact(pinned["options"]) != _exact(options):
            raise EnvironmentMismatchError()


def decode_mono(
    path: Path | BinaryIO, segment: Segment | None, decoder: Decoder | None = None
) -> DecodedAudio:
    """Steps 1 to 3: decode, cut ``[start, end)``, mean of channels, all in float64.

    ``path`` is a file or the bytes of one already read, as the run passes the bytes
    ``bundle.audio_bytes`` verified.

    Decodes with ``soundfile.read(path, **decoder["options"])``, i.e. ``always_2d=True``
    and ``dtype="float64"``; frames are the first axis and the mean is over axis 1.

    Raises:
        ValueError: Decode fails, bounds are outside ``0 ≤ start < end ≤ frames``, no
            frames, or a non-finite sample (the bundle builder marks it
            ``decode_invalid``; the harness never sees such a scored row).
    """
    import soundfile

    options: dict[str, Any] = dict(DECODER_OPTIONS if decoder is None else decoder["options"])
    try:
        frames, rate = soundfile.read(path, **options)
    except (OSError, RuntimeError, ValueError):
        raise ValueError("the file does not decode") from None
    if segment is not None:
        start, end = segment["start"], segment["end"]
        if any(type(bound) not in (int, float) for bound in (start, end)):
            raise ValueError("a segment bound is not a number")
        if not 0 <= start < end <= len(frames):
            raise ValueError("the segment is outside the decoded frames")
        if start != int(start) or end != int(end):
            raise ValueError("a segment bound is not an integer")
        frames = frames[int(start) : int(end)]
    if len(frames) == 0:
        raise ValueError("the audio has no frames")
    if not np.isfinite(frames).all():
        raise ValueError("the audio has a non-finite sample")
    with np.errstate(over="ignore", invalid="ignore"):
        mono = frames.mean(axis=1)
    for row in np.flatnonzero(~np.isfinite(mono)):
        exact = sum(map(Fraction, frames[row].tolist()), Fraction(0)) / frames.shape[1]
        mono[row] = float(exact)
    return DecodedAudio(mono, int(rate))


def resample_16k(audio: DecodedAudio, resampler: Resampler | None = None) -> NDArray[np.float64]:
    """Step 4 with every pinned option; a 16 kHz input is returned unchanged."""
    if audio.sample_rate_hz == TARGET_SAMPLE_RATE_HZ:
        return audio.samples
    librosa = import_numerical("librosa")
    options: dict[str, Any] = dict(RESAMPLER_OPTIONS if resampler is None else resampler["options"])
    resampled: NDArray[np.float64] = librosa.resample(
        audio.samples, orig_sr=audio.sample_rate_hz, target_sr=TARGET_SAMPLE_RATE_HZ, **options
    )
    return resampled


def pcm16k_sha256(samples_16k: NDArray[np.float64]) -> str:
    """Clip to [-1, 1], times 32767, round half to even, int16 little-endian, SHA-256."""
    quantised = np.rint(np.clip(samples_16k, -1.0, 1.0) * 32767.0).astype("<i2")
    return hashlib.sha256(quantised.tobytes()).hexdigest()


__all__ = [
    "DecodedAudio",
    "check_environment",
    "decode_mono",
    "installed_codecs",
    "pcm16k_sha256",
    "resample_16k",
]
