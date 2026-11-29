"""Generated audio for the contract suite: tones, noise, silence, a voiced mix, WAV files.

The generators match the unit suite's stand-ins sample for sample, so the near-tie
input of ``test_u04_determinism.py`` keeps its documented hash.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

CANONICAL_RATE_HZ = 16_000


def _scale_to_rms(signal: NDArray[np.float64], rms_dbfs: float) -> NDArray[np.float32]:
    rms = float(np.sqrt(np.mean(np.square(signal)))) if signal.size else 0.0
    if rms == 0.0:
        return signal.astype(np.float32)
    scaled: NDArray[np.float64] = signal * (10.0 ** (rms_dbfs / 20.0) / rms)
    return scaled.astype(np.float32)


def tone(seconds: float, *, sample_rate_hz: int = CANONICAL_RATE_HZ) -> NDArray[np.float32]:
    """Two tones below 3.5 kHz with a slow envelope, at -20 dBFS RMS."""
    t = np.arange(round(seconds * sample_rate_hz), dtype=np.float64) / sample_rate_hz
    signal = np.sin(2 * np.pi * 220.0 * t) + 0.5 * np.sin(2 * np.pi * 1330.0 * t)
    signal *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t)
    return _scale_to_rms(signal, -20.0)


def noise(seconds: float, *, seed: int = 0) -> NDArray[np.float32]:
    """Seeded white noise at 16 kHz and -20 dBFS RMS."""
    signal = np.random.default_rng(seed).standard_normal(round(seconds * CANONICAL_RATE_HZ))
    return _scale_to_rms(signal, -20.0)


def silence(seconds: float, *, sample_rate_hz: int = CANONICAL_RATE_HZ) -> NDArray[np.float32]:
    return np.zeros(round(seconds * sample_rate_hz), dtype=np.float32)


def voiced(seconds: float, *, seed: int) -> NDArray[np.float32]:
    """A harmonic voice-like signal at 16 kHz with a syllable envelope and seeded noise."""
    t = np.arange(round(seconds * CANONICAL_RATE_HZ), dtype=np.float64) / CANONICAL_RATE_HZ
    phase = 2 * np.pi * (117 * t + 2 * np.sin(2 * np.pi * 1.3 * t))
    harmonics = sum(np.sin(k * phase) / k * (1 + 0.4 * np.sin(k * 0.65 * t)) for k in range(1, 19))
    envelope = np.maximum(0, np.sin(2 * np.pi * (3 + seed / 4) * t)) ** 2
    signal = harmonics * envelope + np.random.default_rng(seed).normal(0, 0.045, len(t))
    return np.asarray(0.24 * signal / np.max(np.abs(signal)), dtype=np.float32)


def mix(
    first: NDArray[np.float32], second: NDArray[np.float32], weight: float
) -> NDArray[np.float32]:
    """``(1 - weight) * first + weight * second``, computed in float64."""
    mixed = (1 - weight) * first.astype(np.float64) + weight * second.astype(np.float64)
    return np.asarray(mixed, dtype=np.float32)


def write_wav(
    path: Path,
    samples: NDArray[np.float32],
    *,
    sample_rate_hz: int = CANONICAL_RATE_HZ,
    subtype: str = "FLOAT",
) -> Path:
    """Writes samples (frames x channels for multi-channel) to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sample_rate_hz, subtype=subtype, format="WAV")
    return path
