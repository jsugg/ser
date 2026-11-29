"""Generated clips: band-limited noise with a speech-like amplitude envelope. No real speech."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SAMPLE_RATE_HZ = 16_000
DURATIONS_S: tuple[float, ...] = (2.0, 5.0, 10.0, 30.0)
_BAND_HZ = (100.0, 4_000.0)


def _lowpassed(rng: np.random.Generator, count: int, cutoff_hz: float) -> NDArray[np.float64]:
    spectrum = np.fft.rfft(rng.standard_normal(count))
    freqs = np.fft.rfftfreq(count, 1.0 / SAMPLE_RATE_HZ)
    spectrum[freqs > cutoff_hz] = 0.0
    out: NDArray[np.float64] = np.fft.irfft(spectrum, count)
    return out


def make_clip(
    seconds: float, *, seed: int = 0, rms_dbfs: float = -20.0, pcm16: bool = False
) -> NDArray[np.float32]:
    """Mono float32 clip at 16 kHz.

    The carrier is noise limited to 100-4000 Hz. The envelope combines syllable-rate
    modulation (about 4 Hz) with phrase-rate gating (about 0.5 Hz), so the clip has
    pauses and bursts like running speech.
    """
    count = round(seconds * SAMPLE_RATE_HZ)
    if count <= 0:
        raise ValueError("seconds must be positive")
    rng = np.random.default_rng(seed)
    carrier = np.fft.rfft(rng.standard_normal(count))
    freqs = np.fft.rfftfreq(count, 1.0 / SAMPLE_RATE_HZ)
    carrier[(freqs < _BAND_HZ[0]) | (freqs > _BAND_HZ[1])] = 0.0
    signal = np.fft.irfft(carrier, count)
    syllable = np.abs(_lowpassed(rng, count, 4.0))
    syllable /= float(syllable.max()) or 1.0
    phrase = _lowpassed(rng, count, 0.5)
    phrase = (phrase - phrase.min()) / (float(np.ptp(phrase)) or 1.0)
    gate = np.clip((phrase - 0.25) * 4.0, 0.0, 1.0)
    shaped = signal * (0.1 + 0.9 * syllable) * (0.05 + 0.95 * gate)
    rms = float(np.sqrt(np.mean(np.square(shaped))))
    scaled = shaped * (10.0 ** (rms_dbfs / 20.0) / rms) if rms > 0 else shaped
    if pcm16:
        pcm = np.clip(np.rint(scaled * 32768), -32768, 32767).astype("<i2")
        decoded: NDArray[np.float32] = pcm.astype(np.float32)
        decoded /= np.float32(32768)
        return decoded
    out: NDArray[np.float32] = np.clip(scaled, -1.0, 1.0).astype(np.float32)
    return out
