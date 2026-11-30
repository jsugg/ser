"""Seeded PCM inputs shared by the version 3 fixture and its verifier."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

RATES = (8000, 16000, 22050, 44100, 48000)


def pcm_sha256(samples: NDArray[np.int16]) -> str:
    return hashlib.sha256(samples.astype("<i2", copy=False).tobytes()).hexdigest()


def signals() -> Iterator[tuple[str, int, int, NDArray[np.int16]]]:
    for rate in RATES:
        time = np.arange(3 * rate, dtype=np.float64) / rate
        envelope = 1 + 0.2 * np.sin(2 * np.pi * 5 * time)
        for seed in range(4):
            rng = np.random.default_rng(seed)
            signal = rng.normal(0, 0.05 if seed == 3 else 0.003, time.size)
            if seed < 3:
                frequencies = (170 + 20 * seed, 340 + 40 * seed, 1210, 2900)
                amplitudes = (0.2, 0.1, 0.05, 0.03)
                tones = sum(
                    a * np.sin(2 * np.pi * f * time)
                    for f, a in zip(frequencies, amplitudes, strict=True)
                )
                signal += envelope * tones
            pcm = np.clip(np.rint(signal * 32768), -32768, 32767).astype("<i2")
            label = "noise" if seed == 3 else f"tonal-{seed}"
            yield f"{rate}-{label}", rate, seed, pcm
