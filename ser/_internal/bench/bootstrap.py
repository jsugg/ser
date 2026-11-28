"""Paired speaker-group bootstrap of protocol 8.3.

The draws depend only on the dataset id, so every model and baseline sees the same
resamples. The only numpy use in scoring is the generator; values stay ``Fraction``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from fractions import Fraction
from hashlib import sha256
from math import ceil, floor
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ser._internal.bench.contracts import SPLIT_SEED
from ser._internal.bench.scoring import Tally

DESCRIPTIVE_LEVELS: Final = (Fraction(1, 40), Fraction(39, 40))


def bootstrap_seed(dataset: str) -> int:
    """First 8 bytes, big-endian, of SHA-256 of ``"17:bootstrap:" + dataset``.

    ``bootstrap_seed("toy") == 4825966949488780857``.
    """
    digest = sha256(f"{SPLIT_SEED}:bootstrap:{dataset}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def draw_indices(dataset: str, n_units: int, *, resamples: int = 10_000) -> NDArray[np.int64]:
    """Shape ``(resamples, n_units)``: row ``b`` is
    ``Generator(PCG64(seed)).integers(0, n_units, size=n_units, dtype=int64)``, drawn
    in order ``b = 0 … resamples − 1`` from one generator."""
    rng = np.random.Generator(np.random.PCG64(bootstrap_seed(dataset)))
    return rng.integers(0, n_units, size=(resamples, n_units), dtype=np.int64)


def resample_values(
    unit_tallies: Sequence[Tally],
    indices: NDArray[np.int64],
    statistic: Callable[[Tally], Fraction | None],
) -> tuple[Fraction | None, ...]:
    """``statistic`` of the summed tallies of each resample's units, with repetition."""
    return tuple(
        statistic(Tally.combine((unit_tallies[i], times) for i, times in Counter(draw).items()))
        for draw in indices
    )


def linear_percentile(sorted_values: Sequence[Fraction], q: Fraction) -> Fraction:
    """``v_⌊h⌋ + (h − ⌊h⌋)·(v_⌈h⌉ − v_⌊h⌋)`` with ``h = q·(B − 1)``, exactly."""
    h = q * (len(sorted_values) - 1)
    lower, upper = floor(h), ceil(h)
    return sorted_values[lower] + (h - lower) * (sorted_values[upper] - sorted_values[lower])


def interval(
    values: Sequence[Fraction | None], levels: tuple[Fraction, Fraction] = DESCRIPTIVE_LEVELS
) -> tuple[Fraction, Fraction] | None:
    """Both percentiles, or ``None`` (flag ``ci_undefined``) if any value is ``None``."""
    defined = sorted(value for value in values if value is not None)
    if not defined or len(defined) != len(values):
        return None
    return linear_percentile(defined, levels[0]), linear_percentile(defined, levels[1])


__all__ = [
    "DESCRIPTIVE_LEVELS",
    "bootstrap_seed",
    "draw_indices",
    "interval",
    "linear_percentile",
    "resample_values",
]
