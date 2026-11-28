"""Paired speaker-group bootstrap of protocol 8.3.

The draws depend only on the dataset id, so every model and baseline sees the same
resamples. The only numpy use in scoring is the generator; values stay ``Fraction``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser._internal.bench.scoring import Tally

DESCRIPTIVE_LEVELS: Final = (Fraction(1, 40), Fraction(39, 40))


def bootstrap_seed(dataset: str) -> int:
    """First 8 bytes, big-endian, of SHA-256 of ``"17:bootstrap:" + dataset``.

    ``bootstrap_seed("toy") == 4825966949488780857``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def draw_indices(dataset: str, n_units: int, *, resamples: int = 10_000) -> NDArray[np.int64]:
    """Shape ``(resamples, n_units)``: row ``b`` is
    ``Generator(PCG64(seed)).integers(0, n_units, size=n_units, dtype=int64)``, drawn
    in order ``b = 0 … resamples − 1`` from one generator."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def resample_values(
    unit_tallies: Sequence[Tally],
    indices: NDArray[np.int64],
    statistic: Callable[[Tally], Fraction | None],
) -> tuple[Fraction | None, ...]:
    """``statistic`` of the summed tallies of each resample's units, with repetition."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def linear_percentile(sorted_values: Sequence[Fraction], q: Fraction) -> Fraction:
    """``v_⌊h⌋ + (h − ⌊h⌋)·(v_⌈h⌉ − v_⌊h⌋)`` with ``h = q·(B − 1)``, exactly."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def interval(
    values: Sequence[Fraction | None], levels: tuple[Fraction, Fraction] = DESCRIPTIVE_LEVELS
) -> tuple[Fraction, Fraction] | None:
    """Both percentiles, or ``None`` (flag ``ci_undefined``) if any value is ``None``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "DESCRIPTIVE_LEVELS",
    "bootstrap_seed",
    "draw_indices",
    "interval",
    "linear_percentile",
    "resample_values",
]
