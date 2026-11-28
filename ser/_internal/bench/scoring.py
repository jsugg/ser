"""Scoring of one configuration on one dataset: protocol 4.3, 7 and 8.1, exact rationals.

Pure. Everything is a ``Fraction``; rounding happens only in ``canonical_json``. One
``Tally`` per resampling unit lets the bootstrap sum units without rescoring a row.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ser._internal.bench.contracts import PredictionRow
from ser._internal.bench.errors import NOT_IMPLEMENTED


@dataclass(frozen=True, slots=True)
class RowScore:
    """A scored row: ``prediction`` and ``confidence`` are ``None`` for a failed row."""

    true_label: str
    prediction: str | None
    confidence: Fraction | None
    out_of_set_mass: Fraction | None


@dataclass(frozen=True, slots=True)
class Tally:
    """Integer counts and exact sums sufficient for every 8.1 metric.

    ``confusion[(a, b)]`` counts rows with true ``a`` and prediction ``b``, where ``b``
    is a label of ``K`` or ``"no_prediction"``. Bins are indexed 1 to 10.
    """

    confusion: Mapping[tuple[str, str], int]
    bin_count: Mapping[int, int]
    bin_correct: Mapping[int, int]
    bin_confidence: Mapping[int, Fraction]
    out_of_set_mass: Fraction
    n_valid: int

    def __add__(self, other: Tally) -> Tally:
        raise NotImplementedError(NOT_IMPLEMENTED)


@dataclass(frozen=True, slots=True)
class PerClassValues:
    label: str
    support: int
    recall: Fraction
    precision: Fraction
    f1: Fraction


@dataclass(frozen=True, slots=True)
class BinValues:
    bin: int
    count: int
    accuracy: Fraction | None
    confidence: Fraction | None


@dataclass(frozen=True, slots=True)
class DatasetMetrics:
    """8.1 values over ``scored`` (``K``) for one configuration; absent only if ``N = 0``."""

    scored: tuple[str, ...]
    n_rows: int
    n_failed: int
    coverage: Fraction
    mean_out_of_set_mass: Fraction | None
    uar: Fraction
    macro_f1: Fraction
    accuracy: Fraction
    ece: Fraction | None
    per_class: tuple[PerClassValues, ...]
    confusion: tuple[tuple[int, ...], ...]
    bins: tuple[BinValues, ...]


def scored_labels(
    dataset_labels: Sequence[str], model_labels: Sequence[str], test_labels: Iterable[str]
) -> tuple[str, ...]:
    """``K = S_d ∩ M_m`` reduced to labels with a test row, in code-point order."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def ece_bin(confidence: Fraction) -> int:
    """``min(10, ⌊10·c⌋ + 1)``: ``ece_bin(Fraction("0.6")) == 7``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def score_row(
    true_label: str, observed: PredictionRow, model_labels: Sequence[str], scored: Sequence[str]
) -> RowScore:
    """Applies 4.3 to one archived observation.

    A row fails if ``outcome`` is not ``returned``, ``status`` is not ``ok``, the
    vector's keys are not exactly ``model_labels`` (an empty vector included), a value
    is negative, ``|Σq − 1| > 10^-4``, or ``Σ_K q = 0``. Otherwise ``p = q / Σ_K q`` and
    the argmax over ``K`` breaks ties by code-point order. Probabilities are read with
    ``parse_probability``. ``scored`` may hold labels outside ``model_labels`` whenever
    a configuration is scored on a label set its artifact does not cover: ``fast@16k``
    and ``fast@native`` on the model's ``K`` (protocol 9) and ``fast@16k`` on ``K*_d``
    for U11. After the vector is checked against ``model_labels``, such a label has
    ``q = 0``, so it counts in ``K``'s denominators and is never predicted; nothing is
    added to the archive.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def tally(rows: Iterable[RowScore], scored: Sequence[str]) -> Tally:
    """Counts of ``rows`` (all with true label in ``scored``)."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def compute_metrics(counts: Tally, scored: Sequence[str]) -> DatasetMetrics | None:
    """8.1 over ``counts``; ``None`` when it has no row.

    The confusion columns stay ``scored`` plus ``no_prediction``. A true label of
    ``scored`` with no row in ``counts`` is left out of UAR, macro-F1 and ``k`` (only
    possible on a bootstrap resample, 8.3): two ``angry`` rows predicted ``angry`` and
    ``happy`` with no ``happy`` row give UAR 1/2. ``ece`` is ``None`` when ``N' = 0``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "BinValues",
    "DatasetMetrics",
    "PerClassValues",
    "RowScore",
    "Tally",
    "compute_metrics",
    "ece_bin",
    "score_row",
    "scored_labels",
    "tally",
]
