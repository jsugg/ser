"""Scoring of one configuration on one dataset: protocol 4.3, 7 and 8.1, exact rationals.

Pure. Everything is a ``Fraction``; rounding happens only in ``canonical_json``. One
``Tally`` per resampling unit lets the bootstrap sum units without rescoring a row.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import floor
from typing import Final

from ser._internal.bench import canonical_json
from ser._internal.bench.contracts import PredictionRow

_SUM_TOLERANCE: Final = Fraction(1, 10_000)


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
        return self.combine(((self, 1), (other, 1)))

    @staticmethod
    def combine(weighted_tallies: Iterable[tuple[Tally, int]]) -> Tally:
        """Sum tallies with the multiplicities of their resampling units."""
        confusion: Counter[tuple[str, str]] = Counter()
        bin_count: Counter[int] = Counter()
        bin_correct: Counter[int] = Counter()
        bin_confidence: defaultdict[int, Fraction] = defaultdict(Fraction)
        out_of_set_mass = Fraction(0)
        n_valid = 0
        for counts, weight in weighted_tallies:
            for pair, count in counts.confusion.items():
                confusion[pair] += count * weight
            for index, count in counts.bin_count.items():
                bin_count[index] += count * weight
            for index, correct in counts.bin_correct.items():
                bin_correct[index] += correct * weight
            for index, confidence in counts.bin_confidence.items():
                bin_confidence[index] += confidence * weight
            out_of_set_mass += counts.out_of_set_mass * weight
            n_valid += counts.n_valid * weight
        return Tally(confusion, bin_count, bin_correct, bin_confidence, out_of_set_mass, n_valid)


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
    return tuple(sorted(set(dataset_labels).intersection(model_labels, test_labels)))


def ece_bin(confidence: Fraction) -> int:
    """``min(10, ⌊10·c⌋ + 1)``: ``ece_bin(Fraction("0.6")) == 7``."""
    return min(10, floor(10 * confidence) + 1)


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
    failed = RowScore(true_label, None, None, None)
    probabilities = observed["probabilities"]
    if (
        observed["outcome"] != "returned"
        or observed["status"] != "ok"
        or not probabilities
        or probabilities.keys() != set(model_labels)
    ):
        return failed

    values = {
        label: canonical_json.parse_probability(text) for label, text in probabilities.items()
    }
    zero = Fraction(0)
    if min(values.values()) < 0 or abs(sum(values.values(), zero) - 1) > _SUM_TOLERANCE:
        return failed
    in_set = {label: values.get(label, zero) for label in scored}
    mass = sum(in_set.values(), zero)
    if mass == 0:
        return failed
    prediction = min(in_set, key=lambda label: (-in_set[label], label))
    return RowScore(true_label, prediction, in_set[prediction] / mass, 1 - mass)


def tally(rows: Iterable[RowScore], scored: Sequence[str]) -> Tally:
    """Counts of ``rows`` (all with true label in ``scored``)."""
    labels = set(scored)
    confusion: Counter[tuple[str, str]] = Counter()
    bin_count: Counter[int] = Counter()
    bin_correct: Counter[int] = Counter()
    bin_confidence: defaultdict[int, Fraction] = defaultdict(Fraction)
    out_of_set_mass = Fraction(0)
    n_valid = 0
    for row in rows:
        if row.true_label not in labels:
            raise ValueError("true label is outside the scored set")
        if row.prediction is None:
            confusion[row.true_label, "no_prediction"] += 1
            continue
        if row.prediction not in labels or row.confidence is None or row.out_of_set_mass is None:
            raise ValueError("invalid scored prediction")
        confusion[row.true_label, row.prediction] += 1
        index = ece_bin(row.confidence)
        bin_count[index] += 1
        bin_correct[index] += row.prediction == row.true_label
        bin_confidence[index] += row.confidence
        out_of_set_mass += row.out_of_set_mass
        n_valid += 1
    return Tally(confusion, bin_count, bin_correct, bin_confidence, out_of_set_mass, n_valid)


def compute_metrics(counts: Tally, scored: Sequence[str]) -> DatasetMetrics | None:
    """8.1 over ``counts``; ``None`` when it has no row.

    The confusion columns stay ``scored`` plus ``no_prediction``. A true label of
    ``scored`` with no row in ``counts`` is left out of UAR, macro-F1 and ``k`` (only
    possible on a bootstrap resample, 8.3): two ``angry`` rows predicted ``angry`` and
    ``happy`` with no ``happy`` row give UAR 1/2. ``ece`` is ``None`` when ``N' = 0``.
    """
    labels = tuple(scored)
    columns = (*labels, "no_prediction")
    confusion = tuple(
        tuple(counts.confusion.get((label, prediction), 0) for prediction in columns)
        for label in labels
    )
    supports = tuple(map(sum, confusion))
    n_rows = sum(supports)
    if not n_rows:
        return None

    per_class = []
    n_correct = 0
    for i, (label, support) in enumerate(zip(labels, supports, strict=True)):
        if not support:
            continue
        correct = confusion[i][i]
        n_predicted = sum(row[i] for row in confusion)
        n_correct += correct
        per_class.append(
            PerClassValues(
                label,
                support,
                Fraction(correct, support),
                Fraction(correct, n_predicted) if n_predicted else Fraction(0),
                Fraction(2 * correct, support + n_predicted),
            )
        )

    bins = []
    calibration_error = Fraction(0)
    for index in range(1, 11):
        count = counts.bin_count.get(index, 0)
        if not count:
            bins.append(BinValues(index, 0, None, None))
            continue
        correct = counts.bin_correct.get(index, 0)
        confidence_sum = counts.bin_confidence[index]
        calibration_error += abs(correct - confidence_sum)
        bins.append(BinValues(index, count, Fraction(correct, count), confidence_sum / count))

    n_valid = counts.n_valid
    return DatasetMetrics(
        scored=labels,
        n_rows=n_rows,
        n_failed=n_rows - n_valid,
        coverage=Fraction(n_valid, n_rows),
        mean_out_of_set_mass=counts.out_of_set_mass / n_valid if n_valid else None,
        uar=sum((c.recall for c in per_class), Fraction(0)) / len(per_class),
        macro_f1=sum((c.f1 for c in per_class), Fraction(0)) / len(per_class),
        accuracy=Fraction(n_correct, n_rows),
        ece=calibration_error / n_valid if n_valid else None,
        per_class=tuple(per_class),
        confusion=confusion,
        bins=tuple(bins),
    )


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
