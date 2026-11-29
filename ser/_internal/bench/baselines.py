"""The analytic baselines of protocol 9: ``chance`` and ``majority``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ser._internal.bench.scoring import PerClassValues, RowScore


@dataclass(frozen=True, slots=True)
class ChanceValues:
    """Expectations under uniform guessing; every other 8.2 field is null (8.5)."""

    uar: Fraction
    macro_f1: Fraction
    accuracy: Fraction
    per_class: tuple[PerClassValues, ...]


def chance_values(supports: Mapping[str, int], scored: Sequence[str]) -> ChanceValues:
    """``UAR = accuracy = 1/k``; per class recall ``1/k``, precision ``π_a``; macro-F1 of
    the expected confusion matrix. Toy: macro-F1 208/627."""
    recall = Fraction(1, len(scored))
    total = sum(supports[label] for label in scored)
    per_class = []
    for label in scored:
        support = supports[label]
        precision = Fraction(support, total)
        per_class.append(
            PerClassValues(
                label, support, recall, precision, 2 * precision * recall / (precision + recall)
            )
        )
    macro_f1 = sum((c.f1 for c in per_class), Fraction(0)) / len(scored)
    return ChanceValues(recall, macro_f1, recall, tuple(per_class))


def majority_label(counts: Mapping[str, int], scored: Sequence[str]) -> str:
    """Label of ``scored`` with most rows in ``counts``; ties to code-point first."""
    return min(scored, key=lambda label: (-counts.get(label, 0), label))


def majority_rows(true_labels: Sequence[str], label: str) -> tuple[RowScore, ...]:
    """One row per true label, predicting ``label`` with confidence 1 and out-of-set mass 0."""
    return tuple(
        RowScore(true_label, label, Fraction(1), Fraction(0)) for true_label in true_labels
    )


__all__ = ["ChanceValues", "chance_values", "majority_label", "majority_rows"]
