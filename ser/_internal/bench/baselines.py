"""The analytic baselines of protocol 9: ``chance`` and ``majority``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ser._internal.bench.errors import NOT_IMPLEMENTED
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
    raise NotImplementedError(NOT_IMPLEMENTED)


def majority_label(counts: Mapping[str, int], scored: Sequence[str]) -> str:
    """Label of ``scored`` with most rows in ``counts``; ties to code-point first."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def majority_rows(true_labels: Sequence[str], label: str) -> tuple[RowScore, ...]:
    """One row per true label, predicting ``label`` with confidence 1 and out-of-set mass 0."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["ChanceValues", "chance_values", "majority_label", "majority_rows"]
