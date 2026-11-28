"""The draw population of protocol 8.3 is fixed by the ledger, whatever a model's labels."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from ser._internal.bench.bootstrap import interval, resample_values
from ser._internal.bench.scoring import RowScore, Tally, compute_metrics, tally

SCORED = ("angry", "happy")


def _uar(counts: Tally) -> Fraction | None:
    metrics = compute_metrics(counts, SCORED)
    return None if metrics is None else metrics.uar


def _units() -> list[Tally]:
    """Two units with rows in ``K`` and a third whose only true label is outside ``K``.

    The third unit's rows are not scored for this model, so its tally is empty, but it
    stays a unit of the population.
    """
    angry = RowScore("angry", "angry", Fraction(9, 10), Fraction(0))
    happy = RowScore("happy", "angry", Fraction(6, 10), Fraction(0))
    return [tally([angry, happy], SCORED), tally([happy], SCORED), tally([], SCORED)]


def test_a_draw_of_units_without_scored_rows_has_no_value() -> None:
    values = resample_values(_units(), np.array([[0, 1, 2], [2, 2, 2]], dtype=np.int64), _uar)
    assert values[0] == Fraction(1, 2)
    assert values[1] is None
    assert interval(values) is None


def test_units_without_scored_rows_still_shift_the_draws() -> None:
    with_empty = resample_values(_units(), np.array([[0, 2, 2]], dtype=np.int64), _uar)
    assert with_empty == (Fraction(1, 2),)


def test_paired_differences_keep_repeated_units_and_sort_before_interpolation() -> None:
    units_a = _units()
    units_b = [units_a[1], units_a[0], units_a[2]]
    draws = np.array([[0, 0, 2], [1, 1, 2], [0, 1, 2]], dtype=np.int64)
    values_a = resample_values(units_a, draws, _uar)
    values_b = resample_values(units_b, draws, _uar)
    assert values_a == (Fraction(1, 2), Fraction(0), Fraction(1, 2))
    assert values_b == (Fraction(0), Fraction(1, 2), Fraction(1, 2))
    differences = [
        a - b for a, b in zip(values_a, values_b, strict=True) if a is not None and b is not None
    ]
    assert interval(differences) == (
        Fraction(-19, 40),
        Fraction(19, 40),
    )


def test_repeating_a_nonempty_unit_changes_the_metric() -> None:
    correct = RowScore("angry", "angry", Fraction(1), Fraction(0))
    wrong = RowScore("angry", "happy", Fraction(1), Fraction(0))
    units = [tally([correct], SCORED), tally([wrong], SCORED)]
    assert resample_values(units, np.array([[0, 0, 1]], dtype=np.int64), _uar) == (Fraction(2, 3),)
