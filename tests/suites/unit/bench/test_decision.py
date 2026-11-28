"""Acceptance (10.4) and selection arithmetic (10.5)."""

from __future__ import annotations

from fractions import Fraction

from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.decision import (
    LanguageValues,
    acceptance_language,
    beats,
    bonferroni_m,
    cost_order_key,
    familywise_levels,
    portuguese_status,
)


def _values(**changes: object) -> LanguageValues:
    base: dict[str, object] = {
        "language": "en",
        "uar": Fraction(2, 3),
        "chance": Fraction(1, 3),
        "comparator_uar": Fraction(1, 2),
        "ece": Fraction(1, 10),
        "n_failed": 0,
        "own_recordings_turns": 100,
        "model_flags_on_required": (),
    }
    base.update(changes)
    return LanguageValues(**base)  # type: ignore[arg-type]


@PENDING
def test_boundaries_compare_rounded_sides_exactly() -> None:
    result = acceptance_language(
        _values(uar=Fraction(6666665, 10**7) + Fraction(1, 10**9)), plan_present=True
    )
    assert result["uar"] == "0.666667"
    assert result["conditions"] == {
        "uar_vs_chance": True,
        "uar_vs_comparator": True,
        "ece": True,
        "no_failed_rows": True,
        "own_recordings": True,
    }


@PENDING
def test_without_a_plan_the_comparator_condition_fails() -> None:
    result = acceptance_language(_values(), plan_present=False)
    assert result["conditions"]["uar_vs_comparator"] is False
    assert result["comparator_uar"] == "0.500000"


@PENDING
def test_null_sides_fail() -> None:
    result = acceptance_language(
        _values(uar=None, ece=None, n_failed=None, own_recordings_turns=None), plan_present=True
    )
    assert result["conditions"] == {
        "uar_vs_chance": False,
        "uar_vs_comparator": False,
        "ece": False,
        "no_failed_rows": False,
        "own_recordings": False,
    }


@PENDING
def test_familywise_levels_and_m() -> None:
    assert familywise_levels(2) == (Fraction(1, 80), Fraction(79, 80))
    assert bonferroni_m(3, 2) == 6
    assert bonferroni_m(1, 2) == 1


@PENDING
def test_beats_needs_every_interval_and_one_strict_win() -> None:
    assert beats([(Fraction(1, 100), Fraction(1, 10)), (Fraction(-1, 100), Fraction(1, 10))])
    assert not beats([(Fraction(-1, 100), Fraction(1, 10)), (Fraction(-1, 100), Fraction(1, 10))])
    assert not beats([(Fraction(1, 100), Fraction(1, 10)), None])
    assert not beats([(Fraction(1, 100), Fraction(1, 10)), (Fraction(-2, 10), Fraction(-1, 10))])


@PENDING
def test_cost_order_and_portuguese_status() -> None:
    key = cost_order_key(
        {
            "artifact_sha256": "a" * 64,
            "p95_seconds_per_audio_second": "0.041000",
            "peak_memory_bytes": 7,
            "model_file_bytes": 9,
        }
    )
    assert key == (Fraction(41, 1000), 7, 9, "a" * 64)
    assert portuguese_status(None) == (None, None)
    assert portuguese_status(
        {
            "schema": "ser.bench.own-recordings/v1",
            "languages": [{"language": "pt", "status": "recorded", "turns": 12}],
        }
    ) == ("recorded", 12)
