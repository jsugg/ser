"""Acceptance (10.4) and selection arithmetic (10.5)."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from tests.suites.unit.bench import _runs

from ser._internal.bench import canonical_json
from ser._internal.bench.contracts import SelectionPlan
from ser._internal.bench.decision import (
    LanguageValues,
    RunIdentity,
    acceptance_language,
    beats,
    bonferroni_m,
    check_plan,
    check_plan_against_run,
    cost_order_key,
    familywise_levels,
    portuguese_recorded,
    portuguese_status,
    required_contrast_count,
)
from ser._internal.bench.errors import PlanError

EXAMPLES = Path(__file__).parent / "fixtures" / "examples"


@pytest.fixture(autouse=True)
def _decimal_formatters(monkeypatch: pytest.MonkeyPatch) -> None:
    def format_decimal(value: Fraction) -> str:
        return format(value, ".6f")

    monkeypatch.setattr(canonical_json, "format_decimal", format_decimal)
    monkeypatch.setattr(
        canonical_json, "round_half_even", lambda value: Fraction(format_decimal(value))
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


def test_acceptance_rounds_the_computed_threshold_not_its_inputs() -> None:
    result = acceptance_language(
        _values(
            uar=Fraction("0.6666675"),
            chance=Fraction("0.3333344"),
            comparator_uar=Fraction("0.5666685"),
            ece=Fraction("0.1000005"),
        ),
        plan_present=True,
    )
    assert result["uar"] == "0.666668"
    assert result["conditions"]["uar_vs_chance"] is False
    assert result["conditions"]["uar_vs_comparator"] is True
    assert result["conditions"]["ece"] is True


def test_without_a_plan_the_comparator_condition_fails() -> None:
    result = acceptance_language(_values(), plan_present=False)
    assert result["conditions"]["uar_vs_comparator"] is False
    assert result["comparator_uar"] == "0.500000"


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


def test_familywise_levels_and_m_are_the_literal_product() -> None:
    assert familywise_levels(2) == (Fraction(1, 80), Fraction(79, 80))
    assert familywise_levels(3) == (Fraction(1, 120), Fraction(119, 120))
    assert bonferroni_m(3, 2) == 6
    assert bonferroni_m(2, 3) == 3
    assert bonferroni_m(1, 2) == 0


def test_no_tail_level_exists_without_a_pair() -> None:
    with pytest.raises(ValueError):
        familywise_levels(0)


def test_a_mixed_unit_language_contributes_one_contrast_per_dataset() -> None:
    cohort = {"en": ("synth-alpha",), "es": ("synth-beta", "synth-gamma")}
    assert required_contrast_count(cohort, frozenset({"es"})) == 3
    assert required_contrast_count(cohort, frozenset()) == 2
    assert required_contrast_count({"en": (), "es": ("synth-beta",)}, frozenset()) == 2


def test_beats_needs_every_interval_and_one_strict_win() -> None:
    assert beats([(Fraction(1, 100), Fraction(1, 10)), (Fraction(-1, 100), Fraction(1, 10))])
    assert not beats([(Fraction(-1, 100), Fraction(1, 10)), (Fraction(-1, 100), Fraction(1, 10))])
    assert not beats([(Fraction(1, 100), Fraction(1, 10)), None])
    assert not beats([(Fraction(1, 100), Fraction(1, 10)), (Fraction(-2, 10), Fraction(-1, 10))])
    assert beats([(Fraction(1, 100), Fraction(1, 10)), (Fraction(-1, 100), Fraction(0))])
    assert not beats([(Fraction(0), Fraction(1, 10))])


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


def _own(*entries: tuple[str, str, int | None]) -> Any:
    return {
        "schema": "ser.bench.own-recordings/v1",
        "languages": [
            {"language": language, "status": status, "turns": turns}
            for language, status, turns in entries
        ],
    }


@pytest.mark.parametrize(
    ("own", "recorded"),
    [
        (_own(("pt", "not_recorded", 0)), True),
        (_own(("pt", "not_recorded", None)), True),
        (_own(("pt", "recorded", 12)), True),
        (_own(("en", "recorded", 100), ("es", "recorded", 100)), False),
        (None, False),
    ],
    ids=["not-recorded-zero", "not-recorded-null", "recorded", "no-pt-entry", "no-file"],
)
def test_the_portuguese_check_is_a_presence_condition(own: Any, recorded: bool) -> None:
    assert portuguese_recorded(own) is recorded
    entry = next(
        (x for x in (own or {"languages": []})["languages"] if x["language"] == "pt"), None
    )
    assert portuguese_status(own) == (
        (None, None) if entry is None else (entry["status"], entry["turns"])
    )


def _plan() -> SelectionPlan:
    return json.loads((EXAMPLES / "selection-plan.valid.json").read_bytes())  # type: ignore[no-any-return]


def _identity(plan: SelectionPlan) -> RunIdentity:
    candidate = plan["candidates"][0]
    return RunIdentity(
        protocol_document_sha256=plan["protocol"]["document_sha256"],
        bundle_id=plan["bundle"]["id"],
        manifest_sha256=plan["bundle"]["manifest_sha256"],
        split_ledger_sha256=plan["bundle"]["split_ledger_sha256"],
        model_artifact_sha256=candidate["artifact_sha256"],
        model_card_sha256=candidate["card_sha256"],
        model_label_set_id=candidate["label_set_id"],
        model_provenance=candidate["provenance"],
        comparator_artifact_sha256=plan["comparator"]["artifact_sha256"],
        comparator_card_sha256=plan["comparator"]["card_sha256"],
        call=plan["comparator"]["call"],
        timeout_seconds=plan["comparator"]["timeout_seconds"],
        code={**_runs.CODE, "commit": plan["comparator"]["code_revision"]},
        required_datasets={x["language"]: tuple(x["required_datasets"]) for x in plan["languages"]},
        reference_labels={
            d: tuple(labels) for x in plan["languages"] for d, labels in x["scored_labels"].items()
        },
        mixed_units=frozenset(),
    )


def test_the_example_plan_is_consistent_and_matches_its_run() -> None:
    plan = _plan()
    check_plan(plan)
    check_plan_against_run(plan, _identity(plan))


def _mismatch(plan: SelectionPlan, run: RunIdentity) -> None:
    with pytest.raises(PlanError) as caught:
        check_plan_against_run(plan, run)
    assert caught.value.code == "plan_mismatch"


@pytest.mark.parametrize(
    "change",
    [
        {"comparator_artifact_sha256": "0" * 64},
        {"comparator_card_sha256": "0" * 64},
        {"timeout_seconds": 60},
        {"model_artifact_sha256": "0" * 64},
        {"model_card_sha256": "0" * 64},
        {"model_label_set_id": "synth-4-v1"},
        {"model_provenance": "unknown"},
        {"manifest_sha256": "0" * 64},
        {"required_datasets": {"en": ("synth-alpha",), "es": ()}},
        {"call": {**_plan()["comparator"]["call"], "language": "en"}},
    ],
    ids=lambda change: next(iter(change)),
)
def test_a_run_that_differs_from_its_plan_is_refused(change: dict[str, Any]) -> None:
    plan = _plan()
    _mismatch(plan, replace(_identity(plan), **change))


def test_a_comparator_from_a_dirty_tree_or_another_commit_is_refused() -> None:
    plan = _plan()
    run = _identity(plan)
    _mismatch(plan, replace(run, code={**run.code, "clean_tree": False}))
    _mismatch(plan, replace(run, code={**run.code, "commit": "f" * 40}))


def test_a_scored_label_set_other_than_the_bundles_is_refused() -> None:
    plan = _plan()
    run = _identity(plan)
    labels = dict(run.reference_labels)
    labels["synth-gamma"] = labels["synth-gamma"][:-1]
    _mismatch(plan, replace(run, reference_labels=labels))


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["familywise"].update(m=3),
        lambda p: p["familywise"].update(candidate_pairs=2),
        lambda p: p["candidates"].reverse(),
        lambda p: p["candidates"].__setitem__(1, p["candidates"][0]),
        lambda p: p["candidates"][0].update(provenance="unknown"),
        lambda p: p["candidates"][0].update(label_set_id="synth-4-v1"),
        lambda p: p["languages"].reverse(),
        lambda p: p["thresholds"].update(ece_max="0.20"),
    ],
    ids=["m", "pairs", "order", "duplicate", "provenance", "label-set", "languages", "threshold"],
)
def test_an_inconsistent_plan_is_invalid(change: Any) -> None:
    plan = _plan()
    change(plan)
    with pytest.raises(PlanError) as caught:
        check_plan(plan)
    assert caught.value.code == "plan_invalid"


def test_a_comparator_within_the_margin_fails_condition_2() -> None:
    frozen = acceptance_language(_values(comparator_uar=Fraction(57, 100)), plan_present=True)
    assert frozen["comparator_uar"] == "0.570000"
    assert frozen["conditions"]["uar_vs_comparator"] is False
