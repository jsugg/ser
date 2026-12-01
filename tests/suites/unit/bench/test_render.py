"""The Markdown report is a pure function of the report JSON (ADR 0003, decision 6)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ser._internal.bench.contracts import Report
from ser._internal.bench.render import escape_cell, render_markdown

EXAMPLES = Path(__file__).parent / "fixtures" / "examples"


def _report() -> Report:
    return json.loads((EXAMPLES / "report.valid.json").read_bytes())  # type: ignore[no-any-return]


def test_the_example_report_renders_to_the_golden_file() -> None:
    assert render_markdown(_report()) == (EXAMPLES / "report.md").read_bytes().decode("utf-8")


def test_rendering_depends_on_values_not_on_key_order() -> None:
    report = _report()
    reordered = json.loads(json.dumps(report, sort_keys=False)[::1])
    reordered["datasets"][0] = dict(reversed(list(reordered["datasets"][0].items())))
    assert render_markdown(reordered) == render_markdown(report)


def test_a_changed_value_changes_the_rendering() -> None:
    report = _report()
    changed = copy.deepcopy(report)
    changed["datasets"][0]["results"]["model"]["uar"] = "0.694445"
    assert render_markdown(changed) != render_markdown(report)


@pytest.mark.parametrize(
    ("text", "escaped"),
    [
        ("a|b", "a\\|b"),
        ("`x`", "\\`x\\`"),
        ("a\\b", "a\\\\b"),
        ("line\nbreak\ttab\x7f", "line\\u000abreak\\u0009tab\\u007f"),
        ("plain é—", "plain é—"),
    ],
    ids=["pipe", "backtick", "backslash", "controls", "unchanged"],
)
def test_cells_escape_markdown_and_control_characters(text: str, escaped: str) -> None:
    assert escape_cell(text) == escaped


def test_a_string_from_the_report_cannot_break_a_table() -> None:
    report = _report()
    changed = copy.deepcopy(report)
    changed["model"]["model_id"] = "toy|model`\n"
    text = render_markdown(changed)
    assert "toy\\|model\\`\\u000a" in text
    assert text.count("\n") == render_markdown(report).count("\n")


def test_an_empty_optional_section_is_left_out_with_its_heading() -> None:
    report = _report()
    assert all(x["comparator_datasets"] == [] for x in report["acceptance"]["languages"])
    assert "### fast@16k on the reference labels" not in render_markdown(report)


def test_the_comparator_on_the_reference_labels_has_its_own_table() -> None:
    report = _report()
    changed = copy.deepcopy(report)
    changed["acceptance"]["languages"][0]["comparator_datasets"] = [
        {"dataset": "toy", "scored_labels": ["angry", "happy", "neutral"], "uar": "0.333333"}
    ]
    changed["acceptance"]["languages"][0]["comparator_uar"] = "0.333333"
    text = render_markdown(changed)
    section = text.split("### fast@16k on the reference labels\n\n", 1)[1].split("\n\n", 1)[0]
    assert section == (
        "| language | dataset | scored labels | UAR |\n"
        "|---|---|---|---|\n"
        "| en | toy | angry, happy, neutral | 0.333333 |"
    )


def test_a_backtick_in_a_report_string_renders_as_escaped_plain_text() -> None:
    report = _report()
    changed = copy.deepcopy(report)
    changed["model"]["model_id"] = "toy`model|x"
    golden = (EXAMPLES / "report.md").read_bytes().decode("utf-8").split("\n")
    expected = [
        line.replace("- model: toy-model,", "- model: toy\\`model\\|x,", 1) for line in golden
    ]
    assert expected != golden
    assert render_markdown(changed).split("\n") == expected


def test_an_empty_per_class_list_keeps_its_table_header() -> None:
    report = _report()
    changed = copy.deepcopy(report)
    result = changed["datasets"][0]["results"]["model"]
    result["per_class"] = []
    result["confusion"] = None
    result["ece_bins"] = None
    text = render_markdown(changed)
    section = text.split("#### toy · model\n\n", 1)[1].split("\n\n", 1)[0]
    assert section == "| label | support | recall | precision | F1 |\n|---|---|---|---|---|"
