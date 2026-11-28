"""The Markdown report is a pure function of the report JSON (ADR 0002, decision 6)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.contracts import Report
from ser._internal.bench.render import render_markdown

EXAMPLES = Path(__file__).parent / "fixtures" / "examples"


def _report() -> Report:
    return json.loads((EXAMPLES / "report.valid.json").read_bytes())  # type: ignore[no-any-return]


@PENDING
def test_the_example_report_renders_to_the_golden_file() -> None:
    assert render_markdown(_report()) == (EXAMPLES / "report.md").read_bytes().decode("utf-8")


@PENDING
def test_rendering_depends_on_values_not_on_key_order() -> None:
    report = _report()
    reordered = json.loads(json.dumps(report, sort_keys=False)[::1])
    reordered["datasets"][0] = dict(reversed(list(reordered["datasets"][0].items())))
    assert render_markdown(reordered) == render_markdown(report)


@PENDING
def test_a_changed_value_changes_the_rendering() -> None:
    report = _report()
    changed = copy.deepcopy(report)
    changed["datasets"][0]["results"]["model"]["uar"] = "0.694445"
    assert render_markdown(changed) != render_markdown(report)
