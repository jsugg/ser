"""The harness against the protocol document it pins (ADR 0003, O8 and decision 1, L5)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ser._internal.bench.bundle import DatasetRule, protocol_dataset_rule
from ser._internal.bench.contracts import PROTOCOL_DOCUMENT_SHA256

PROTOCOL = Path(__file__).resolve().parents[4] / "docs" / "benchmark-protocol.md"


def _section(text: str, heading: str) -> str:
    return text.split(f"\n{heading}\n", 1)[1].split("\n#", 1)[0]


def _table(section: str, first_header: str) -> list[list[str]]:
    lines = section.split(f"\n| {first_header} |", 1)[1].split("\n\n", 1)[0].splitlines()[2:]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]


def test_the_pin_is_the_digest_of_the_protocol_document() -> None:
    assert hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() == PROTOCOL_DOCUMENT_SHA256


def test_the_dataset_rules_are_the_documents_tables() -> None:
    text = PROTOCOL.read_text(encoding="utf-8")
    roles = {
        row[0].strip("`"): row[-1]
        for row in _table(_section(text, "## 3. Datasets and roles"), "Dataset id")
    }
    maps = {
        row[0].strip("`"): dict(re.findall(r"`([^`]+)` ([a-z]+)", row[2]))
        for row in _table(_section(text, "### 4.1 Label sets and source maps"), "Dataset")
    }
    assert roles.keys() == maps.keys()
    for dataset, role in roles.items():
        if role == "train/dev/test":
            expected = DatasetRule(frozenset({"train_dev_test"}), False, maps[dataset])
        else:
            assert role.startswith("test-only candidate")
            expected = DatasetRule(frozenset({"test_only", "train_dev_test"}), True, maps[dataset])
        assert protocol_dataset_rule(dataset) == expected


def test_an_id_the_document_does_not_list_has_no_role() -> None:
    assert protocol_dataset_rule("unlisted-corpus") == DatasetRule(frozenset(), False, None)
    assert protocol_dataset_rule("synth-alpha") is None
