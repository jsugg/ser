"""U12: two analyses of the same turn by different models coexist and both parse."""

from __future__ import annotations

import json
from pathlib import Path

from tests.suites.contract._support import schema_errors, sha256_of
from tests.suites.contract.conftest import Models, Served
from tests.suites.unit.analysis._stand_ins import noise, write_wav

from ser.api import UtteranceAnalyzer


def test_records_of_two_models_on_one_turn_coexist_and_both_parse(
    served: Served,
    inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer],
    models: Models,
    tmp_path: Path,
) -> None:
    wav = write_wav(tmp_path / "turn.wav", noise(2.0, seed=7))
    first = served.analyzer.analyze(wav)
    second = inline_analyzers[1].analyze(wav)
    store = tmp_path / "store.jsonl"
    store.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")

    parsed = [json.loads(line) for line in store.read_text(encoding="utf-8").splitlines()]

    assert parsed == [first, second]
    assert [schema_errors(record) for record in parsed] == [[], []]
    assert [record["status"] for record in parsed] == ["ok", "ok"]
    assert [record["model_sha256"] for record in parsed] == [
        sha256_of(models.primary),
        sha256_of(models.other),
    ]
    assert len({(record["model_id"], record["model_sha256"]) for record in parsed}) == 2
