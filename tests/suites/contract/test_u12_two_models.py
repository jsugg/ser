"""U12: two analyses of the same turn by different models coexist and both parse.

Each record must come from its own model: on the same clip the two stand-ins' scores
differ, and an in-process analyser of the primary model scores like its worker.
Checked for data-only models and for legacy pickles. The two models' public
``model_id`` values differ, each the one its own file declares. Each score must also carry its
own label's name: a model whose output layer ignores the audio scores every clip and
every frame with known scores, one per label, which a record must report under those
labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.suites.contract._audio import noise, write_wav
from tests.suites.contract._safe_model import known_scores
from tests.suites.contract._support import schema_errors, sha256_of
from tests.suites.contract.conftest import Models, Served

from ser.api import AnalysisConfig, UtteranceAnalyzer, UtteranceRecord

SCORE_TOLERANCE = 1e-6
DISTINCT_BY = 1e-3


def _largest_gap(first: UtteranceRecord, second: UtteranceRecord) -> float:
    labels, others = first["labels"], second["labels"]
    assert labels is not None and others is not None and labels.keys() == others.keys()
    return max(abs(labels[key] - others[key]) for key in labels)


def test_records_of_two_models_on_one_turn_coexist_and_both_parse(
    served: Served,
    inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer],
    models: Models,
    tmp_path: Path,
) -> None:
    wav = write_wav(tmp_path / "turn.wav", noise(2.0, seed=7))
    first = served.analyzer.analyze(wav)
    second = inline_analyzers[1].analyze(wav)
    inline_first = inline_analyzers[0].analyze(wav)
    store = tmp_path / "store.jsonl"
    store.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")

    parsed = [json.loads(line) for line in store.read_text(encoding="utf-8").splitlines()]

    assert parsed == [first, second]
    assert [schema_errors(record) for record in parsed] == [[], []]
    assert [record["status"] for record in (first, second, inline_first)] == ["ok"] * 3
    assert [record["model_sha256"] for record in parsed] == [
        models.primary.sha256,
        models.other.sha256,
    ]
    assert [record["model_id"] for record in parsed] == [
        models.primary.manifest["model_id"],
        models.other.manifest["model_id"],
    ]
    assert first["model_id"] != second["model_id"]
    assert [(r["confidence_floor"], r["proven_language_set_id"]) for r in parsed] == [
        (None, None)
    ] * 2
    assert _largest_gap(inline_first, first) <= SCORE_TOLERANCE
    assert _largest_gap(second, first) > DISTINCT_BY


def test_two_legacy_baselines_score_a_turn_each_with_its_own_model(
    legacy_inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer],
    models: Models,
    tmp_path: Path,
) -> None:
    wav = write_wav(tmp_path / "turn.wav", noise(2.0, seed=7))
    first, second = (analyzer.analyze(wav) for analyzer in legacy_inline_analyzers)

    assert [record["status"] for record in (first, second)] == ["ok", "ok"]
    assert [record["model_sha256"] for record in (first, second)] == [
        sha256_of(models.legacy),
        sha256_of(models.legacy_other),
    ]
    identities = [
        UtteranceAnalyzer.inspect_model(
            profile="fast", model_path=path, allow_legacy_baseline=True
        ).identity
        for path in (models.legacy, models.legacy_other)
    ]
    assert [identity.model_sha256 for identity in identities] == [
        record["model_sha256"] for record in (first, second)
    ]
    assert [record["model_id"] for record in (first, second)] == [
        identity.model_id for identity in identities
    ]
    assert first["model_id"] != second["model_id"]
    assert _largest_gap(second, first) > DISTINCT_BY


@pytest.mark.parametrize("legacy", [False, True], ids=["data-only", "legacy"])
def test_each_score_is_reported_under_its_own_label(
    legacy: bool, models: Models, tmp_path: Path, warm_inline_features: None
) -> None:
    wav = write_wav(tmp_path / "turn.wav", noise(5.0, seed=7))
    expected = known_scores()
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=models.legacy_known if legacy else models.known.path,
        allow_legacy_baseline=legacy,
        config=AnalysisConfig(isolation="inline"),
        settings=models.settings if legacy else None,
    ) as analyzer:
        record = analyzer.analyze(wav)

    assert record["status"] == "ok"
    assert record["top_label"] == max(expected, key=expected.__getitem__)
    assert record["labels"] == pytest.approx(expected, abs=SCORE_TOLERANCE)
    frames = record["frames"]
    assert frames is not None and len(frames) > 1
    for frame in frames:
        assert frame["labels"] == pytest.approx(expected, abs=SCORE_TOLERANCE)
