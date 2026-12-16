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
from tests.suites.contract._safe_model import FixturePolicy, known_scores
from tests.suites.contract._support import (
    assert_scored_record,
    proven_language,
    schema_errors,
    sha256_of,
)
from tests.suites.contract.conftest import ContractModel, Models, ModelWriter, Served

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


def test_fast_and_medium_records_on_one_turn_coexist_and_both_parse(
    inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer],
    medium_served: Served,
    medium_model: ContractModel,
    models: Models,
    tmp_path: Path,
) -> None:
    wav = write_wav(tmp_path / "turn.wav", noise(2.0, seed=7))
    medium_manifest = medium_served.analyzer.model_manifest
    medium_language = proven_language(medium_manifest)
    first = inline_analyzers[0].analyze(wav)
    second = medium_served.analyzer.analyze(wav, language=medium_language)
    store = tmp_path / "store.jsonl"
    store.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    parsed = [json.loads(line) for line in store.read_text(encoding="utf-8").splitlines()]

    assert parsed == [first, second]
    assert [schema_errors(record) for record in parsed] == [[], []]
    assert parsed[0]["status"] == "ok"
    assert_scored_record(parsed[1], medium_manifest, language=medium_language)
    assert [record["model_sha256"] for record in parsed] == [
        models.primary.sha256,
        medium_model.artifact.sha256,
    ]
    assert [record["model_id"] for record in parsed] == [
        models.primary.manifest["model_id"],
        medium_model.artifact.manifest["model_id"],
    ]
    assert first["model_id"] != second["model_id"]


def test_each_legacy_score_is_reported_under_its_own_label(
    models: Models, tmp_path: Path, warm_inline_features: None
) -> None:
    wav = write_wav(tmp_path / "turn.wav", noise(5.0, seed=7))
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=models.legacy_known,
        allow_legacy_baseline=True,
        config=AnalysisConfig(isolation="inline"),
        settings=models.settings,
    ) as analyzer:
        record = analyzer.analyze(wav)

    _assert_known_scores(record)


def test_each_data_only_score_is_reported_under_its_own_label(
    variant_model_writer: ModelWriter, tmp_path: Path, warm_inline_features: None
) -> None:
    model = variant_model_writer(tmp_path / "known.ser", True, FixturePolicy())
    wav = write_wav(tmp_path / "turn.wav", noise(5.0, seed=7))
    with model.load(AnalysisConfig(isolation="inline")) as analyzer:
        record = analyzer.analyze(wav)
    _assert_known_scores(record)


def _assert_known_scores(record: UtteranceRecord) -> None:
    expected = known_scores()
    assert record["status"] == "ok"
    assert record["top_label"] == max(expected, key=expected.__getitem__)
    assert record["labels"] == pytest.approx(expected, abs=SCORE_TOLERANCE)
    frames = record["frames"]
    assert frames is not None and len(frames) > 1
    for frame in frames:
        assert frame["labels"] == pytest.approx(expected, abs=SCORE_TOLERANCE)
