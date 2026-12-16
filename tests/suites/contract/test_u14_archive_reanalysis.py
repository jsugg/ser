"""U14: reanalysing an archive of turns gives one row per manifest row; a file that
cannot be analysed gets an explicit per-file failure, its record's status.

Each row carries the duration, scores, top label and frames of a direct analysis of
the named turn. Two equal-length turns contain distinct signals and give different scores.

A manifest language hint can give a turn a reading under a model with a proven-language
set. Without a hint, scored turns are ``language_unproven`` and their withheld output
records a null language.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import cast

import pytest
from tests.suites.contract._audio import noise, silence, write_wav
from tests.suites.contract._safe_model import FixturePolicy
from tests.suites.contract._support import (
    assert_different_scores,
    assert_scored_record,
    batch_rows,
    clean_environment,
    proven_language,
    samples_of,
    truncated_header_wav,
    write_manifest,
)
from tests.suites.contract.conftest import ContractModel, ModelWriter
from tests.suites.contract.test_u04_determinism import _scores
from tests.suites.contract.test_u10_batch_resume import (
    BATCH_WAIT_S,
    batch_command,
)

from ser.api import AnalysisConfig, UtteranceAnalyzer, UtteranceRecord

SCORE_TOLERANCE = 1e-6


def _spans(record: UtteranceRecord) -> list[tuple[float, float]]:
    assert record["frames"] is not None
    return [(frame["start_s"], frame["end_s"]) for frame in record["frames"]]


def test_an_archive_with_bad_rows_gives_one_row_per_turn(
    contract_model: ContractModel,
    contract_inline: UtteranceAnalyzer,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "archive"
    paths = {
        "turn-1": write_wav(audio / "1.wav", samples_of(1.0)),
        "turn-2": write_wav(audio / "2.wav", noise(1.3, seed=2)),
        "turn-3": truncated_header_wav(audio / "3.wav"),
        "turn-4": write_wav(audio / "4.wav", samples_of(0.7)),
        "turn-5": audio / "deleted.wav",
        "turn-6": write_wav(audio / "6.wav", noise(1.0, seed=6)),
    }
    manifest = write_manifest(
        tmp_path / "in.jsonl", [{"id": key, "path": str(path)} for key, path in paths.items()]
    )
    model_manifest = contract_inline.model_manifest
    language = proven_language(model_manifest)
    out = tmp_path / "out" / "out.jsonl"
    out.parent.mkdir()

    result = subprocess.run(
        batch_command(
            manifest,
            out,
            contract_model.artifact.path,
            profile=contract_model.profile,
            language=language,
        ),
        env=contract_model.environment(clean_environment()),
        capture_output=True,
        timeout=BATCH_WAIT_S,
    )

    assert result.returncode == 0, result.stderr[-500:]
    rows = batch_rows(out, profile=contract_model.profile)
    assert [key for key, _ in rows] == list(paths)
    expected_durations: dict[str, float | None] = {
        "turn-1": 1.0,
        "turn-2": 1.3,
        "turn-3": None,
        "turn-4": 0.7,
        "turn-5": None,
        "turn-6": 1.0,
    }
    for key, row in rows:
        record = cast(UtteranceRecord, row)
        assert record["audio"]["duration_s"] == expected_durations[key], key
        if key in {"turn-3", "turn-5"}:
            assert record["status"] == "unreadable", key
        else:
            assert_scored_record(record, model_manifest, language=language)
    by_id = dict(rows)
    assert_different_scores(
        cast(UtteranceRecord, by_id["turn-1"]),
        cast(UtteranceRecord, by_id["turn-6"]),
        model_manifest,
    )
    expected_policy = (model_manifest.confidence_floor, model_manifest.proven_language_set_id)
    for key, row in rows:
        record = cast(UtteranceRecord, row)
        assert record["model_sha256"] == contract_model.artifact.sha256
        assert (record["confidence_floor"], record["proven_language_set_id"]) == expected_policy
        if record["status"] not in contract_model.scored_statuses:
            assert "unaccepted_model_output" not in record
            continue
        direct = contract_inline.analyze(paths[key], language=language)
        assert record["status"] == direct["status"], key
        if record["status"] == "ok":
            assert "unaccepted_model_output" not in record
            assert (key, record["top_label"], _spans(record)) == (
                key,
                direct["top_label"],
                _spans(direct),
            )
        else:
            assert "unaccepted_model_output" in record
        assert _scores(record) == pytest.approx(_scores(direct), abs=SCORE_TOLERANCE), key


def _analyse_archive_with_language_policy(
    tmp_path: Path, model: ContractModel, *, manifest_language: dict[str, str]
) -> tuple[dict[str, Path], dict[str, UtteranceRecord]]:
    audio = tmp_path / "archive"
    paths = {
        "turn-1": write_wav(audio / "1.wav", samples_of(1.0)),
        "turn-2": write_wav(audio / "2.wav", noise(1.3, seed=2)),
        "turn-3": write_wav(audio / "3.wav", silence(0.5)),
        "turn-4": truncated_header_wav(audio / "4.wav"),
    }
    manifest = write_manifest(
        tmp_path / "in.jsonl",
        [{"id": key, "path": str(path), **manifest_language} for key, path in paths.items()],
    )
    out = tmp_path / "out" / "out.jsonl"
    out.parent.mkdir()
    result = subprocess.run(
        batch_command(manifest, out, model.artifact.path, profile=model.profile),
        env=model.environment(clean_environment()),
        capture_output=True,
        timeout=BATCH_WAIT_S,
    )

    assert result.returncode == 0, result.stderr[-500:]
    return paths, {
        key: cast(UtteranceRecord, row) for key, row in batch_rows(out, profile=model.profile)
    }


@pytest.fixture
def proven_model(tmp_path: Path, variant_model_writer: ModelWriter) -> ContractModel:
    return variant_model_writer(
        tmp_path / "proven.ser",
        False,
        FixturePolicy(proven_languages=("en", "es", "pt"), proven_language_set_id="all/v1"),
    )


def test_the_batch_honours_the_manifest_language(
    proven_model: ContractModel, tmp_path: Path, warm_inline_features: None
) -> None:
    paths, rows = _analyse_archive_with_language_policy(
        tmp_path, proven_model, manifest_language={"language": "en"}
    )
    assert {key: record["status"] for key, record in rows.items()} == {
        "turn-1": "ok",
        "turn-2": "ok",
        "turn-3": "silent",
        "turn-4": "unreadable",
    }
    with proven_model.load(AnalysisConfig(isolation="inline")) as analyzer:
        for key, record in rows.items():
            assert (record["confidence_floor"], record["proven_language_set_id"]) == (
                None,
                "all/v1",
            )
            assert "unaccepted_model_output" not in record
            if record["status"] == "ok":
                direct = analyzer.analyze(paths[key], language="en")
                assert record["top_label"] == direct["top_label"]
                assert _spans(record) == _spans(direct)
                assert _scores(record) == pytest.approx(_scores(direct), abs=SCORE_TOLERANCE), key


def test_the_batch_gives_no_reading_without_a_language_hint(
    proven_model: ContractModel, tmp_path: Path, warm_inline_features: None
) -> None:
    paths, rows = _analyse_archive_with_language_policy(
        tmp_path, proven_model, manifest_language={}
    )
    assert {key: record["status"] for key, record in rows.items()} == {
        "turn-1": "language_unproven",
        "turn-2": "language_unproven",
        "turn-3": "silent",
        "turn-4": "unreadable",
    }
    with proven_model.load(AnalysisConfig(isolation="inline")) as analyzer:
        for key, record in rows.items():
            assert (record["confidence_floor"], record["proven_language_set_id"]) == (
                None,
                "all/v1",
            )
            if record["status"] != "language_unproven":
                assert "unaccepted_model_output" not in record
                continue
            withheld = record.get("unaccepted_model_output")
            assert withheld is not None and withheld["language"] is None
            direct = analyzer.analyze(paths[key], language="en")
            assert direct["labels"] is not None
            assert withheld["scores"] == pytest.approx(direct["labels"], abs=SCORE_TOLERANCE), key
