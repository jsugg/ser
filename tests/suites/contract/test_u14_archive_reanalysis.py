"""U14: reanalysing an archive of turns gives one row per manifest row; a file that
cannot be analysed gets an explicit per-file failure, its record's status.

Every turn that can be analysed has its own length, so each row's record must
carry the duration of the turn its id names; and its scores, top label and frames must
be those a direct in-process analysis of that turn's file gives.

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
from tests.suites.contract._safe_model import write_safe_model
from tests.suites.contract._support import (
    batch_rows,
    clean_environment,
    samples_of,
    truncated_header_wav,
    write_manifest,
)
from tests.suites.contract.conftest import Models
from tests.suites.contract.test_u04_determinism import _scores
from tests.suites.contract.test_u10_batch_resume import (
    BATCH_WAIT_S,
    batch_command,
)

from ser.api import UtteranceAnalyzer, UtteranceRecord

SCORE_TOLERANCE = 1e-6


def _spans(record: UtteranceRecord) -> list[tuple[float, float]]:
    assert record["frames"] is not None
    return [(frame["start_s"], frame["end_s"]) for frame in record["frames"]]


def test_an_archive_with_bad_rows_gives_one_row_per_turn(
    models: Models,
    inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer],
    tmp_path: Path,
) -> None:
    audio = tmp_path / "archive"
    paths = {
        "turn-1": write_wav(audio / "1.wav", samples_of(1.0)),
        "turn-2": write_wav(audio / "2.wav", noise(1.3, seed=2)),
        "turn-3": truncated_header_wav(audio / "3.wav"),
        "turn-4": write_wav(audio / "4.wav", samples_of(0.7)),
        "turn-5": audio / "deleted.wav",
        "turn-6": write_wav(audio / "6.wav", noise(0.9, seed=6)),
    }
    manifest = write_manifest(
        tmp_path / "in.jsonl", [{"id": key, "path": str(path)} for key, path in paths.items()]
    )
    out = tmp_path / "out" / "out.jsonl"
    out.parent.mkdir()

    result = subprocess.run(
        batch_command(manifest, out, models.primary.path),
        env=clean_environment(),
        capture_output=True,
        timeout=BATCH_WAIT_S,
    )

    assert result.returncode == 0, result.stderr[-500:]
    rows = batch_rows(out)
    assert [key for key, _ in rows] == list(paths)
    assert {key: (record["status"], record["audio"]["duration_s"]) for key, record in rows} == {  # type: ignore[index]
        "turn-1": ("ok", 1.0),
        "turn-2": ("ok", 1.3),
        "turn-3": ("unreadable", None),
        "turn-4": ("ok", 0.7),
        "turn-5": ("unreadable", None),
        "turn-6": ("ok", 0.9),
    }
    for key, row in rows:
        record = cast(UtteranceRecord, row)
        assert (record["confidence_floor"], record["proven_language_set_id"]) == (None, None)
        assert "unaccepted_model_output" not in record
        if record["status"] != "ok":
            continue
        direct = inline_analyzers[0].analyze(paths[key])
        assert (key, record["top_label"], _spans(record)) == (
            key,
            direct["top_label"],
            _spans(direct),
        )
        assert _scores(record) == pytest.approx(_scores(direct), abs=SCORE_TOLERANCE), key


def _analyse_archive_with_language_policy(
    tmp_path: Path, *, manifest_language: dict[str, str]
) -> tuple[dict[str, Path], dict[str, UtteranceRecord]]:
    model = write_safe_model(
        tmp_path / "proven.ser",
        proven_languages=("en", "es", "pt"),
        proven_language_set_id="all/v1",
    )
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
        batch_command(manifest, out, model.path),
        env=clean_environment(),
        capture_output=True,
        timeout=BATCH_WAIT_S,
    )

    assert result.returncode == 0, result.stderr[-500:]
    return paths, {key: cast(UtteranceRecord, row) for key, row in batch_rows(out)}


def test_the_batch_honours_the_manifest_language(
    inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer], tmp_path: Path
) -> None:
    paths, rows = _analyse_archive_with_language_policy(
        tmp_path, manifest_language={"language": "en"}
    )
    assert {key: record["status"] for key, record in rows.items()} == {
        "turn-1": "ok",
        "turn-2": "ok",
        "turn-3": "silent",
        "turn-4": "unreadable",
    }
    for key, record in rows.items():
        assert (record["confidence_floor"], record["proven_language_set_id"]) == (None, "all/v1")
        assert "unaccepted_model_output" not in record
        if record["status"] == "ok":
            direct = inline_analyzers[0].analyze(paths[key], language="en")
            assert record["top_label"] == direct["top_label"]
            assert _spans(record) == _spans(direct)
            assert _scores(record) == pytest.approx(_scores(direct), abs=SCORE_TOLERANCE), key


def test_the_batch_gives_no_reading_without_a_language_hint(
    inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer], tmp_path: Path
) -> None:
    paths, rows = _analyse_archive_with_language_policy(tmp_path, manifest_language={})
    assert {key: record["status"] for key, record in rows.items()} == {
        "turn-1": "language_unproven",
        "turn-2": "language_unproven",
        "turn-3": "silent",
        "turn-4": "unreadable",
    }
    for key, record in rows.items():
        assert (record["confidence_floor"], record["proven_language_set_id"]) == (None, "all/v1")
        if record["status"] != "language_unproven":
            assert "unaccepted_model_output" not in record
            continue
        withheld = record.get("unaccepted_model_output")
        assert withheld is not None and withheld["language"] is None
        direct = inline_analyzers[0].analyze(paths[key], language="en")
        assert direct["labels"] is not None
        assert withheld["scores"] == pytest.approx(direct["labels"], abs=SCORE_TOLERANCE), key
