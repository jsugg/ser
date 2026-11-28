"""U14: reanalysing an archive of turns gives one row per manifest row; a file that
cannot be analysed gets an explicit per-file failure, its record's status.

Every turn that can be analysed has its own length, so each row's record must
carry the duration of the turn its id names; and its scores, top label and frames must
be those a direct in-process analysis of that turn's file gives.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import cast

import pytest
from tests.suites.contract._audio import noise, write_wav
from tests.suites.contract._support import (
    NotOnMain,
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
    NOT_ON_MAIN,
    batch_command,
    require_batch_command,
)

from ser.api import UtteranceAnalyzer, UtteranceRecord

SCORE_TOLERANCE = 1e-6


def _spans(record: UtteranceRecord) -> list[tuple[float, float]]:
    assert record["frames"] is not None
    return [(frame["start_s"], frame["end_s"]) for frame in record["frames"]]


@pytest.mark.xfail(strict=True, raises=NotOnMain, reason=f"{NOT_ON_MAIN} is not on main")
def test_an_archive_with_bad_rows_gives_one_row_per_turn(
    models: Models,
    inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer],
    tmp_path: Path,
) -> None:
    require_batch_command()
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
        if record["status"] != "ok":
            continue
        direct = inline_analyzers[0].analyze(paths[key])
        assert (key, record["top_label"], _spans(record)) == (
            key,
            direct["top_label"],
            _spans(direct),
        )
        assert _scores(record) == pytest.approx(_scores(direct), abs=SCORE_TOLERANCE), key
