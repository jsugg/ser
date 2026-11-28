"""U14: reanalysing an archive of turns gives one row per manifest row; a file that
cannot be analysed gets an explicit per-file failure, its record's status."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from tests.suites.contract._audio import noise, write_wav
from tests.suites.contract._support import (
    CliProbe,
    NotOnMain,
    batch_rows,
    clean_environment,
    samples_of,
    truncated_header_wav,
    write_manifest,
)
from tests.suites.contract.conftest import Models
from tests.suites.contract.test_u10_batch_resume import (
    BATCH_WAIT_S,
    NOT_ON_MAIN,
    batch_command,
    require_batch_command,
)


@pytest.mark.xfail(strict=True, raises=NotOnMain, reason=f"{NOT_ON_MAIN} is not on main")
def test_an_archive_with_bad_rows_gives_one_row_per_turn(
    models: Models, cli: CliProbe, tmp_path: Path
) -> None:
    require_batch_command(cli)
    audio = tmp_path / "archive"
    paths = {
        "turn-1": write_wav(audio / "1.wav", samples_of(1.0)),
        "turn-2": write_wav(audio / "2.wav", noise(1.0, seed=2)),
        "turn-3": truncated_header_wav(audio / "3.wav"),
        "turn-4": write_wav(audio / "4.wav", samples_of(0.5)),
        "turn-5": audio / "deleted.wav",
        "turn-6": write_wav(audio / "6.wav", noise(0.5, seed=6)),
    }
    manifest = write_manifest(
        tmp_path / "in.jsonl", [{"id": key, "path": str(path)} for key, path in paths.items()]
    )
    out = tmp_path / "out" / "out.jsonl"
    out.parent.mkdir()

    result = subprocess.run(
        batch_command(manifest, out, models.default_features),
        env=clean_environment(),
        capture_output=True,
        timeout=BATCH_WAIT_S,
    )

    assert result.returncode == 0, result.stderr[-500:]
    rows = batch_rows(out)
    assert [key for key, _ in rows] == list(paths)
    assert {key: record["status"] for key, record in rows} == {
        "turn-1": "ok",
        "turn-2": "ok",
        "turn-3": "unreadable",
        "turn-4": "ok",
        "turn-5": "unreadable",
        "turn-6": "ok",
    }
