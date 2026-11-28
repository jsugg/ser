"""U14: reanalysing an archive of turns gives one row per manifest row, failures included."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from tests.suites.contract._support import (
    NotOnMain,
    batch_rows,
    clean_environment,
    samples_of,
    truncated_header_wav,
    write_manifest,
)
from tests.suites.contract.conftest import CommandProbes, Models
from tests.suites.contract.test_u10_batch_resume import BATCH_WAIT_S, NOT_ON_MAIN, batch_command
from tests.suites.unit.analysis._stand_ins import noise, write_wav


@pytest.mark.xfail(strict=True, raises=NotOnMain, reason=NOT_ON_MAIN)
def test_an_archive_with_bad_rows_gives_one_row_per_turn(
    models: Models, command_probes: CommandProbes, tmp_path: Path
) -> None:
    command_probes.batch.require()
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

    assert result.returncode == 0
    rows = dict(batch_rows(out))
    assert sorted(rows) == sorted(paths)
    assert len(batch_rows(out)) == len(paths)
    assert {key for key, row in rows.items() if row.get("status") == "ok"} == {
        "turn-1",
        "turn-2",
        "turn-4",
        "turn-6",
    }
    for key in ("turn-3", "turn-5"):
        assert rows[key].get("status") in {"unreadable", None}, rows[key]
