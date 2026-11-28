"""U10: a batch killed with SIGKILL resumes with no duplicate and no missing rows.

Written against ``ser analyze --manifest in.jsonl --out out.jsonl`` (brief A1-3, not
on main). Its ``--model`` and ``--allow-legacy-baseline`` options and the row layout
read by ``batch_rows`` follow that branch's ADR 0002. The checklist names 1,000
files; that size is A1-3's own integration test. Here the batch is killed as soon as
its first chunk of 32 rows is published. Most of those rows are silent, which costs
no scoring; the scored files come last, so the kill lands while they are analysed.
"""

from __future__ import annotations

import signal
import subprocess
import time
from pathlib import Path

import pytest
from tests.suites.contract._support import (
    NotOnMain,
    batch_rows,
    clean_environment,
    samples_of,
    schema_errors,
    ser_command,
    write_manifest,
)
from tests.suites.contract.conftest import CommandProbes, Models
from tests.suites.unit.analysis._stand_ins import noise, silence, write_wav

FILES = 40
FIRST_CHUNK = 32
BATCH_WAIT_S = 120.0
NOT_ON_MAIN = (
    "`ser analyze --manifest --out` (brief A1-3, branch feat/analyze-batch-command) "
    "is not on main"
)


def batch_command(manifest: Path, out: Path, model: Path) -> list[str]:
    return ser_command(
        "analyze",
        "--manifest",
        str(manifest),
        "--out",
        str(out),
        "--model",
        str(model),
        "--allow-legacy-baseline",
    )


@pytest.mark.xfail(strict=True, raises=NotOnMain, reason=NOT_ON_MAIN)
def test_a_killed_batch_resumes_without_duplicate_or_missing_rows(
    models: Models, command_probes: CommandProbes, tmp_path: Path
) -> None:
    command_probes.batch.require()
    audio = tmp_path / "audio"
    rows, expected = [], []
    for index in range(FILES):
        if index < FIRST_CHUNK and index % 8:
            samples, status = silence(1.0), "silent"
        else:
            samples, status = (samples_of(0.5) if index % 2 else noise(0.5, seed=index)), "ok"
        rows.append(
            {"id": f"clip-{index:03d}", "path": str(write_wav(audio / f"{index}.wav", samples))}
        )
        expected.append(status)
    manifest = write_manifest(tmp_path / "in.jsonl", rows)
    out = tmp_path / "out" / "out.jsonl"
    out.parent.mkdir()
    command = batch_command(manifest, out, models.default_features)

    process = subprocess.Popen(
        command, env=clean_environment(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    deadline = time.monotonic() + BATCH_WAIT_S
    while process.poll() is None and time.monotonic() < deadline:
        if out.exists() and out.stat().st_size > 0:
            process.send_signal(signal.SIGKILL)
            break
        time.sleep(0.01)
    process.wait(timeout=30)
    assert process.returncode == -signal.SIGKILL, "the batch was not killed while running"
    prefix = out.read_bytes()
    assert prefix.endswith(b"\n"), "a torn line was published"
    assert 0 < len(batch_rows(out)) < FILES

    resumed = subprocess.run(
        command, env=clean_environment(), capture_output=True, timeout=BATCH_WAIT_S
    )

    assert resumed.returncode == 0
    assert out.read_bytes().startswith(prefix)
    result = batch_rows(out)
    assert [row_id for row_id, _ in result] == [row["id"] for row in rows]
    assert [outcome.get("status") for _, outcome in result] == expected
    assert [schema_errors(outcome) for _, outcome in result] == [[]] * FILES
