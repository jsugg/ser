"""U10: a batch over 1,000 files, killed with SIGKILL, resumes with no duplicate and no
missing row, and reads no committed input again; run once more on the completed output,
it leaves the output byte for byte as it was and reads no input.

Runs ``ser analyze --manifest in.jsonl --out out.jsonl --model``; the row layout,
``{"id": ..., "record": ...}``, is ADR 0002's. The batch is killed as soon as its first chunk is
published. Most files are silent, which costs no scoring; every hundredth is scored.
The resumed run carries the worker probe, which records the SHA-256 of the resolved
path of every ``.wav`` file any of its processes opens for reading, so a relative
name or a path through ``/proc/self/root`` names the same file.
"""

from __future__ import annotations

import signal
import subprocess
import time
from pathlib import Path

from tests.suites.contract._audio import noise, silence, write_wav
from tests.suites.contract._support import (
    batch_rows,
    clean_environment,
    path_digest,
    probe_environment,
    probe_lines,
    samples_of,
    ser_command,
    write_manifest,
)
from tests.suites.contract.conftest import Models

FILES = 1_000
SCORED_EVERY = 100
BATCH_WAIT_S = 120.0


def batch_command(manifest: Path, out: Path, model: Path) -> list[str]:
    return ser_command(
        "analyze", "--manifest", str(manifest), "--out", str(out), "--model", str(model)
    )


def test_a_killed_batch_resumes_without_duplicate_or_missing_rows(
    models: Models, tmp_path: Path
) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    silent = write_wav(tmp_path / "silent.wav", silence(0.3), subtype="PCM_16").read_bytes()
    rows, expected = [], []
    for index in range(FILES):
        path = audio / f"{index}.wav"
        if index % SCORED_EVERY == SCORED_EVERY - 1:
            write_wav(path, samples_of(0.5) if index % 2 else noise(0.5, seed=index))
            expected.append("ok")
        else:
            path.write_bytes(silent)
            expected.append("silent")
        rows.append({"id": f"clip-{index:04d}", "path": str(path)})
    manifest = write_manifest(tmp_path / "in.jsonl", rows)
    out = tmp_path / "out" / "out.jsonl"
    out.parent.mkdir()
    command = batch_command(manifest, out, models.primary.path)

    process = subprocess.Popen(
        command, env=clean_environment(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        deadline = time.monotonic() + BATCH_WAIT_S
        while process.poll() is None and time.monotonic() < deadline:
            if out.exists() and out.stat().st_size > 0:
                process.send_signal(signal.SIGKILL)
                break
            time.sleep(0.01)
    finally:
        process.kill()
        process.wait(timeout=30)
    assert process.returncode == -signal.SIGKILL, "the batch was not killed while running"
    prefix = out.read_bytes()
    assert prefix.endswith(b"\n"), "a torn line was published"
    committed = len(batch_rows(out))
    assert 0 < committed < FILES

    probe = tmp_path / "resume-probe.txt"
    probe.touch()
    resumed = subprocess.run(
        command, env=probe_environment(probe), capture_output=True, timeout=BATCH_WAIT_S
    )

    assert resumed.returncode == 0, resumed.stderr[-500:]
    assert out.read_bytes().startswith(prefix)
    result = batch_rows(out)
    assert [row_id for row_id, _ in result] == [row["id"] for row in rows]
    assert [record["status"] for _, record in result] == expected
    read = {line.split()[-1] for line in probe_lines(probe.read_text(), "READ")}
    digests = [path_digest(row["path"]) for row in rows]
    print(f"U10 {committed} rows committed before the kill; {len(read)} inputs read on resume")
    assert read.isdisjoint(digests[:committed]), "the resumed batch read a committed input"
    assert set(digests[committed:]) <= read

    completed = out.read_bytes()
    again_probe = tmp_path / "again-probe.txt"
    again_probe.touch()
    again = subprocess.run(
        command, env=probe_environment(again_probe), capture_output=True, timeout=BATCH_WAIT_S
    )

    assert again.returncode == 0, again.stderr[-500:]
    assert out.read_bytes() == completed, "a completed batch changed its output when run again"
    again_text = again_probe.read_text()
    assert probe_lines(again_text, "START"), "the probe did not watch the run"
    again_read = {line.split()[-1] for line in probe_lines(again_text, "READ")}
    assert again_read.isdisjoint(digests), "a completed batch read an input when run again"
