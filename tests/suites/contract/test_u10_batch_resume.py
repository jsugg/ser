"""U10: a batch over 1,000 files, killed with SIGKILL, resumes with no duplicate and no
missing row, and reads no committed input again; run once more on the completed output,
it leaves the output byte for byte as it was and reads no input.

Runs ``ser analyze --manifest in.jsonl --out out.jsonl --model``; the row layout,
``{"id": ..., "record": ...}``, is ADR 0002's. The batch is killed as soon as its first chunk is
published. Most files are silent, which costs no scoring; every hundredth is scored.
The resumed run carries the worker probe, which records the SHA-256 of the resolved
path of every ``.wav`` file any of its processes opens for reading, so a relative
name or a path through ``/proc/self/root`` names the same file.

An output written with the other record version, ``ser.utterance/v1``, complete or a
prefix, is refused on resume and left as it was (ADR 0002), while the same prefix in
the current version resumes.
"""

from __future__ import annotations

import json
import signal
import subprocess
import time
from pathlib import Path

from tests.suites.contract._audio import noise, silence, write_wav
from tests.suites.contract._support import (
    POLICY_FIELDS,
    SCHEMA_V1,
    batch_rows,
    clean_environment,
    path_digest,
    probe_environment,
    probe_lines,
    samples_of,
    schema_errors,
    ser_command,
    without_timing,
    write_manifest,
)
from tests.suites.contract.conftest import ContractModel

FILES = 1_000
SCORED_EVERY = 100
BATCH_WAIT_S = 120.0


def batch_command(
    manifest: Path,
    out: Path,
    model: Path,
    *,
    profile: str = "fast",
    language: str | None = None,
) -> list[str]:
    args = [
        "analyze",
        "--profile",
        profile,
        "--manifest",
        str(manifest),
        "--out",
        str(out),
        "--model",
        str(model),
    ]
    if language is not None:
        args += ["--language", language]
    return ser_command(*args)


def test_a_killed_batch_resumes_without_duplicate_or_missing_rows(
    contract_model: ContractModel, tmp_path: Path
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
    command = batch_command(
        manifest,
        out,
        contract_model.artifact.path,
        profile=contract_model.profile,
        language=contract_model.proven_language,
    )

    process = subprocess.Popen(
        command,
        env=contract_model.environment(clean_environment()),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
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
    committed = len(batch_rows(out, profile=contract_model.profile))
    assert 0 < committed < FILES

    probe = tmp_path / "resume-probe.txt"
    probe.touch()
    resumed = subprocess.run(
        command,
        env=contract_model.environment(probe_environment(probe)),
        capture_output=True,
        timeout=BATCH_WAIT_S,
    )

    assert resumed.returncode == 0, resumed.stderr[-500:]
    assert out.read_bytes().startswith(prefix)
    result = batch_rows(out, profile=contract_model.profile)
    assert [row_id for row_id, _ in result] == [row["id"] for row in rows]
    allowed_scored = contract_model.scored_statuses
    for (_, record), expected_status in zip(result, expected, strict=True):
        if expected_status == "ok":
            assert record["status"] in allowed_scored, record
        else:
            assert record["status"] == expected_status, record
    assert {record["model_sha256"] for _, record in result} == {contract_model.artifact.sha256}
    read = {line.split()[-1] for line in probe_lines(probe.read_text(), "READ")}
    digests = [path_digest(row["path"]) for row in rows]
    print(f"U10 {committed} rows committed before the kill; {len(read)} inputs read on resume")
    assert read.isdisjoint(digests[:committed]), "the resumed batch read a committed input"
    assert set(digests[committed:]) <= read

    completed = out.read_bytes()
    again_probe = tmp_path / "again-probe.txt"
    again_probe.touch()
    again = subprocess.run(
        command,
        env=contract_model.environment(probe_environment(again_probe)),
        capture_output=True,
        timeout=BATCH_WAIT_S,
    )

    assert again.returncode == 0, again.stderr[-500:]
    assert out.read_bytes() == completed, "a completed batch changed its output when run again"
    again_text = again_probe.read_text()
    assert probe_lines(again_text, "START"), "the probe did not watch the run"
    again_read = {line.split()[-1] for line in probe_lines(again_text, "READ")}
    assert again_read.isdisjoint(digests), "a completed batch read an input when run again"


def _as_v1(line: bytes) -> bytes:
    """The row as an earlier SER wrote it: the record without the policy fields, as v1."""
    row = json.loads(line)
    record = {key: value for key, value in row["record"].items() if key not in POLICY_FIELDS}
    withheld = record.pop("unaccepted_model_output", None)
    if withheld is not None:
        scores = withheld["scores"]
        top_label = min(scores, key=lambda name: (-scores[name], name))
        record["status"] = "ok"
        record["labels"] = scores
        record["top_label"] = top_label
        record["confidence"] = withheld["confidence"]
        record["frames"] = [
            {"start_s": 0.0, "end_s": record["audio"]["duration_s"], "labels": scores}
        ]
    record["schema_version"] = SCHEMA_V1
    assert schema_errors(record, SCHEMA_V1) == [], record
    return (json.dumps({**row, "record": record}) + "\n").encode()


def test_an_output_of_the_other_record_version_is_refused_and_left_unchanged(
    contract_model: ContractModel, tmp_path: Path
) -> None:
    rows = [
        {"id": "scored", "path": str(write_wav(tmp_path / "a" / "scored.wav", samples_of(0.5)))},
        {"id": "silent", "path": str(write_wav(tmp_path / "a" / "silent.wav", silence(0.3)))},
    ]
    manifest = write_manifest(tmp_path / "in.jsonl", rows)
    out = tmp_path / "out" / "out.jsonl"
    out.parent.mkdir()
    command = batch_command(
        manifest,
        out,
        contract_model.artifact.path,
        profile=contract_model.profile,
        language=contract_model.proven_language,
    )
    first = subprocess.run(
        command,
        env=contract_model.environment(clean_environment()),
        capture_output=True,
        timeout=BATCH_WAIT_S,
    )
    assert first.returncode == 0, first.stderr[-500:]
    current = out.read_bytes().splitlines(keepends=True)
    completed = batch_rows(out, profile=contract_model.profile)
    assert completed[0][1]["status"] in contract_model.scored_statuses
    assert completed[1][1]["status"] == "silent"

    for kept in (len(current), 1):
        written = b"".join(_as_v1(line) for line in current[:kept])
        out.write_bytes(written)
        listing = sorted(path.name for path in out.parent.iterdir())
        refused = subprocess.run(
            command,
            env=contract_model.environment(clean_environment()),
            capture_output=True,
            timeout=BATCH_WAIT_S,
        )
        assert refused.returncode == 2, (kept, refused.stderr[-500:])
        assert refused.stdout == b""
        assert out.read_bytes() == written, f"a v1 output of {kept} rows was changed"
        assert sorted(path.name for path in out.parent.iterdir()) == listing

    out.write_bytes(current[0])
    resumed = subprocess.run(
        command,
        env=contract_model.environment(clean_environment()),
        capture_output=True,
        timeout=BATCH_WAIT_S,
    )
    assert resumed.returncode == 0, resumed.stderr[-500:]
    assert out.read_bytes().startswith(current[0])
    assert [
        (row_id, without_timing(record))
        for row_id, record in batch_rows(out, profile=contract_model.profile)
    ] == [(row_id, without_timing(record)) for row_id, record in completed]
