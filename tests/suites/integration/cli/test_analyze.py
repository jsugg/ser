"""Batch CLI contract tests using generated audio and a tiny stand-in model."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.suites.unit.analysis._json_schema_subset import validate
from tests.suites.unit.analysis._stand_ins import (
    CANONICAL_RATE_HZ,
    FailingClassifier,
    noise,
    silence,
    tone,
    write_model,
    write_wav,
)

from ser._internal.analysis.batch import _CHUNK_ROWS
from ser._internal.features.feature_extractor import extract_feature_from_signal
from ser._internal.models import artifact_safe
from ser._internal.models.artifact_cli import run_models_command
from ser.api import AnalysisConfig, UtteranceAnalyzer, utterance_record_json_schema

_PRIVATE = "caller-content-never-logged"
_PAUSE_BEFORE_RENAME = """
import os
import sys
from ser.__main__ import main

output = sys.argv.pop(1)
after_first = sys.argv[1] == "after-first"
if after_first:
    sys.argv.pop(1)

def pause_before_publish(event, args):
    if event == "os.rename" and os.fspath(args[1]) == output:
        if after_first and not os.path.exists(output):
            return
        print("ready to rename", file=sys.stderr, flush=True)
        sys.stdin.buffer.read(1)

sys.addaudithook(pause_before_publish)
main()
"""


@pytest.fixture(scope="module")
def batch_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("batch-model")
    size = int(extract_feature_from_signal(tone(3.0), CANONICAL_RATE_HZ).size)
    return write_model(directory / "synthetic.pkl", feature_size=size)


def _argv(*args: str | Path) -> list[str]:
    return [sys.executable, "-m", "ser", "analyze", *map(str, args)]


@pytest.fixture(scope="module")
def safe_batch_model(tmp_path_factory: pytest.TempPathFactory, batch_model: Path) -> Path:
    directory: Path = tmp_path_factory.mktemp("safe-batch-model")
    return _convert_batch_model(directory, batch_model, {})


def _convert_batch_model(directory: Path, batch_model: Path, policy: dict[str, object]) -> Path:
    provenance = directory / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                **policy,
                "training_audio": {
                    "sample_rate_hz": CANONICAL_RATE_HZ,
                    "channels": 1,
                    "canonical_conversion": True,
                },
                "datasets": [
                    {
                        "name": "synthetic",
                        "licence": "MIT",
                        "licence_class": "open",
                        "source": "generated",
                    }
                ],
            }
        )
    )
    safe = directory / "synthetic.ser"
    argv = [
        "convert",
        "--trust-pickle",
        "--provenance",
        str(provenance),
        str(batch_model),
        str(safe),
    ]
    assert run_models_command(argv) == 0
    return safe


@pytest.mark.parametrize(
    ("policy", "status"),
    [
        ({"confidence_floor": 1.0}, "low_confidence"),
        ({"proven_language_set": {"id": "fixture/v1", "languages": ["en"]}}, "language_unproven"),
    ],
)
def test_batch_writes_and_resumes_no_reading_status(
    tmp_path: Path, batch_model: Path, policy: dict[str, object], status: str
) -> None:
    model = _convert_batch_model(tmp_path, batch_model, policy)
    audio = write_wav(tmp_path / "audio" / "tone.wav", tone(0.35))
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(json.dumps({"id": "clip", "path": str(audio.relative_to(tmp_path))}) + "\n")
    out = tmp_path / "out.jsonl"
    args = ("--manifest", manifest, "--out", out, "--model", model, "--summary")

    for analyzed in (1, 0):
        result = _run(*args)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stderr) == {
            "read": 1,
            "analyzed": analyzed,
            "skipped": 1 - analyzed,
            "statuses": {status: 1},
        }
        (row,) = _rows(out)
        assert row["record"]["status"] == status
        assert validate(row["record"], utterance_record_json_schema()) == []
        assert row["record"]["unaccepted_model_output"]["language"] is None


def _run(*args: str | Path, python_warnings: str | None = None) -> subprocess.CompletedProcess[str]:
    env = None if python_warnings is None else {**os.environ, "PYTHONWARNINGS": python_warnings}
    return subprocess.run(
        _argv(*args), capture_output=True, text=True, timeout=90, check=False, env=env
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
    assert not data or data.endswith(b"\n")
    return [json.loads(line) for line in data.splitlines()]


def test_batch_records_failures_and_summarizes_resume(tmp_path: Path, batch_model: Path) -> None:
    audio = write_wav(tmp_path / "audio" / "tone.wav", tone(0.35))
    manifest = tmp_path / f"{_PRIVATE}.jsonl"
    manifest.write_text(
        json.dumps({"id": "opaque\né", "path": "audio/tone.wav", "ignore": _PRIVATE})
        + "\n"
        + json.dumps({"id": "second", "path": f"audio/{_PRIVATE}.wav"})
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "output.jsonl"
    args = (
        "--manifest",
        manifest,
        "--out",
        out,
        "--model",
        batch_model,
        "--allow-legacy-baseline",
        "--threads",
        "1",
        "--summary",
        "--log-level",
        "DEBUG",
    )
    first = _run(*args)
    assert first.returncode == 0, first.stderr
    assert first.stdout == ""
    assert _PRIVATE not in first.stderr
    rows = _rows(out)
    assert [row["id"] for row in rows] == ["opaque\né", "second"]
    for row in rows:
        assert row.keys() == {"id", "record"}
        assert validate(row["record"], utterance_record_json_schema()) == []
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=batch_model,
        allow_legacy_baseline=True,
        config=AnalysisConfig(max_threads=1),
    ) as analyzer:
        expected = analyzer.analyze(audio)
    expected["timing_ms"] = rows[0]["record"]["timing_ms"]
    assert rows[0]["record"] == expected
    assert _PRIVATE not in out.read_text()
    counts = {"ok": 1, "unreadable": 1}
    assert [row["record"]["status"] for row in rows] == list(counts)
    assert json.loads(first.stderr.splitlines()[-1]) == {
        "read": 2,
        "analyzed": 2,
        "skipped": 0,
        "statuses": counts,
    }

    before = out.read_bytes()
    again = _run(*args)
    assert again.returncode == 0, again.stderr
    assert again.stdout == ""
    assert out.read_bytes() == before
    assert json.loads(again.stderr.splitlines()[-1]) == {
        "read": 2,
        "analyzed": 0,
        "skipped": 2,
        "statuses": counts,
    }


def test_batch_summary_out_covers_resumed_output_and_is_private(
    tmp_path: Path, batch_model: Path
) -> None:
    audio = write_wav(tmp_path / "audio" / "tone.wav", tone(0.35))
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(
        json.dumps({"id": "ok", "path": str(audio.relative_to(tmp_path))})
        + "\n"
        + json.dumps({"id": "missing", "path": "audio/missing.wav"})
        + "\n"
    )
    out, summary_path = tmp_path / "out.jsonl", tmp_path / "summary.json"
    args = (
        "--manifest",
        manifest,
        "--out",
        out,
        "--model",
        batch_model,
        "--allow-legacy-baseline",
        "--summary-out",
        summary_path,
    )
    assert _run(*args).returncode == 0
    first_summary = json.loads(summary_path.read_text())
    assert first_summary["schema_version"] == "ser.batch.summary/v1"
    assert first_summary["total_rows"] == 2
    assert first_summary["status_counts"] == {"ok": 1, "unreadable": 1}
    assert first_summary["label_counts"] == {"happy": 1}
    assert str(audio) not in summary_path.read_text()
    assert _run(*args).returncode == 0
    assert json.loads(summary_path.read_text()) == first_summary


def test_batch_summary_out_has_null_confidence_without_ok_rows(
    tmp_path: Path, batch_model: Path
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    manifest = source / "input.jsonl"
    manifest.write_text('{"id":"missing","path":"missing.wav"}\n')
    out, summary_path = tmp_path / "out.jsonl", tmp_path / "summary.json"
    result = _run(
        "--manifest",
        manifest,
        "--out",
        out,
        "--model",
        batch_model,
        "--allow-legacy-baseline",
        "--summary-out",
        summary_path,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(summary_path.read_text())
    assert summary["confidence"] is None
    assert summary["status_counts"] == {"unreadable": 1}


def test_summary_out_requires_batch_input() -> None:
    result = _run("--out", "out.jsonl", "--summary-out", "summary.json")
    assert result.returncode == 2
    assert "--manifest" in result.stderr or "--dir" in result.stderr


def test_batch_continues_after_model_error(tmp_path: Path) -> None:
    feature_size = int(extract_feature_from_signal(tone(3.0), CANONICAL_RATE_HZ).size)
    model = write_model(
        tmp_path / "model.pkl", feature_size=feature_size, classifier_type=FailingClassifier
    )
    audio = tmp_path / "audio"
    write_wav(audio / "b-error.wav", tone(0.35))
    write_wav(audio / "c-short.wav", tone(0.1))
    write_wav(audio / "d-silent.wav", silence(0.35))
    manifest = tmp_path / "input.jsonl"
    names = ["a-missing.wav", "b-error.wav", "c-short.wav", "d-silent.wav"]
    manifest.write_text(
        "".join(json.dumps({"id": name, "path": f"audio/{name}"}) + "\n" for name in names)
    )
    out = tmp_path / "out.jsonl"
    result = _run("--manifest", manifest, "--out", out, "--model", model, "--allow-legacy-baseline")
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    rows = _rows(out)
    assert [row["id"] for row in rows] == names
    assert [row["record"]["status"] for row in rows] == [
        "unreadable",
        "model_error",
        "too_short",
        "silent",
    ]


@pytest.mark.parametrize("python_warnings", [None, "ignore::FutureWarning"])
def test_batch_directory_is_sorted_and_quiet(
    tmp_path: Path, batch_model: Path, python_warnings: str | None
) -> None:
    audio = tmp_path / "audio"
    for name in ("b.WAV", "a.wav", "nested/c.wav"):
        write_wav(audio / name, tone(0.1))
    (audio / "not-a-wav.txt").touch()
    out = tmp_path / "output.jsonl"
    args = ("--dir", audio, "--out", out, "--model", batch_model, "--allow-legacy-baseline")
    result = _run(*args, python_warnings=python_warnings)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == (
        "ser analyze: Loading a legacy pickle analysis model is deprecated; "
        "use a safe model artifact.\n"
    )
    assert [row["id"] for row in _rows(out)] == ["a.wav", "b.WAV"]


def test_batch_safe_model_prints_no_legacy_notice(tmp_path: Path, safe_batch_model: Path) -> None:
    audio = write_wav(tmp_path / "audio" / "a.wav", tone(0.35))
    out = tmp_path / "output.jsonl"
    result = _run("--dir", audio.parent, "--out", out, "--model", safe_batch_model)
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""
    assert [row["record"]["status"] for row in _rows(out)] == ["ok"]


@pytest.mark.parametrize(
    "last_line",
    [b'{"id":"first","path":"another.wav"}', b'{"id":"second"}', b"{not-json", b"\xff"],
)
def test_batch_rejects_bad_manifest_without_exposing_content(
    tmp_path: Path,
    last_line: bytes,
) -> None:
    manifest = tmp_path / f"{_PRIVATE}.jsonl"
    manifest.write_bytes(b'{"id":"first","path":"audio/missing.wav"}\n' + last_line + b"\n")
    out = tmp_path / "output.jsonl"
    result = _run("--manifest", manifest, "--out", out)
    assert result.returncode == 2
    assert "manifest row 2" in result.stderr
    assert _PRIVATE not in result.stderr
    assert result.stdout == ""
    assert not out.exists()


@pytest.mark.parametrize("existing", [b'{"id":"clip"}', b'{"id":"another","record":{}}\n'])
def test_batch_refuses_an_invalid_checkpoint(tmp_path: Path, existing: bytes) -> None:
    manifest = tmp_path / "input.jsonl"
    manifest.write_text('{"id":"clip","path":"audio/x.wav"}\n')
    out = tmp_path / "output.jsonl"
    out.write_bytes(existing)
    result = _run("--manifest", manifest, "--out", out)
    assert result.returncode == 2
    assert "existing output" in result.stderr
    assert out.read_bytes() == existing


def test_batch_never_writes_in_the_audio_directory(tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    wav = write_wav(audio / "input.wav", tone(0.1))
    original = wav.read_bytes()
    result = _run("--dir", audio, "--out", audio / "output.jsonl")
    assert result.returncode == 2
    assert "audio directory" in result.stderr
    assert list(audio.iterdir()) == [wav]
    assert wav.read_bytes() == original


def test_batch_empty_input_needs_no_model(tmp_path: Path) -> None:
    manifest = tmp_path / "input.jsonl"
    manifest.touch()
    out = tmp_path / "output.jsonl"
    result = _run("--manifest", manifest, "--out", out, "--summary")
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert out.read_bytes() == b""
    assert json.loads(result.stderr) == {"read": 0, "analyzed": 0, "skipped": 0, "statuses": {}}


@pytest.mark.parametrize("source", ["--manifest", "--dir"])
def test_batch_rejects_a_model_change_on_partial_resume(
    tmp_path: Path, batch_model: Path, source: str
) -> None:
    manifest = tmp_path / "input.jsonl"
    manifest.write_text('{"id":"first","path":"audio/missing.wav"}\n')
    audio = tmp_path / "audio"
    audio.mkdir()
    (audio / "first.wav").touch()
    path = manifest if source == "--manifest" else audio
    out = tmp_path / "output.jsonl"
    args = (source, path, "--out", out, "--allow-legacy-baseline", "--model")
    first = _run(*args, batch_model)
    assert first.returncode == 0, first.stderr
    checkpoint = out.read_bytes()
    with manifest.open("a") as stream:
        stream.write('{"id":"second","path":"audio/missing.wav"}\n')
    (audio / "second.wav").touch()
    changed = tmp_path / f"{_PRIVATE}.pkl"
    changed.write_bytes(batch_model.read_bytes() + b"\x00")
    resume = _run(*args, changed)
    assert resume.returncode == 2
    assert resume.stdout == ""
    assert resume.stderr == "ser: error: The model digest does not match.\n"
    assert out.read_bytes() == checkpoint


@pytest.fixture(scope="module")
def refused_models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.suites.unit.analysis.test_analyzer_inputs import contrast_model

    directory: Path = tmp_path_factory.mktemp("refused-models")
    safe = contrast_model(directory / "safe.ser", 2).read_bytes()
    manifest_end = 18 + int.from_bytes(safe[14:18], "big")
    manifest = json.loads(safe[18:manifest_end])
    features = manifest["features"]

    def rewrite(name: str, **changes: object) -> None:
        header = json.dumps({**manifest, **changes}).encode()
        body = safe[:14] + len(header).to_bytes(4, "big") + header + safe[manifest_end:-32]
        (directory / name).write_bytes(body + hashlib.sha256(body).digest())

    rewrite("profile.ser", profile="unknown")
    rewrite("feature-version.ser", features={**features, "version": 4})
    rewrite("baseline.ser", features={**features, "training_audio": None})
    rewrite("feature-subset.ser", features={**features, "enabled": None})
    rewrite("licence.ser", provenance={**manifest["provenance"], "datasets": []})
    rewrite("model-id.ser", model_id=None)
    rewrite("label-set-id.ser", label_set_id=None)
    rewrite("payload-digest.ser", payload_sha256="0" * 64)
    (directory / "unknown.ser").write_bytes(b"unknown format")
    (directory / "truncated.ser").write_bytes(artifact_safe.MAGIC)
    (directory / "checksum.ser").write_bytes(safe[:-1] + bytes([safe[-1] ^ 1]))
    (directory / "format-version.ser").write_bytes(safe[:10] + b"\x00\x00\x00\xff" + safe[14:])
    (directory / "broken.pkl").write_bytes(b"\x80\x04")
    with (directory / "oversize.ser").open("wb") as stream:
        stream.truncate(artifact_safe.MAX_FILE_SIZE + 1)
    if hasattr(os, "mkfifo"):
        os.mkfifo(directory / "fifo")
    write_model(directory / "legacy.pkl", feature_size=7)
    write_model(directory / "profile.pkl", feature_size=7, profile="medium")
    return directory


@pytest.mark.parametrize("source", ["--manifest", "--dir"])
@pytest.mark.parametrize(
    ("model", "opt_in", "reason"),
    [
        ("missing.ser", False, "No model file is available."),
        (".", False, "The model file could not be read."),
        ("fifo", False, "The model must be a regular file."),
        ("oversize.ser", False, "Invalid model file size."),
        ("unknown.ser", False, "Unrecognised model format."),
        ("legacy.pkl", False, "The legacy model requires baseline opt-in."),
        ("baseline.ser", False, "The model requires baseline opt-in."),
        ("feature-subset.ser", True, "The model does not record its feature subset."),
        ("profile.ser", False, "Invalid safe model profile."),
        ("profile.pkl", True, "The model does not match the requested profile."),
        ("broken.pkl", True, "The model artifact could not be opened."),
        ("truncated.ser", False, "Invalid safe model format size."),
        ("checksum.ser", False, "The safe model digest does not match."),
        ("payload-digest.ser", False, "The safe model payload digest does not match."),
        ("licence.ser", True, "The model licence record is incomplete."),
        ("model-id.ser", False, "Invalid safe model model id."),
        ("label-set-id.ser", False, "Invalid safe model label set id."),
        (
            "format-version.ser",
            False,
            "The safe model uses newer format version 255; supported: 1.",
        ),
        (
            "feature-version.ser",
            False,
            "Unsupported handcrafted feature version 4 in fast feature contract.",
        ),
    ],
)
def test_batch_model_refusal(
    tmp_path: Path, refused_models: Path, source: str, model: str, opt_in: bool, reason: str
) -> None:
    if model == "fifo" and not hasattr(os, "mkfifo"):
        pytest.skip("named pipes require POSIX")
    audio = tmp_path / "audio"
    audio.mkdir()
    (audio / "x.wav").touch()
    manifest = tmp_path / "in.jsonl"
    manifest.write_text('{"id":"clip","path":"audio/x.wav"}\n')
    out = tmp_path / "output.jsonl"
    path = manifest if source == "--manifest" else audio
    options = ("--allow-legacy-baseline",) if opt_in else ()
    result = _run(source, path, "--out", out, "--model", refused_models / model, *options)
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert result.stderr == f"ser: error: {reason}\n"
    assert not out.exists()


def test_batch_does_not_echo_unrecognized_arguments(tmp_path: Path) -> None:
    result = _run("--manifest", tmp_path / _PRIVATE, "--unexpected", _PRIVATE)
    assert result.returncode == 2
    assert "usage: ser analyze" in result.stderr
    assert _PRIVATE not in result.stderr
    assert result.stdout == ""


@pytest.mark.skipif(sys.platform != "linux", reason="SIGKILL process-resume proof")
def test_batch_cleans_staging_after_kill_before_rename(tmp_path: Path, batch_model: Path) -> None:
    manifest = tmp_path / "input.jsonl"
    manifest.write_text('{"id":"clip","path":"audio/missing.wav"}\n')
    directory = tmp_path / "outputs"
    directory.mkdir()
    out = directory / "output[1].jsonl"
    args = ("--manifest", manifest, "--out", out, "--model", batch_model, "--allow-legacy-baseline")
    argv = [sys.executable, "-c", _PAUSE_BEFORE_RENAME, str(out), "analyze", *map(str, args)]
    _kill_after_event(argv, b"ready to rename")
    assert not out.exists()
    sidecar = out.with_name(f".{out.name}.lock")
    (abandoned,) = set(directory.iterdir()) - {sidecar}
    prefix = f".{out.name}.ser-batch-"
    assert re.fullmatch(re.escape(prefix) + r"[a-z0-9_]{8}", abandoned.name)

    files = [
        ".output1.jsonl.ser-batch-abcd1234",
        prefix + "x.ser-batch-abcd1234",
        prefix + "x.lock",
        prefix + "notes.txt",
        prefix + "abcd1234.bak",
        prefix + "abcd12345",
        prefix + "ABCd1234",
        prefix + "abc",
        prefix,
    ]
    for name in files:
        (directory / name).write_bytes(b"keep")
    link = directory / (prefix + "link1234")
    link.symlink_to(manifest)
    folder = directory / (prefix + "dir12345")
    folder.mkdir()
    (folder / "child").touch()
    before = set(directory.iterdir())

    result = _run(*args)
    assert result.returncode == 0, result.stderr
    assert [row["id"] for row in _rows(out)] == ["clip"]
    assert before - set(directory.iterdir()) == {abandoned}
    assert set(directory.iterdir()) - before == {out}
    assert all((directory / name).read_bytes() == b"keep" for name in files)
    assert link.readlink() == manifest and manifest.is_file()
    assert (folder / "child").is_file()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX output locking")
def test_batch_cleanup_preserves_other_writers_lock(tmp_path: Path) -> None:
    manifest = tmp_path / "input.jsonl"
    manifest.touch()
    out = tmp_path / "out.jsonl"
    live = tmp_path / "out.jsonl.ser-batch-x"
    other = tmp_path / "other.jsonl"
    lock = live.with_name(f".{live.name}.lock")
    args = ["--manifest", str(manifest), "--out"]

    def paused(path: Path) -> list[str]:
        return [sys.executable, "-c", _PAUSE_BEFORE_RENAME, str(path), "analyze", *args, str(path)]

    with (
        _process_at_event(paused(live), b"ready to rename") as writer,
        _process_at_event(paused(other), b"ready to rename") as independent,
    ):
        original_lock = lock.stat()
        assert _run(*args, out).returncode == 0
        contender = _run(*args, live)
        writer.communicate(input=b"\n", timeout=30)
        independent.communicate(input=b"\n", timeout=30)
        assert (contender.returncode, writer.returncode, independent.returncode) == (2, 0, 0)
        assert os.path.samestat(original_lock, lock.stat())
    assert contender.stderr == "ser analyze: Another batch owns the output lock.\n"
    assert live.read_bytes() == other.read_bytes() == out.read_bytes() == b""


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX output locking")
def test_batch_refuses_concurrent_writer(tmp_path: Path, batch_model: Path) -> None:
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(
        '{"id":"first","path":"audio/x.wav"}\n{"id":"second","path":"audio/y.wav"}\n'
    )
    out = tmp_path / f"{_PRIVATE}.jsonl"
    args = ("--manifest", manifest, "--out", out, "--model", batch_model, "--allow-legacy-baseline")
    argv = [sys.executable, "-c", _PAUSE_BEFORE_RENAME, str(out), "analyze", *map(str, args)]
    with _process_at_event(argv, b"ready to rename") as writer:
        contender = _run(*args)
        assert contender.returncode == 2, contender.stderr
        assert contender.stdout == ""
        assert contender.stderr == "ser analyze: Another batch owns the output lock.\n"
        assert not out.exists()
        stdout, stderr = writer.communicate(input=b"\n", timeout=30)
        assert writer.returncode == 0, stderr
        assert stdout == b""
    assert [row["id"] for row in _rows(out)] == ["first", "second"]
    assert out.with_name(f".{out.name}.lock").is_file()


@contextmanager
def _process_at_event(
    argv: list[str], target: bytes, *, limit_s: float = 90
) -> Iterator[subprocess.Popen[bytes]]:
    with subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        assert process.stderr is not None
        deadline = time.monotonic() + limit_s
        pending = b""
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stderr, selectors.EVENT_READ)
                while True:
                    assert selector.select(max(0, deadline - time.monotonic())), pending
                    chunk = os.read(process.stderr.fileno(), 8192)
                    assert chunk, (process.poll(), pending)
                    lines = (pending + chunk).split(b"\n")
                    pending = lines.pop()
                    if target in lines:
                        break
            yield process
        finally:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)


def _kill_after_event(argv: list[str], target: bytes, *, limit_s: float = 90) -> None:
    with _process_at_event(argv, target, limit_s=limit_s) as process:
        process.kill()
        stdout, _ = process.communicate(timeout=10)
        assert process.returncode == -signal.SIGKILL
        assert stdout == b""


# A failure bound for one start-to-kill step of the resume test; at rest a step takes
# well under a minute.
_STEP_LIMIT_S = 300


@pytest.mark.skipif(sys.platform != "linux", reason="SIGKILL process-resume proof")
def test_batch_sigkill_resume_keeps_every_row_once(tmp_path: Path, batch_model: Path) -> None:
    # Each kill lands at a random offset inside a chunk-wide window, two chunks after the
    # previous window, so every resume skips published rows and redoes a partial chunk.
    # More recordings would only lengthen each step.
    windows = [(40 + 3 * _CHUNK_ROWS * k, 40 + (3 * k + 1) * _CHUNK_ROWS) for k in range(3)]
    total = windows[-1][1] + 2 * _CHUNK_ROWS
    audio = tmp_path / "audio"
    ids = [f"{i:04d}.wav" for i in range(total)]
    for i, name in enumerate(ids):
        samples = tone(0.32) if i % 2 == 0 else noise(0.32, seed=i)
        write_wav(audio / name, samples, subtype="PCM_16")
    out = tmp_path / "output.jsonl"
    argv = _argv(
        "--dir",
        audio,
        "--out",
        out,
        "--model",
        batch_model,
        "--allow-legacy-baseline",
        "--threads",
        "1",
        "--progress",
        "--summary",
    )
    # The kill points differ per run; SER_TEST_RESUME_SEED replays the seed a failure printed.
    seed = int(os.environ.get("SER_TEST_RESUME_SEED", random.SystemRandom().randrange(2**32)))
    print(f"resume seed {seed}")
    rng = random.Random(seed)
    saved = b""
    rows: list[dict[str, Any]] = []
    for start, stop in windows:
        cut = rng.randrange(start, stop)
        _kill_after_event(argv, f"Analyzed {cut}/{total}".encode("ascii"), limit_s=_STEP_LIMIT_S)
        snapshot = out.read_bytes()
        assert len(snapshot) > len(saved)
        assert snapshot.startswith(saved)
        saved = snapshot
        rows = _rows(out)
        assert len(rows) < total
        assert [row["id"] for row in rows] == ids[: len(rows)]
        # The command prints its progress after publishing the chunk that progress completes,
        # so a resume may redo at most the rows of one unpublished chunk.
        assert len(rows) % _CHUNK_ROWS == 0
        assert len(rows) >= cut // _CHUNK_ROWS * _CHUNK_ROWS

    final = subprocess.run(argv, capture_output=True, text=True, timeout=_STEP_LIMIT_S, check=False)
    assert final.returncode == 0, final.stderr
    assert final.stdout == ""
    assert out.read_bytes().startswith(saved)
    assert [row["id"] for row in _rows(out)] == ids
    assert json.loads(final.stderr.splitlines()[-1]) == {
        "read": total,
        "analyzed": total - len(rows),
        "skipped": len(rows),
        "statuses": {"ok": total},
    }


def test_v3_batch_scores_and_resume_are_bound_to_the_artifact(tmp_path: Path) -> None:
    from tests.suites.unit.analysis._contract import without_timing
    from tests.suites.unit.analysis.test_analyzer_inputs import (
        contrast_model,
        direct_contrast_scores,
    )

    v2 = contrast_model(tmp_path / "v2.ser", 2)
    v3 = contrast_model(tmp_path / "v3.ser", 3)
    manifest = tmp_path / "manifest.jsonl"
    samples = tone(0.35, sample_rate_hz=8000)
    path = write_wav(tmp_path / "audio" / "clip.wav", samples, sample_rate_hz=8000)
    rows = [json.dumps({"id": key, "path": "audio/clip.wav"}) + "\n" for key in ("one", "two")]
    manifest.write_text(rows[0])
    out = tmp_path / "out.jsonl"
    args = ("--manifest", manifest, "--out", out, "--model")
    initial = _run(*args, v3)
    assert initial.returncode == 0, initial.stderr
    prefix = out.read_bytes()

    manifest.write_text("".join(rows))
    wrong = _run(*args, v2)
    assert wrong.returncode == 2
    assert wrong.stderr == "ser: error: The model digest does not match.\n"
    assert out.read_bytes() == prefix

    resumed = _run(*args, v3)
    assert resumed.returncode == 0, resumed.stderr
    actual = _rows(out)
    assert out.read_bytes().startswith(prefix)
    assert [row["id"] for row in actual] == ["one", "two"]

    old_out = tmp_path / "old.jsonl"
    manifest.write_text(rows[0])
    old_args = ("--manifest", manifest, "--out", old_out, "--model")
    old = _run(*old_args, v2)
    assert old.returncode == 0, old.stderr
    old_prefix = old_out.read_bytes()
    manifest.write_text("".join(rows))
    attempt = _run(*old_args, v3)
    assert attempt.returncode == 2
    assert attempt.stderr == "ser: error: The model digest does not match.\n"
    assert old_out.read_bytes() == old_prefix

    with UtteranceAnalyzer.load(
        profile="fast", model_path=v3, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        direct = analyzer.analyze(path)
    assert _rows(old_out)[0]["record"]["model_id"] == direct["model_id"]
    assert [without_timing(row["record"]) for row in actual] == [without_timing(direct)] * 2
    expected = direct_contrast_scores(v3, samples, 8000, 3)[0]
    assert direct["labels"] == pytest.approx(expected, abs=1e-12, rel=0)


def test_batch_help_lists_language() -> None:
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    assert "--language {en,es,pt}" in result.stdout
    assert "Language hint for every recording without its own (en, es or pt)" in " ".join(
        result.stdout.split()
    )


def test_batch_rejects_invalid_language_option(tmp_path: Path) -> None:
    manifest = tmp_path / "input.jsonl"
    manifest.touch()
    out = tmp_path / "output.jsonl"
    result = _run("--manifest", manifest, "--out", out, "--language", "fr")
    assert result.returncode == 2
    assert result.stdout == ""
    assert "--language {en,es,pt}" in result.stderr
    assert result.stderr.endswith(
        "ser analyze: error: invalid arguments (see ser analyze --help)\n"
    )
    assert not out.exists()


@pytest.mark.parametrize("language", ["fr", "EN", "", 1, True, ["en"], {}])
def test_batch_rejects_invalid_manifest_language(tmp_path: Path, language: object) -> None:
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(
        '{"id":"first","path":"audio/missing.wav"}\n'
        + json.dumps({"id": "second", "path": "audio/missing.wav", "language": language})
        + "\n"
    )
    out = tmp_path / "output.jsonl"
    result = _run("--manifest", manifest, "--out", out)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "ser analyze: Invalid manifest row 2.\n"
    assert not out.exists()


def test_batch_checks_manifest_language_before_output(tmp_path: Path) -> None:
    manifest = tmp_path / "input.jsonl"
    out = tmp_path / "missing" / "output.jsonl"
    manifest.write_text('{"id":"clip","path":"audio/missing.wav","language":"fr"}\n')
    invalid_row = _run("--manifest", manifest, "--out", out)
    assert invalid_row.returncode == 2
    assert invalid_row.stdout == ""
    assert invalid_row.stderr == "ser analyze: Invalid manifest row 1.\n"

    manifest.write_text('{"id":"clip","path":"audio/missing.wav","language":"en"}\n')
    invalid_out = _run("--manifest", manifest, "--out", out)
    assert invalid_out.returncode == 2
    assert invalid_out.stdout == ""
    assert (
        invalid_out.stderr == "ser analyze: The output directory must exist and be a directory.\n"
    )
    assert not out.parent.exists()


@pytest.fixture(scope="module")
def proven_batch_model(tmp_path_factory: pytest.TempPathFactory, batch_model: Path) -> Path:
    directory = tmp_path_factory.mktemp("proven-batch-model")
    return _convert_batch_model(
        directory, batch_model, {"proven_language_set": {"id": "fixture/v1", "languages": ["en"]}}
    )


def _tone_manifest(tmp_path: Path, entries: list[dict[str, object]]) -> Path:
    audio = write_wav(tmp_path / "audio" / "tone.wav", tone(0.35))
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(
        "".join(
            json.dumps({"id": str(index), "path": str(audio.relative_to(tmp_path)), **entry}) + "\n"
            for index, entry in enumerate(entries)
        )
    )
    return manifest


def test_batch_rejects_invalid_language_in_last_manifest_row(
    tmp_path: Path, safe_batch_model: Path
) -> None:
    manifest = _tone_manifest(tmp_path, [{}] * 39 + [{"language": "fr"}])
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    out = output_dir / "records.jsonl"
    result = _run(
        "--manifest", manifest, "--out", out, "--model", safe_batch_model, "--language", "en"
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "ser analyze: Invalid manifest row 40.\n"
    assert list(output_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("option", "status", "withheld_language"),
    [
        ((), "language_unproven", None),
        (("--language", "en"), "ok", None),
        (("--language", "es"), "language_unproven", "es"),
    ],
)
def test_batch_uses_language_option(
    tmp_path: Path,
    proven_batch_model: Path,
    option: tuple[str, ...],
    status: str,
    withheld_language: str | None,
) -> None:
    manifest = _tone_manifest(tmp_path, [{}])
    out = tmp_path / "output.jsonl"
    result = _run("--manifest", manifest, "--out", out, "--model", proven_batch_model, *option)
    assert result.returncode == 0, result.stderr
    (row,) = _rows(out)
    record = row["record"]
    assert record["status"] == status
    if status == "language_unproven":
        assert record["unaccepted_model_output"]["language"] == withheld_language


def test_batch_manifest_language_overrides_option(tmp_path: Path, proven_batch_model: Path) -> None:
    manifest = _tone_manifest(tmp_path, [{"language": "en"}, {"language": "es"}])
    out = tmp_path / "output.jsonl"
    result = _run(
        "--manifest",
        manifest,
        "--out",
        out,
        "--model",
        proven_batch_model,
        "--language",
        "es",
        "--progress",
        "--summary",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    progress_first, progress_second, summary = (
        line
        for line in result.stderr.splitlines()
        if line.startswith(("Analyzed ", '{"analyzed":'))
    )
    assert (progress_first, progress_second) == ("Analyzed 1/2", "Analyzed 2/2")
    assert json.loads(summary) == {
        "read": 2,
        "analyzed": 2,
        "skipped": 0,
        "statuses": {"ok": 1, "language_unproven": 1},
    }
    first, second = _rows(out)
    assert first.keys() == second.keys() == {"id", "record"}
    assert first["record"]["status"] == "ok"
    assert second["record"]["status"] == "language_unproven"
    assert second["record"]["unaccepted_model_output"]["language"] == "es"


def test_batch_null_and_missing_language_use_option(
    tmp_path: Path, proven_batch_model: Path
) -> None:
    manifest = _tone_manifest(tmp_path, [{"language": None}, {}])
    out = tmp_path / "output.jsonl"
    result = _run(
        "--manifest", manifest, "--out", out, "--model", proven_batch_model, "--language", "en"
    )
    assert result.returncode == 0, result.stderr
    assert [row["record"]["status"] for row in _rows(out)] == ["ok", "ok"]


def test_batch_directory_uses_language_option(tmp_path: Path, proven_batch_model: Path) -> None:
    audio = write_wav(tmp_path / "audio" / "tone.wav", tone(0.35))
    out = tmp_path / "output.jsonl"
    result = _run(
        "--dir", audio.parent, "--out", out, "--model", proven_batch_model, "--language", "en"
    )
    assert result.returncode == 0, result.stderr
    assert [row["record"]["status"] for row in _rows(out)] == ["ok"]


def test_batch_language_preserves_scores_without_proven_set(
    tmp_path: Path, safe_batch_model: Path
) -> None:
    manifest = _tone_manifest(tmp_path, [{}])
    unhinted = tmp_path / "unhinted.jsonl"
    hinted = tmp_path / "hinted.jsonl"
    args = ("--manifest", manifest, "--model", safe_batch_model)
    first = _run(*args, "--out", unhinted)
    second = _run(*args, "--out", hinted, "--language", "en")
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    (before,) = _rows(unhinted)
    (after,) = _rows(hinted)
    assert before["record"]["status"] == after["record"]["status"] == "ok"
    assert before["record"]["labels"] == after["record"]["labels"]
    assert before["record"]["frames"] == after["record"]["frames"]


def _partial_language_batch(
    tmp_path: Path, model: Path, *option: str, status: str
) -> tuple[tuple[str | Path, ...], Path, bytes]:
    manifest = _tone_manifest(tmp_path, [{}] * (_CHUNK_ROWS + 1))
    out = tmp_path / "output.jsonl"
    args = ("--manifest", manifest, "--out", out, "--model", model, "--threads", "1")
    argv = [
        sys.executable,
        "-c",
        _PAUSE_BEFORE_RENAME,
        str(out),
        "after-first",
        "analyze",
        *map(str, (*args, *option)),
    ]
    _kill_after_event(argv, b"ready to rename")
    assert [row["record"]["status"] for row in _rows(out)] == [status] * _CHUNK_ROWS
    return args, out, out.read_bytes()


def _assert_language_resume_refused(
    resume: subprocess.CompletedProcess[str], out: Path, checkpoint: bytes
) -> None:
    assert resume.returncode == 2, resume.stderr
    assert resume.stdout == ""
    assert [line for line in resume.stderr.splitlines() if line.startswith("ser analyze: ")] == [
        "ser analyze: The existing output was written with another language hint."
    ]
    assert out.read_bytes() == checkpoint


@pytest.mark.skipif(sys.platform != "linux", reason="SIGKILL process-resume proof")
def test_batch_resume_refuses_adding_language_to_unproven_rows(
    tmp_path: Path, proven_batch_model: Path
) -> None:
    args, out, checkpoint = _partial_language_batch(
        tmp_path, proven_batch_model, status="language_unproven"
    )
    _assert_language_resume_refused(_run(*args, "--language", "en"), out, checkpoint)


@pytest.mark.skipif(sys.platform != "linux", reason="SIGKILL process-resume proof")
def test_batch_resume_refuses_removing_language_from_ok_rows(
    tmp_path: Path, proven_batch_model: Path
) -> None:
    args, out, checkpoint = _partial_language_batch(
        tmp_path, proven_batch_model, "--language", "en", status="ok"
    )
    _assert_language_resume_refused(_run(*args), out, checkpoint)


@pytest.mark.skipif(sys.platform != "linux", reason="SIGKILL process-resume proof")
def test_batch_resume_completes_with_same_language(
    tmp_path: Path, proven_batch_model: Path
) -> None:
    args, out, checkpoint = _partial_language_batch(
        tmp_path, proven_batch_model, "--language", "en", status="ok"
    )
    resume = _run(*args, "--language", "en")
    assert resume.returncode == 0, resume.stderr
    assert out.read_bytes().startswith(checkpoint)
    assert [row["record"]["status"] for row in _rows(out)] == ["ok"] * (_CHUNK_ROWS + 1)


@pytest.mark.skipif(sys.platform != "linux", reason="SIGKILL process-resume proof")
def test_batch_resume_refuses_unproven_language_for_ok_rows(
    tmp_path: Path, proven_batch_model: Path
) -> None:
    args, out, checkpoint = _partial_language_batch(
        tmp_path, proven_batch_model, "--language", "en", status="ok"
    )
    _assert_language_resume_refused(_run(*args, "--language", "es"), out, checkpoint)


def test_batch_resume_refuses_changing_language_of_low_confidence_row(
    tmp_path: Path, batch_model: Path
) -> None:
    model = _convert_batch_model(
        tmp_path,
        batch_model,
        {
            "confidence_floor": 1.0,
            "proven_language_set": {"id": "fixture/en-pt", "languages": ["en", "pt"]},
        },
    )
    manifest = _tone_manifest(tmp_path, [{}])
    out = tmp_path / "output.jsonl"
    args = ("--manifest", manifest, "--out", out, "--model", model)
    first = _run(*args, "--language", "en")
    assert first.returncode == 0, first.stderr
    (row,) = _rows(out)
    assert row["record"]["status"] == "low_confidence"
    assert row["record"]["unaccepted_model_output"]["language"] == "en"
    checkpoint = out.read_bytes()

    _assert_language_resume_refused(_run(*args, "--language", "pt"), out, checkpoint)


def test_batch_resume_compares_the_manifest_language(
    tmp_path: Path, proven_batch_model: Path
) -> None:
    manifest = _tone_manifest(tmp_path, [{"language": "es"}])
    out = tmp_path / "output.jsonl"
    args = ("--manifest", manifest, "--out", out, "--model", proven_batch_model, "--language", "en")
    first = _run(*args)
    assert first.returncode == 0, first.stderr
    (row,) = _rows(out)
    assert row["record"]["status"] == "language_unproven"
    assert row["record"]["unaccepted_model_output"]["language"] == "es"
    checkpoint = out.read_bytes()

    same_hint = _run(*args)
    assert same_hint.returncode == 0, same_hint.stderr
    assert out.read_bytes() == checkpoint

    entry = json.loads(manifest.read_text())
    entry["language"] = "pt"
    manifest.write_text(json.dumps(entry) + "\n")
    _assert_language_resume_refused(_run(*args), out, checkpoint)


def test_batch_resume_refuses_removing_language_from_finished_ok_rows(
    tmp_path: Path, proven_batch_model: Path
) -> None:
    manifest = _tone_manifest(tmp_path, [{}])
    out = tmp_path / "output.jsonl"
    args = ("--manifest", manifest, "--out", out, "--model", proven_batch_model)
    first = _run(*args, "--language", "en")
    assert first.returncode == 0, first.stderr
    (row,) = _rows(out)
    assert row["record"]["status"] == "ok"
    assert row["record"]["proven_language_set_id"] == "fixture/v1"
    checkpoint = out.read_bytes()

    _assert_language_resume_refused(_run(*args), out, checkpoint)
