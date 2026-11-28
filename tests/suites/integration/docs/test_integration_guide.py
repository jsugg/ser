"""Run every example in docs/integration.md, in order, against a stand-in model.

Every fenced block in the guide carries a mark. An ``example`` block is either a file the guide tells
the reader to save, which a later shell example must use, or a shell example, which this module runs
with bash and which must exit 0. A ``not-run`` block must be one of the skips listed here, with the
same reason. Any other block, a missing example or an extra one fails the module.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from ser._internal.features.feature_extractor import extract_feature_from_signal
from ser._internal.models.artifact_envelope import build_model_artifact

pytestmark = pytest.mark.integration

_GUIDE = Path(__file__).resolve().parents[4] / "docs" / "integration.md"
_MARK = re.compile(r"<!-- (example|not-run): (.+?) -->")
_FENCE = re.compile(r"\s*(```|~~~)")
_FILES = {
    "provenance.json": "json",
    "service.py": "python",
    "recheck.py": "python",
    "inline.py": "python",
}
_SHELL = (
    "convert",
    "run-service",
    "run-recheck",
    "batch-interrupt",
    "batch-resume",
    "batch-exit-codes",
    "run-inline",
)
_SKIPS = {"needs network access": "bash"}
_LABELS = ["angry", "calm", "happy", "neutral", "sad"]


@dataclass(frozen=True)
class _Block:
    kind: str
    name: str
    language: str
    body: str
    line: int


def _blocks(text: str) -> list[_Block]:
    lines = text.splitlines()
    blocks: list[_Block] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        mark = _MARK.fullmatch(line)
        if mark is None:
            assert not _FENCE.match(line), f"line {index + 1}: a fenced block without a mark"
            assert (
                "<!-- example" not in line and "<!-- not-run" not in line
            ), f"line {index + 1}: a malformed mark"
            index += 1
            continue
        opening = lines[index + 1] if index + 1 < len(lines) else ""
        assert opening.startswith("```"), f"line {index + 1}: a mark not followed by a block"
        end = next((j for j in range(index + 2, len(lines)) if lines[j] == "```"), None)
        assert end is not None, f"line {index + 2}: an unterminated block"
        body = "\n".join(lines[index + 2 : end]) + "\n"
        blocks.append(_Block(mark[1], mark[2], opening[3:].strip(), body, index + 1))
        index = end + 1
    return blocks


def _manifest() -> list[_Block]:
    """The guide's examples in document order, after checking them against the exact manifest."""
    blocks = _blocks(_GUIDE.read_text(encoding="utf-8"))
    examples = [block for block in blocks if block.kind == "example"]
    names = [block.name for block in examples]
    assert len(names) == len(set(names)), f"example names repeat: {names}"
    expected = {**_FILES, **dict.fromkeys(_SHELL, "bash")}
    assert {block.name: block.language for block in examples} == expected
    assert [name for name in names if name in _SHELL] == list(_SHELL)
    skips = sorted((block.name, block.language) for block in blocks if block.kind == "not-run")
    assert skips == sorted(_SKIPS.items())
    for position, block in enumerate(examples):
        if block.name in _FILES:
            used = re.compile(rf"(?<![\w.-]){re.escape(block.name)}(?![\w.-])")
            assert any(
                later.name in _SHELL and used.search(later.body)
                for later in examples[position + 1 :]
            ), f"{block.name} is not used by a later shell example"
    return examples


def _env(**extra: str) -> dict[str, str]:
    bin_dir = str(Path(sys.executable).parent)
    return {
        **os.environ,
        "PATH": os.pathsep.join([bin_dir, os.environ.get("PATH", "")]),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        **extra,
    }


def _run(argv: list[str], cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, cwd=cwd, capture_output=True, text=True, check=False, env=_env(**env), timeout=600
    )


def _write_legacy_model(path: Path) -> None:
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(48_000) / 16_000)
    size = int(extract_feature_from_signal(tone.astype(np.float32), 16_000).shape[0])
    x = np.random.default_rng(0).normal(size=(40, size))
    y = [_LABELS[i % len(_LABELS)] for i in range(len(x))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = MLPClassifier(hidden_layer_sizes=(8,), max_iter=50, random_state=0).fit(x, y)
    path.write_bytes(pickle.dumps(build_model_artifact(model, size, len(x), y)))


def _write_audio(directory: Path) -> None:
    rng = np.random.default_rng(1)
    turn = rng.uniform(-9_000, 9_000, 32_000).astype("<i2")
    turn.tofile(directory / "turn.pcm")
    sf.write(directory / "a.wav", turn, 16_000, subtype="PCM_16")
    sf.write(
        directory / "speech.wav", rng.uniform(-0.3, 0.3, (88_200, 2)), 44_100, subtype="PCM_16"
    )
    sf.write(directory / "short.wav", rng.uniform(-0.3, 0.3, 3_200).astype(np.float32), 16_000)
    sf.write(directory / "long.wav", np.full(1_936_000, 0.1, np.float32), 16_000)
    sf.write(directory / "silent.wav", np.zeros(16_000, np.float32), 16_000)
    (directory / "broken.wav").write_bytes(b"RIFF....WAVEfmt ")
    (directory / "odd.pcm").write_bytes(b"\x01\x02\x03")


@dataclass(frozen=True)
class _Guide:
    work: Path
    digest: str
    outputs: dict[str, subprocess.CompletedProcess[str]]


@pytest.fixture(scope="module")
def guide(tmp_path_factory: pytest.TempPathFactory) -> _Guide:
    """Every example of the guide, run in order in one directory with a stand-in model and audio."""
    examples = _manifest()
    bin_dir = Path(sys.executable).parent
    assert (bin_dir / "ser").is_file() and (bin_dir / "python").is_file()
    work = tmp_path_factory.mktemp("guide")
    _write_legacy_model(work / "trusted.pkl")
    _write_audio(work)
    outputs: dict[str, subprocess.CompletedProcess[str]] = {}
    digest = ""
    for block in examples:
        if block.name in _FILES:
            (work / block.name).write_text(block.body, encoding="utf-8")
            continue
        script = ["bash", "-euo", "pipefail", "-c", block.body]
        result = _run(script, work, EXPECTED_MODEL_SHA256=digest)
        assert result.returncode == 0, (block.name, result.stdout, result.stderr)
        outputs[block.name] = result
        if block.name == "convert":
            digest = hashlib.sha256((work / "model.ser").read_bytes()).hexdigest()
    assert list(outputs) == list(_SHELL)
    return _Guide(work, digest, outputs)


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_examples_convert_store_recheck_and_warm_up(guide: _Guide) -> None:
    converted = guide.outputs["convert"].stdout
    shown = json.loads(converted[: converted.rindex("}") + 1])
    assert shown["verified"] is True
    assert "stand-in" in converted and '"open"' in converted
    assert converted.split()[-2:] == [guide.digest, "model.ser"]

    assert guide.outputs["run-service"].stdout == ""
    rows = _rows(guide.work / "readings.jsonl")
    assert [(row["source"], row["status"], row["has_reading"]) for row in rows] == [
        ("a.wav", "ok", True),
        ("turn.pcm", "ok", True),
    ]
    assert {row["record"]["model_sha256"] for row in rows} == {guide.digest}
    assert rows[1]["input"] == {"format": "pcm_s16le", "sample_rate_hz": 16_000, "language": "en"}
    assert {row["max_threads"] for row in rows} == {2}

    assert guide.outputs["run-recheck"].stdout.splitlines() == [
        "a.wav agrees",
        "turn.pcm agrees",
    ]
    assert guide.outputs["run-inline"].stdout == "ok\n"


def test_the_batch_example_resumes_after_an_interrupted_run(guide: _Guide) -> None:
    assert guide.outputs["batch-interrupt"].stdout.split() == ["32"]
    resumed = guide.outputs["batch-resume"]
    assert resumed.stdout == ""
    assert json.loads(resumed.stderr) == {
        "analyzed": 30,
        "read": 62,
        "skipped": 32,
        "statuses": {"ok": 60, "silent": 1, "unreadable": 1},
    }
    rows = _rows(guide.work / "results" / "readings.jsonl")
    assert [row["id"] for row in rows] == [f"call-{i:02d}" for i in range(1, 63)]
    assert [row["record"]["status"] for row in rows[-3:]] == ["ok", "silent", "unreadable"]
    assert {row["record"]["model_sha256"] for row in rows} == {guide.digest}
    assert sorted(os.listdir(guide.work / "results")) == [
        ".legacy.jsonl.lock",
        ".readings.jsonl.lock",
        "readings.jsonl",
    ]
    codes = guide.outputs["batch-exit-codes"].stderr.splitlines()
    assert codes == [
        "ser analyze: The existing output is not an ordered input prefix.",
        "ser analyze: model is not conforming; see --allow-legacy-baseline.",
    ]


def test_the_service_stores_every_status_and_continues_after_a_source_failure(
    guide: _Guide,
) -> None:
    sources = [
        "speech.wav",
        "short.wav",
        "long.wav",
        "silent.wav",
        "broken.wav",
        "missing.wav",
        "odd.pcm",
        "missing.pcm",
        "turn.pcm",
    ]
    stored = _run(
        [sys.executable, "service.py", "model.ser", "statuses.jsonl", *sources],
        guide.work,
        SER_MODEL_SHA256=guide.digest,
    )
    assert stored.returncode == 0, stored.stderr
    rows = _rows(guide.work / "statuses.jsonl")
    assert [(row["source"], row["status"], row["source_error"]) for row in rows] == [
        ("speech.wav", "ok", None),
        ("short.wav", "too_short", None),
        ("long.wav", "too_long", None),
        ("silent.wav", "silent", None),
        ("broken.wav", "unreadable", None),
        ("missing.wav", "unreadable", None),
        ("odd.pcm", None, "ValueError"),
        ("missing.pcm", None, "FileNotFoundError"),
        ("turn.pcm", "ok", None),
    ]
    records = {row["source"]: row["record"] for row in rows}
    assert records["speech.wav"]["audio"] == {"duration_s": 2.0, "input_sample_rate_hz": 44_100}
    assert records["short.wav"]["audio"]["duration_s"] == pytest.approx(0.2)
    assert records["long.wav"]["audio"]["duration_s"] == pytest.approx(121.0)
    for source in ("broken.wav", "missing.wav"):
        assert records[source]["audio"] == {"duration_s": None, "input_sample_rate_hz": None}
    for row in rows:
        assert row["has_reading"] is (row["status"] == "ok")
        if row["record"] is not None and not row["has_reading"]:
            verdict = ("labels", "top_label", "confidence", "frames")
            assert all(row["record"][field] is None for field in verdict)

    rechecked = _run(
        [sys.executable, "recheck.py", "model.ser", "statuses.jsonl"],
        guide.work,
        SER_MODEL_SHA256=guide.digest,
    )
    assert rechecked.returncode == 0, rechecked.stderr
    assert rechecked.stdout.splitlines() == ["speech.wav agrees", "turn.pcm agrees"]


def test_the_recheck_reports_a_score_outside_the_tolerance(guide: _Guide) -> None:
    rows = _rows(guide.work / "readings.jsonl")
    labels = rows[0]["record"]["labels"]
    label = min(labels, key=labels.get)
    labels[label] += 1e-5
    (guide.work / "altered.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    rechecked = _run(
        [sys.executable, "recheck.py", "model.ser", "altered.jsonl"],
        guide.work,
        SER_MODEL_SHA256=guide.digest,
    )
    assert rechecked.returncode == 0, rechecked.stderr
    assert rechecked.stdout.splitlines() == ["a.wav DIFFERS", "turn.pcm agrees"]


def test_the_service_refuses_a_model_other_than_the_deployed_one(guide: _Guide) -> None:
    refused = _run(
        [sys.executable, "service.py", "model.ser", "refused.jsonl", "a.wav"],
        guide.work,
        SER_MODEL_SHA256="0" * 64,
    )
    assert refused.returncode == 1
    assert "not the one this service was deployed with" in refused.stderr
    assert not (guide.work / "refused.jsonl").exists()
