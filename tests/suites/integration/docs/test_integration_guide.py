"""Run every example in docs/integration.md against a stand-in model."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import shlex
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from ser._internal.features.feature_extractor import extract_feature_from_signal
from ser._internal.models.artifact_envelope import build_model_artifact

pytestmark = pytest.mark.integration

_GUIDE = Path(__file__).resolve().parents[4] / "docs" / "integration.md"
_BLOCK = re.compile(r"<!-- (example|not-run): ([^>]+?) -->\n```(\w+)\n(.*?)\n```", re.DOTALL)
_LABELS = ["angry", "calm", "happy", "neutral", "sad"]


def _examples() -> dict[str, str]:
    text = _GUIDE.read_text(encoding="utf-8")
    blocks = _BLOCK.findall(text)
    assert (
        len(blocks) == text.count("\n```") // 2
    ), "every fenced block needs an example or not-run mark"
    examples = {name: body + "\n" for kind, name, _, body in blocks if kind == "example"}
    assert len(examples) == sum(kind == "example" for kind, *_ in blocks), "example names repeat"
    return examples


def _env(**extra: str) -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", **extra}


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
    sf.write(
        directory / "speech.wav", rng.uniform(-0.3, 0.3, (88_200, 2)), 44_100, subtype="PCM_16"
    )
    sf.write(directory / "short.wav", rng.uniform(-0.3, 0.3, 3_200).astype(np.float32), 16_000)
    sf.write(directory / "silent.wav", np.zeros(16_000, np.float32), 16_000)
    rng.uniform(-9_000, 9_000, 32_000).astype("<i2").tofile(directory / "turn.pcm")
    (directory / "broken.wav").write_bytes(b"RIFF....WAVEfmt ")


@pytest.fixture(scope="module")
def guide(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """A directory holding the guide's examples, a converted stand-in model and audio."""
    work = tmp_path_factory.mktemp("guide")
    examples = _examples()
    for name, body in examples.items():
        if name != "convert":
            (work / name).write_text(body, encoding="utf-8")
    _write_legacy_model(work / "trusted.pkl")
    _write_audio(work)
    printed = []
    for line in examples["convert"].splitlines():
        argv = shlex.split(line)
        if argv[0] == "ser":
            argv = [sys.executable, "-m", "ser", *argv[1:]]
        result = _run(argv, work)
        assert result.returncode == 0, (line, result.stderr)
        printed.append(result.stdout)
    digest = hashlib.sha256((work / "model.ser").read_bytes()).hexdigest()
    assert printed[2].split()[0] == digest
    shown = json.loads(printed[1])
    assert shown["verified"] is True
    assert "open" in printed[1] and "stand-in" in printed[1]
    return work, digest


def test_the_service_stores_one_row_per_source_and_a_recheck_agrees(
    guide: tuple[Path, str],
) -> None:
    work, digest = guide
    sources = ["speech.wav", "short.wav", "silent.wav", "turn.pcm", "broken.wav", "missing.wav"]
    stored = _run(
        [sys.executable, "service.py", "model.ser", "readings.jsonl", *sources],
        work,
        SER_MODEL_SHA256=digest,
    )
    assert stored.returncode == 0, stored.stderr
    assert stored.stdout == ""
    rows = [json.loads(line) for line in (work / "readings.jsonl").read_text().splitlines()]
    assert [(row["source"], row["status"], row["has_reading"]) for row in rows] == [
        ("speech.wav", "ok", True),
        ("short.wav", "too_short", False),
        ("silent.wav", "silent", False),
        ("turn.pcm", "ok", True),
        ("broken.wav", "unreadable", False),
        ("missing.wav", "unreadable", False),
    ]
    assert {row["model_sha256"] for row in rows} == {digest}
    assert rows[0]["record"]["audio"] == {"duration_s": 2.0, "input_sample_rate_hz": 44_100}
    assert rows[1]["record"]["audio"]["duration_s"] == pytest.approx(0.2)
    assert all(row["record"]["labels"] is None for row in rows if not row["has_reading"])

    rechecked = _run(
        [sys.executable, "recheck.py", "model.ser", "readings.jsonl"], work, SER_MODEL_SHA256=digest
    )
    assert rechecked.returncode == 0, rechecked.stderr
    assert rechecked.stdout.splitlines() == ["speech.wav agrees"]


def test_the_service_refuses_a_model_other_than_the_deployed_one(guide: tuple[Path, str]) -> None:
    work, _ = guide
    refused = _run(
        [sys.executable, "service.py", "model.ser", "refused.jsonl", "speech.wav"],
        work,
        SER_MODEL_SHA256="0" * 64,
    )
    assert refused.returncode == 1
    assert "not the one this service was deployed with" in refused.stderr
    assert not (work / "refused.jsonl").exists()


def test_the_inline_warm_up_example_analyses(guide: tuple[Path, str]) -> None:
    work, _ = guide
    result = _run([sys.executable, "inline.py", "model.ser", "speech.wav"], work)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "ok\n"
