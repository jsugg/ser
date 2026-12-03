"""Follow docs/integration.md as each of its two readers, from an empty directory, with a stand-in model.

Every fenced block in the guide carries a mark. An ``example`` block is either a file the guide tells
the reader to save, which a later shell example must use, or a shell example, which this module runs
with bash and which must exit 0. Each shell example runs in a new bash process that starts with the
variables the earlier examples of the same reader exported. A ``not-run`` block must be one of the skips listed
here, with the same reason. Any other block, a missing example or an extra one fails the module.

The publisher reader starts with only ``model.ser`` and replaces the digest placeholder with its
digest. The converting reader starts with only ``trusted.pkl``. Blocks listed in ``_ONLY`` belong to
one reader; every other example is run by both.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import shlex
import signal
import subprocess
import sys
import time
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
    "policy-provenance.json": "json",
    "policy.py": "python",
    "policy.json": "json",
}
_SHELL = (
    "publisher-digest",
    "convert",
    "convert-digest",
    "sample-audio",
    "run-service",
    "run-policy",
    "run-set-policy",
    "run-recheck",
    "batch-first",
    "batch-resume",
    "batch-changed-input",
    "batch-legacy",
    "batch-language",
    "run-inline",
)
_ONLY = {
    "publisher-digest": "publisher",
    "provenance.json": "convert",
    "convert": "convert",
    "convert-digest": "convert",
    "batch-legacy": "convert",
    "policy-provenance.json": "convert",
    "policy.py": "convert",
    "run-policy": "convert",
    "policy.json": "convert",
    "run-set-policy": "convert",
    "batch-language": "convert",
}
_READERS = ("publisher", "convert")
_PLACEHOLDER = "<publisher-digest>"
_RECORD_VERSION = "ser.utterance/v2"
_SKIPS = {
    "needs network access": "bash",
    "downloads the checkpoint and exports the graph": "bash",
}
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
        assert "ser.utterance/v1" not in block.body, f"{block.name} shows a version 1 record"
        if block.name in _FILES:
            used = re.compile(rf"(?<![\w.-]){re.escape(block.name)}(?![\w.-])")
            assert any(
                later.name in _SHELL and used.search(later.body)
                for later in examples[position + 1 :]
            ), f"{block.name} is not used by a later shell example"
    return examples


def _env(**extra: str) -> dict[str, str]:
    bin_dir = str(Path(sys.executable).parent)
    inherited = {
        key: value
        for key, value in os.environ.items()
        if key not in {"EXPECTED_MODEL_SHA256", "SER_MODEL_SHA256"}
    }
    return {
        **inherited,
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
    reader: str
    work: Path
    digest: str
    outputs: dict[str, subprocess.CompletedProcess[str]]


def _publish_model(directory: Path, provenance: str) -> Path:
    """A model as a publisher would hand it over, built outside the reader's directory."""
    directory.mkdir()
    _write_legacy_model(directory / "trusted.pkl")
    (directory / "provenance.json").write_text(provenance, encoding="utf-8")
    argv = ["ser", "models", "convert", "--trust-pickle", "--provenance", "provenance.json"]
    built = _run([*argv, "trusted.pkl", "model.ser"], directory)
    assert built.returncode == 0, built.stderr
    return directory / "model.ser"


def _follow(reader: str, root: Path) -> _Guide:
    """Every example of one reader, in order, from an empty directory, keeping exported variables."""
    examples = [block for block in _manifest() if _ONLY.get(block.name, reader) == reader]
    bin_dir = Path(sys.executable).parent
    assert (bin_dir / "ser").is_file() and (bin_dir / "python").is_file()
    work = root / "work"
    work.mkdir()
    digest = ""
    if reader == "publisher":
        provenance = next(block.body for block in _manifest() if block.name == "provenance.json")
        published = _publish_model(root / "publisher", provenance)
        (work / "model.ser").write_bytes(published.read_bytes())
        digest = hashlib.sha256(published.read_bytes()).hexdigest()
        assert os.listdir(work) == ["model.ser"]
    else:
        _write_legacy_model(work / "trusted.pkl")
        assert os.listdir(work) == ["trusted.pkl"]
    state = root / "shell.env"
    state.write_text("", encoding="utf-8")
    saved = shlex.quote(str(state))
    outputs: dict[str, subprocess.CompletedProcess[str]] = {}
    for block in examples:
        if block.name in _FILES:
            (work / block.name).write_text(block.body, encoding="utf-8")
            continue
        body = block.body
        if block.name == "publisher-digest":
            assert body.count(_PLACEHOLDER) == 1, body
            body = body.replace(_PLACEHOLDER, digest)
        script = f"source {saved}\n{body}export -p > {saved}\n"
        result = _run(["bash", "-euo", "pipefail", "-c", script], work)
        assert result.returncode == 0, (block.name, result.stdout, result.stderr)
        outputs[block.name] = result
        if block.name == "convert":
            digest = hashlib.sha256((work / "model.ser").read_bytes()).hexdigest()
    assert list(outputs) == [name for name in _SHELL if _ONLY.get(name, reader) == reader]
    return _Guide(reader, work, digest, outputs)


@pytest.fixture(scope="module")
def _followed() -> dict[str, _Guide]:
    return {}


def _guide_of(reader: str, followed: dict[str, _Guide], factory: pytest.TempPathFactory) -> _Guide:
    if reader not in followed:
        followed[reader] = _follow(reader, factory.mktemp(reader))
    return followed[reader]


@pytest.fixture(params=_READERS)
def guide(
    request: pytest.FixtureRequest,
    _followed: dict[str, _Guide],
    tmp_path_factory: pytest.TempPathFactory,
) -> _Guide:
    return _guide_of(request.param, _followed, tmp_path_factory)


@pytest.fixture
def converted(_followed: dict[str, _Guide], tmp_path_factory: pytest.TempPathFactory) -> _Guide:
    return _guide_of("convert", _followed, tmp_path_factory)


def _rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row.get("record") is not None:
            assert row["record"]["schema_version"] == _RECORD_VERSION
    return rows


def _shown(output: str) -> None:
    """Every line an example prints is shown in the guide as it is printed."""
    text = _GUIDE.read_text(encoding="utf-8")
    for line in output.strip().splitlines():
        assert f"`{line}`" in text, line


def test_the_examples_convert_store_recheck_and_warm_up(guide: _Guide) -> None:
    if guide.reader == "convert":
        converted = guide.outputs["convert"].stdout
        shown = json.loads(converted[: converted.rindex("}") + 1])
        assert shown["verified"] is True
        assert "stand-in" in converted and '"open"' in converted
        assert converted.split()[-2:] == [guide.digest, "model.ser"]
        assert guide.outputs["convert-digest"].stdout == ""

    assert guide.outputs["run-service"].stdout == ""
    rows = _rows(guide.work / "readings.jsonl")
    assert [(row["source"], row["status"], row["has_reading"]) for row in rows] == [
        ("a.wav", "ok", True),
        ("turn.pcm", "ok", True),
    ]
    assert {row["record"]["model_sha256"] for row in rows} == {guide.digest}
    policy = {
        (row["record"]["confidence_floor"], row["record"]["proven_language_set_id"]) for row in rows
    }
    assert policy == {(None, None)}
    assert rows[1]["input"] == {"format": "pcm_s16le", "sample_rate_hz": 16_000, "language": "en"}
    assert {row["max_threads"] for row in rows} == {2}

    assert guide.outputs["run-recheck"].stdout.splitlines() == [
        "a.wav agrees",
        "turn.pcm agrees",
    ]
    assert guide.outputs["run-inline"].stdout == "ok\n"


def test_the_policy_example_withholds_the_reading_language_first(converted: _Guide) -> None:
    printed = converted.outputs["run-policy"].stdout
    withheld = "withheld ['confidence', 'language', 'scores']"
    assert printed.splitlines() == [
        "floor 0.9, languages ('en',)",
        f"None: {_RECORD_VERSION} language_unproven, top_label None, {withheld}",
        f"es: {_RECORD_VERSION} language_unproven, top_label None, {withheld}",
        f"en: {_RECORD_VERSION} low_confidence, top_label None, {withheld}",
    ]
    _shown(printed)


def test_the_set_policy_example_declares_the_same_policy_on_a_copy(converted: _Guide) -> None:
    printed = converted.outputs["run-set-policy"].stdout
    end = printed.index("}") + 1
    model, declared = (converted.work / name for name in ("model.ser", "declared.ser"))
    assert json.loads(printed[:end]) == {
        "input_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(declared.read_bytes()).hexdigest(),
    }
    assert printed[end:].strip().splitlines() == (
        converted.outputs["run-policy"].stdout.strip().splitlines()
    )


def _summary(stderr: str) -> dict[str, object]:
    """The batch summary: the last line on stderr. A library may print warnings before it."""
    summary = json.loads(stderr.splitlines()[-1])
    assert isinstance(summary, dict)
    return summary


def test_the_batch_example_prints_the_counts_the_guide_shows(guide: _Guide) -> None:
    text = _GUIDE.read_text(encoding="utf-8")
    first = guide.outputs["batch-first"]
    resumed = guide.outputs["batch-resume"]
    assert first.stdout == "" and resumed.stdout == ""
    assert _summary(first.stderr) == {
        "analyzed": 32,
        "read": 32,
        "skipped": 0,
        "statuses": {"ok": 32},
    }
    assert _summary(resumed.stderr) == {
        "analyzed": 30,
        "read": 62,
        "skipped": 32,
        "statuses": {"ok": 60, "silent": 1, "unreadable": 1},
    }
    for printed in (first.stderr, resumed.stderr):
        assert f"`{printed.splitlines()[-1]}`" in text
    if guide.reader == "convert":
        hinted = guide.outputs["batch-language"]
        assert _summary(hinted.stderr) == {
            "analyzed": 2,
            "read": 2,
            "skipped": 0,
            "statuses": {"low_confidence": 2},
        }
        _shown(hinted.stderr.splitlines()[-1])
        for row in _rows(guide.work / "results" / "hinted.jsonl"):
            record = row["record"]
            assert (record["confidence_floor"], record["proven_language_set_id"]) == (
                0.9,
                "stand-in-en",
            )
            assert record["top_label"] is None
            assert record["unaccepted_model_output"]["language"] == "en"
    rows = _rows(guide.work / "results" / "readings.jsonl")
    assert [row["id"] for row in rows] == [f"call-{i:02d}" for i in range(1, 63)]
    assert [row["record"]["status"] for row in rows[-3:]] == ["ok", "silent", "unreadable"]
    assert {row["record"]["model_sha256"] for row in rows} == {guide.digest}
    assert guide.outputs["batch-changed-input"].stderr == (
        "ser analyze: The existing output is not an ordered input prefix.\n"
    )
    listing = [".readings.jsonl.lock", "readings.jsonl"]
    if guide.reader == "convert":
        assert guide.outputs["batch-legacy"].stderr == (
            "ser: error: The legacy model requires baseline opt-in.\n"
        )
        listing = [".hinted.jsonl.lock", ".legacy.jsonl.lock", *listing, "hinted.jsonl"]
        listing.sort()
    assert sorted(os.listdir(guide.work / "results")) == listing


def test_an_interrupted_batch_resumes_to_a_complete_output(
    converted: _Guide, tmp_path: Path
) -> None:
    sources = [converted.work / "a.wav"] * 60 + [
        converted.work / "silent.wav",
        converted.work / "missing.wav",
    ]
    ids = [f"call-{i:02d}" for i in range(1, 63)]
    manifest = tmp_path / "recordings.jsonl"
    manifest.write_text(
        "".join(
            json.dumps({"id": i, "path": str(path)}) + "\n"
            for i, path in zip(ids, sources, strict=True)
        ),
        encoding="utf-8",
    )
    (tmp_path / "results").mkdir()
    out = tmp_path / "results" / "readings.jsonl"
    argv = ["ser", "analyze", "--model", str(converted.work / "model.ser")]
    argv += ["--manifest", str(manifest), "--out", str(out)]
    progress = tmp_path / "progress.log"
    with progress.open("w", encoding="utf-8") as log:
        batch = subprocess.Popen([*argv, "--progress"], stderr=log, env=_env())
        deadline = time.monotonic() + 600
        while "Analyzed 45/" not in progress.read_text(encoding="utf-8"):
            assert batch.poll() is None, progress.read_text(encoding="utf-8")
            assert time.monotonic() < deadline
            time.sleep(0.05)
        batch.send_signal(signal.SIGKILL)
        assert batch.wait(timeout=60) == -signal.SIGKILL
    held = _rows(out) if out.exists() else []
    assert [row["id"] for row in held] == ids[: len(held)]

    resumed = _run([*argv, "--summary"], tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    summary = _summary(resumed.stderr)
    assert (summary["read"], summary["skipped"]) == (62, len(held))
    assert summary["analyzed"] == 62 - len(held)
    assert summary["statuses"] == {"ok": 60, "silent": 1, "unreadable": 1}
    assert [row["id"] for row in _rows(out)] == ids


def test_the_service_stores_every_status_and_continues_after_a_source_failure(
    converted: _Guide,
) -> None:
    (converted.work / "extra").mkdir()
    _write_audio(converted.work / "extra")
    names = [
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
    sources = [f"extra/{name}" for name in names]
    stored = _run(
        [sys.executable, "service.py", "model.ser", "statuses.jsonl", *sources],
        converted.work,
        SER_MODEL_SHA256=converted.digest,
    )
    assert stored.returncode == 0, stored.stderr
    rows = _rows(converted.work / "statuses.jsonl")
    assert [(row["source"], row["status"], row["source_error"]) for row in rows] == [
        ("extra/speech.wav", "ok", None),
        ("extra/short.wav", "too_short", None),
        ("extra/long.wav", "too_long", None),
        ("extra/silent.wav", "silent", None),
        ("extra/broken.wav", "unreadable", None),
        ("extra/missing.wav", "unreadable", None),
        ("extra/odd.pcm", None, "ValueError"),
        ("extra/missing.pcm", None, "FileNotFoundError"),
        ("extra/turn.pcm", "ok", None),
    ]
    records = {row["source"]: row["record"] for row in rows}
    speech = records["extra/speech.wav"]["audio"]
    assert speech == {"duration_s": 2.0, "input_sample_rate_hz": 44_100}
    assert records["extra/short.wav"]["audio"]["duration_s"] == pytest.approx(0.2)
    assert records["extra/long.wav"]["audio"]["duration_s"] == pytest.approx(121.0)
    for source in ("extra/broken.wav", "extra/missing.wav"):
        assert records[source]["audio"] == {"duration_s": None, "input_sample_rate_hz": None}
    for row in rows:
        assert row["has_reading"] is (row["status"] == "ok")
        if row["record"] is not None and not row["has_reading"]:
            verdict = ("labels", "top_label", "confidence", "frames")
            assert all(row["record"][field] is None for field in verdict)

    rechecked = _run(
        [sys.executable, "recheck.py", "model.ser", "statuses.jsonl"],
        converted.work,
        SER_MODEL_SHA256=converted.digest,
    )
    assert rechecked.returncode == 0, rechecked.stderr
    assert rechecked.stdout.splitlines() == ["extra/speech.wav agrees", "extra/turn.pcm agrees"]


def test_the_recheck_reports_a_score_outside_the_tolerance(converted: _Guide) -> None:
    rows = _rows(converted.work / "readings.jsonl")
    labels = rows[0]["record"]["labels"]
    label = min(labels, key=labels.get)
    labels[label] += 1e-5
    (converted.work / "altered.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    rechecked = _run(
        [sys.executable, "recheck.py", "model.ser", "altered.jsonl"],
        converted.work,
        SER_MODEL_SHA256=converted.digest,
    )
    assert rechecked.returncode == 0, rechecked.stderr
    assert rechecked.stdout.splitlines() == ["a.wav DIFFERS", "turn.pcm agrees"]


def test_the_service_refuses_a_model_other_than_the_deployed_one(converted: _Guide) -> None:
    refused = _run(
        [sys.executable, "service.py", "model.ser", "refused.jsonl", "a.wav"],
        converted.work,
        SER_MODEL_SHA256="0" * 64,
    )
    assert refused.returncode == 1
    assert "not the one this service was deployed with" in refused.stderr
    assert not (converted.work / "refused.jsonl").exists()


def test_fast_feature_version_default_matches_training_help(tmp_path: Path) -> None:
    from tests.suites.unit.analysis.test_analyzer_inputs import contrast_model

    guide = _GUIDE.read_text(encoding="utf-8")
    assert "Fast training writes feature version 3 by default." in guide
    assert "`ser --train --fast-feature-version 2`" in guide
    assert "`manifest.features.version`" in guide

    help_result = _run(["ser", "--help"], tmp_path)
    assert help_result.returncode == 0, help_result.stderr
    help_text = " ".join(help_result.stdout.split())
    assert "--fast-feature-version {2,3}" in help_text
    assert (
        "Handcrafted feature version of the new fast model (default: 3, which agrees "
        "within 1e-9 across the tested platforms at any input sample rate)"
    ) in help_text

    model = contrast_model(tmp_path / "portable.ser", 3)
    shown = _run(["ser", "models", "show", str(model)], tmp_path)
    assert shown.returncode == 0, shown.stderr
    assert json.loads(shown.stdout)["manifest"]["features"]["version"] == 3
