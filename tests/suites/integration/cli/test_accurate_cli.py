"""`ser --file` and `ser analyze` with `--profile accurate`: safe models only, offline."""

from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from tests.suites.integration.cli.test_safe_fast_workflow import _ENCODER_STAND_INS, _cli, _tone

from ser._internal.config.schema import default_profile_model_id, profile_artifact_file_names
from ser._internal.models.artifact_safe import ReadingPolicy, encode_model
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

_OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
_NO_NETWORK = """
import socket
import sys


def _refuse_network(event, args):
    if event == "socket.getaddrinfo" or (
        event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6)
    ):
        raise RuntimeError("network access")


sys.addaudithook(_refuse_network)
"""
_WITHOUT_ACCURATE_EXTRA = """
import importlib.util

_find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, *args, **kwargs: (
    None if name in ("torch", "transformers") else _find_spec(name, *args, **kwargs)
)
"""
_PICKLE_OPENS = """
import os
import sys


def _record_pickle_open(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        if os.fsdecode(args[0]).endswith(".pkl"):
            with open({events!r}, "a") as stream:
                print(os.path.basename(os.fsdecode(args[0])), file=stream)


sys.addaudithook(_record_pickle_open)
"""
_EXTRA_REFUSAL = "Install `ser[accurate]` to use accurate analysis."
_LEGACY_NAME = profile_artifact_file_names(profile="accurate")[0]
_SAFE_NAME = str(Path(_LEGACY_NAME).with_suffix(".ser"))


def _safe_accurate_bytes(width: int = 16) -> bytes:
    encoder = default_profile_model_id("accurate")
    classifier = MLPClassifier(hidden_layer_sizes=(2,), solver="lbfgs", random_state=1)
    classifier.fit(np.random.default_rng(1).normal(size=(4, width)), ["happy", "sad"] * 2)
    classifier.coefs_[-1].fill(0)
    classifier.intercepts_[-1].fill(5)
    return encode_model(
        classifier,
        model_id="tiny-accurate",
        encoder_model_id=encoder,
        profile="accurate",
        encoder_licence=LicenceRecord(encoder.partition("@")[0], "MIT", "open", "fixture"),
        training_audio=TrainingAudioForm(16000, 1, True),
        datasets=(LicenceRecord("fixture", "MIT", "open", "fixture"),),
        feature_version=1,
        frame_size_seconds=0.5,
        frame_stride_seconds=0.5,
        pooling_strategy="mean_std",
        reading_policy=ReadingPolicy(
            confidence_floor=0.5, proven_language_set_id="fixture-en", proven_languages=("en",)
        ),
    )


def _trap(path: Path, sentinel: Path) -> Path:
    """A pickle that creates `sentinel` if anything ever unpickles it."""

    class _Opens:
        def __reduce__(self) -> tuple[object, tuple[str, str]]:
            return (open, (str(sentinel), "w"))

    path.write_bytes(pickle.dumps(_Opens()))
    return path


def _setup(tmp_path: Path, *, hook: str = "", models: dict[str, bytes] | None = None) -> Path:
    (tmp_path / "sitecustomize.py").write_text(_NO_NETWORK + hook + _ENCODER_STAND_INS)
    folder = tmp_path / "models"
    folder.mkdir()
    for name, content in (models or {}).items():
        (folder / name).write_bytes(content)
    audio = tmp_path / "audio"
    audio.mkdir()
    _tone(audio / "one.wav", rate=16_000, seconds=1.0)
    _tone(audio / "two.wav", frequency=700, rate=16_000, seconds=1.0)
    (tmp_path / "results").mkdir()
    return audio


def _predict(
    tmp_path: Path, audio: Path, worker: bool, **env: str
) -> subprocess.CompletedProcess[str]:
    return _cli(
        tmp_path,
        "--file",
        str(audio / "one.wav"),
        "--profile",
        "accurate",
        "--language",
        "en",
        "--no-transcript",
        "--preflight",
        "off",
        use_worker=False,
        **{"SER_ACCURATE_PROCESS_ISOLATION": str(worker).lower(), **_OFFLINE, **env},
    )


def _analyze(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return _cli(tmp_path, "analyze", "--profile", "accurate", *args, use_worker=False, **_OFFLINE)


@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
def test_file_scores_the_configured_safe_accurate_model(tmp_path: Path, worker: bool) -> None:
    audio = _setup(tmp_path, models={_SAFE_NAME: _safe_accurate_bytes()})
    used = _predict(tmp_path, audio, worker)
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[:2] == ["Time", "EmotionSpeech"]
    assert "Sad" in used.stdout
    assert "Legacy" not in used.stderr


@pytest.mark.parametrize("named", [False, True], ids=["configured", "model-flag"])
def test_analyze_scores_a_safe_accurate_model(tmp_path: Path, named: bool) -> None:
    content = _safe_accurate_bytes()
    audio = _setup(tmp_path, models={_SAFE_NAME: content})
    out, summary = tmp_path / "results" / "readings.jsonl", tmp_path / "results" / "summary.json"
    model_args = ("--model", str(tmp_path / "models" / _SAFE_NAME)) if named else ()
    args = (
        "--dir",
        str(audio),
        "--out",
        str(out),
        "--language",
        "en",
        "--summary-out",
        str(summary),
    )
    used = _analyze(tmp_path, *model_args, *args)
    assert used.returncode == 0, used.stderr
    assert used.stdout == ""
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [row["id"] for row in rows] == ["one.wav", "two.wav"]
    for row in rows:
        record = row["record"]
        assert record["status"] == "ok", record
        assert record["top_label"] == "sad"
        assert record["model_id"] == "tiny-accurate"
        assert record["model_sha256"] == hashlib.sha256(content).hexdigest()
        assert record["proven_language_set_id"] == "fixture-en"
    reported = json.loads(summary.read_text())
    assert reported["total_rows"] == 2
    assert reported["status_counts"] == {"ok": 2}
    assert reported["model_id"] == "tiny-accurate"


def test_analyze_resumes_only_with_the_profile_that_wrote_the_output(tmp_path: Path) -> None:
    audio = _setup(tmp_path, models={_SAFE_NAME: _safe_accurate_bytes()})
    out = tmp_path / "results" / "readings.jsonl"
    args = ("--dir", str(audio), "--out", str(out), "--language", "en", "--summary")
    assert _analyze(tmp_path, *args).returncode == 0
    written = out.read_bytes()
    assert [json.loads(line)["profile"] for line in written.splitlines()] == ["accurate"] * 2

    other = _cli(tmp_path, "analyze", "--profile", "fast", *args, use_worker=False, **_OFFLINE)
    assert other.returncode == 2, other.stderr
    assert (
        other.stderr.strip() == "ser analyze: The existing output was written with another profile."
    )
    assert out.read_bytes() == written

    same = _analyze(tmp_path, *args)
    assert same.returncode == 0, same.stderr
    assert json.loads(same.stderr.strip().splitlines()[-1])["skipped"] == 2
    assert out.read_bytes() == written


def test_analyze_refuses_a_head_that_does_not_fit_the_encoder(tmp_path: Path) -> None:
    audio = _setup(tmp_path, models={_SAFE_NAME: _safe_accurate_bytes(width=18)})
    out = tmp_path / "results" / "readings.jsonl"
    refused = _analyze(tmp_path, "--dir", str(audio), "--out", str(out))
    assert refused.returncode == 2, refused.stderr
    assert refused.stdout == ""
    assert refused.stderr.strip().splitlines()[-1] == (
        "ser: error: Accurate head input width does not match encoder pooled dimension."
    )
    assert not out.exists()


@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
def test_file_without_the_accurate_extra_exits_2(tmp_path: Path, worker: bool) -> None:
    audio = _setup(
        tmp_path, hook=_WITHOUT_ACCURATE_EXTRA, models={_SAFE_NAME: _safe_accurate_bytes()}
    )
    refused = _predict(tmp_path, audio, worker)
    assert refused.returncode == 2, refused.stderr
    assert refused.stdout == ""
    assert "Install `ser[accurate]`" in refused.stderr


def test_analyze_without_the_accurate_extra_exits_2(tmp_path: Path) -> None:
    audio = _setup(
        tmp_path, hook=_WITHOUT_ACCURATE_EXTRA, models={_SAFE_NAME: _safe_accurate_bytes()}
    )
    out = tmp_path / "results" / "readings.jsonl"
    refused = _analyze(tmp_path, "--dir", str(audio), "--out", str(out))
    assert refused.returncode == 2, refused.stderr
    assert refused.stdout == ""
    assert refused.stderr.strip().splitlines()[-1] == f"ser: error: {_EXTRA_REFUSAL}"
    assert not out.exists()


@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
@pytest.mark.parametrize("named", [True, False], ids=["named", "discovered"])
def test_file_refuses_a_legacy_accurate_pickle_unopened(
    tmp_path: Path, named: bool, worker: bool
) -> None:
    sentinel, opened = tmp_path / "unpickled", tmp_path / "opened"
    audio = _setup(tmp_path, hook=_PICKLE_OPENS.format(events=str(opened)))
    for name in ("legacy.pkl", _LEGACY_NAME, "ser_model_backup.pkl", "ser_model.pkl"):
        _trap(tmp_path / "models" / name, sentinel)
    env = {"SER_MODEL_FILE_NAME": "legacy.pkl"} if named else {}
    refused = _predict(tmp_path, audio, worker, **env)
    assert refused.returncode == 2, refused.stderr
    assert refused.stdout == ""
    expected = (
        "legacy.pkl: The accurate profile requires a safe model."
        if named
        else f"{_SAFE_NAME}: The model file does not exist."
    )
    assert expected in refused.stderr
    assert str(tmp_path) not in refused.stderr
    assert not sentinel.exists()
    assert not opened.exists()


@pytest.mark.parametrize("opt_in", [False, True], ids=["no-opt-in", "allow-legacy-baseline"])
def test_analyze_refuses_a_legacy_accurate_pickle_unopened(tmp_path: Path, opt_in: bool) -> None:
    sentinel, opened = tmp_path / "unpickled", tmp_path / "opened"
    audio = _setup(tmp_path, hook=_PICKLE_OPENS.format(events=str(opened)))
    legacy = _trap(tmp_path / "models" / "legacy.pkl", sentinel)
    out = tmp_path / "results" / "readings.jsonl"
    flags = ("--allow-legacy-baseline",) if opt_in else ()
    refused = _analyze(
        tmp_path, "--model", str(legacy), *flags, "--dir", str(audio), "--out", str(out)
    )
    assert refused.returncode == 2, refused.stderr
    assert refused.stdout == ""
    assert refused.stderr.strip() == "ser: error: Accurate analysis requires a safe model."
    assert not out.exists()
    assert not sentinel.exists()
    assert not opened.exists()
