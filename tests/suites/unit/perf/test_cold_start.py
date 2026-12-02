from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from perf import cold_start
from tests.suites.contract._safe_model import write_safe_model


@pytest.mark.skipif(shutil.which("taskset") is None, reason="requires taskset")
def test_impossible_cpu_set_reports_a_single_line(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "perf.cold_start",
            "--model",
            str(tmp_path / "model.ser"),
            "--cpus",
            "9999",
            "--cache",
            "empty",
            "--runs",
            "1",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert len(result.stderr.splitlines()) == 1, result.stderr
    assert result.stderr.startswith("cold start child exited 1: taskset:")


def test_child_failure_prints_only_the_last_stderr_line_with_private_fields_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "private-home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOGNAME", "private-user")
    monkeypatch.setattr(sys, "argv", ["cold_start", "--model", "model.ser"])

    def failed_child(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(
            7, ["child"], stderr=f"discard this line\nerror at {home}/model for private-user\n"
        )

    monkeypatch.setattr(cold_start.subprocess, "run", failed_child)
    with pytest.raises(SystemExit) as raised:
        cold_start.main()
    assert raised.value.code == 1
    assert capsys.readouterr().err == "cold start child exited 7: error at ~/model for <user>\n"


@pytest.mark.parametrize(("override", "expected"), [(None, "en"), ("es", "es")])
def test_summary_uses_explicit_or_first_proven_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, override: str | None, expected: str
) -> None:
    model = write_safe_model(tmp_path / "model.ser", proven_languages=("en", "es"))
    output = tmp_path / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cold_start",
            "--model",
            str(model.path),
            "--runs",
            "1",
            "--cache",
            "empty",
            "--json",
            str(output),
        ]
        + ([] if override is None else ["--language", override]),
    )
    observed: list[str | None] = []

    def run(_model: Path, _cpus: str, _cache_home: Path, language: str | None) -> dict[str, float]:
        observed.append(language)
        return {key: 1.0 for key in cold_start._PARTS} | {
            "load_after_ready_s": 1.0,
            "spawn_begun_monotonic_s": 1.0,
        }

    monkeypatch.setattr(cold_start, "_run", run)
    cold_start.main()
    payload = json.loads(output.read_text())
    assert observed == [expected]
    assert payload["language"] == expected
    assert payload["feature_version"] == 1
    assert payload["calibration_temperature"] is None
