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
    assert list(payload) == [
        "runs",
        "summary",
        "language",
        "feature_version",
        "calibration_temperature",
    ]
    assert payload["language"] == expected
    assert payload["feature_version"] == 1
    assert payload["calibration_temperature"] is None


@pytest.mark.parametrize(
    ("profile_args", "expected_profile"),
    [
        ([], None),
        (["--profile", "fast"], None),
        (["--profile", "medium"], "medium"),
        (["--profile", "accurate"], "accurate"),
    ],
)
def test_cold_start_preserves_fast_json_shape_and_records_non_fast_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile_args: list[str],
    expected_profile: str | None,
) -> None:
    output = tmp_path / "cold-start.json"
    spawned: list[list[str]] = []

    def fake_subprocess_run(
        cmd: list[str], *args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        spawned.append(list(cmd))
        metrics = {key: 0.5 for key in cold_start._PARTS} | {
            "load_after_ready_s": 0.1,
            "spawn_begun_monotonic_s": 10.0,
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(metrics) + "\n", stderr="")

    monkeypatch.setattr(cold_start.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cold_start",
            *profile_args,
            "--runs",
            "1",
            "--cache",
            "warm",
            "--json",
            str(output),
        ],
    )
    cold_start.main()
    assert len(spawned) == 2  # warm-cache prime + 1 timed run
    payload = json.loads(output.read_text())
    base_keys = ["runs", "summary", "language", "feature_version", "calibration_temperature"]
    if expected_profile is None:
        for cmd in spawned:
            assert "--profile" not in cmd
        assert list(payload) == base_keys
    else:
        for cmd in spawned:
            idx = cmd.index("--profile")
            assert cmd[idx + 1] == expected_profile
        assert list(payload) == [*base_keys, "profile"]
        assert payload["profile"] == expected_profile
    assert payload["feature_version"] == 1
    assert len(payload["runs"]) == 1
    assert set(payload["summary"]) == set(cold_start._PARTS)


@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_cold_start_once_passes_requested_profile_to_analyzer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    profile: cold_start.ColdStartProfile,
) -> None:
    from ser._internal.analysis import worker
    from ser.api import UtteranceAnalyzer

    loaded_profiles: list[str] = []

    class _MockAnalyzer:
        def __enter__(self) -> _MockAnalyzer:
            worker.start_worker(None, None, None)  # type: ignore[arg-type]
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def analyze(self, *args: object, **kwargs: object) -> dict[str, str]:
            return {"status": "ok"}

    def fake_start_worker(*args: object, **kwargs: object) -> object:
        return object()

    def fake_load(**kwargs: object) -> _MockAnalyzer:
        loaded_profiles.append(str(kwargs["profile"]))
        return _MockAnalyzer()

    monkeypatch.setattr(worker, "start_worker", fake_start_worker)
    monkeypatch.setattr(UtteranceAnalyzer, "load", fake_load)
    monkeypatch.setattr(
        sys,
        "argv",
        ["cold_start", "--once", str(tmp_path / "model.ser"), "--profile", profile],
    )
    cold_start.main()
    assert loaded_profiles == [profile]
    emitted = json.loads(capsys.readouterr().out.strip())
    assert set(cold_start._PARTS).issubset(emitted)


def test_cold_start_rejects_unsupported_profile(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["cold_start", "--profile", "accurate-research"])
    with pytest.raises(SystemExit) as raised:
        cold_start.main()
    assert raised.value.code == 2
    assert "accurate-research" in capsys.readouterr().err
