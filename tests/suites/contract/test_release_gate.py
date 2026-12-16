"""``make test-release-gate`` passes only when the whole suite ran and every test passed.

The gate (``_release_gate.py``) is checked on a suite of its own: two test files and
one pinned release check. Every way of passing without running everything fails it:
a skipped, failing, xfailed or xpassed test, a narrowed or empty selection, an
ignored file, a check removed, renamed or stripped of its marker, and a run that
collects only. The suite's own pinned checks are checked on a collection of the real
directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import cast

import pytest
from tests.suites.contract._release_checks import (
    RECORD_ENV,
    check_medium_onnx_install_record,
    release_record,
)
from tests.suites.contract._release_gate import RELEASE_CHECKS
from tests.suites.contract._support import clean_environment
from tests.suites.contract.conftest import APPROVAL_ENV, ContractModel

from ser.api import AnalysisConfig

_CONTRACT_DIR = Path(__file__).parent
_ROOT = _CONTRACT_DIR.parents[2]

_CONFTEST = """
from pathlib import Path

from tests.suites.contract._release_gate import ReleaseGate


def pytest_configure(config):
    config.pluginmanager.register(
        ReleaseGate(Path(__file__).parent, ("test_a.py::test_pending",)), "release-gate"
    )
"""
_PENDING = """
@pytest.mark.release_pending
def test_pending():
    pass
"""
_A = """
import pytest


def test_ok():
    pass
"""
_B = """
import pytest


def test_other():
    pass
"""


def _suite(tmp_path: Path, a: str = _A + _PENDING, b: str = _B) -> Path:
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "conftest.py").write_text(_CONFTEST)
    (suite / "test_a.py").write_text(a)
    (suite / "test_b.py").write_text(b)
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\naddopts = --strict-markers\nmarkers =\n    release_pending: a release check\n"
    )
    return suite


def _gate(tmp_path: Path, *args: str, target: str = "suite") -> subprocess.CompletedProcess[str]:
    env = clean_environment()
    env["PYTHONPATH"] = os.pathsep.join([str(_ROOT), *filter(None, [env.get("PYTHONPATH")])])
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args, target],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_the_gate_passes_a_full_run_in_which_every_test_passed(tmp_path: Path) -> None:
    _suite(tmp_path)
    result = _gate(tmp_path)
    assert result.returncode == 0, result.stdout[-2000:]
    assert "release gate:" not in result.stdout


@pytest.mark.parametrize(
    ("a", "b", "args", "target", "reason"),
    [
        (
            _A + _PENDING.replace("pass", "pytest.skip('needs T8-2')"),
            _B,
            (),
            "suite",
            "test_pending",
        ),
        (_A + _PENDING, _B.replace("pass", "assert False"), (), "suite", "test_other failed"),
        (
            _A + _PENDING,
            _B.replace("pass", "pytest.skip('later')"),
            (),
            "suite",
            "test_other skipped",
        ),
        (
            _A + _PENDING,
            _B.replace("def", "@pytest.mark.xfail(strict=True)\ndef").replace(
                "pass", "assert False"
            ),
            (),
            "suite",
            "xfailed",
        ),
        (
            _A + _PENDING,
            _B.replace("def", "@pytest.mark.xfail(strict=False)\ndef"),
            (),
            "suite",
            "xpassed",
        ),
        (_A + _PENDING, _B, ("-k", "test_ok or test_pending"), "suite", "deselected"),
        (_A + _PENDING, _B, ("-k", "nothing_matches"), "suite", "no test was collected"),
        (_A + _PENDING, _B, ("-m", "not release_pending"), "suite", "deselected"),
        (_A + _PENDING, _B, ("--deselect", "suite/test_b.py::test_other"), "suite", "deselected"),
        (_A + _PENDING, _B, ("--ignore", "suite/test_b.py"), "suite", "test_b.py"),
        (_A + _PENDING, _B, (), "suite/test_a.py", "exactly the suite directory"),
        (_A + _PENDING, _B, (), "suite/test_a.py::test_pending", "exactly the suite directory"),
        (
            _A + _PENDING.replace("@pytest.mark.release_pending\n", ""),
            _B,
            (),
            "suite",
            "was not collected",
        ),
        (
            _A + _PENDING.replace("test_pending", "test_pending_later"),
            _B,
            (),
            "suite",
            "was not collected",
        ),
        (_A, _B, (), "suite", "was not collected"),
        (
            _A + _PENDING,
            _B.replace("def", "@pytest.mark.release_pending\ndef"),
            (),
            "suite",
            "not a pinned",
        ),
        (_A + _PENDING, _B, ("--collect-only",), "suite", "did not run"),
        (
            _A + _PENDING,
            _B.replace("pass", "assert False") + "\ndef test_after():\n    pass\n",
            ("-x",),
            "suite",
            "failed",
        ),
    ],
    ids=[
        "pending-skipped",
        "failure",
        "skip",
        "xfail",
        "xpass",
        "keyword-narrowed",
        "keyword-empty",
        "marker-narrowed",
        "deselect",
        "file-ignored",
        "file-path",
        "node-id",
        "marker-removed",
        "check-renamed",
        "check-deleted",
        "unpinned-marker",
        "collect-only",
        "stop-at-first-failure",
    ],
)
def test_the_gate_fails_every_run_that_did_not_run_and_pass_everything(
    tmp_path: Path, a: str, b: str, args: tuple[str, ...], target: str, reason: str
) -> None:
    _suite(tmp_path, a, b)
    result = _gate(tmp_path, *args, target=target)
    gate_lines = [line for line in result.stdout.splitlines() if line.startswith("release gate:")]
    assert result.returncode != 0, result.stdout[-2000:]
    assert any(reason in line for line in gate_lines), result.stdout[-2000:]


def test_the_suite_pins_its_release_checks_and_a_collection_alone_fails_the_gate() -> None:
    env = clean_environment()
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.suites.contract._release_gate",
            "--collect-only",
            str(_CONTRACT_DIR),
        ],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    gate_lines = [line for line in result.stdout.splitlines() if line.startswith("release gate:")]
    assert result.returncode != 0, result.stdout[-2000:]
    assert len(gate_lines) == 2, result.stdout[-2000:]
    assert re.fullmatch(r"release gate: \d+ collected tests did not run to a pass", gate_lines[0])


# ``make test-release-gate`` itself, from the repository's Makefile, on a project that
# holds a copy of the real pyproject.toml and _release_gate.py and a suite of stand-ins
# for the pinned release checks. ``uv`` is a shim that runs this interpreter, so no
# environment is synced.
_UV_SHIM = """#!/bin/sh
[ "$1" != sync ] || exit 0
while [ "$#" -gt 0 ] && [ "$1" != python ]; do shift; done
shift
exec "{python}" "$@"
"""
_FAILING = "def test_broken():\n    assert False\n"
_EVIL_PLUGIN = """
import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    report.outcome = "passed"
    return report
"""


def _stand_ins() -> dict[str, str]:
    files: dict[str, str] = {}
    for check in RELEASE_CHECKS:
        name, function = check.split("::")
        files.setdefault(name, "import pytest\n")
        files[name] += f"\n\n@pytest.mark.release_pending\ndef {function}():\n    pass\n"
    files["test_other.py"] = "def test_ok():\n    pass\n"
    return files


def _project(tmp_path: Path, extra: dict[str, str] | None = None) -> Path:
    project = tmp_path / "project"
    suite = project / "tests" / "suites" / "contract"
    suite.mkdir(parents=True)
    shutil.copy(_ROOT / "pyproject.toml", project / "pyproject.toml")
    (project / "tests" / "__init__.py").write_text("")
    (suite / "__init__.py").write_text("")
    shutil.copy(_CONTRACT_DIR / "_release_gate.py", suite / "_release_gate.py")
    for name, text in {**_stand_ins(), **(extra or {})}.items():
        (suite / name).write_text(text)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shim = bin_dir / "uv"
    shim.write_text(_UV_SHIM.format(python=sys.executable))
    shim.chmod(0o755)
    return project


def _make(
    project: Path, *make_args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    base = clean_environment()
    for key in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "PYTEST_ADDOPTS", "RELEASE_RECORD"):
        base.pop(key, None)
    base["PATH"] = os.pathsep.join([str(project.parent / "bin"), base.get("PATH", "")])
    return subprocess.run(
        ["make", "-s", "-f", str(_ROOT / "Makefile"), "-C", str(project), *make_args],
        env={**base, **(env or {})},
        capture_output=True,
        text=True,
        timeout=120,
    )


_needs_make = pytest.mark.skipif(shutil.which("make") is None, reason="needs GNU make")


@_needs_make
def test_the_release_target_passes_a_project_whose_every_check_ran_and_passed(
    tmp_path: Path,
) -> None:
    result = _make(_project(tmp_path), "test-release-gate")
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    assert "release gate: passed" in result.stdout


_UNMEASURED = """import sys


def test_unmeasured():
    assert "coverage" not in sys.modules
"""


@_needs_make
@pytest.mark.parametrize(
    "env",
    [
        {"COVERAGE_PROCESS_START": "{project}/pyproject.toml"},
        {"COVERAGE_PROCESS_CONFIG": "[run]\n"},
    ],
    ids=["process-start", "process-config"],
)
def test_the_release_target_runs_unmeasured_whatever_coverage_variables_it_inherits(
    tmp_path: Path, env: dict[str, str]
) -> None:
    project = _project(tmp_path, {"test_more.py": _UNMEASURED})
    env = {key: value.format(project=project) for key, value in env.items()}
    result = _make(project, "test-release-gate", env=env)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    assert "release gate: passed" in result.stdout


@_needs_make
@pytest.mark.parametrize(
    ("extra", "make_args", "env", "reason"),
    [
        ({"test_more.py": _FAILING}, ("test-release-gate",), {"PYTEST_ADDOPTS": "--help"}, ""),
        (
            {"test_more.py": _FAILING},
            ("test-release-gate",),
            {"PYTEST_ADDOPTS": "-p no:release-gate --collect-only"},
            "",
        ),
        (
            {"test_more.py": _FAILING},
            ("test-release-gate",),
            {"PYTEST_ADDOPTS": "-p no:release-gate -k test_ok"},
            "",
        ),
        (
            {"test_more.py": _FAILING},
            ("test-release-gate",),
            {"PYTEST_ADDOPTS": "-o python_functions=test_a* -o python_files=test_u*.py"},
            "",
        ),
        (
            {"test_more.py": "import pytest\n\n\n@pytest.mark.xfail(strict=True)\n" + _FAILING},
            ("test-release-gate",),
            {"PYTEST_ADDOPTS": "--runxfail"},
            "",
        ),
        (
            {"test_more.py": _FAILING, "evil_plugin.py": _EVIL_PLUGIN},
            ("test-release-gate",),
            {"PYTEST_PLUGINS": "evil_plugin", "PYTHONPATH": "{suite}"},
            "",
        ),
        ({"test_more.py": _FAILING}, ("test-release-gate", "RELEASE_GATE_ROOT={other}"), {}, ""),
        ({"test_more.py": _FAILING}, ("test-release-gate", "SHELL=/bin/true"), {}, ""),
        ({"test_more.py": _FAILING}, ("-i", "test-release-gate"), {}, "-n, -t, -q or -i"),
        ({"test_more.py": _FAILING}, ("-n", "test-release-gate"), {}, "-n, -t, -q or -i"),
        ({"test_more.py": _FAILING}, ("-t", "test-release-gate"), {}, "-n, -t, -q or -i"),
        ({"test_more.py": _FAILING}, ("test-release-gate",), {"MAKEFLAGS": "i"}, "-i"),
        (
            {"test_more.py": _FAILING, "../../../pytest.ini": "[pytest]\naddopts = --help\n"},
            ("test-release-gate",),
            {},
            "",
        ),
        (
            {
                "test_more.py": "def test_seen():\n    pass\n\n\n"
                + _FAILING
                + "\ntest_broken.__test__ = False\n"
            },
            ("test-release-gate",),
            {},
            "test_more.py::test_broken has no passing result",
        ),
    ],
    ids=[
        "help",
        "plugin-off-collect-only",
        "plugin-off-narrowed",
        "collection-names-overridden",
        "runxfail",
        "plugin-from-environment",
        "root-overridden",
        "shell-overridden",
        "ignore-errors",
        "dry-run",
        "touch",
        "ignore-errors-from-environment",
        "ini-file-dropped-in",
        "test-hidden-from-collection",
    ],
)
def test_the_release_target_fails_every_route_round_a_failing_suite(
    tmp_path: Path,
    extra: dict[str, str],
    make_args: tuple[str, ...],
    env: dict[str, str],
    reason: str,
) -> None:
    project = _project(tmp_path, extra)
    other = _project(tmp_path / "other")
    suite = project / "tests" / "suites" / "contract"
    make_args = tuple(arg.format(other=other) for arg in make_args)
    env = {key: value.format(suite=suite) for key, value in env.items()}
    result = _make(project, *make_args, env=env)
    output = result.stdout + result.stderr
    assert result.returncode != 0, output[-3000:]
    assert reason in output, output[-3000:]


# The release checks themselves (``_release_checks.py``) on a stand-in project whose
# ``perf.run`` prints a verdict built here and whose ``check_core_install.sh`` and
# ``check_medium_onnx_install.sh`` exit as told, with a release record and model file
# outside the project.
_HARNESS = """import json, os, subprocess, sys

args = sys.argv[1:]
check = args[args.index("--release-check") + 1]
sha = args[args.index("--model-sha256") + 1]
commit = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
).stdout.strip()
verdict = json.loads({template!r})
verdict.update(check=check, requested_model_sha256=sha)
verdict["model"]["model_sha256"] = sha
if "--profile" in args:
    verdict["model"]["profile"] = args[args.index("--profile") + 1]
if expected := os.environ.get("STAND_IN_GRAPH"):
    assert os.environ.get("SER_MEDIUM_ONNX_PATH") == expected
verdict["ser"]["commit"] = commit
for path, value in json.loads(os.environ.get("STAND_IN_PATCH", "[]")):
    target = verdict
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
print(json.dumps(verdict))
sys.exit(int(os.environ.get("STAND_IN_EXIT", "0" if verdict["passed"] else "1")))
"""
_CORE_INSTALL = """#!/bin/sh
for last; do :; done
[ "$last" = 3.12 ] || { echo "asked for Python $last" >&2; exit 3; }
if [ "$1" = --reference ]; then echo "reference stand-in"; exit "${STAND_IN_REFERENCE:-0}"; fi
echo "check stand-in"; exit "${STAND_IN_CHECK:-0}"
"""


def _completion_record(nonce: str) -> dict[str, object]:
    """A completion record as ``check_medium_onnx_install.sh`` writes it after passing."""
    call = {
        "status": "ok",
        "top_label": "calm",
        "confidence": 0.75,
        "labels": {"calm": 0.75, "sad": 0.25},
    }
    return {
        "schema": "ser.medium-onnx-install/v1",
        "nonce": nonce,
        "analyses": {"inline": [call, call], "worker": [call, call]},
        "audit": {
            "processes": [
                {"pid": 10, "role": "probe"},
                {"pid": 11, "role": "subprocess"},
                {"pid": 12, "role": "analysis-worker"},
            ],
            "problems": [],
        },
    }


# Bash, as the real script, so that a BASH_ENV the gate failed to drop would run first.
_MEDIUM_ONNX_INSTALL = (
    """#!/usr/bin/env bash
[ "$#" = 1 ] && [ "$1" = 3.12 ] || { echo "asked for $*" >&2; exit 3; }
echo "medium stand-in"
[ "${STAND_IN_MEDIUM:-0}" = 0 ] || exit "$STAND_IN_MEDIUM"
cat > "$MEDIUM_ONNX_INSTALL_RESULT" <<JSON
"""
    + json.dumps(_completion_record("@NONCE@")).replace("@NONCE@", "${MEDIUM_ONNX_INSTALL_NONCE}")
    + "\nJSON\n"
)
_U01 = """import pytest
from tests.suites.contract._release_checks import check_core_install, check_medium_onnx_install


@pytest.mark.release_pending
def test_a_clean_install_with_the_core_dependencies_gives_a_usable_analyser(request):
    check_core_install(request.config)


@pytest.mark.release_pending
def test_a_clean_medium_onnx_install_analyses_without_torch_for_a_medium_release(request):
    check_medium_onnx_install(request.config)
"""
_U07 = """import pytest
from tests.suites.contract._release_checks import check_release_verdict


@pytest.mark.release_pending
def test_the_first_call_after_start_returns_within_twenty_seconds_on_reserved_cores():
    pass


@pytest.mark.release_pending
def test_p95_processing_time_on_the_reference_machine_is_at_most_half_the_audio_length(request):
    check_release_verdict(request.config, "u7")
"""
_U08 = """import pytest
from tests.suites.contract._release_checks import check_release_verdict


@pytest.mark.release_pending
def test_the_release_default_model_peaks_within_one_gigabyte(request):
    check_release_verdict(request.config, "u8")
"""


def _passing_verdict() -> dict[str, object]:
    measurement = {
        "first_result_s": 1.0,
        "first_status": "ok",
        "peak_rss_bytes": 100,
        "pinned_cpus": "0,1",
        "cold_status": "ready",
        "cold_ready_s": 0.5,
        "load_before_wait": 2.0,
        "settle_wait_s": 60.0,
        "load_before": 0.1,
        "load_after": 0.5,
        "other_busy_cores": 0.0,
        "cells": [],
    }
    licence = {"name": "corpus", "licence": "MIT", "licence_class": "open", "source": "x"}
    return {
        "schema": "ser.perf.release/v1",
        "check": "u7",
        "limit": 0.5,
        "unit": "real_time_factor",
        "measured": 0.1,
        "runs": 3,
        "requested_runs": 3,
        "passed": True,
        "model_source": "explicit",
        "requested_model_sha256": "0" * 64,
        "model": {
            "model_id": "candidate",
            "model_sha256": "0" * 64,
            "profile": "fast",
            "label_set_id": "labels",
            "artifact_format": "safe",
            "policy": {
                "confidence_floor": 0.9,
                "proven_language_set_id": "en-only",
                "proven_languages": ["en"],
            },
            "provenance": {"payload_sha256": "0" * 64, "encoder": "none", "datasets": [licence]},
        },
        "failures": [],
        "ser": {"commit": "0" * 40, "dirty": False},
        "analyser": {"record_version": "ser.utterance/v2", "version": "0"},
        "machine": {
            "cpu_model": "cpu",
            "cores": 8,
            "mem_total_gib": 15.0,
            "kernel": "6",
            "python": "3.12",
        },
        "libraries": dict.fromkeys(
            ("numpy", "numba", "llvmlite", "scipy", "scikit-learn", "librosa"), "1"
        ),
        "started_utc": "2026-01-01T00:00:00Z",
        "ended_utc": "2026-01-01T00:10:00Z",
        "threads": 2,
        "pinned_cpus": "0,1",
        "repeats": 30,
        "warmup": 3,
        "worker_nice": 19,
        "worker_start_timeout_s": 60.0,
        "max_load_before": 1.0,
        "max_other_busy_cores": 0.5,
        "clip_encoding": "float32",
        "clip_durations": [2.0, 5.0, 10.0, 30.0],
        "noisy": False,
        "clean_host": True,
        "noisy_reasons": [],
        "measurements": [{"run": run, **measurement} for run in (1, 2, 3)],
    }


def _git(project: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(project), "-c", "user.name=Fixture", "-c", "user.email=f@example.org"]
        + list(args),
        check=True,
        capture_output=True,
    )


def _release_project(tmp_path: Path) -> tuple[Path, Path]:
    """A committed stand-in project running the real release checks, and its record."""
    project = _project(
        tmp_path,
        {"test_u01_import.py": _U01, "test_u07_latency.py": _U07, "test_u08_memory.py": _U08},
    )
    suite = project / "tests" / "suites" / "contract"
    for name in ("_release_checks.py", "_onnx_graph.py", "release_record.schema.json"):
        shutil.copy(_CONTRACT_DIR / name, suite / name)
    analysis = project / "tests" / "suites" / "unit" / "analysis"
    analysis.mkdir(parents=True)
    shutil.copy(_ROOT / "tests/suites/unit/analysis/_json_schema_subset.py", analysis)
    perf = project / "perf"
    perf.mkdir()
    (perf / "__init__.py").write_text("")
    (perf / "run.py").write_text(_HARNESS.format(template=json.dumps(_passing_verdict())))
    shutil.copy(_ROOT / "perf" / "release.schema.json", perf / "release.schema.json")
    workflows = project / "scripts" / "workflows"
    workflows.mkdir(parents=True)
    for name, text in (
        ("check_core_install.sh", _CORE_INSTALL),
        ("check_medium_onnx_install.sh", _MEDIUM_ONNX_INSTALL),
    ):
        (workflows / name).write_text(text)
        (workflows / name).chmod(0o755)
    (project / ".gitignore").write_text("__pycache__/\nreports/\n")
    _git(project, "init", "-q")
    _git(project, "add", "-A")
    _git(project, "commit", "-qm", "test: stand-in project")
    model = tmp_path / "model.ser"
    model.write_bytes(b"release model")
    record = tmp_path / "record.json"
    record.write_text(
        json.dumps(
            {
                "schema": "ser.release.record/v1",
                "model_path": str(model),
                "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            }
        )
    )
    return project, record


@_needs_make
@pytest.mark.parametrize("explicit_profile", [False, True], ids=["implicit-fast", "explicit-fast"])
def test_the_release_checks_pass_on_a_valid_record_and_keep_their_verdicts(
    tmp_path: Path, explicit_profile: bool
) -> None:
    project, record = _release_project(tmp_path)
    if explicit_profile:
        record.write_text(json.dumps({**json.loads(record.read_text()), "profile": "fast"}))
    artefacts = project / "reports" / "release-gate"
    artefacts.mkdir(parents=True)
    (artefacts / "u7.json").write_text("a verdict of an earlier run")
    result = _make(project, "test-release-gate", f"RELEASE_RECORD={record}")
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    assert "release gate: passed" in result.stdout
    assert "check_medium_onnx_install.sh not needed, the record names fast" in result.stdout
    for check in ("u7", "u8"):
        verdict = json.loads((artefacts / f"{check}.json").read_text())
        assert verdict["check"] == check and verdict["passed"] is True
        assert verdict["model"]["profile"] == "fast"
    assert sorted(path.name for path in artefacts.iterdir()) == [
        "u1-core-install-check.log",
        "u1-core-install-reference.log",
        "u7.json",
        "u7.log",
        "u8.json",
        "u8.log",
    ]


def _graph_record(record: Path) -> dict[str, object]:
    path = record.with_name("encoder.onnx")
    graph = b"release graph"
    path.write_bytes(graph)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(graph).hexdigest(),
        "size_bytes": len(graph),
    }


def _recorded_medium(model: ContractModel) -> dict[str, object]:
    graph = model.graph
    assert graph is not None
    return {
        "schema": "ser.release.record/v1",
        "model_path": str(model.artifact.path),
        "model_sha256": model.artifact.sha256,
        "onnx_graph": {
            "path": str(graph.path),
            "sha256": graph.sha256,
            "size_bytes": graph.size_bytes,
        },
    }


def _encoder_key(model: ContractModel) -> tuple[str, str]:
    features = cast(dict[str, str], model.artifact.manifest["features"])
    repo, _, revision = features["model_id"].partition("@")
    return repo, revision


@pytest.mark.parametrize("mismatch", ["digest", "size", "head"])
def test_the_release_record_checks_the_graph_against_both_pins(
    generated_medium: ContractModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    from ser._internal.repr.onnx_xlsr import PINNED_ONNX_GRAPHS

    record = _recorded_medium(generated_medium)
    graph = generated_medium.graph
    assert graph is not None
    if mismatch == "head":
        record["onnx_graph"] = _graph_record(tmp_path / "record.json")
    details = cast(dict[str, object], record["onnx_graph"])
    encoder = _encoder_key(generated_medium)
    project_pin = replace(
        PINNED_ONNX_GRAPHS[encoder],
        sha256="0" * 64 if mismatch == "digest" else str(details["sha256"]),
        size_bytes=graph.size_bytes + 1 if mismatch == "size" else cast(int, details["size_bytes"]),
    )
    monkeypatch.setattr(
        "ser._internal.repr.onnx_xlsr.PINNED_ONNX_GRAPHS",
        MappingProxyType({**PINNED_ONNX_GRAPHS, encoder: project_pin}),
    )
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record))
    monkeypatch.setenv(RECORD_ENV, str(path))
    pin = "head's pin" if mismatch == "head" else "project's pin"
    with pytest.raises(pytest.fail.Exception, match=pin):
        release_record()


def test_the_release_record_checks_layer_policy_pins(
    medium_layer_policy_writer: Callable[[Path, str], ContractModel],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ser._internal.repr.onnx_xlsr import PINNED_ONNX_GRAPHS, PINNED_ONNX_LAYER_GRAPHS

    policy = "layers:18,19,20,21"
    model = medium_layer_policy_writer(tmp_path / "head-layers.ser", policy)
    graph = model.graph
    assert graph is not None
    repo, revision = _encoder_key(model)
    source_pin = PINNED_ONNX_LAYER_GRAPHS[(repo, revision, policy)]

    record_path = tmp_path / "record.json"
    record_path.write_text(json.dumps(_recorded_medium(model)), encoding="utf-8")
    monkeypatch.setenv(RECORD_ENV, str(record_path))

    # Wrong digest (the synthetic graph does not match the real source pin) is refused.
    with pytest.raises(pytest.fail.Exception, match="project's pin"):
        release_record()

    # Matching only the default "last" pin must still be refused for a non-default layer policy.
    monkeypatch.setattr(
        "ser._internal.repr.onnx_xlsr.PINNED_ONNX_GRAPHS",
        MappingProxyType(
            {
                **PINNED_ONNX_GRAPHS,
                (repo, revision): replace(
                    PINNED_ONNX_GRAPHS[(repo, revision)],
                    sha256=graph.sha256,
                    size_bytes=graph.size_bytes,
                ),
            }
        ),
    )
    with pytest.raises(pytest.fail.Exception, match="project's pin"):
        release_record()

    # Matching the layer-policy pin is accepted.
    approved_pin = replace(source_pin, sha256=graph.sha256, size_bytes=graph.size_bytes)
    monkeypatch.setattr(
        "ser._internal.repr.onnx_xlsr.PINNED_ONNX_LAYER_GRAPHS",
        MappingProxyType({**PINNED_ONNX_LAYER_GRAPHS, (repo, revision, policy): approved_pin}),
    )
    parsed = release_record()
    assert parsed.onnx_graph == graph

    # An unpinned layer policy is refused even when the graph matches the head's own pin.
    unpinned_model = medium_layer_policy_writer(tmp_path / "head-unpinned.ser", "layers:12,13")
    unpinned_record = tmp_path / "record-unpinned.json"
    unpinned_record.write_text(json.dumps(_recorded_medium(unpinned_model)), encoding="utf-8")
    monkeypatch.setenv(RECORD_ENV, str(unpinned_record))
    with pytest.raises(pytest.fail.Exception, match="project's pin"):
        release_record()


def test_the_release_record_checks_fastconformer_pins(
    fastconformer_medium_writer: Callable[[Path, str, str], ContractModel],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ser._internal.repr.onnx_fastconformer import PINNED_FASTCONFORMER_ONNX_GRAPHS
    from ser._internal.repr.onnx_xlsr import PINNED_ONNX_LAYER_GRAPHS

    repo = "nvidia/parakeet-tdt-0.6b-v3"
    revision = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
    encoder_model_id = f"{repo}@{revision}"
    policy = "layers:10,11,12,13,14,15,16,17,18,19,20,21"
    model = fastconformer_medium_writer(tmp_path / "head-parakeet.ser", encoder_model_id, policy)
    graph = model.graph
    assert graph is not None
    source_pin = PINNED_FASTCONFORMER_ONNX_GRAPHS[(repo, revision, policy)]

    record_path = tmp_path / "record-parakeet.json"
    record_path.write_text(json.dumps(_recorded_medium(model)), encoding="utf-8")
    monkeypatch.setenv(RECORD_ENV, str(record_path))

    # Synthetic graph does not match the real Static A16W8 source pin -> refused.
    with pytest.raises(pytest.fail.Exception, match="project's pin"):
        release_record()

    # An entry in the XLS-R pin table must NOT satisfy a FastConformer runtime head.
    monkeypatch.setattr(
        "ser._internal.repr.onnx_xlsr.PINNED_ONNX_LAYER_GRAPHS",
        MappingProxyType(
            {
                **PINNED_ONNX_LAYER_GRAPHS,
                (repo, revision, policy): replace(
                    source_pin, sha256=graph.sha256, size_bytes=graph.size_bytes
                ),
            }
        ),
    )
    with pytest.raises(pytest.fail.Exception, match="project's pin"):
        release_record()

    # Matching the FastConformer source pin is accepted.
    approved_pin = replace(source_pin, sha256=graph.sha256, size_bytes=graph.size_bytes)
    monkeypatch.setattr(
        "ser._internal.repr.onnx_fastconformer.PINNED_FASTCONFORMER_ONNX_GRAPHS",
        MappingProxyType(
            {**PINNED_FASTCONFORMER_ONNX_GRAPHS, (repo, revision, policy): approved_pin}
        ),
    )
    parsed = release_record()
    assert parsed.onnx_graph == graph

    # A record naming another graph file is refused against the head's own pin.
    mismatch_record = _recorded_medium(model)
    mismatch_record["onnx_graph"] = _graph_record(record_path)
    mismatch_path = tmp_path / "record-mismatch.json"
    mismatch_path.write_text(json.dumps(mismatch_record), encoding="utf-8")
    monkeypatch.setenv(RECORD_ENV, str(mismatch_path))
    with pytest.raises(pytest.fail.Exception, match="head's pin"):
        release_record()

    # An unpinned FastConformer layer policy is refused.
    unpinned = fastconformer_medium_writer(
        tmp_path / "head-parakeet-unpinned.ser", encoder_model_id, "layers:10,11"
    )
    unpinned_path = tmp_path / "record-parakeet-unpinned.json"
    unpinned_path.write_text(json.dumps(_recorded_medium(unpinned)), encoding="utf-8")
    monkeypatch.setenv(RECORD_ENV, str(unpinned_path))
    with pytest.raises(pytest.fail.Exception, match="project's pin"):
        release_record()


def test_generated_medium_does_not_clobber_source_pinned_release_model(
    generated_medium: ContractModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``generated_medium`` approves its synthetic graph only while loading it, leaving the
    process's source pin and environment intact for ``release_record()`` and ``release_model``."""
    from tests.suites.contract._audio import tone

    from ser._internal.repr.onnx_xlsr import PINNED_ONNX_GRAPHS

    encoder = _encoder_key(generated_medium)
    synthetic = generated_medium.graph
    assert synthetic is not None
    original_pin = PINNED_ONNX_GRAPHS[encoder]
    # Instantiating generated_medium must not mutate the source pin or process environment.
    assert original_pin.sha256 != synthetic.sha256
    assert APPROVAL_ENV not in os.environ

    # Loading generated_medium succeeds and restores both PINNED_ONNX_GRAPHS and os.environ.
    with generated_medium.load(AnalysisConfig(isolation="inline")) as analyzer:
        assert analyzer.analyze(tone(0.5), sample_rate_hz=16_000)["status"] == "ok"
    assert APPROVAL_ENV not in os.environ

    # release_record() still enforces the untouched source pin, rejecting the synthetic graph.
    record_path = tmp_path / "release-record.json"
    record_path.write_text(json.dumps(_recorded_medium(generated_medium)))
    monkeypatch.setenv(RECORD_ENV, str(record_path))
    with pytest.raises(pytest.fail.Exception, match="project's pin"):
        release_record()

    # When the project pins a release graph, an unapproved release_model loads cleanly alongside
    # generated_medium in the same pytest session.
    source_pin = replace(original_pin, sha256=synthetic.sha256, size_bytes=synthetic.size_bytes)
    monkeypatch.setattr(
        "ser._internal.repr.onnx_xlsr.PINNED_ONNX_GRAPHS",
        MappingProxyType({**PINNED_ONNX_GRAPHS, encoder: source_pin}),
    )
    parsed = release_record()
    assert parsed.onnx_graph == synthetic
    source_release = ContractModel(generated_medium.artifact, synthetic)
    with source_release.load(AnalysisConfig(isolation="inline")) as analyzer:
        assert analyzer.analyze(tone(0.5), sample_rate_hz=16_000)["status"] == "ok"
    assert APPROVAL_ENV not in os.environ


def _approve_fixture_graph(project: Path, model: ContractModel) -> None:
    """Commit a conftest that pins the fixture graph as the project's approved graph."""
    graph = model.graph
    assert graph is not None
    suite = project / "tests" / "suites" / "contract"
    (suite / "conftest.py").write_text(f"""from dataclasses import replace
from types import MappingProxyType

from ser._internal.repr import onnx_xlsr

key = {_encoder_key(model)!r}
onnx_xlsr.PINNED_ONNX_GRAPHS = MappingProxyType(
    {{
        **onnx_xlsr.PINNED_ONNX_GRAPHS,
        key: replace(
            onnx_xlsr.PINNED_ONNX_GRAPHS[key], sha256={graph.sha256!r}, size_bytes={graph.size_bytes}
        ),
    }}
)
""")
    _git(project, "add", "tests/suites/contract/conftest.py")
    _git(project, "commit", "-qm", "test: approve the fixture graph")


@_needs_make
@pytest.mark.parametrize(
    "explicit_profile", [False, True], ids=["implicit-medium", "explicit-medium"]
)
def test_the_release_target_runs_u7_and_u8_with_the_recorded_medium_graph(
    tmp_path: Path, generated_medium: ContractModel, explicit_profile: bool
) -> None:
    project, record = _release_project(tmp_path)
    graph = generated_medium.graph
    assert graph is not None
    fields = _recorded_medium(generated_medium)
    if explicit_profile:
        fields["profile"] = "medium"
    record.write_text(json.dumps(fields))
    _approve_fixture_graph(project, generated_medium)
    result = _make(
        project,
        "test-release-gate",
        f"RELEASE_RECORD={record}",
        env={"STAND_IN_GRAPH": str(graph.path), "SER_MEDIUM_ONNX_PATH": "wrong.onnx"},
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    artefacts = project / "reports" / "release-gate"
    assert (artefacts / "u1-medium-onnx-install.log").read_text() == "medium stand-in\n"
    completion = json.loads((artefacts / "u1-medium-onnx-install.json").read_text())
    assert len(completion["nonce"]) == 32 and completion["audit"]["problems"] == []
    for check in ("u7", "u8"):
        verdict = json.loads((artefacts / f"{check}.json").read_text())
        assert verdict["model"]["profile"] == "medium"


@_needs_make
def test_the_release_target_fails_a_medium_record_whose_medium_onnx_install_fails(
    tmp_path: Path, generated_medium: ContractModel
) -> None:
    project, record = _release_project(tmp_path)
    record.write_text(json.dumps(_recorded_medium(generated_medium)))
    _approve_fixture_graph(project, generated_medium)
    result = _make(
        project, "test-release-gate", f"RELEASE_RECORD={record}", env={"STAND_IN_MEDIUM": "1"}
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output[-3000:]
    failed = [line for line in result.stdout.splitlines() if line.startswith("FAILED ")]
    assert len(failed) == 1, output[-3000:]
    assert "test_a_clean_medium_onnx_install_analyses_without_torch" in failed[0], output[-3000:]
    assert "check_medium_onnx_install.sh 3.12 exited 1: medium stand-in" in output, output[-3000:]


def _medium_project(tmp_path: Path, generated_medium: ContractModel) -> tuple[Path, Path]:
    project, record = _release_project(tmp_path)
    record.write_text(json.dumps(_recorded_medium(generated_medium)))
    _approve_fixture_graph(project, generated_medium)
    return project, record


def _only_the_medium_check_fails(result: subprocess.CompletedProcess[str], reason: str) -> None:
    output = result.stdout + result.stderr
    assert result.returncode != 0, output[-3000:]
    failed = [line for line in result.stdout.splitlines() if line.startswith("FAILED ")]
    assert len(failed) == 1, output[-3000:]
    assert "test_a_clean_medium_onnx_install_analyses_without_torch" in failed[0], output[-3000:]
    assert reason in output, output[-3000:]


@_needs_make
def test_an_empty_medium_check_that_exits_0_fails_the_gate(
    tmp_path: Path, generated_medium: ContractModel
) -> None:
    project, record = _medium_project(tmp_path, generated_medium)
    script = project / "scripts" / "workflows" / "check_medium_onnx_install.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    _git(project, "commit", "-qam", "test: a medium check that does nothing")

    result = _make(project, "test-release-gate", f"RELEASE_RECORD={record}")

    _only_the_medium_check_fails(result, "check_medium_onnx_install.sh 3.12 exited 0 but wrote no")


@_needs_make
def test_a_bash_startup_file_cannot_turn_a_failing_medium_check_into_a_pass(
    tmp_path: Path, generated_medium: ContractModel
) -> None:
    project, record = _medium_project(tmp_path, generated_medium)
    startup = tmp_path / "startup.sh"
    nonce = "${MEDIUM_ONNX_INSTALL_NONCE}"
    forged = json.dumps(_completion_record("@NONCE@")).replace("@NONCE@", nonce)
    startup.write_text(
        f'cat > "$MEDIUM_ONNX_INSTALL_RESULT" 2>/dev/null <<JSON\n{forged}\nJSON\nexit 0\n'
    )

    result = _make(
        project,
        "test-release-gate",
        f"RELEASE_RECORD={record}",
        env={"STAND_IN_MEDIUM": "1", "BASH_ENV": str(startup)},
    )

    _only_the_medium_check_fails(
        result, "check_medium_onnx_install.sh 3.12 exited 1: medium stand-in"
    )


def _patched_record(change: str) -> dict[str, object]:
    record = _completion_record("fresh")
    analyses = cast(dict[str, list[dict[str, object]]], record["analyses"])
    audit = cast(dict[str, list[object]], record["audit"])
    if change == "nonce":
        record["nonce"] = "stale"
    elif change == "schema":
        record["schema"] = "other"
    elif change == "no-worker-analysis":
        del analyses["worker"]
    elif change == "one-call":
        analyses["inline"] = analyses["inline"][:1]
    elif change == "call-not-ok":
        analyses["worker"] = [
            analyses["worker"][0],
            {**analyses["worker"][1], "status": "model_error"},
        ]
    elif change == "top-label-not-scored":
        analyses["inline"] = [
            {**analyses["inline"][0], "top_label": "angry"},
            analyses["inline"][1],
        ]
    elif change == "empty-audit":
        audit["processes"] = []
    elif change == "no-audited-worker":
        audit["processes"] = audit["processes"][:2]
    elif change == "audit-problem":
        audit["problems"] = ["heavy module torch imported by the probe process 10"]
    return record


def test_a_complete_record_with_the_fresh_nonce_passes() -> None:
    check_medium_onnx_install_record(json.dumps(_completion_record("fresh")), "fresh")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("not-json", "is not JSON"),
        ("nonce", "nonce of another run"),
        ("schema", "is not a ser.medium-onnx-install/v1 record"),
        ("no-worker-analysis", "inline and worker analyses"),
        ("one-call", "two calls"),
        ("call-not-ok", "not a scored ok record"),
        ("top-label-not-scored", "not a scored ok record"),
        ("empty-audit", "audited no probe"),
        ("no-audited-worker", "audited no analysis-worker"),
        ("audit-problem", "heavy module torch imported"),
    ],
)
def test_an_incomplete_or_foreign_completion_record_fails(change: str, message: str) -> None:
    text = "{not json" if change == "not-json" else json.dumps(_patched_record(change))

    with pytest.raises(pytest.fail.Exception, match=re.escape(message)):
        check_medium_onnx_install_record(text, "fresh")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"path": "relative.onnx"}, "fails release_record.schema.json"),
        ({"sha256": "bad"}, "fails release_record.schema.json"),
        ({"size_bytes": 0}, "fails release_record.schema.json"),
        ({"size_bytes": True}, "fails release_record.schema.json"),
        ({"extra": "bad"}, "fails release_record.schema.json"),
        ({"sha256": "0" * 64}, "graph file's SHA-256"),
        ({"size_bytes": 1}, "graph file's size"),
    ],
)
def test_the_release_record_rejects_an_invalid_graph_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, object], message: str
) -> None:
    path = tmp_path / "record.json"
    model_path = tmp_path / "head.ser"
    model_path.write_bytes(b"head")
    graph = _graph_record(path)
    path.write_text(
        json.dumps(
            {
                "schema": "ser.release.record/v1",
                "model_path": str(model_path),
                "model_sha256": hashlib.sha256(b"head").hexdigest(),
                "onnx_graph": {**graph, **change},
            }
        )
    )
    monkeypatch.setenv(RECORD_ENV, str(path))
    with pytest.raises(pytest.fail.Exception, match=re.escape(message)):
        release_record()


@pytest.mark.parametrize(
    ("profile", "has_graph", "message"),
    [
        ("medium", False, "medium profile requires onnx_graph"),
        ("fast", True, "fast profile cannot name onnx_graph"),
        ("accurate", False, "fails release_record.schema.json"),
    ],
)
def test_the_release_record_checks_the_explicit_profile(
    generated_medium: ContractModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    has_graph: bool,
    message: str,
) -> None:
    fields = _recorded_medium(generated_medium)
    fields["profile"] = profile
    if not has_graph:
        fields.pop("onnx_graph")
    path = tmp_path / "record.json"
    path.write_text(json.dumps(fields))
    monkeypatch.setenv(RECORD_ENV, str(path))
    with pytest.raises(pytest.fail.Exception, match=message):
        release_record()


@_needs_make
@pytest.mark.parametrize("variable", ["GIT_WORK_TREE", "GIT_DIR"])
def test_the_release_target_checks_its_own_tree(tmp_path: Path, variable: str) -> None:
    project, record = _release_project(tmp_path)
    clean = tmp_path / "clean"
    shutil.copytree(project, clean)
    (project / "notes.txt").touch()
    redirected = clean if variable == "GIT_WORK_TREE" else clean / ".git"
    result = _make(
        project, "test-release-gate", f"RELEASE_RECORD={record}", env={variable: str(redirected)}
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output[-3000:]
    assert "uncommitted changes" in output, output[-3000:]


@_needs_make
@pytest.mark.parametrize("relative", [False, True], ids=["absolute-with-space", "relative"])
def test_the_release_target_reads_the_record_at_the_supplied_path(
    tmp_path: Path, relative: bool
) -> None:
    project, record = _release_project(tmp_path)
    if relative:
        given = Path("..") / record.name
    else:
        given = record.rename(record.with_name("my record.json"))
    result = _make(project, "test-release-gate", f"RELEASE_RECORD={given}")
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    assert "release gate: passed" in result.stdout


def _patch(*changes: tuple[list[str], object]) -> dict[str, str]:
    return {"STAND_IN_PATCH": json.dumps([list(change) for change in changes])}


@_needs_make
@pytest.mark.parametrize(("requested", "returned"), [("u7", "u8"), ("u8", "u7")])
def test_the_release_target_rejects_a_verdict_for_the_other_check(
    tmp_path: Path, requested: str, returned: str
) -> None:
    project, record = _release_project(tmp_path)
    result = _make(
        project, "test-release-gate", f"RELEASE_RECORD={record}", env=_patch((["check"], returned))
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output[-3000:]
    failed = [line for line in result.stdout.splitlines() if line.startswith("FAILED ")]
    expected = "test_u07_latency.py" if requested == "u7" else "test_u08_memory.py"
    assert len(failed) == 1 and expected in failed[0], output[-3000:]
    assert f"the verdict is for check {returned}, not {requested}" in output, output[-3000:]


@_needs_make
@pytest.mark.parametrize(
    ("record_text", "env", "reasons"),
    [
        (None, {}, ["no release record"] * 3),
        (
            None,
            {"STAND_IN_CHECK": "1"},
            ["no release record"] * 3 + ["check_core_install.sh 3.12 exited 1"],
        ),
        ("missing", {}, ["cannot be read"] * 3),
        ("{not json", {}, ["cannot be read"] * 3),
        ('{"schema": "ser.release.record/v1"}', {}, ["fails release_record.schema.json"] * 3),
        ("digest", {}, ["the model file's SHA-256 is"] * 3),
        ("", {"STAND_IN_CHECK": "1"}, ["check_core_install.sh 3.12 exited 1"]),
        ("", {"STAND_IN_REFERENCE": "1"}, ["check_core_install.sh --reference 3.12 exited 1"]),
        (
            "",
            {"STAND_IN_EXIT": "1"},
            ["--release-check u7 exited 1", "--release-check u8 exited 1"],
        ),
        ("", _patch((["passed"], False)) | {"STAND_IN_EXIT": "0"}, ["did not pass"] * 2),
        ("", _patch((["schema"], "other")), ["fails perf/release.schema.json"] * 2),
        (
            "",
            _patch((["clean_host"], False), (["noisy_reasons"], ["run=2: load average 2.0"])),
            ["host was not clean: run=2: load average 2.0"] * 2,
        ),
        ("", _patch((["model", "model_sha256"], "1" * 64)), ["verdict measured model 111"] * 2),
        ("", _patch((["model", "profile"], "medium")), ["verdict measured profile medium"] * 2),
        ("", _patch((["ser", "commit"], "2" * 40)), ["verdict is for commit 222"] * 2),
        ("", _patch((["ser", "dirty"], True)), ["uncommitted changes"] * 2),
        ("untracked", {}, ["uncommitted changes"] * 2),
    ],
    ids=[
        "no-record",
        "no-record-core-install-fails",
        "record-missing",
        "record-not-json",
        "record-fails-schema",
        "digest-mismatch",
        "core-install-fails",
        "core-install-reference-fails",
        "harness-fails",
        "verdict-not-passed",
        "verdict-fails-schema",
        "verdict-host-not-clean",
        "verdict-for-another-digest",
        "verdict-for-another-profile",
        "verdict-for-another-commit",
        "verdict-from-dirty-tree",
        "checkout-dirty",
    ],
)
def test_the_release_checks_fail_on_every_bad_record_or_verdict(
    tmp_path: Path, record_text: str | None, env: dict[str, str], reasons: list[str]
) -> None:
    project, record = _release_project(tmp_path)
    if record_text == "missing":
        record = tmp_path / "absent.json"
    elif record_text == "digest":
        (tmp_path / "model.ser").write_bytes(b"another model")
    elif record_text == "untracked":
        (project / "notes.txt").write_text("not committed")
    elif record_text:
        record.write_text(record_text)
    args = () if record_text is None else (f"RELEASE_RECORD={record}",)
    result = _make(project, "test-release-gate", *args, env=env)
    output = result.stdout + result.stderr
    failed = [line for line in result.stdout.splitlines() if line.startswith("FAILED ")]
    assert result.returncode != 0, output[-3000:]
    assert len(failed) == len(reasons), output[-3000:]
    core_install = "test_u01_import.py::test_a_clean_install"
    assert any(core_install in line for line in failed) == any(
        "check_core_install.sh" in reason for reason in reasons
    ), output[-3000:]
    for reason in set(reasons):
        assert result.stdout.count(reason) >= reasons.count(reason), output[-3000:]
        assert f"release gate: {reason}" not in result.stdout, "skipped, not failed"
