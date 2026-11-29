"""``make test-release-gate`` passes only when the whole suite ran and every test passed.

The gate (``_release_gate.py``) is checked on a suite of its own: two test files and
one pinned release check. Every way of passing without running everything fails it:
a skipped, failing, xfailed or xpassed test, a narrowed or empty selection, an
ignored file, a check removed, renamed or stripped of its marker, and a run that
collects only. The suite's own pinned checks are checked on a collection of the real
directory.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from tests.suites.contract._release_gate import RELEASE_CHECKS
from tests.suites.contract._support import clean_environment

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
    for key in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "PYTEST_ADDOPTS"):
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
