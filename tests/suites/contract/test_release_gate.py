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
import subprocess
import sys
from pathlib import Path

import pytest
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
            "--collect-only",
            "--release-gate",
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
