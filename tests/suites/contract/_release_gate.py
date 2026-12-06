"""The release gate: ``make test-release-gate`` passes only if the whole suite ran here
and every test passed.

The Makefile target owns its invocation. It drops every inherited ``PYTEST_*`` and
``PYTHON*`` variable, names the configuration file, the root and the suite directory
itself, loads this module with ``-p``, and gives pytest a fresh result path and a
random nonce. In that run ``ReleaseGate`` fails the session, and prints why, unless:

- the run was given the suite directory itself, nothing narrower;
- no test was deselected and every ``test_*.py`` file of the directory was collected;
- collection uses pytest's default names and ``--runxfail`` is off;
- every pinned release check was collected under its name, with ``release_pending``,
  and no other test carries that marker;
- every collected test ran and passed: no failure, error, skip, xfail or xpass.

At the end of the session it writes what it saw to the result path. The target then
runs this file as a script, in a process of its own, which passes only if pytest
exited 0, the result carries the nonce, the gate found nothing, every collected test
passed, every pinned check passed, and every test function found in the suite's
files by parsing them has a passing result. A run that never reached the end of a
session (``--help``, a crash, the plugin missing) leaves no result and fails.

``test_release_gate.py`` checks the plugin and the real target on suites of its own.
"""

from __future__ import annotations

import ast
import json
import os
import sys
from collections.abc import Generator, Sequence
from pathlib import Path

import pytest

MARKER = "release_pending"
RESULT_ENV = "SER_RELEASE_GATE_RESULT"
NONCE_ENV = "SER_RELEASE_GATE_NONCE"
SUITE_DIR = Path(__file__).resolve().parent
RELEASE_CHECKS = (
    "test_u01_import.py::test_a_clean_install_with_the_core_dependencies_gives_a_usable_analyser",
    "test_u01_import.py::test_a_clean_medium_onnx_install_analyses_without_torch_for_a_medium_release",
    "test_u07_latency.py::test_the_first_call_after_start_returns_within_twenty_seconds_on_reserved_cores",
    "test_u07_latency.py::test_p95_processing_time_on_the_reference_machine_is_at_most_half_the_audio_length",
    "test_u07_start_environment.py::test_the_installed_modules_the_worker_starts_with_have_current_bytecode",
    "test_u08_memory.py::test_the_release_default_model_peaks_within_one_gigabyte",
)
_DEFAULT_COLLECTION = {
    "python_files": ["test_*.py", "*_test.py"],
    "python_classes": ["Test"],
    "python_functions": ["test"],
}


def in_release_gate(config: pytest.Config) -> bool:
    """Whether this session is the release target's run."""
    return bool(config.pluginmanager.has_plugin(__name__))


def pytest_configure(config: pytest.Config) -> None:
    """Active when the release target loads this module with ``-p``."""
    result = os.environ.get(RESULT_ENV)
    config.pluginmanager.register(
        ReleaseGate(
            SUITE_DIR,
            RELEASE_CHECKS,
            Path(result) if result else None,
            os.environ.get(NONCE_ENV, ""),
        ),
        "release-gate",
    )


class ReleaseGate:
    def __init__(
        self,
        suite_dir: Path,
        pending: Sequence[str],
        result: Path | None = None,
        nonce: str = "",
    ) -> None:
        self._suite_dir = suite_dir.resolve()
        self._pending = tuple(pending)
        self._result = result
        self._nonce = nonce
        self._reasons: list[str] = []
        self._collected: list[str] = []
        self._passed: list[str] = []
        self._deselected = 0
        self._failures: list[str] = []

    def pytest_deselected(self, items: Sequence[pytest.Item]) -> None:
        self._deselected += len(items)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        reasons = self._reasons
        config = session.config
        given = [Path(arg).resolve() for arg in config.args]
        if given != [self._suite_dir]:
            reasons.append(f"the run was not given exactly the suite directory: {config.args}")
        for name, default in _DEFAULT_COLLECTION.items():
            if list(config.getini(name)) != default:
                reasons.append(f"{name} is {config.getini(name)}, not pytest's default")
        if config.option.runxfail:
            reasons.append("--runxfail treats expected failures as ordinary tests")
        if self._deselected:
            reasons.append(f"{self._deselected} tests were deselected")
        items = session.items
        if not items:
            reasons.append("no test was collected")
        files = {item.path.name for item in items if item.path.parent == self._suite_dir}
        missing = sorted(p.name for p in self._suite_dir.glob("test_*.py") if p.name not in files)
        if missing:
            reasons.append(f"test files not collected: {', '.join(missing)}")
        marked = {
            f"{item.path.name}::{item.name}"
            for item in items
            if item.get_closest_marker(MARKER) is not None
        }
        for name in self._pending:
            if name not in marked:
                reasons.append(f"release check {name} was not collected with {MARKER}")
        for name in sorted(marked - set(self._pending)):
            reasons.append(f"{name} carries {MARKER} but is not a pinned release check")
        self._collected = [item.nodeid for item in items]

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(
        self, item: pytest.Item, call: pytest.CallInfo[None]
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        report: pytest.TestReport = yield
        if report.skipped and item.get_closest_marker(MARKER) is not None:
            reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longrepr
            report.outcome = "failed"
            report.longrepr = f"release gate: {str(reason).removeprefix('Skipped: ')}"
        return report

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if hasattr(report, "wasxfail"):
            kind = "xpassed" if report.passed else "xfailed"
            self._reasons.append(f"{report.nodeid} {kind}")
        elif report.failed or report.skipped:
            self._reasons.append(f"{report.nodeid} {report.outcome} in {report.when}")
        elif report.when == "call" and report.passed:
            self._passed.append(report.nodeid)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        not_run = [nodeid for nodeid in self._collected if nodeid not in set(self._passed)]
        self._failures = list(dict.fromkeys(self._reasons))
        if not_run and not self._failures:
            self._failures.append(f"{len(not_run)} collected tests did not run to a pass")
        if self._failures and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        if self._result is not None:
            self._result.write_text(
                json.dumps(
                    {
                        "nonce": self._nonce,
                        "exitstatus": int(session.exitstatus),
                        "reasons": self._failures,
                        "collected": self._collected,
                        "passed": self._passed,
                    }
                ),
                encoding="utf-8",
            )

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        if not self._failures:
            return
        terminalreporter.ensure_newline()
        for reason in self._failures:
            terminalreporter.write_line(f"release gate: {reason}")
        terminalreporter.write_line(f"release gate: FAILED ({len(self._failures)} reasons)")


def _test_functions(path: Path) -> set[str]:
    """``file::name`` of every test function in a file, read from its source."""
    found: set[str] = set()
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, functions) and node.name.startswith("test"):
            found.add(f"{path.name}::{node.name}")
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            found.update(
                f"{path.name}::{node.name}::{member.name}"
                for member in node.body
                if isinstance(member, functions) and member.name.startswith("test")
            )
    return found


def verify(result: Path, nonce: str, status: str, suite_dir: Path) -> list[str]:
    """Why the run that should have written ``result`` does not pass the gate."""
    if status != "0":
        return [f"pytest exited {status}"]
    if not nonce:
        return ["no nonce was given"]
    try:
        seen = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"no result from this run: {error}"]
    if seen.get("nonce") != nonce:
        return ["the result was not written by this run"]
    problems = [f"the gate found: {reason}" for reason in seen.get("reasons", ())]
    if seen.get("exitstatus") != 0:
        problems.append(f"the session ended with status {seen.get('exitstatus')}")
    collected, passed = list(seen.get("collected", ())), set(seen.get("passed", ()))
    if not collected:
        problems.append("no test was collected")
    problems += [f"{nodeid} did not pass" for nodeid in collected if nodeid not in passed]
    passed_names = {f"{Path(n.split('::')[0]).name}::{n.split('::', 1)[1]}" for n in passed}
    passed_functions = {name.split("[")[0] for name in passed_names}
    problems += [
        f"release check {name} did not pass" for name in RELEASE_CHECKS if name not in passed_names
    ]
    expected = set().union(*(_test_functions(p) for p in sorted(suite_dir.glob("test_*.py"))))
    if not expected:
        problems.append(f"no test function found in {suite_dir}")
    problems += [f"{name} has no passing result" for name in sorted(expected - passed_functions)]
    return problems


if __name__ == "__main__":
    result_path, given_nonce, exit_status, suite = sys.argv[1:5]
    found = verify(Path(result_path), given_nonce, exit_status, Path(suite).resolve())
    for problem in found:
        print(f"release gate: {problem}")
    if found:
        print(f"release gate: FAILED ({len(found)} reasons)")
        sys.exit(1)
    print(f"release gate: passed, release checks {', '.join(RELEASE_CHECKS)}")
