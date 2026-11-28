"""The release gate: a run passes only if it ran the whole suite and every test passed.

``conftest.py`` registers ``ReleaseGate`` under ``--release-gate``. At the end of the
session the gate fails the run, and prints why, unless:

- the run was given the suite directory itself, nothing narrower;
- no test was deselected (``-k``, ``-m``, ``--deselect``, ``--lf`` and the like) and
  every ``test_*.py`` file of the directory was collected;
- every pinned release check was collected under its name, with ``release_pending``,
  and no other test carries that marker;
- every collected test ran and passed: no failure, error, skip, xfail or xpass.

``test_release_gate.py`` checks the gate on a suite of its own.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from pathlib import Path

import pytest

MARKER = "release_pending"


class ReleaseGate:
    def __init__(self, suite_dir: Path, pending: Sequence[str]) -> None:
        self._suite_dir = suite_dir.resolve()
        self._pending = tuple(pending)
        self._reasons: list[str] = []
        self._collected: list[str] = []
        self._passed: set[str] = set()
        self._deselected = 0
        self._failures: list[str] = []

    def pytest_deselected(self, items: Sequence[pytest.Item]) -> None:
        self._deselected += len(items)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        reasons = self._reasons
        given = [Path(arg).resolve() for arg in session.config.args]
        if given != [self._suite_dir]:
            reasons.append(
                f"the run was not given exactly the suite directory: {session.config.args}"
            )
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
            self._passed.add(report.nodeid)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        not_run = [nodeid for nodeid in self._collected if nodeid not in self._passed]
        self._failures = list(dict.fromkeys(self._reasons))
        if not_run and not self._failures:
            self._failures.append(f"{len(not_run)} collected tests did not run to a pass")
        if self._failures and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        if not self._failures:
            return
        terminalreporter.ensure_newline()
        for reason in self._failures:
            terminalreporter.write_line(f"release gate: {reason}")
        terminalreporter.write_line(f"release gate: FAILED ({len(self._failures)} reasons)")
