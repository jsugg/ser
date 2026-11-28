"""U5: analysis writes nothing to standard output, creates no files and opens no
network connection; logs contain no content (content: see ``test_u05_privacy.py``).

The caller's process is watched with an audit hook and captured file descriptors.
The worker was spawned with its stdout and stderr on a tap file, in a read-only
working and temporary directory, and with the probe that records its file writes
and network use (``_probe/sitecustomize.py``).
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pytest
from tests.suites.contract._audio import write_wav
from tests.suites.contract._support import probe_lines, samples_of
from tests.suites.contract.conftest import Served
from tests.suites.unit.analysis._contract import io_guard


def test_analysis_prints_writes_and_connects_nothing(
    served: Served,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    wav = write_wav(tmp_path / "clip.wav", samples_of(1.0))
    empty = tmp_path / "empty.wav"
    empty.touch()
    guard = io_guard()
    filters_before = list(warnings.filters)
    handlers_before = list(logging.getLogger().handlers)
    capfd.readouterr()
    mark = served.watch.mark()

    with guard.watching(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        statuses = [
            served.analyzer.analyze(wav)["status"],
            served.analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)["status"],
            served.analyzer.analyze(np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000)[
                "status"
            ],
            served.analyzer.analyze(empty)["status"],
        ]

    worker_output, probe = served.watch.since(mark)
    caller_output = capfd.readouterr()
    assert statuses == ["ok", "ok", "silent", "unreadable"]
    assert probe_lines(probe, "LOG", served.worker_pid), "the worker probe recorded nothing"
    assert (caller_output.out, caller_output.err, worker_output) == ("", "", "")
    assert (guard.writes, guard.network) == ([], [])
    assert probe_lines(probe, "VIOLATION", served.worker_pid) == []
    assert [str(w.message) for w in caught] == []
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert warnings.filters == filters_before
    assert logging.getLogger().handlers == handlers_before


def test_the_worker_has_written_nothing_to_its_output_since_it_was_spawned(served: Served) -> None:
    assert served.watch.tap.read_text(encoding="utf-8") == ""
