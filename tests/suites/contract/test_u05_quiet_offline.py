"""U5: analysis writes nothing to standard output, creates no files and opens no
network connection; logs contain no content (content: see ``test_u05_privacy.py``).

The caller's process is watched with an audit hook and captured file descriptors,
in worker and in inline isolation. The worker was spawned with its stdout and
stderr on a tap file, in a read-only working and temporary directory, and with the
probe that records its file writes and network use (``_probe/sitecustomize.py``)
from interpreter start.

ADR 0001 (D14, output): at load a worker may write the compile cache of its
numerical dependencies in their own cache locations; the analyser writes nothing
else at load, and nothing at all during analysis.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pytest
from tests.suites.contract._audio import write_wav
from tests.suites.contract._support import (
    finish_load,
    is_compile_cache_path,
    probe_lines,
    samples_of,
    writes,
)
from tests.suites.contract.conftest import Served
from tests.suites.unit.analysis._contract import io_guard

from ser.api import AnalysisModelLoadError, UtteranceAnalyzer

_OBSERVED_FROM_START = ("blocking-read", "blocked-scoring", "default-features")


def test_analysis_prints_writes_and_connects_nothing(
    served: Served,
    inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer],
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
            [
                analyzer.analyze(wav)["status"],
                analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)["status"],
                analyzer.analyze(np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000)[
                    "status"
                ],
                analyzer.analyze(empty)["status"],
            ]
            for analyzer in (served.analyzer, inline_analyzers[0])
        ]

    worker_output, probe = served.watch.since(mark)
    caller_output = capfd.readouterr()
    assert statuses == [["ok", "ok", "silent", "unreadable"]] * 2
    assert probe_lines(probe, "LOG", served.worker_pid), "the worker probe recorded nothing"
    assert (caller_output.out, caller_output.err, worker_output) == ("", "", "")
    assert (guard.writes, guard.network) == ([], [])
    assert probe_lines(probe, "VIOLATION", served.worker_pid) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["clip.wav", "empty.wav"]
    assert [str(w.message) for w in caught] == []
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert warnings.filters == filters_before
    assert logging.getLogger().handlers == handlers_before


def test_the_worker_has_written_nothing_to_its_output_since_it_was_spawned(served: Served) -> None:
    assert served.watch.tap.read_text(encoding="utf-8") == ""


def test_a_worker_writes_only_its_compile_cache_before_ready_and_nothing_after(
    served: Served,
) -> None:
    workers = {served.worker_pid: served.ready_ns}
    for name in _OBSERVED_FROM_START:
        load = served.load_of(name)
        finish_load(load)
        workers[load.worker_pid] = load.ready_ns
    assert served.analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)["status"] == "ok"
    default_features = served.background("default-features")[0]
    assert default_features.analyze(samples_of(1.0), sample_rate_hz=16_000)["status"] == "ok"
    probe = served.watch.probe.read_text(encoding="utf-8")

    for pid, ready_ns in workers.items():
        assert probe_lines(probe, "START", pid), pid
        found = writes(probe, pid)
        before = [w for w in found if w.ns < ready_ns]
        print(f"U5 worker {pid}: {len(before)} compile cache writes before ready")
        outside = [
            w
            for w in before
            if not all(is_compile_cache_path(path, served.watch.cache_home) for path in w.paths)
            or not w.paths
        ]
        assert outside == [], pid
        assert [w for w in found if w.ns >= ready_ns] == [], pid


def test_with_no_writable_compile_cache_a_worker_does_not_become_ready(served: Served) -> None:
    """Pins what happens today, a defect reported to the analyser's owner: with every
    compile cache location read-only and no writable fallback, ``load`` fails."""
    load = served.load_of("no-writable-cache")
    with pytest.raises(AnalysisModelLoadError):
        finish_load(load)
    refused = writes(served.watch.probe.read_text(encoding="utf-8"), load.worker_pid)
    assert refused, "the worker was refused no write"
    assert all(
        w.paths and all(is_compile_cache_path(p, served.watch.cache_home) for p in w.paths)
        for w in refused
    )
