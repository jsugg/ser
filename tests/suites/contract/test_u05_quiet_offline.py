"""U5: analysis writes nothing to standard output, creates no files and opens no
network connection; logs contain no content (content: see ``test_u05_privacy.py``).

The caller's process is watched with an audit hook and captured file descriptors,
in worker and in inline isolation. The worker was spawned with its stdout and
stderr on a tap file, in a read-only working and temporary directory, and with the
probe that records its file writes and network use (``_probe/sitecustomize.py``)
from interpreter start.

ADR 0001 (D14, output): at load a worker may write the compile cache of its
numerical dependencies, in their own cache locations; the analyser writes nothing
else at load, and nothing at all during analysis. ``is_compile_cache_path`` says
which files those are. Two defects against that ruling are strict xfails: an inline
analyser writes the compile cache during its first analysis, and a worker with no
writable compile cache does not become ready.

What the observers do not see: a write by native code is not an audit event, so the
worker's cache directory is walked as well, but native writes elsewhere (``/tmp``,
the package directories) are not seen; nor are writes through shared memory in
``/dev/shm``, which the worker uses for IPC, or through a file descriptor that was
opened before the probe started.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from tests.suites.contract._audio import write_wav
from tests.suites.contract._support import (
    CallerWrites,
    files_not_compile_cache,
    finish_load,
    outside_compile_cache,
    probe_environment,
    probe_lines,
    samples_of,
    user_cache_home,
    writes,
)
from tests.suites.contract.conftest import Models, Served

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
    caller = CallerWrites.get()
    filters_before = list(warnings.filters)
    handlers_before = list(logging.getLogger().handlers)
    capfd.readouterr()
    mark = served.watch.mark()

    with caller.watching() as found, warnings.catch_warnings(record=True) as caught:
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
    assert found == []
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
        assert outside_compile_cache(before, served.watch.cache_home) == [], pid
        assert [w for w in found if w.ns >= ready_ns] == [], pid
    assert files_not_compile_cache(served.watch.cache_home, served.watch.cache_home) == []


class CompileCacheWrittenDuringAnalysis(AssertionError):
    """The defect pinned below, and only it: the first inline analysis wrote, and wrote
    nothing but the compile cache."""


@pytest.mark.xfail(
    strict=True,
    raises=AnalysisModelLoadError,
    reason="defect: with no writable compile cache a worker fails to load",
)
def test_with_no_writable_compile_cache_a_worker_becomes_ready(served: Served) -> None:
    load = served.load_of("no-writable-cache")
    try:
        finish_load(load)
    except AnalysisModelLoadError:
        refused = writes(served.watch.probe.read_text(encoding="utf-8"), load.worker_pid)
        assert refused, "the worker was refused no write"
        assert outside_compile_cache(refused, served.watch.cache_home) == []
        raise


_FIRST_INLINE = """
import sys, time
import numpy as np
from ser.api import AnalysisConfig, UtteranceAnalyzer
# A cold compile cache can make that first analysis outlast the default 10 s floor.
config = AnalysisConfig(isolation="inline", timeout_floor_s=120.0)
analyzer = UtteranceAnalyzer.load(profile="fast", model_path=sys.argv[1], config=config)
loaded = time.monotonic_ns()
t = np.arange(16_000) / 16_000
record = analyzer.analyze((0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sample_rate_hz=16_000)
print(loaded, time.monotonic_ns(), record["status"])
"""


@pytest.mark.xfail(
    strict=True,
    raises=CompileCacheWrittenDuringAnalysis,
    reason="defect: an inline analyser writes the compile cache during its first analysis",
)
def test_a_first_inline_analysis_writes_nothing(models: Models, tmp_path: Path) -> None:
    """An inline analyser imports the feature stack on its first analysis, not at load,
    so today the compile cache is written during that analysis, and with a cold cache
    that analysis can outlast its own deadline."""
    probe = tmp_path / "probe.txt"
    probe.touch()
    result = subprocess.run(
        [sys.executable, "-c", _FIRST_INLINE, str(models.primary.path)],
        env=probe_environment(probe),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    loaded, analysed, status = result.stdout.split()
    pid = int(probe_lines(probe.read_text(), "START")[0].split()[1])
    during = [w for w in writes(probe.read_text(), pid) if int(loaded) <= w.ns <= int(analysed)]
    print(f"U5 first inline analysis: {len(during)} writes")
    assert status == "ok"
    assert outside_compile_cache(during, user_cache_home()) == []
    if during:
        raise CompileCacheWrittenDuringAnalysis(f"{len(during)} compile cache writes")
