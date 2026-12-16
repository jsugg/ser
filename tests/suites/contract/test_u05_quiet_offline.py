"""U5: analysis writes nothing to standard output, creates no files and opens no
network connection; logs contain no content (content: see ``test_u05_privacy.py``).

The caller's process is watched with an audit hook and captured file descriptors,
in worker and in inline isolation. The worker was spawned with its stdout and
stderr on a tap file, in a read-only working and temporary directory, and with the
probe that records its file writes and network use (``_probe/sitecustomize.py``)
from interpreter start.

ADR 0001 (D14, output): at load the analyser may write the compile cache of its
numerical dependencies, in the private location D3 states; it writes nothing else at
load, and nothing at all during analysis. ``is_compile_cache_path`` says which files
those are. Two tests check what used to break that ruling: an inline analyser's first
analysis writes nothing, and a worker with no writable compile cache becomes ready.

A write by native code is not an audit event. So a fresh caller also runs under
``strace`` (``_fs_trace.py``), which sees every file system change of the whole process
tree, native ones included, and judges cache files by their content; the ready
message is the worker's own write to its pipe. It skips where ``strace`` is missing.
Not seen: stores through a writable shared mapping, and metadata changes.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from tests.suites.contract import _fs_trace as fs_trace
from tests.suites.contract._audio import write_wav
from tests.suites.contract._support import (
    CallerWrites,
    clean_environment,
    files_not_compile_cache,
    finish_load,
    outside_compile_cache,
    probe_environment,
    probe_lines,
    proven_language,
    samples_of,
    scored_statuses,
    writes,
)
from tests.suites.contract.conftest import ContractModel, Served

from ser.api import AnalysisModelLoadError, UtteranceAnalyzer

_OBSERVED_FROM_START = ("blocking-read", "blocked-scoring", "default-features")


def test_analysis_prints_writes_and_connects_nothing(
    contract_served: Served,
    contract_inline: UtteranceAnalyzer,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    served = contract_served
    manifest = served.analyzer.model_manifest
    language = proven_language(manifest)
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
                analyzer.analyze(wav, language=language)["status"],
                analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000, language=language)[
                    "status"
                ],
                analyzer.analyze(
                    np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000, language=language
                )["status"],
                analyzer.analyze(empty, language=language)["status"],
            ]
            for analyzer in (served.analyzer, contract_inline)
        ]

    worker_output, probe = served.watch.since(mark)
    caller_output = capfd.readouterr()
    assert statuses[0] == statuses[1]
    assert statuses[0][0] in scored_statuses(manifest)
    assert statuses[0][1] in scored_statuses(manifest)
    assert statuses[0][2:] == ["silent", "unreadable"]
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
    for name in (*_OBSERVED_FROM_START, "no-writable-cache"):
        served.load_of(name)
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


_TRACED_HOST = """
import multiprocessing, sys
import numpy as np
from ser.api import AnalysisConfig, UtteranceAnalyzer
# The trace slows a cold compile; how long start-up takes is U7's concern, not this one's.
config = AnalysisConfig(worker_start_timeout_s=600.0)
t = np.arange(16_000) / 16_000
clip = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
with UtteranceAnalyzer.load(profile=sys.argv[2], model_path=sys.argv[1], config=config) as analyzer:
    assert len(multiprocessing.active_children()) == 1
    if len(sys.argv) > 3:
        with open(sys.argv[3], "rb"):
            pass
    proven = analyzer.model_manifest.proven_languages
    language = proven[0] if proven else None
    print(analyzer.analyze(clip, sample_rate_hz=16_000, language=language)["status"])
"""


def test_the_process_tree_writes_only_for_startup(
    contract_model: ContractModel, tmp_path: Path
) -> None:
    """A fresh caller loads the default worker and analyses once under ``strace``, which
    sees every file system change of every process of the tree, native ones too. Until
    the worker sends its ready message only compile cache files, judged by content,
    may change; from that message on nothing may."""
    if reason := fs_trace.available():
        pytest.skip(reason)
    quiet = tmp_path / "quiet"
    quiet.mkdir()
    # Both exist, as on a used machine, so a stray write succeeds and the trace must see it.
    cache_home = tmp_path / "cache"
    cache_home.mkdir()
    numba_dir = tmp_path / "numba-cache"
    env = clean_environment() | {
        "XDG_CACHE_HOME": str(cache_home),
        "NUMBA_CACHE_DIR": str(numba_dir),
        "TMPDIR": str(quiet),
    }
    command = [
        sys.executable,
        "-B",
        "-c",
        _TRACED_HOST,
        str(contract_model.artifact.path),
        contract_model.profile,
    ]
    load_marker = None
    if contract_model.graph is not None:
        # Mark load's return without recording the bytes written during graph verification.
        load_marker = tmp_path / "loaded"
        load_marker.touch()
        command.append(str(load_marker))
    result, found = fs_trace.trace(
        command,
        env=contract_model.environment(env),
        cwd=quiet,
        log_dir=tmp_path / "strace",
        timeout_s=600,
        load_marker=load_marker,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() in contract_model.scored_statuses, (result.stdout, result.stderr)
    if load_marker is None:
        assert len(found.workers) == 1, found.workers
        assert set(found.ready) == found.workers, "no ready message from the worker was seen"
        before = found.before_ready()
        after = found.after_ready()
    else:
        ready = found.load_returned
        assert ready is not None, "the load return was not traced"
        before = [change for change in found.changes if change.ts < ready]
        after = [change for change in found.changes if change.ts >= ready]
        roots = {
            path
            for change in before
            if change.call in {"mkdir", "mkdirat"}
            for name in change.paths
            if (path := Path(name)).parent == quiet and path.name.startswith("ser-onnx-worker-")
        }
        (root,) = roots
        before = [
            change
            for change in before
            if not all(Path(name).is_relative_to(root) for name in change.paths)
        ]
    print(f"U5 traced tree: {len(found.processes)} processes, {len(before)} changes before ready")
    assert fs_trace.not_compile_cache(before, numba_dir) == []
    assert after == []
    assert found.network_calls == []
    assert sorted(p.name for p in quiet.iterdir()) == []


class CompileCacheWrittenDuringAnalysis(AssertionError):
    """The defect checked below, and only it: the first inline analysis wrote, and wrote
    nothing but the compile cache."""


class NotReadyWithoutWritableCompileCache(AssertionError):
    """The defect checked below, and only it: the worker, refused only compile cache
    writes, did not become ready. Raised by the test body, so a failure of the shared
    fixture's setup is an error, not this defect."""


def test_with_no_writable_compile_cache_a_worker_becomes_ready(served: Served) -> None:
    load = served.load_of("no-writable-cache")
    try:
        finish_load(load)
    except AnalysisModelLoadError as error:
        refused = writes(served.watch.probe.read_text(encoding="utf-8"), load.worker_pid)
        assert refused, "the worker was refused no write"
        assert outside_compile_cache(refused, served.watch.cache_home) == []
        raise NotReadyWithoutWritableCompileCache(str(error)) from error


_FIRST_INLINE = """
import sys, time
import numpy as np
from ser.api import AnalysisConfig, UtteranceAnalyzer
# A cold compile cache can make that first analysis outlast the default 10 s floor.
config = AnalysisConfig(isolation="inline", timeout_floor_s=120.0)
analyzer = UtteranceAnalyzer.load(profile=sys.argv[2], model_path=sys.argv[1], config=config)
loaded = time.monotonic_ns()
t = np.arange(16_000) / 16_000
proven = analyzer.model_manifest.proven_languages
language = proven[0] if proven else None
record = analyzer.analyze(
    (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
    sample_rate_hz=16_000,
    language=language,
)
print(loaded, time.monotonic_ns(), record["status"])
"""


def test_a_first_inline_analysis_writes_nothing(
    contract_model: ContractModel, tmp_path: Path
) -> None:
    """An inline analyser compiles at load, so its first analysis writes nothing; if it
    compiled then instead, the compile cache would be written during that analysis, and
    with a cold cache that analysis could outlast its own deadline."""
    probe = tmp_path / "probe.txt"
    probe.touch()
    env = probe_environment(probe) | {
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
        "XDG_CACHE_HOME": str(tmp_path),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _FIRST_INLINE,
            str(contract_model.artifact.path),
            contract_model.profile,
        ],
        env=contract_model.environment(env),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    loaded, analysed, status = result.stdout.split()
    pid = int(probe_lines(probe.read_text(), "START")[0].split()[1])
    during = [w for w in writes(probe.read_text(), pid) if int(loaded) <= w.ns <= int(analysed)]
    print(f"U5 first inline analysis: {len(during)} writes")
    assert status in contract_model.scored_statuses
    assert outside_compile_cache(during, tmp_path) == []
    if during:
        raise CompileCacheWrittenDuringAnalysis(f"{len(during)} compile cache writes")
