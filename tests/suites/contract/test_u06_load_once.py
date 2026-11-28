"""U6: 100 analyses with one analyser load the model once; memory grows less than 5%.

ADR 0001 (D14): the file is read once, at ``load``; in worker mode the backend is
deserialised once per worker start, and the caller reads a legacy pickle once for
its metadata. A data-only file is verified once by the caller (ADR 0004).

Deserialisations are counted from before ``load``. A data-only model's weights are
UTF-8 JSON, so its deserialisation is ``json.loads`` of its payload, recognised by
the payload's SHA-256; a legacy pickle's is the unpickler resolving the stand-in's
classifier class. The worker probe counts both in the worker from interpreter start,
``CallerDeserialisations`` in this process from before ``load``. The worker counts
are read at readiness, before the first analysis, and again after the calls.

Reading the file twice through one open stream is no audit event, so a fresh process
also counts the bytes it reads from files (``rchar`` in ``/proc/self/io``) while it
loads a model of several megabytes; that is the file once, not twice.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import psutil
import pytest
from tests.suites.contract._safe_model import write_safe_model
from tests.suites.contract._support import (
    clean_environment,
    peak_and_current_rss_bytes,
    probe_lines,
    samples_of,
    without_timing,
)
from tests.suites.contract.conftest import Models, Served

CALLS = 100
WARM_UP_CALLS = 10
LEGACY_CALLS = 10
MAX_GROWTH = 0.05
LARGE_MODEL_HIDDEN = 2_000
MAX_READ_PER_FILE_BYTE = 1.5

_BYTES_READ_BY_LOAD = """
import sys
from ser.api import AnalysisConfig, UtteranceAnalyzer

def bytes_read():
    with open("/proc/self/io") as io:
        return next(int(line.split()[1]) for line in io if line.startswith("rchar:"))

inline = AnalysisConfig(isolation="inline")
UtteranceAnalyzer.load(profile="fast", model_path=sys.argv[1], config=inline).close()
before = bytes_read()
UtteranceAnalyzer.load(profile="fast", model_path=sys.argv[2], config=inline).close()
print(bytes_read() - before)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="reads worker memory from Linux /proc")
def test_one_hundred_analyses_load_once_and_hold_memory(served: Served, models: Models) -> None:
    worker = psutil.Process(served.worker_pid)
    started_at = worker.create_time()
    samples = samples_of(0.3)
    assert not (models.model_dir / "served.ser").exists()

    def footprint() -> int:
        caller_rss = int(psutil.Process().memory_info().rss)
        return peak_and_current_rss_bytes(served.worker_pid)[1] + caller_rss

    def in_worker() -> int:
        return len(probe_lines(served.watch.probe.read_text(), "DECODE", served.worker_pid))

    in_caller = served.caller.payloads
    records = [
        served.analyzer.analyze(samples, sample_rate_hz=16_000) for _ in range(WARM_UP_CALLS)
    ]
    warm = footprint()
    records += [
        served.analyzer.analyze(samples, sample_rate_hz=16_000)
        for _ in range(CALLS - WARM_UP_CALLS)
    ]
    grown = footprint()

    print(f"U6 footprint after {WARM_UP_CALLS} calls {warm} B, after {CALLS} calls {grown} B")
    assert {r["status"] for r in records} == {"ok"}
    assert all(without_timing(r) == without_timing(records[0]) for r in records)
    assert (served.caller_payloads_at_load, served.worker_payloads_at_ready) == (1, 1)
    assert (served.caller.payloads - in_caller, in_worker()) == (0, 1)
    assert worker.is_running() and worker.create_time() == started_at
    assert (grown - warm) / warm < MAX_GROWTH


def test_a_legacy_baseline_is_unpickled_once_by_the_caller_and_once_by_its_worker(
    served: Served,
) -> None:
    analyzer, pid = served.background("blocked-scoring")

    def in_worker() -> int:
        return len(probe_lines(served.watch.probe.read_text(), "FIND_CLASS", pid))

    at_ready = (served.caller.classes, in_worker())
    records = [
        analyzer.analyze(samples_of(0.3), sample_rate_hz=16_000) for _ in range(LEGACY_CALLS)
    ]

    assert {r["status"] for r in records} == {"ok"}
    assert at_ready == (1, 1)
    assert (served.caller.classes, in_worker()) == (1, 1)


@pytest.mark.skipif(sys.platform != "linux", reason="reads process I/O counts from Linux /proc")
def test_load_reads_the_model_file_once(models: Models, tmp_path: Path) -> None:
    large = write_safe_model(tmp_path / "large.ser", hidden=LARGE_MODEL_HIDDEN).path
    result = subprocess.run(
        [sys.executable, "-c", _BYTES_READ_BY_LOAD, str(models.primary.path), str(large)],
        env=clean_environment(),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    size = large.stat().st_size
    read = int(result.stdout)
    print(f"U6 load of a {size} B model read {read} B")
    assert size <= read < MAX_READ_PER_FILE_BYTE * size
