"""U6: 100 analyses with one analyser load the model once; memory grows less than 5%.

The worker probe counts how often the worker's unpickler resolves the stand-in's
classifier class, which happens once per model deserialisation: once at load, and
never again during the calls. The caller's own count stays unchanged too, the model
file was deleted right after ``load``, and the worker process is the same throughout.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import psutil
import pytest
from tests.suites.contract._support import (
    COUNTED_CLASS,
    peak_and_current_rss_bytes,
    probe_lines,
    samples_of,
    without_timing,
)
from tests.suites.contract.conftest import Models, Served

CALLS = 100
WARM_UP_CALLS = 10
MAX_GROWTH = 0.05


@contextmanager
def _caller_deserialisations() -> Iterator[Callable[[], int]]:
    """Counts them while the block runs; audit hooks cannot be removed, so it then goes idle."""
    count, active = [0], [True]

    def hook(event: str, args: tuple[object, ...]) -> None:
        if active[0] and event == "pickle.find_class" and f"{args[0]}:{args[1]}" == COUNTED_CLASS:
            count[0] += 1

    sys.addaudithook(hook)
    try:
        yield lambda: count[0]
    finally:
        active[0] = False


@pytest.mark.skipif(sys.platform != "linux", reason="reads worker memory from Linux /proc")
def test_one_hundred_analyses_load_once_and_hold_memory(served: Served, models: Models) -> None:
    worker = psutil.Process(served.worker_pid)
    started_at = worker.create_time()
    samples = samples_of(0.3)
    assert not (models.model_dir / "served.pkl").exists()

    def footprint() -> int:
        caller_rss = int(psutil.Process().memory_info().rss)
        return peak_and_current_rss_bytes(served.worker_pid)[1] + caller_rss

    def worker_deserialisations() -> int:
        return len(probe_lines(served.watch.probe.read_text(), "FIND_CLASS", served.worker_pid))

    with _caller_deserialisations() as caller_count:
        records = [
            served.analyzer.analyze(samples, sample_rate_hz=16_000) for _ in range(WARM_UP_CALLS)
        ]
        warm = footprint()
        loaded = worker_deserialisations()
        records += [
            served.analyzer.analyze(samples, sample_rate_hz=16_000)
            for _ in range(CALLS - WARM_UP_CALLS)
        ]
        grown = footprint()
        in_caller = caller_count()

    print(f"U6 footprint after {WARM_UP_CALLS} calls {warm} B, after {CALLS} calls {grown} B")
    assert {r["status"] for r in records} == {"ok"}
    assert all(without_timing(r) == without_timing(records[0]) for r in records)
    assert (loaded, worker_deserialisations(), in_caller) == (1, 1, 0)
    assert worker.is_running() and worker.create_time() == started_at
    assert (grown - warm) / warm < MAX_GROWTH
