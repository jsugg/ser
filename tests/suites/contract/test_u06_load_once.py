"""U6: 100 analyses with one analyser load the model once; memory grows less than 5%.

The analyser's model file was deleted right after ``load``, so no analysis can read
it again; the worker process is the same one throughout, so the model was not
deserialised again either.
"""

from __future__ import annotations

import sys

import psutil
import pytest
from tests.suites.contract._support import peak_and_current_rss_bytes, samples_of, without_timing
from tests.suites.contract.conftest import Models, Served

CALLS = 100
WARM_UP_CALLS = 10
MAX_GROWTH = 0.05


@pytest.mark.skipif(sys.platform != "linux", reason="reads worker memory from Linux /proc")
def test_one_hundred_analyses_load_once_and_hold_memory(served: Served, models: Models) -> None:
    worker = psutil.Process(served.worker_pid)
    started_at = worker.create_time()
    samples = samples_of(0.3)
    assert not (models.model_dir / "served.pkl").exists()

    def footprint() -> int:
        caller_rss = int(psutil.Process().memory_info().rss)
        return peak_and_current_rss_bytes(served.worker_pid)[1] + caller_rss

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
    assert worker.is_running() and worker.create_time() == started_at
    assert (grown - warm) / warm < MAX_GROWTH
