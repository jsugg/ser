"""U8: peak memory of the analysis worker stays at or below 1.0 GB (decimal).

The limit is the plan's (section 2.3), not the implementation's target. Proven for
the ``fast`` backend on this machine; the default model of the plan and the
reference machine are the performance harness's (brief C7-1).
"""

from __future__ import annotations

import sys

import pytest
from tests.suites.contract._support import peak_and_current_rss_bytes, samples_of
from tests.suites.contract.conftest import Served

PEAK_MEMORY_LIMIT_BYTES = 1_000_000_000


@pytest.mark.skipif(sys.platform != "linux", reason="reads worker memory from Linux /proc")
def test_the_worker_peak_memory_stays_within_the_target(served: Served) -> None:
    assert served.analyzer.analyze(samples_of(6.0), sample_rate_hz=16_000)["status"] == "ok"
    peak, _ = peak_and_current_rss_bytes(served.worker_pid)
    print(f"U8 worker peak {peak} B (limit {PEAK_MEMORY_LIMIT_BYTES} B)")
    assert peak <= PEAK_MEMORY_LIMIT_BYTES
