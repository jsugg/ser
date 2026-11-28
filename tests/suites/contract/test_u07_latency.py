"""U7: the first call after start returns within 20 s.

The 95th-percentile real-time factor for 2-30 s clips on 2 threads is measured by
the performance harness on a reference machine (brief C7-1), not here.
"""

from __future__ import annotations

from tests.suites.contract.conftest import Served

from ser.api import AnalysisConfig


def test_the_first_call_after_start_returns_within_twenty_seconds(served: Served) -> None:
    limit_s = AnalysisConfig().targets.cold_start_s
    print(f"U7 load and first call {served.cold_start_s:.2f} s (limit {limit_s} s)")
    assert served.first_record["status"] == "ok"
    assert served.cold_start_s <= limit_s
