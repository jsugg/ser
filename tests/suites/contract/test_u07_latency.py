"""U7: the first call after start returns within 20 s.

The limit is the plan's (section 2.3), not the implementation's target. The
95th-percentile real-time factor for 2-30 s clips on 2 threads is the performance
harness's on a reference machine (brief C7-1), not this suite's.
"""

from __future__ import annotations

from tests.suites.contract.conftest import Served

FIRST_CALL_LIMIT_S = 20.0


def test_the_first_call_after_start_returns_within_twenty_seconds(served: Served) -> None:
    print(f"U7 load and first call {served.cold_start_s:.2f} s (limit {FIRST_CALL_LIMIT_S} s)")
    assert served.first_record["status"] == "ok"
    assert served.cold_start_s <= FIRST_CALL_LIMIT_S
