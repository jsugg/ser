"""U7: p95 processing time is at most 0.5 x audio length on 2 threads, and the first
call after start returns within 20 s.

The limits are the plan's (section 2.3), not the implementation's targets. The p95
over 2-30 s clips on the reference machine is a release check (``release_pending``)
until the performance harness of brief C7-1 produces it. Here every sampled clip
length of that range, analysed by the two-thread worker of this machine, must stay
within the same ratio; every even length from 2 s to 30 s is sampled.
"""

from __future__ import annotations

import time

import pytest
from tests.suites.contract._audio import noise
from tests.suites.contract.conftest import Served

FIRST_CALL_LIMIT_S = 20.0
REAL_TIME_FACTOR_LIMIT = 0.5
CLIP_LENGTHS_S = tuple(float(seconds) for seconds in range(2, 31, 2))


def test_the_first_call_after_start_returns_within_twenty_seconds(served: Served) -> None:
    print(f"U7 load and first call {served.cold_start_s:.2f} s (limit {FIRST_CALL_LIMIT_S} s)")
    assert served.first_record["status"] == "ok"
    assert served.cold_start_s <= FIRST_CALL_LIMIT_S


def test_clips_of_two_to_thirty_seconds_take_at_most_half_their_length(served: Served) -> None:
    served.settle()
    factors: dict[float, float] = {}
    for seconds in CLIP_LENGTHS_S:
        samples = noise(seconds, seed=int(seconds))
        started = time.monotonic()
        record = served.analyzer.analyze(samples, sample_rate_hz=16_000)
        factors[seconds] = (time.monotonic() - started) / seconds
        assert record["status"] == "ok", seconds
    print("U7 processing time / audio length", {s: round(f, 3) for s, f in factors.items()})
    assert {s: f for s, f in factors.items() if f > REAL_TIME_FACTOR_LIMIT} == {}


@pytest.mark.release_pending
def test_p95_processing_time_on_the_reference_machine_is_at_most_half_the_audio_length() -> None:
    pytest.skip(
        "needs the p95 real-time factor over 2-30 s clips on 2 threads, measured on the "
        "reference machine by the performance harness of brief C7-1"
    )
