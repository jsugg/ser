"""U7: p95 processing time is at most 0.5 x audio length on 2 threads, and the first
call after start returns within 20 s.

The limits are the plan's (section 2.3), not the implementation's targets. Both
absolute limits are release checks (``release_pending``), because on a shared machine
they measure the machine: the 20 s first call runs only in ``make test-release-gate``,
which is run on reserved cores of the machine class the project designates for
release, and the p95 over 2-30 s clips there is the harness's own
``perf.run --release-check u7`` on the model the release record names. The ordinary suite checks
that the first call returns ``ok``, and that every sampled clip length of that
range, analysed by the two-thread worker of this machine, stays within the same
ratio: every whole second from 2 s to 30 s and a set of lengths between them.
"""

from __future__ import annotations

import time

import pytest
from tests.suites.contract._audio import noise
from tests.suites.contract._release_checks import check_release_verdict
from tests.suites.contract._release_gate import in_release_gate
from tests.suites.contract._support import (
    assert_scored_record,
    proven_language,
    scored_statuses,
)
from tests.suites.contract.conftest import ContractModel, Served

from ser.api import AnalysisConfig

FIRST_CALL_LIMIT_S = 20.0
REAL_TIME_FACTOR_LIMIT = 0.5
CLIP_LENGTHS_S = (
    *(float(seconds) for seconds in range(2, 31)),
    2.25,
    4.6,
    7.5,
    11.1,
    14.96,
    15.04,
    19.7,
    23.33,
    29.9,
)


def test_the_first_call_after_start_returns_a_record(contract_served: Served) -> None:
    served = contract_served
    manifest = served.analyzer.model_manifest
    print(f"U7 load and first call {served.cold_start_s:.2f} s")
    assert_scored_record(served.first_record, manifest, language=proven_language(manifest))
    assert served.first_record["model_id"] == manifest.identity.model_id


@pytest.mark.release_pending
def test_the_first_call_after_start_returns_within_twenty_seconds_on_reserved_cores(
    request: pytest.FixtureRequest,
) -> None:
    if not in_release_gate(request.config):
        pytest.skip("an absolute start-up limit; runs only in make test-release-gate")
    model: ContractModel = request.getfixturevalue("release_model")
    samples = noise(2.0)
    started = time.monotonic()
    with model.load(AnalysisConfig(max_threads=2)) as analyzer:
        manifest = analyzer.model_manifest
        language = proven_language(manifest)
        record = analyzer.analyze(samples, sample_rate_hz=16_000, language=language)
        elapsed = time.monotonic() - started
    print(f"U7 load and first call {elapsed:.2f} s (limit {FIRST_CALL_LIMIT_S} s)")
    assert_scored_record(record, manifest, language=language)
    assert record["model_sha256"] == model.artifact.sha256
    assert elapsed <= FIRST_CALL_LIMIT_S


def test_clips_of_two_to_thirty_seconds_take_at_most_half_their_length(
    contract_served: Served,
) -> None:
    served = contract_served
    served.settle()
    manifest = served.analyzer.model_manifest
    language = proven_language(manifest)
    allowed = scored_statuses(manifest)
    factors: dict[float, float] = {}
    for seconds in CLIP_LENGTHS_S:
        samples = noise(seconds, seed=int(seconds))
        started = time.monotonic()
        record = served.analyzer.analyze(samples, sample_rate_hz=16_000, language=language)
        factors[seconds] = (time.monotonic() - started) / seconds
        assert record["status"] in allowed, (seconds, record["status"])
    print("U7 processing time / audio length", {s: round(f, 3) for s, f in factors.items()})
    assert {s: f for s, f in factors.items() if f > REAL_TIME_FACTOR_LIMIT} == {}


@pytest.mark.release_pending
def test_p95_processing_time_on_the_reference_machine_is_at_most_half_the_audio_length(
    request: pytest.FixtureRequest,
) -> None:
    verdict = check_release_verdict(request.config, "u7")
    print(
        "U7 release p95 / audio length",
        {
            clip["duration_s"]: round(clip["p95_s"] / clip["duration_s"], 4)
            for clip in verdict["clips"]
        },
        f"slowest first result {verdict['first_result_s']:.2f} s",
    )
