"""U8: peak memory of the default model is at most 1.0 GB (decimal).

The limit is the plan's (section 2.3), not the implementation's target. Here the
worker of a stand-in with every feature group, the default feature set, is
measured after scoring a six-second clip, as a data-only model and as a legacy
pickle. The release default model on the reference machine is a release check
(``release_pending``) until the measurements of brief C7-1 produce it.
"""

from __future__ import annotations

import sys

import pytest
from tests.suites.contract._support import peak_and_current_rss_bytes, samples_of
from tests.suites.contract.conftest import Served

PEAK_MEMORY_LIMIT_BYTES = 1_000_000_000


@pytest.mark.skipif(sys.platform != "linux", reason="reads worker memory from Linux /proc")
def test_a_worker_of_every_feature_group_peaks_within_the_limit(served: Served) -> None:
    analyzer, pid = served.background("default-features")
    assert analyzer.analyze(samples_of(6.0), sample_rate_hz=16_000)["status"] == "ok"
    _, legacy_pid = served.background("blocking-read")
    peaks = {
        "data-only": peak_and_current_rss_bytes(pid)[0],
        "legacy": peak_and_current_rss_bytes(legacy_pid)[0],
    }
    print(f"U8 worker peaks {peaks} (limit {PEAK_MEMORY_LIMIT_BYTES} B)")
    assert {name: peak for name, peak in peaks.items() if peak > PEAK_MEMORY_LIMIT_BYTES} == {}


@pytest.mark.release_pending
def test_the_release_default_model_peaks_within_one_gigabyte() -> None:
    pytest.skip(
        "needs the peak memory of the release default model, measured by the "
        "performance harness of brief C7-1"
    )
