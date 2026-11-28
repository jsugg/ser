"""U8: peak memory of the default model is at most 1.0 GB (decimal).

The limit is the plan's (section 2.3), not the implementation's target. Here the
worker of a stand-in with every feature group, the default feature set, is
measured after scoring a six-second clip, as a data-only model and as a legacy
pickle, and what the caller's memory grew by during that call is added to it. The release default model on the reference machine is a release check
(``release_pending``) until the measurements of brief C7-1 produce it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from tests.suites.contract._support import peak_and_current_rss_bytes, samples_of
from tests.suites.contract.conftest import Served

from ser.api import UtteranceAnalyzer

PEAK_MEMORY_LIMIT_BYTES = 1_000_000_000


def _caller_growth_while_scoring(analyzer: UtteranceAnalyzer) -> int:
    """How far this process's peak resident memory rose above its resident memory at
    the start of one six-second analysis (writing 5 to ``clear_refs`` resets the peak)."""
    Path("/proc/self/clear_refs").write_text("5")
    _, before = peak_and_current_rss_bytes(os.getpid())
    assert analyzer.analyze(samples_of(6.0), sample_rate_hz=16_000)["status"] == "ok"
    return peak_and_current_rss_bytes(os.getpid())[0] - before


@pytest.mark.skipif(sys.platform != "linux", reason="reads worker memory from Linux /proc")
def test_a_worker_of_every_feature_group_peaks_within_the_limit(served: Served) -> None:
    peaks: dict[str, tuple[int, int]] = {}
    for name, background in (("data-only", "default-features"), ("legacy", "legacy-default")):
        analyzer, pid = served.background(background)
        caller = _caller_growth_while_scoring(analyzer)
        peaks[name] = (peak_and_current_rss_bytes(pid)[0], caller)
    print(f"U8 (worker peak, caller growth) {peaks} (limit {PEAK_MEMORY_LIMIT_BYTES} B)")
    assert {
        name: sum(peak) for name, peak in peaks.items() if sum(peak) > PEAK_MEMORY_LIMIT_BYTES
    } == {}


@pytest.mark.release_pending
def test_the_release_default_model_peaks_within_one_gigabyte() -> None:
    pytest.skip(
        "needs the peak memory of the release default model, measured by the "
        "performance harness of brief C7-1"
    )
