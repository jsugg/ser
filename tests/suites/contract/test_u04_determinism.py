"""U4: the same file twice gives identical output, timing fields excluded."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.suites.contract._support import without_timing
from tests.suites.contract.conftest import Served
from tests.suites.unit.analysis._stand_ins import noise, write_wav

THREAD_DEFECT = (
    "defect on main: scores depend on the native thread count (about 1e-8 between "
    "max_threads=1 and 2), and an inline analyser uses the caller's thread pools"
)


def test_the_same_file_twice_gives_the_same_record(served: Served, tmp_path: Path) -> None:
    samples = noise(2.0, seed=4)
    wav = write_wav(tmp_path / "noise.wav", samples)

    first, second = served.analyzer.analyze(wav), served.analyzer.analyze(wav)
    third = served.analyzer.analyze(samples, sample_rate_hz=16_000)

    assert first["status"] == "ok"
    assert without_timing(first) == without_timing(second) == without_timing(third)


def test_another_worker_with_the_same_configuration_gives_the_same_record(
    served: Served, tmp_path: Path
) -> None:
    wav = write_wav(tmp_path / "noise.wav", noise(2.0, seed=5))

    first = served.analyzer.analyze(wav)
    second = served.background_analyzer("u04-two-threads").analyze(wav)

    assert first["status"] == "ok"
    assert without_timing(first) == without_timing(second)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=THREAD_DEFECT)
def test_the_thread_cap_does_not_change_the_record(served: Served, tmp_path: Path) -> None:
    wav = write_wav(tmp_path / "noise.wav", noise(2.0, seed=5))

    two_threads = served.analyzer.analyze(wav)
    one_thread = served.background_analyzer("u04-one-thread").analyze(wav)

    assert two_threads["status"] == "ok"
    assert without_timing(two_threads) == without_timing(one_thread)
