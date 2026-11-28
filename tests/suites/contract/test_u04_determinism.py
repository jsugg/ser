"""U4: the same file twice gives identical output, timing fields excluded."""

from __future__ import annotations

from pathlib import Path

from tests.suites.contract._support import without_timing
from tests.suites.contract.conftest import Served
from tests.suites.unit.analysis._stand_ins import noise, write_wav

from ser.api import UtteranceAnalyzer


def test_the_same_file_twice_gives_the_same_record(served: Served, tmp_path: Path) -> None:
    samples = noise(2.0, seed=4)
    wav = write_wav(tmp_path / "noise.wav", samples)

    first, second = served.analyzer.analyze(wav), served.analyzer.analyze(wav)
    third = served.analyzer.analyze(samples, sample_rate_hz=16_000)

    assert first["status"] == "ok"
    assert without_timing(first) == without_timing(second) == without_timing(third)


def test_another_analyser_of_the_same_model_gives_the_same_record(
    served: Served, inline_analyzers: tuple[UtteranceAnalyzer, UtteranceAnalyzer], tmp_path: Path
) -> None:
    wav = write_wav(tmp_path / "noise.wav", noise(2.0, seed=5))

    in_worker = served.analyzer.analyze(wav)
    in_process = inline_analyzers[0].analyze(wav)

    assert in_worker["status"] == "ok"
    assert without_timing(in_worker) == without_timing(in_process)
