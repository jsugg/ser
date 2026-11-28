"""U9: too short, silent, corrupt and missing inputs each give their documented status
or exception; nothing hangs past the timeout."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.suites.contract._support import samples_of, truncated_header_wav
from tests.suites.contract.conftest import DEADLINE_CONFIG, Served
from tests.suites.unit.analysis._stand_ins import write_wav

from ser.api import (
    AnalysisError,
    AnalysisModelUnavailableError,
    AnalysisUsageError,
    UtteranceAnalyzer,
    UtteranceRecord,
)

# Real-clock allowance for thread scheduling on a shared machine; the rule allows no overrun.
SCHEDULING_SLACK_S = 0.25

type Analyze = Callable[[UtteranceAnalyzer, Path], UtteranceRecord]
type Audio = tuple[float | None, int | None]


def _array(samples: np.ndarray) -> Analyze:
    return lambda analyzer, _: analyzer.analyze(samples.astype(np.float32), sample_rate_hz=16_000)


def _file(make: Callable[[Path], Path]) -> Analyze:
    return lambda analyzer, tmp_path: analyzer.analyze(make(tmp_path))


def _empty(tmp_path: Path) -> Path:
    path = tmp_path / "empty.wav"
    path.touch()
    return path


def _not_audio(tmp_path: Path) -> Path:
    path = tmp_path / "text.wav"
    path.write_bytes(b"this is not audio\n" * 64)
    return path


def _truncated_payload(tmp_path: Path) -> Path:
    path = write_wav(tmp_path / "cut-payload.wav", samples_of(2.0), subtype="PCM_16")
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    return path


def _no_permission(tmp_path: Path) -> Path:
    path = write_wav(tmp_path / "locked.wav", samples_of(1.0))
    path.chmod(0)
    return path


UNKNOWN: Audio = (None, None)
CASES: dict[str, tuple[Analyze, str, Audio]] = {
    "short array": (_array(samples_of(0.1)), "too_short", (0.1, 16_000)),
    "short wav at 44.1 kHz": (
        _file(
            lambda p: write_wav(
                p / "short.wav", samples_of(0.1, sample_rate_hz=44_100), sample_rate_hz=44_100
            )
        ),
        "too_short",
        (0.1, 44_100),
    ),
    "empty array": (_array(np.zeros(0)), "too_short", (0.0, 16_000)),
    "silent array": (_array(np.zeros(16_000)), "silent", (1.0, 16_000)),
    "silent wav": (
        _file(lambda p: write_wav(p / "silent.wav", np.zeros(16_000, np.float32))),
        "silent",
        (1.0, 16_000),
    ),
    "long array": (_array(np.zeros(121 * 16_000)), "too_long", (121.0, 16_000)),
    "long wav at 8 kHz": (
        _file(
            lambda p: write_wav(
                p / "long.wav",
                samples_of(121.0, sample_rate_hz=8_000),
                sample_rate_hz=8_000,
                subtype="PCM_16",
            )
        ),
        "too_long",
        (121.0, 8_000),
    ),
    "empty file": (_file(_empty), "unreadable", UNKNOWN),
    "truncated header": (
        _file(lambda p: truncated_header_wav(p / "cut.wav")),
        "unreadable",
        UNKNOWN,
    ),
    "truncated payload": (_file(_truncated_payload), "unreadable", UNKNOWN),
    "not audio": (_file(_not_audio), "unreadable", UNKNOWN),
    "directory": (_file(lambda p: p), "unreadable", UNKNOWN),
    "missing file": (_file(lambda p: p / "absent.wav"), "unreadable", UNKNOWN),
    "no read permission": (_file(_no_permission), "unreadable", UNKNOWN),
    "non-finite samples": (_array(np.full(16_000, np.nan)), "unreadable", (1.0, 16_000)),
}


@pytest.mark.parametrize("case", list(CASES))
def test_bad_input_gives_its_documented_status(served: Served, tmp_path: Path, case: str) -> None:
    analyze, expected, (duration_s, rate_hz) = CASES[case]
    if case == "no read permission" and os.geteuid() == 0:
        pytest.skip("root reads files without read permission")
    record = analyze(served.analyzer, tmp_path)
    assert record["status"] == expected
    assert (record["audio"]["duration_s"], record["audio"]["input_sample_rate_hz"]) == (
        duration_s,
        rate_hz,
    )
    assert (record["labels"], record["top_label"], record["confidence"], record["frames"]) == (
        None,
    ) * 4


def test_misuse_and_a_missing_model_raise_the_documented_family(
    served: Served, tmp_path: Path
) -> None:
    float64_samples: Any = samples_of(1.0).astype(np.float64)
    with pytest.raises(AnalysisUsageError):
        served.analyzer.analyze(float64_samples, sample_rate_hz=16_000)
    with pytest.raises(AnalysisModelUnavailableError) as missing:
        UtteranceAnalyzer.load(
            profile="fast", model_path=tmp_path / "absent.pkl", allow_legacy_baseline=True
        )
    assert isinstance(missing.value, AnalysisError)


def test_nothing_hangs_past_the_deadline(served: Served, tmp_path: Path) -> None:
    """A path whose read blocks forever, then audio that takes far longer than the deadline."""
    analyzer = served.background_analyzer("u09")
    blocking = tmp_path / "pipe.wav"
    os.mkfifo(blocking)
    deadline_s = DEADLINE_CONFIG.timeout_floor_s
    calls: dict[str, Callable[[], UtteranceRecord]] = {
        "blocking read": lambda: analyzer.analyze(blocking),
        "slow scoring": lambda: analyzer.analyze(samples_of(30.0), sample_rate_hz=16_000),
    }

    for name, call in calls.items():
        started = time.monotonic()
        record = call()
        elapsed = time.monotonic() - started
        print(f"U9 {name}: {record['status']} after {elapsed:.3f} s (deadline {deadline_s} s)")
        assert record["status"] == "timeout", name
        assert elapsed <= deadline_s + SCHEDULING_SLACK_S, name
