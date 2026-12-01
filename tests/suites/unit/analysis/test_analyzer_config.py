"""Configuration: enforced limits at their boundaries, unenforced targets, process policy."""

from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import threadpoolctl
from numpy.typing import NDArray
from tests.suites.unit.analysis._contract import (
    INLINE,
    assert_valid_record,
    load_artifact,
)
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, noise, tone, write_wav
from tests.suites.unit.analysis._synthetic_artifacts import write_artifact

from ser._internal.analysis.pipeline import analysis_deadline_s
from ser.api import (
    AnalysisConfig,
    AnalysisTargets,
    AnalysisUsageError,
    UtteranceAnalyzer,
    UtteranceStatus,
)
from ser.runtime.contracts import MAX_WORKER_START_TIMEOUT_S


def _with(**changes: Any) -> AnalysisConfig:
    return dataclasses.replace(AnalysisConfig(), **changes)


def _targets(**changes: Any) -> AnalysisConfig:
    return _with(targets=dataclasses.replace(AnalysisTargets(), **changes))


_INVALID: dict[str, AnalysisConfig] = {
    "min-negative": _with(min_duration_s=-0.1),
    "min-zero": _with(min_duration_s=0.0),
    "min-nan": _with(min_duration_s=float("nan")),
    "max-below-min": _with(min_duration_s=2.0, max_duration_s=1.0),
    "max-inf": _with(max_duration_s=float("inf")),
    "floor-zero": _with(timeout_floor_s=0.0),
    "floor-nan": _with(timeout_floor_s=float("nan")),
    "rate-zero": _with(timeout_per_audio_second=0.0),
    "rate-inf": _with(timeout_per_audio_second=float("inf")),
    "silence-nan": _with(silence_rms_dbfs=float("nan")),
    "silence-above-full-scale": _with(silence_rms_dbfs=0.1),
    "silence-minus-inf": _with(silence_rms_dbfs=float("-inf")),
    "isolation": _with(isolation="thread"),
    "threads-zero": _with(max_threads=0),
    "threads-bool": _with(max_threads=True),
    "threads-float": _with(max_threads=1.5),
    "nice-negative": _with(worker_nice=-1),
    "nice-above-19": _with(worker_nice=20),
    "start-timeout-zero": _with(worker_start_timeout_s=0.0),
    "start-timeout-above-bound": _with(
        worker_start_timeout_s=math.nextafter(MAX_WORKER_START_TIMEOUT_S, math.inf)
    ),
    "start-timeout-huge": _with(worker_start_timeout_s=1e308),
    "p95-zero": _targets(p95_real_time_factor=0.0),
    "cold-start-negative": _targets(cold_start_s=-1.0),
    "memory-zero": _targets(steady_memory_bytes=0),
    "memory-float": _targets(steady_memory_bytes=1e9),
}


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("bad_config", list(_INVALID.values()), ids=list(_INVALID))
def test_invalid_configuration_is_a_usage_error(tmp_path: Path, bad_config: AnalysisConfig) -> None:
    path = write_artifact(tmp_path / "model.ser")

    with pytest.raises(AnalysisUsageError):
        load_artifact(path, bad_config)


@pytest.mark.usefixtures("scripted")
def test_the_largest_start_limit_loads(tmp_path: Path) -> None:
    config = _with(worker_start_timeout_s=MAX_WORKER_START_TIMEOUT_S)
    with load_artifact(write_artifact(tmp_path / "model.ser"), config) as analyzer:
        assert analyzer.analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)["status"] == "ok"


@pytest.mark.parametrize("field", ["timeout_floor_s", "timeout_per_audio_second"])
@pytest.mark.parametrize(
    "value",
    [math.nextafter(86_400.0, math.inf), 1e308, math.inf, math.nan, 0.0],
    ids=["just-above", "huge", "infinity", "nan", "zero"],
)
def test_call_time_limits_are_refused_at_load(tmp_path: Path, field: str, value: float) -> None:
    with pytest.raises(AnalysisUsageError, match=rf"^{field} must be above 0 and at most 86400\.$"):
        UtteranceAnalyzer.load(
            profile="fast", model_path=tmp_path / "absent.ser", config=_with(**{field: value})
        )


@pytest.mark.usefixtures("scripted")
def test_maximum_call_time_limits_load_and_produce_a_finite_deadline(tmp_path: Path) -> None:
    config = _with(timeout_floor_s=86_400.0, timeout_per_audio_second=86_400.0)
    # Frame counts are signed 64-bit and the sample rate is at least 1 Hz.
    longest_duration_s = float(2**63 - 1)
    assert analysis_deadline_s(config, None) == 86_400.0
    longest_deadline_s = analysis_deadline_s(config, longest_duration_s)
    assert math.isfinite(longest_deadline_s)
    assert longest_deadline_s == 86_400.0 * longest_duration_s
    with load_artifact(write_artifact(tmp_path / "model.ser"), config) as analyzer:
        assert analyzer.analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)["status"] == "ok"


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("file_input", [False, True], ids=["array", "file"])
def test_maximum_timeout_rate_handles_deadlines_beyond_native_wait_limits(
    tmp_path: Path, file_input: bool
) -> None:
    config = _with(timeout_floor_s=86_400.0, timeout_per_audio_second=86_400.0)
    samples = np.zeros(120_000, dtype=np.float32)
    with load_artifact(write_artifact(tmp_path / "model.ser"), config) as analyzer:
        if file_input:
            record = analyzer.analyze(write_wav(tmp_path / "long.wav", samples, sample_rate_hz=1))
        else:
            record = analyzer.analyze(samples, sample_rate_hz=1)
    assert record["status"] == "too_long"
    assert record["audio"]["duration_s"] == 120_000.0


def _samples(count: int) -> NDArray[np.float32]:
    return tone(0.0, num_samples=count)


_DEFAULT_MIN = round(0.3 * CANONICAL_RATE_HZ)
_DEFAULT_MAX = 120 * CANONICAL_RATE_HZ
_BOUNDARIES = [
    pytest.param(None, _samples(_DEFAULT_MIN - 1), "too_short", id="default-min-minus-one"),
    pytest.param(None, _samples(_DEFAULT_MIN), "ok", id="default-min"),
    pytest.param(None, _samples(_DEFAULT_MAX), "ok", id="default-max"),
    pytest.param(None, _samples(_DEFAULT_MAX + 1), "too_long", id="default-max-plus-one"),
    pytest.param(None, noise(1.0, rms_dbfs=-59.9), "ok", id="default-silence-above"),
    pytest.param(None, noise(1.0, rms_dbfs=-60.1), "silent", id="default-silence-below"),
    pytest.param(_with(min_duration_s=1.0), _samples(15_999), "too_short", id="min-1s-below"),
    pytest.param(_with(min_duration_s=1.0), _samples(16_000), "ok", id="min-1s"),
    pytest.param(_with(max_duration_s=2.0), _samples(32_000), "ok", id="max-2s"),
    pytest.param(_with(max_duration_s=2.0), _samples(32_001), "too_long", id="max-2s-above"),
    pytest.param(
        _with(silence_rms_dbfs=-30.0), noise(1.0, rms_dbfs=-29.9), "ok", id="silence-30-above"
    ),
    pytest.param(
        _with(silence_rms_dbfs=-30.0), noise(1.0, rms_dbfs=-30.1), "silent", id="silence-30-below"
    ),
]


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize(("config", "samples", "expected"), _BOUNDARIES)
def test_limits_apply_exactly_at_their_boundaries(
    tmp_path: Path,
    config: AnalysisConfig | None,
    samples: NDArray[np.float32],
    expected: UtteranceStatus,
) -> None:
    with load_artifact(
        write_artifact(tmp_path / "model.ser"),
        dataclasses.replace(config or AnalysisConfig(), isolation="inline"),
    ) as analyzer:
        record = analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ)

    assert record["status"] == expected
    assert_valid_record(record, analyzer.model_manifest)


@pytest.mark.usefixtures("scripted")
def test_exact_silence_threshold_is_not_silent(tmp_path: Path) -> None:
    samples = np.ones(CANONICAL_RATE_HZ, dtype=np.float32)
    with load_artifact(
        write_artifact(tmp_path / "model.ser"), _with(isolation="inline", silence_rms_dbfs=0.0)
    ) as analyzer:
        assert analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ)["status"] == "ok"


@pytest.mark.usefixtures("virtual_analysis_time")
def test_performance_targets_are_not_enforced(tmp_path: Path) -> None:
    path = write_artifact(tmp_path / "model.ser", script={"extract_elapsed_s": 1.0})
    config = dataclasses.replace(
        _targets(p95_real_time_factor=0.1, cold_start_s=0.01), isolation="inline"
    )
    analyzer = load_artifact(path, config)

    record = analyzer.analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)

    assert record["status"] == "ok"
    assert record["timing_ms"]["features"] == 1_000


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize(("nice", "threads"), [(5, 2), (19, 1)], ids=["default", "custom"])
def test_worker_runs_at_low_priority_with_capped_threads_and_no_gpu(
    tmp_path: Path, nice: int, threads: int
) -> None:
    expected_nice = max(nice, os.nice(0))
    probe = {"nice": expected_nice, "max_threads": threads, "gpu_hidden": True}
    path = write_artifact(tmp_path / "model.ser", script={"probe": probe})
    config = None if (nice, threads) == (5, 2) else _with(worker_nice=nice, max_threads=threads)

    record = load_artifact(path, config).analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)

    assert record["status"] == "ok"


@pytest.mark.usefixtures("scripted")
def test_inline_mode_leaves_the_caller_process_alone(tmp_path: Path) -> None:
    path = write_artifact(tmp_path / "model.ser", script={"probe": {}})
    before = (os.nice(0), threadpoolctl.threadpool_info(), os.environ.get("CUDA_VISIBLE_DEVICES"))

    record = load_artifact(path, INLINE).analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)

    after = (os.nice(0), threadpoolctl.threadpool_info(), os.environ.get("CUDA_VISIBLE_DEVICES"))
    assert record["status"] == "ok"
    assert after == before
