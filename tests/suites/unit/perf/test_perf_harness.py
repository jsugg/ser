"""Statistics, noisy/unstable marking, budget mode and reports. No real timing."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perf import report, system
from perf.clips import SAMPLE_RATE_HZ, make_clip
from perf.measure import measure_cell
from perf.stats import agreement, assess_noise, check_budget, percentile, summarise


class FakeClock:
    def __init__(self, steps: list[float]) -> None:
        self._steps = iter(steps)
        self.now = 0.0

    def __call__(self) -> float:
        self.now += next(self._steps)
        return self.now


class FakeSampler:
    def reset(self) -> None:
        pass

    def peak_kib(self) -> int:
        return 2048


class FakeAnalyzer:
    def __init__(self, status: str = "ok") -> None:
        self.calls = 0
        self.status = status

    def analyze(self, audio: Any, *, sample_rate_hz: int) -> dict[str, str]:
        assert audio.dtype == np.float32 and sample_rate_hz == SAMPLE_RATE_HZ
        self.calls += 1
        return {"status": self.status}


def test_percentile_interpolates_and_rejects_bad_input() -> None:
    assert percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_summary_reports_real_time_factor() -> None:
    summary = summarise([1.0, 2.0, 3.0], audio_s=4.0)
    assert summary["p50_s"] == 2.0
    assert summary["rtf_p50"] == 0.5
    assert summary["n"] == 3


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1.00, 1.05, 1.09], True),
        ([1.00, 1.20, 1.00], False),
        ([1.0, 1.1], True),
        ([1.0, 1.2], False),
        ([1.0], None),
    ],
)
def test_agreement_uses_ten_percent_of_the_median(
    values: list[float], expected: bool | None
) -> None:
    assert agreement(values) is expected


def test_noise_is_marked_with_reasons() -> None:
    assert not assess_noise(load_before=0.2, other_busy_cores=0.1).noisy
    busy = assess_noise(load_before=5.0, other_busy_cores=0.1)
    assert busy.noisy and "load average" in busy.reasons[0]
    other = assess_noise(load_before=0.0, other_busy_cores=2.0)
    assert other.noisy and "other processes" in other.reasons[0]
    assert assess_noise(load_before=0.0, other_busy_cores=None).noisy


def test_budget_passes_under_the_limit() -> None:
    result = check_budget(lambda: True, 5.0, FakeClock([0.0, 3.0]))
    assert result.passed and result.elapsed_s == 3.0


@pytest.mark.parametrize(("ok", "steps"), [(True, [0.0, 6.0]), (False, [0.0, 1.0])])
def test_budget_fails_when_slow_or_not_ok(ok: bool, steps: list[float]) -> None:
    assert not check_budget(lambda: ok, 5.0, FakeClock(steps)).passed


def test_measure_cell_times_with_the_injected_clock() -> None:
    analyzer = FakeAnalyzer()
    clock = FakeClock([0.0, 1.0, 0.0, 3.0])
    cell = measure_cell(
        analyzer,
        duration_s=2.0,
        repeats=2,
        warmup=1,
        clock=clock,
        sampler=FakeSampler(),
    )
    assert analyzer.calls == 3
    assert cell["times_s"] == [1.0, 3.0]
    assert cell["p50_s"] == 2.0 and cell["rtf_p50"] == 1.0
    assert cell["peak_rss_mib"] == 2.0
    assert cell["statuses"] == {"ok": 2}


def _run(p50s: list[float]) -> list[dict[str, Any]]:
    return [
        {
            "cold_start_s": 1.0,
            "load_s": 0.5,
            "idle_rss_mib": 100.0,
            "peak_rss_mib": 150.0,
            "cells": [
                {
                    "duration_s": 2.0,
                    "p50_s": p,
                    "p95_s": p * 1.2,
                    "rtf_p50": p / 2,
                    "rtf_p95": p * 0.6,
                    "peak_rss_mib": 120.0,
                }
            ],
        }
        for p in p50s
    ]


def test_aggregation_marks_unstable_runs() -> None:
    steady = report.aggregate_runs(_run([1.0, 1.04, 1.08]))
    assert steady["stable"] is True and steady["durations"][0]["p50_s"] == 1.04
    wobbly = report.aggregate_runs(_run([1.0, 1.3, 1.0]))
    assert wobbly["stable"] is False
    single = report.aggregate_runs(_run([1.0]))
    assert single["stable"] is None
    assert report.verdict([wobbly], [])["unstable"] is True
    assert report.verdict([single], [])["stability_checked"] is False
    assert report.verdict([steady], ["busy"]) == {
        "noisy": True,
        "noisy_reasons": ["busy"],
        "unstable": False,
        "stability_checked": True,
    }


def _document(noisy: bool) -> dict[str, Any]:
    entry = {"threads": 2, **report.aggregate_runs(_run([1.0, 1.0, 1.0]))}
    return {
        "date": "2026-01-01",
        "host": "box",
        "machine": {"cpu_model": "cpu", "cores": 8, "mem_total_gib": 16.0, "kernel": "k"},
        "ser": {"commit": "abc", "dirty": False},
        "model": {"profile": "fast", "model_id": "m", "sha256": "ff", "stand_in": True},
        "load": {"before": 0.1, "after": 0.2},
        "status": {**report.verdict([entry], ["x"] if noisy else []), "non_ok_records": 0},
        "results": [entry],
    }


def test_markdown_shows_the_noisy_mark_and_the_table() -> None:
    noisy = report.render_markdown(_document(True))
    assert "**NOISY**" in noisy
    assert "| 2 | 2 | 1.000 | 1.200 | 0.500 | 0.600 | 1.00 | 100 | 120 | yes |" in noisy
    assert "NOISY" not in report.render_markdown(_document(False))


def test_private_paths_and_user_names_are_refused(tmp_path: Path) -> None:
    clean = {"a": ["/opt/x/model.pkl", "cloud-host"]}
    report.assert_no_private_data(clean, ["/home/someone", "someone"])
    with pytest.raises(ValueError):
        report.assert_no_private_data({"a": "/home/someone/m.pkl"}, ["/home/someone"])
    with pytest.raises(ValueError):
        report.assert_no_private_data({"a": ["x", "owner someone here"]}, ["someone"])
    assert json.loads(report.to_json(clean)) == clean


def test_tree_memory_sums_descendants(tmp_path: Path) -> None:
    def process(pid: int, ppid: int, rss_kib: int) -> None:
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(f"{pid} (a b) S {ppid} 0 0\n")
        (directory / "status").write_text(f"Name:\tx\nVmRSS:\t   {rss_kib} kB\n")

    process(10, 1, 100)
    process(11, 10, 200)
    process(12, 11, 400)
    process(20, 1, 800)
    assert system.tree_rss_kib(10, tmp_path) == 700
    assert system.process_tree(10, tmp_path) == [10, 11, 12]


def test_generated_clip_is_deterministic_mono_float32_at_the_requested_length() -> None:
    clip: Callable[[], Any] = lambda: make_clip(1.0, seed=3)  # noqa: E731
    first = clip()
    assert first.dtype == np.float32 and first.shape == (SAMPLE_RATE_HZ,)
    assert np.array_equal(first, clip())
    assert float(np.abs(first).max()) <= 1.0
    assert not np.array_equal(first, make_clip(1.0, seed=4))
