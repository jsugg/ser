"""Hard deadline: ``analyze`` returns ``timeout`` by its deadline, whatever the backend does.

The worker that holds the model is evicted at the deadline and restarted; calls made
while it restarts wait at most their own deadline. Inline isolation checks the
deadline only between stages and is not a hard bound.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.suites.unit.analysis._contract import (
    assert_valid_record,
    load_artifact,
)
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone
from tests.suites.unit.analysis._synthetic_artifacts import write_artifact

import ser._internal.analysis.analyzer as analyzer_module
import ser._internal.analysis.worker as worker_module
from ser._internal.analysis.pipeline import analysis_deadline_s
from ser.api import AnalysisConfig, UtteranceAnalyzer, UtteranceRecord

# How long a call may take before the test fails, not how long it should take.
_FAILURE_BOUND_S = 30.0


def _started(call: Callable[[], UtteranceRecord]) -> Future[UtteranceRecord]:
    outcome: Future[UtteranceRecord] = Future()

    def run() -> None:
        try:
            outcome.set_result(call())
        except BaseException as error:
            outcome.set_exception(error)

    threading.Thread(target=run, daemon=True).start()
    return outcome


def _bounded(call: Callable[[], UtteranceRecord]) -> UtteranceRecord:
    return _started(call).result(timeout=_FAILURE_BOUND_S)


class _SteppedClock:
    """Real time, or frozen and moved only by the test; never goes back."""

    def __init__(self) -> None:
        self._frozen: float | None = None
        self._floor = 0.0

    def __call__(self) -> float:
        if self._frozen is not None:
            return self._frozen
        return max(time.monotonic(), self._floor)

    def freeze(self) -> None:
        self._frozen = self()

    def step_to(self, at: float) -> None:
        self._frozen = at

    def thaw(self) -> None:
        self._floor = self()
        self._frozen = None


def _analyse(analyzer: UtteranceAnalyzer, samples: NDArray[np.float32]) -> UtteranceRecord:
    return analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ)


def _until_settled(
    analyzer: UtteranceAnalyzer, samples: NDArray[np.float32], config: AnalysisConfig
) -> list[UtteranceRecord]:
    """Calls until a status other than ``timeout``."""
    records: list[UtteranceRecord] = []
    give_up = time.monotonic() + config.worker_start_timeout_s + 10.0
    while time.monotonic() < give_up:
        record = _bounded(lambda: _analyse(analyzer, samples))
        records.append(record)
        if record["status"] != "timeout":
            return records
    raise AssertionError("the worker never came back")


@pytest.mark.parametrize(
    ("duration_s", "expected_s"),
    [(None, 10.0), (0.3, 10.0), (5.0, 10.0), (5.5, 11.0), (120.0, 240.0)],
)
def test_deadline_is_the_floor_or_two_seconds_per_audio_second(
    duration_s: float | None, expected_s: float
) -> None:
    assert analysis_deadline_s(AnalysisConfig(), duration_s) == pytest.approx(expected_s)


_BRANCHES = AnalysisConfig(isolation="inline", timeout_floor_s=2.0, timeout_per_audio_second=1.0)


@pytest.mark.usefixtures("virtual_analysis_time")
@pytest.mark.parametrize(
    ("seconds", "elapsed_s"),
    [(0.5, 1.2), (4.0, 3.0)],
    ids=["floor-covers-short-audio", "per-second-covers-long-audio"],
)
def test_both_deadline_branches_allow_work_within_them(
    tmp_path: Path, seconds: float, elapsed_s: float
) -> None:
    path = write_artifact(tmp_path / "model.ser", script={"score_elapsed_s": elapsed_s})
    analyzer = load_artifact(path, _BRANCHES)

    assert _analyse(analyzer, tone(seconds))["status"] == "ok"


@pytest.mark.usefixtures("scripted")
def test_a_hung_backend_times_out_on_time_and_the_worker_comes_back(
    tmp_path: Path, spies: Counter[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _SteppedClock()
    supervisors: list[worker_module.WorkerSupervisor] = []
    supervisor = worker_module.WorkerSupervisor

    def supervise(*args: Any) -> worker_module.WorkerSupervisor:
        made = supervisor(*args, clock=clock, clock_ns=lambda: round(clock() * 1_000_000_000))
        supervisors.append(made)
        return made

    monkeypatch.setattr(worker_module, "WorkerSupervisor", supervise)
    monkeypatch.setattr(analyzer_module, "time", SimpleNamespace(monotonic=clock))
    # Priority is not under test; at nice 19, busy work beside the suite starves the worker.
    config = AnalysisConfig(timeout_floor_s=1.0, timeout_per_audio_second=0.5, worker_nice=0)
    script = {"hang_if_duration_at_least_s": 0.9, "outlast_job_alarm": True}
    analyzer = load_artifact(write_artifact(tmp_path / "model.ser", script=script), config)
    (runner,) = supervisors
    released, evicting = threading.Event(), threading.Event()
    evictions = 0
    stop = worker_module.AnalysisWorker.stop

    def stop_once_released(self: worker_module.AnalysisWorker, *, graceful: bool) -> None:
        nonlocal evictions
        if not graceful:
            evictions += 1
            evicting.set()
        released.wait(2 * _FAILURE_BOUND_S)
        stop(self, graceful=graceful)

    admitted = threading.Event()
    submit = worker_module.AnalysisWorker.submit

    def submit_admitted(self: worker_module.AnalysisWorker, job: Any) -> None:
        admitted.set()
        submit(self, job)

    entered = threading.Event()
    run = runner.run

    def run_entered(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        return run(*args, **kwargs)

    monkeypatch.setattr(worker_module.AnalysisWorker, "stop", stop_once_released)
    monkeypatch.setattr(worker_module.AnalysisWorker, "submit", submit_admitted)
    monkeypatch.setattr(runner, "run", run_entered)

    def expire_on_the_clock(
        samples: NDArray[np.float32], placed: threading.Event
    ) -> UtteranceRecord:
        """Calls with the clock frozen and, once ``placed`` is set, moves it to the deadline."""
        entry = clock()
        placed.clear()
        outcome = _started(lambda: _analyse(analyzer, samples))
        assert placed.wait(_FAILURE_BOUND_S)
        clock.step_to(entry + 1.0)
        return outcome.result(timeout=_FAILURE_BOUND_S)

    clock.freeze()
    try:
        hung = expire_on_the_clock(tone(1.0), admitted)
        assert evicting.wait(_FAILURE_BOUND_S)
        # The eviction cannot finish yet, so this call can only end at its own deadline.
        waiting = expire_on_the_clock(tone(0.5), entered)
    finally:
        released.set()
        clock.thaw()
    recovered = _until_settled(analyzer, tone(0.5), config)

    assert hung["status"] == "timeout"
    assert waiting["status"] == "timeout"
    assert_valid_record(hung, analyzer.model_manifest)
    assert recovered[-1]["status"] == "ok"
    # A recovery call may also outlive its deadline on a busy machine; each eviction
    # restarts the worker once.
    assert evictions >= 1
    assert spies["start_worker"] == 1 + evictions
    assert spies["read_model_file"] == 1


@pytest.mark.usefixtures("scripted")
def test_a_worker_that_dies_is_a_model_error_and_is_replaced(
    tmp_path: Path, spies: Counter[str]
) -> None:
    config = AnalysisConfig(timeout_floor_s=5.0)
    path = write_artifact(tmp_path / "model.ser", script={"die": True})
    analyzer = load_artifact(path, config)

    died = _analyse(analyzer, tone(1.0))
    again = _until_settled(analyzer, tone(1.0), config)

    assert died["status"] == "model_error"
    assert again[-1]["status"] == "model_error"
    assert_valid_record(died, analyzer.model_manifest)
    assert spies["start_worker"] >= 2
    assert spies["read_model_file"] == 1


@pytest.mark.usefixtures("scripted")
def test_a_failed_restart_is_a_model_error_and_the_next_call_retries(tmp_path: Path) -> None:
    config = AnalysisConfig(timeout_floor_s=1.0, timeout_per_audio_second=0.5)
    marker = tmp_path / "refuse-restart"
    script = {"hang_if_duration_at_least_s": 0.9, "fail_load_if_exists": str(marker)}
    analyzer = load_artifact(write_artifact(tmp_path / "model.ser", script=script), config)
    marker.touch()

    assert _analyse(analyzer, tone(1.0))["status"] == "timeout"
    failed = _until_settled(analyzer, tone(0.5), config)
    marker.unlink()
    recovered = _until_settled(analyzer, tone(0.5), config)

    assert failed[-1]["status"] == "model_error"
    assert recovered[-1]["status"] == "ok"


@pytest.mark.usefixtures("virtual_analysis_time")
def test_inline_isolation_checks_the_deadline_between_stages_only(tmp_path: Path) -> None:
    config = AnalysisConfig(isolation="inline", timeout_floor_s=0.5, timeout_per_audio_second=0.1)
    path = write_artifact(tmp_path / "model.ser", script={"score_elapsed_s": 1.5})
    analyzer = load_artifact(path, config)

    record = _analyse(analyzer, tone(1.0))
    assert record["status"] == "timeout"
    assert record["timing_ms"]["predict"] == 1_500


@pytest.mark.usefixtures("virtual_analysis_time")
def test_inline_expired_extraction_never_starts_scoring(tmp_path: Path) -> None:
    config = AnalysisConfig(isolation="inline", timeout_floor_s=0.5, timeout_per_audio_second=0.1)
    path = write_artifact(
        tmp_path / "model.ser", script={"extract_elapsed_s": 1.5, "score_elapsed_s": 0.1}
    )
    with load_artifact(path, config) as analyzer:
        record = _analyse(analyzer, tone(1.0))
    assert record["status"] == "timeout"
    assert record["timing_ms"] == {"features": 1_500, "predict": 0}
