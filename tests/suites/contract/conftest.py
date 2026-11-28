"""Fixtures for the contract suite: generated models, and analysers shared per package.

Loading an analyser spawns a worker that imports the feature stack, which costs
seconds; the suite therefore shares its worker analysers:

- ``served.analyzer``: default configuration (two threads), its model file deleted
  after load, observed by the probe;
- ``served.background(name)``: the others, spawned after the first analyser's cold
  start is measured, loading while other tests run:
  - ``one-thread``, ``four-threads`` and ``two-threads``: the primary model at
    ``max_threads`` 1, 4 and 2, for U4;
  - ``blocking-read`` and ``blocked-scoring``: observed, with a one-second deadline,
    one per deadline overrun, because a timeout evicts the worker and a call made
    while it restarts never reaches a worker. ``blocked-scoring`` serves a model
    whose scoring blocks (``_model_files.BlockingClassifier``).
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.suites.contract._audio import tone
from tests.suites.contract._support import (
    MODEL_MARKER,
    SPAWN_WAIT_S,
    CliProbe,
    PendingLoad,
    WorkerWatch,
    finish_load,
    kill_workers,
    light_settings,
    observed_spawns,
    read_only_directory,
    sha256_of,
    start_load,
    worker_pids,
)

from ser.api import AnalysisConfig, AppConfig, UtteranceAnalyzer, UtteranceRecord

_CONTRACT_DIR = Path(__file__).parent
DEADLINE_CONFIG = AnalysisConfig(timeout_floor_s=1.0, timeout_per_audio_second=0.001)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if item.path.is_relative_to(_CONTRACT_DIR):
            item.add_marker(pytest.mark.contract)


@dataclass(frozen=True)
class Models:
    """``primary``, ``other`` and ``blocking`` are for ``settings``; ``default_features``
    is for the default settings."""

    primary: Path
    primary_sha256: str
    other: Path
    blocking: Path
    default_features: Path
    model_dir: Path
    settings: AppConfig


@dataclass
class Served:
    analyzer: UtteranceAnalyzer
    worker_pid: int
    watch: WorkerWatch
    cold_start_s: float
    first_record: UtteranceRecord
    _pending: dict[str, PendingLoad]

    def background(self, name: str) -> tuple[UtteranceAnalyzer, int]:
        """Waits for an analyser that loads while other tests run; returns it and its worker pid."""
        pending = self._pending[name]
        return finish_load(pending), pending.worker_pid


@pytest.fixture(scope="package")
def models(tmp_path_factory: pytest.TempPathFactory) -> Models:
    from tests.suites.contract._model_files import write_blocking_model, write_stand_in_model

    model_dir = tmp_path_factory.mktemp(MODEL_MARKER)
    settings = light_settings()
    primary = write_stand_in_model(model_dir / f"{MODEL_MARKER}.pkl", settings=settings)
    other = write_stand_in_model(model_dir / f"{MODEL_MARKER}-other.pkl", seed=1, settings=settings)
    blocking = write_blocking_model(model_dir / f"{MODEL_MARKER}-blocking.pkl", settings=settings)
    default_features = write_stand_in_model(model_dir / f"{MODEL_MARKER}-default.pkl")
    return Models(
        primary, sha256_of(primary), other, blocking, default_features, model_dir, settings
    )


@pytest.fixture(scope="package")
def cli() -> CliProbe:
    return CliProbe()


@pytest.fixture(scope="package")
def served(models: Models, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Served]:
    base = tmp_path_factory.mktemp("served")
    watch = WorkerWatch(base / "worker-output.txt", base / "worker-probe.txt")
    watch.tap.touch()
    watch.probe.touch()
    quiet_dir = read_only_directory(base / "quiet")
    copy = shutil.copyfile(models.primary, models.model_dir / "served.pkl")
    workers_before = worker_pids()
    background: dict[str, PendingLoad] = {}
    analyzers: list[UtteranceAnalyzer] = []
    with ExitStack() as stack:
        stack.callback(quiet_dir.chmod, 0o755)
        stack.callback(_close_all, analyzers, background, workers_before)
        started = time.monotonic()
        with observed_spawns(watch, quiet_dir):
            pending = start_load(copy, AnalysisConfig(), models.settings)
        analyzer = finish_load(pending)
        analyzers.append(analyzer)
        first_record = analyzer.analyze(tone(0.5), sample_rate_hz=16_000)
        cold_start_s = time.monotonic() - started
        os.remove(copy)
        for name, model in (
            ("blocking-read", models.primary),
            ("blocked-scoring", models.blocking),
        ):
            with observed_spawns(watch, quiet_dir):
                background[name] = start_load(model, DEADLINE_CONFIG, models.settings)
        for name, threads in (("one-thread", 1), ("four-threads", 4), ("two-threads", 2)):
            config = AnalysisConfig(max_threads=threads)
            background[name] = start_load(models.primary, config, models.settings)
        yield Served(analyzer, pending.worker_pid, watch, cold_start_s, first_record, background)


def _close_all(
    analyzers: list[UtteranceAnalyzer], background: dict[str, PendingLoad], before: set[int]
) -> None:
    """Closes every analyser at once, then kills the workers still starting, all bounded.

    An analyser whose worker was evicted is restarting it, and ``close`` waits for that
    start; killing the starting worker ends the wait.
    """
    for pending in background.values():
        pending.thread.join(SPAWN_WAIT_S)
        analyzers += pending.result
    closers = [threading.Thread(target=analyzer.close, daemon=True) for analyzer in analyzers]
    for closer in closers:
        closer.start()
    kill_workers(worker_pids() - before)
    for closer in closers:
        closer.join(SPAWN_WAIT_S)
    kill_workers(worker_pids() - before)


@pytest.fixture(scope="package")
def inline_analyzers(models: Models) -> Iterator[tuple[UtteranceAnalyzer, UtteranceAnalyzer]]:
    """In-process analysers of the primary and the other model."""
    inline = AnalysisConfig(isolation="inline")
    with (
        UtteranceAnalyzer.load(
            profile="fast",
            model_path=models.primary,
            allow_legacy_baseline=True,
            config=inline,
            settings=models.settings,
        ) as primary,
        UtteranceAnalyzer.load(
            profile="fast",
            model_path=models.other,
            allow_legacy_baseline=True,
            config=inline,
            settings=models.settings,
        ) as other,
    ):
        yield primary, other
