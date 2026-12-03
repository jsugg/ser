"""Fixtures for the contract suite: generated models, and analysers shared per package.

Loading an analyser spawns a worker that imports the feature stack, which costs
seconds; the suite therefore shares its worker analysers:

- ``served.analyzer``: the primary data-only model in the default configuration (two
  threads), its model file deleted after load, observed by the probe from before
  ``load``;
- ``served.background(name)``: the others, each spawned when a test first asks for
  it, so that a stage starts only the workers it needs:
  - ``blocking-read``: observed, a legacy pickle of every feature group with a
    one-second deadline, for the read that blocks;
  - ``blocked-scoring``: observed, the legacy pickle whose scoring blocks
    (``_blocking.BlockingClassifier``) with a deadline of half a second per second
    of audio; also the legacy branch of U6;
  - ``default-features``: observed, a data-only model of every feature group, for U8;
  - ``legacy-default``: a legacy pickle of every feature group in the default
    configuration, the legacy branch of U8;
  - ``no-writable-cache``: observed with every file write refused, for U5;
  - ``one-thread``, ``four-threads`` and ``two-threads``: the primary model at
    ``max_threads`` 1, 4 and 2, for U4.

A timeout evicts its worker and a call made while it restarts never reaches a
worker, so each deadline overrun has its own analyser.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest
from tests.suites.contract._audio import tone
from tests.suites.contract._safe_model import ALL_FEATURES, SafeModel, write_safe_model
from tests.suites.contract._support import (
    MODEL_MARKER,
    SPAWN_WAIT_S,
    CallerDeserialisations,
    PendingLoad,
    WorkerWatch,
    finish_load,
    kill_workers,
    light_settings,
    observed_spawns,
    probe_lines,
    read_only_directory,
    start_load,
    worker_pids,
)

from ser.api import AnalysisConfig, AppConfig, UtteranceAnalyzer, UtteranceRecord

_CONTRACT_DIR = Path(__file__).parent
DEADLINE_CONFIG = AnalysisConfig(timeout_floor_s=1.0, timeout_per_audio_second=0.001)
SCORING_CONFIG = AnalysisConfig(timeout_floor_s=1.0, timeout_per_audio_second=0.5)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if item.path.is_relative_to(_CONTRACT_DIR):
            item.add_marker(pytest.mark.contract)


@dataclass(frozen=True)
class Models:
    """Data-only models from ``_safe_model.py`` and legacy pickles from
    ``_model_files.py``; ``settings`` gives the light legacy pickles their features."""

    primary: SafeModel
    other: SafeModel
    default_features: SafeModel
    known: SafeModel
    legacy: Path
    legacy_other: Path
    legacy_default: Path
    legacy_known: Path
    blocking: Path
    model_dir: Path
    settings: AppConfig


@dataclass
class Served:
    analyzer: UtteranceAnalyzer
    worker_pid: int
    ready_ns: int
    watch: WorkerWatch
    cold_start_s: float
    first_record: UtteranceRecord
    caller: CallerDeserialisations
    caller_payloads_at_load: int
    worker_payloads_at_ready: int
    _starters: dict[str, Callable[[], PendingLoad]]
    _pending: dict[str, PendingLoad]

    def background(self, name: str) -> tuple[UtteranceAnalyzer, int]:
        """Starts the named analyser unless it has started and waits for it; returns it
        and its worker pid."""
        pending = self.load_of(name)
        return finish_load(pending), pending.worker_pid

    def settle(self) -> None:
        """Waits until every started analyser has finished loading, so that nothing of
        the suite's own start-up competes with a timed call."""
        for pending in list(self._pending.values()):
            pending.thread.join(SPAWN_WAIT_S)

    def prepare(self, *names: str) -> None:
        """Starts the named analysers that have not started, without waiting for them."""
        for name in names:
            if name not in self._pending:
                self._pending[name] = self._starters[name]()

    def load_of(self, name: str) -> PendingLoad:
        """Starts the named analyser unless it has started; waits for its load to end."""
        self.prepare(name)
        self._pending[name].thread.join(SPAWN_WAIT_S)
        return self._pending[name]


@pytest.fixture(scope="package")
def models(tmp_path_factory: pytest.TempPathFactory) -> Models:
    from tests.suites.contract._blocking import BlockingClassifier
    from tests.suites.contract._model_files import write_legacy_model

    model_dir = tmp_path_factory.mktemp(MODEL_MARKER)
    return Models(
        primary=write_safe_model(model_dir / f"{MODEL_MARKER}.ser"),
        other=write_safe_model(model_dir / f"{MODEL_MARKER}-other.ser", seed=1),
        default_features=write_safe_model(
            model_dir / f"{MODEL_MARKER}-default.ser", features=ALL_FEATURES
        ),
        known=write_safe_model(model_dir / f"{MODEL_MARKER}-known.ser", known=True),
        legacy=write_legacy_model(model_dir / f"{MODEL_MARKER}.pkl"),
        legacy_other=write_legacy_model(model_dir / f"{MODEL_MARKER}-other.pkl", seed=1),
        legacy_default=write_legacy_model(
            model_dir / f"{MODEL_MARKER}-default.pkl", features=ALL_FEATURES
        ),
        legacy_known=write_legacy_model(model_dir / f"{MODEL_MARKER}-known.pkl", known=True),
        blocking=write_legacy_model(
            model_dir / f"{MODEL_MARKER}-blocking.pkl", classifier_type=BlockingClassifier
        ),
        model_dir=model_dir,
        settings=light_settings(),
    )


@pytest.fixture(scope="package")
def prepared_compile_cache(models: Models) -> None:
    """Fills the session's private compile cache with one worker load, as a deployment
    prepares it (ADR 0001, D3), so that U7 times a start and not the compile."""
    config = AnalysisConfig(worker_start_timeout_s=600.0)
    with UtteranceAnalyzer.load(
        profile="fast", model_path=models.default_features.path, config=config
    ):
        pass


@pytest.fixture(scope="package")
def served(
    models: Models, tmp_path_factory: pytest.TempPathFactory, prepared_compile_cache: None
) -> Iterator[Served]:
    base = tmp_path_factory.mktemp("served")
    cache_home = base / "cache"
    cache_home.mkdir()
    watch = WorkerWatch(base / "worker-output.txt", base / "worker-probe.txt", cache_home)
    watch.tap.touch()
    watch.probe.touch()
    quiet_dir = read_only_directory(base / "quiet")
    copy = shutil.copyfile(models.primary.path, models.model_dir / "served.ser")
    workers_before = worker_pids()
    background: dict[str, PendingLoad] = {}
    analyzers: list[UtteranceAnalyzer] = []
    with ExitStack() as stack:
        stack.callback(quiet_dir.chmod, 0o755)
        stack.callback(_close_all, analyzers, background, workers_before)
        caller = CallerDeserialisations(models.primary.payload_sha256)
        stack.callback(caller.close)
        started = time.monotonic()
        with observed_spawns(watch, quiet_dir, payload_sha256=models.primary.payload_sha256):
            pending = start_load(copy, AnalysisConfig())
        analyzer = finish_load(pending)
        analyzers.append(analyzer)
        caller_payloads_at_load = caller.payloads
        worker_payloads_at_ready = len(
            probe_lines(watch.probe.read_text(), "DECODE", pending.worker_pid)
        )
        first_record = analyzer.analyze(tone(0.5), sample_rate_hz=16_000)
        cold_start_s = time.monotonic() - started
        os.remove(copy)
        starters: dict[str, Callable[[], PendingLoad]] = {}
        for name, model, config, settings, legacy, deny in (
            ("blocking-read", models.legacy_default, DEADLINE_CONFIG, None, True, False),
            ("blocked-scoring", models.blocking, SCORING_CONFIG, models.settings, True, False),
            (
                "default-features",
                models.default_features.path,
                AnalysisConfig(),
                None,
                False,
                False,
            ),
            ("no-writable-cache", models.primary.path, AnalysisConfig(), None, False, True),
            ("legacy-default", models.legacy_default, AnalysisConfig(), None, True, False),
        ):
            starters[name] = partial(
                _observed_load, watch, quiet_dir, deny, model, config, settings, legacy
            )
        for name, threads in (("one-thread", 1), ("four-threads", 4), ("two-threads", 2)):
            starters[name] = partial(
                start_load, models.primary.path, AnalysisConfig(max_threads=threads)
            )
        yield Served(
            analyzer,
            pending.worker_pid,
            pending.ready_ns,
            watch,
            cold_start_s,
            first_record,
            caller,
            caller_payloads_at_load,
            worker_payloads_at_ready,
            starters,
            background,
        )


def _observed_load(
    watch: WorkerWatch,
    quiet_dir: Path,
    deny_writes: bool,
    model: Path,
    config: AnalysisConfig,
    settings: AppConfig | None,
    legacy: bool,
) -> PendingLoad:
    with observed_spawns(watch, quiet_dir, deny_writes=deny_writes):
        return start_load(model, config, settings, legacy=legacy)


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
def warm_inline_features(models: Models) -> None:
    """Prepare the caller's feature path before tests that use the default deadline."""
    config = AnalysisConfig(isolation="inline", worker_start_timeout_s=600.0, timeout_floor_s=600.0)
    with UtteranceAnalyzer.load(
        profile="fast", model_path=models.primary.path, config=config
    ) as analyzer:
        record = analyzer.analyze(tone(1.0), sample_rate_hz=16_000)
    assert record["status"] == "ok", record


@pytest.fixture(scope="package")
def inline_analyzers(
    models: Models, warm_inline_features: None
) -> Iterator[tuple[UtteranceAnalyzer, UtteranceAnalyzer]]:
    """In-process analysers of the primary and other data-only models, ready to score."""
    inline = AnalysisConfig(isolation="inline")
    with (
        UtteranceAnalyzer.load(
            profile="fast", model_path=models.primary.path, config=inline
        ) as primary,
        UtteranceAnalyzer.load(
            profile="fast", model_path=models.other.path, config=inline
        ) as other,
    ):
        for analyzer in (primary, other):
            record = analyzer.analyze(tone(0.5), sample_rate_hz=16_000)
            assert record["status"] == "ok", record
        yield primary, other


@pytest.fixture(scope="package")
def legacy_inline_analyzers(
    models: Models, warm_inline_features: None
) -> Iterator[tuple[UtteranceAnalyzer, UtteranceAnalyzer]]:
    """In-process analysers of the two light legacy pickles, seeds 0 and 1."""
    inline = AnalysisConfig(isolation="inline")
    loaded = [
        UtteranceAnalyzer.load(
            profile="fast",
            model_path=path,
            allow_legacy_baseline=True,
            config=inline,
            settings=models.settings,
        )
        for path in (models.legacy, models.legacy_other)
    ]
    try:
        yield loaded[0], loaded[1]
    finally:
        for analyzer in loaded:
            analyzer.close()
