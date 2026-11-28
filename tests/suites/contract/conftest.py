"""Fixtures for the contract suite: generated models, and analysers shared per package.

Loading an analyser spawns a worker that imports the feature stack, which costs
seconds; the suite therefore shares its worker analysers:

- ``served.analyzer``: default configuration, its model file deleted after load;
- ``served.background_analyzer(name)``: the others, spawned after the first
  analyser's cold start is measured, loading while other tests run. ``privacy`` and
  ``u09`` serve a default-features model with a half-second deadline, one per test
  that overruns it, because a timeout evicts the worker and calls made while it
  restarts never reach a worker. ``u04-two-threads`` and ``u04-one-thread`` serve the
  primary model with the default and with a one-thread cap.
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.suites.contract._support import (
    MODEL_MARKER,
    CommandProbe,
    PendingLoad,
    WorkerWatch,
    finish_load,
    light_settings,
    observed_spawns,
    read_only_directory,
    samples_of,
    sha256_of,
    start_load,
    write_stand_in_model,
)

from ser.api import AnalysisConfig, AppConfig, UtteranceAnalyzer, UtteranceRecord

_CONTRACT_DIR = Path(__file__).parent
DEADLINE_CONFIG = AnalysisConfig(timeout_floor_s=0.5, timeout_per_audio_second=0.001)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if item.path.is_relative_to(_CONTRACT_DIR):
            item.add_marker(pytest.mark.contract)


@dataclass(frozen=True)
class Models:
    """``primary`` and ``other`` are for ``settings``; ``default_features`` is for defaults."""

    primary: Path
    primary_sha256: str
    other: Path
    default_features: Path
    model_dir: Path
    settings: AppConfig


@dataclass(frozen=True)
class CommandProbes:
    batch: CommandProbe
    models: CommandProbe


@dataclass
class Served:
    analyzer: UtteranceAnalyzer
    worker_pid: int
    watch: WorkerWatch
    cold_start_s: float
    first_record: UtteranceRecord
    _pending: dict[str, PendingLoad]

    def background_analyzer(self, name: str) -> UtteranceAnalyzer:
        """Waits for one analyser that loads while other tests run."""
        return finish_load(self._pending[name])


@pytest.fixture(scope="package")
def models(tmp_path_factory: pytest.TempPathFactory) -> Models:
    model_dir = tmp_path_factory.mktemp(MODEL_MARKER)
    settings = light_settings()
    primary = write_stand_in_model(model_dir / f"{MODEL_MARKER}.pkl", settings=settings)
    other = write_stand_in_model(model_dir / f"{MODEL_MARKER}-other.pkl", seed=1, settings=settings)
    default_features = write_stand_in_model(model_dir / f"{MODEL_MARKER}-default.pkl")
    return Models(primary, sha256_of(primary), other, default_features, model_dir, settings)


@pytest.fixture(scope="package")
def command_probes() -> CommandProbes:
    return CommandProbes(
        batch=CommandProbe("analyze", ("--manifest", "--out")),
        models=CommandProbe("models", ("show", "convert")),
    )


@pytest.fixture(scope="package")
def served(models: Models, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Served]:
    base = tmp_path_factory.mktemp("served")
    watch = WorkerWatch(base / "worker-output.txt", base / "worker-probe.txt")
    watch.tap.touch()
    watch.probe.touch()
    quiet_dir = read_only_directory(base / "quiet")
    copy = shutil.copyfile(models.primary, models.model_dir / "served.pkl")
    with ExitStack() as stack:
        stack.callback(quiet_dir.chmod, 0o755)
        started = time.monotonic()
        with observed_spawns(watch, quiet_dir):
            pending, worker_pid = start_load(copy, AnalysisConfig(), models.settings)
        analyzer = stack.enter_context(finish_load(pending))
        first_record = analyzer.analyze(samples_of(0.5), sample_rate_hz=16_000)
        cold_start_s = time.monotonic() - started
        os.remove(copy)
        background: dict[str, PendingLoad] = {}
        for name in ("privacy", "u09"):
            with observed_spawns(watch, quiet_dir):
                background[name], _ = start_load(models.default_features, DEADLINE_CONFIG)
        for name, config in (
            ("u04-two-threads", AnalysisConfig()),
            ("u04-one-thread", AnalysisConfig(max_threads=1)),
        ):
            background[name], _ = start_load(models.primary, config, models.settings)
        for name in background:
            stack.callback(_close_when_loaded, background[name])
        yield Served(analyzer, worker_pid, watch, cold_start_s, first_record, background)


def _close_when_loaded(pending: PendingLoad) -> None:
    pending.thread.join()
    for analyzer in pending.result:
        analyzer.close()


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
