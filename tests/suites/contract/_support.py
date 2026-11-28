"""Shared helpers for the contract suite.

The tests exercise SER only through ``ser.api`` and the ``ser`` command; stand-in
model files come from ``_model_files.py``, the one module that uses private code.

The shared analysers use the handcrafted features without tonnetz, passed through
the public ``settings`` argument: tonnetz alone costs about half a second per call
here, which the 100-call U6 check cannot afford.

Worker processes are observed from outside: while an analyser spawns its worker,
the worker's stdout and stderr are pointed at a tap file, its working directory and
``TMPDIR`` at read-only directories, and ``_probe/sitecustomize.py`` onto its
``PYTHONPATH``. A restarted worker is spawned without these.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import psutil
from numpy.typing import NDArray
from sklearn.neural_network import MLPClassifier
from tests.suites.contract._audio import CANONICAL_RATE_HZ, tone, write_wav
from tests.suites.unit.analysis._json_schema_subset import validate

from ser.api import (
    AnalysisConfig,
    AppConfig,
    FeatureFlags,
    UtteranceAnalyzer,
    reload_settings,
    utterance_record_json_schema,
)

SCHEMA_V1: Final = "ser.utterance/v1"
MARKER = "ctr-marker-5e1d9a"
MODEL_MARKER = "ctr-model-marker-0b77c4"
PROBE_DIR = Path(__file__).with_name("_probe")
SPAWN_WAIT_S = 30.0
SCORING_AUDIT_EVENT = "ser.contract.scoring"
COUNTED_CLASS = f"{MLPClassifier.__module__}:{MLPClassifier.__qualname__}"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def path_digest(path: str | os.PathLike[str]) -> str:
    """How the worker probe names a file it opened for reading."""
    return hashlib.sha256(os.fsencode(os.path.abspath(path))).hexdigest()


def schema_errors(record: Mapping[str, object]) -> list[str]:
    """Violations of the published ``ser.utterance/v1`` schema, requested by its literal id."""
    return validate(record, utterance_record_json_schema(SCHEMA_V1))


def without_timing(record: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in record.items() if key != "timing_ms"}


def light_settings() -> AppConfig:
    """Default settings with every handcrafted feature group but tonnetz."""
    return dataclasses.replace(reload_settings(), feature_flags=FeatureFlags(tonnetz=False))


def samples_of(seconds: float, *, sample_rate_hz: int = CANONICAL_RATE_HZ) -> NDArray[np.float32]:
    return tone(seconds, sample_rate_hz=sample_rate_hz)


def write_tone_wav(path: Path, seconds: float, *, sample_rate_hz: int = CANONICAL_RATE_HZ) -> Path:
    return write_wav(
        path, tone(seconds, sample_rate_hz=sample_rate_hz), sample_rate_hz=sample_rate_hz
    )


def truncated_header_wav(path: Path) -> Path:
    """The first 20 bytes of a valid WAV: a RIFF header cut inside the fmt chunk."""
    valid = write_tone_wav(path.with_name(path.name + ".full.wav"), 1.0)
    path.write_bytes(valid.read_bytes()[:20])
    valid.unlink()
    return path


def can_read(path: Path) -> bool:
    """Whether this process may open ``path`` despite its permission bits (root may)."""
    try:
        path.open("rb").close()
    except PermissionError:
        return False
    return True


@dataclass(frozen=True)
class WorkerWatch:
    """Files a spawned worker writes to: its stdout and stderr, and the probe log."""

    tap: Path
    probe: Path

    def mark(self) -> tuple[int, int]:
        return self.tap.stat().st_size, self.probe.stat().st_size

    def since(self, mark: tuple[int, int]) -> tuple[str, str]:
        """Text written to the tap and the probe log after ``mark``."""
        return _tail(self.tap, mark[0]), _tail(self.probe, mark[1])


def _tail(path: Path, offset: int) -> str:
    with path.open("rb") as stream:
        stream.seek(offset)
        return stream.read().decode("utf-8", errors="replace")


def probe_lines(probe_text: str, kind: str, pid: int | None = None) -> list[str]:
    """Probe lines of one kind (``LOG``, ``VIOLATION``, ``READ``, ``FIND_CLASS``,
    ``AUDIT``), optionally of one worker; each line is ``KIND PID ...``."""
    prefix = f"{kind} " if pid is None else f"{kind} {pid} "
    return [line for line in probe_text.splitlines() if line.startswith(prefix)]


def worker_pids() -> set[int]:
    pids: set[int] = set()
    for child in psutil.Process().children():
        try:
            if any("spawn_main" in part for part in child.cmdline()):
                pids.add(child.pid)
        except psutil.Error:
            continue
    return pids


def kill_workers(pids: set[int]) -> None:
    """SIGKILL for those of ``pids`` that are still analysis workers of this process."""
    for pid in pids & worker_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            continue


def wait_until(condition: Callable[[], bool], *, limit_s: float = 5.0) -> bool:
    """Polls ``condition`` until it holds or ``limit_s`` passes; returns its last value."""
    deadline = time.monotonic() + limit_s
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


@dataclass
class PendingLoad:
    thread: threading.Thread
    result: list[UtteranceAnalyzer]
    errors: list[BaseException]
    worker_pid: int


@contextmanager
def observed_spawns(watch: WorkerWatch, quiet_dir: Path) -> Iterator[None]:
    """Points fds 1 and 2, the environment and the working directory at the observers.

    Only spawns made inside this block inherit them; everything is restored on exit.
    """
    names = ("PYTHONPATH", "SER_CONTRACT_PROBE_LOG", "SER_CONTRACT_COUNT_CLASS", "TMPDIR")
    saved_env = {name: os.environ.get(name) for name in names}
    saved_cwd = os.getcwd()
    sys.stdout.flush()
    sys.stderr.flush()
    saved_fds = (os.dup(1), os.dup(2))
    tap_fd = os.open(watch.tap, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.dup2(tap_fd, 1)
        os.dup2(tap_fd, 2)
        python_path = [str(PROBE_DIR), *filter(None, [saved_env["PYTHONPATH"]])]
        os.environ["PYTHONPATH"] = os.pathsep.join(python_path)
        os.environ["SER_CONTRACT_PROBE_LOG"] = str(watch.probe)
        os.environ["SER_CONTRACT_COUNT_CLASS"] = COUNTED_CLASS
        os.environ["TMPDIR"] = str(quiet_dir)
        os.chdir(quiet_dir)
        yield
    finally:
        os.chdir(saved_cwd)
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        os.dup2(saved_fds[0], 1)
        os.dup2(saved_fds[1], 2)
        for fd in (*saved_fds, tap_fd):
            os.close(fd)


def start_load(
    model_path: Path, config: AnalysisConfig, settings: AppConfig | None = None
) -> PendingLoad:
    """Starts ``UtteranceAnalyzer.load`` in a thread; returns once its worker exists."""
    before = worker_pids()
    pending = PendingLoad(threading.Thread(target=lambda: None), [], [], 0)

    def run() -> None:
        try:
            pending.result.append(
                UtteranceAnalyzer.load(
                    profile="fast",
                    model_path=model_path,
                    allow_legacy_baseline=True,
                    config=config,
                    settings=settings,
                )
            )
        except BaseException as error:
            pending.errors.append(error)

    pending.thread = threading.Thread(target=run, daemon=True)
    pending.thread.start()
    deadline = time.monotonic() + SPAWN_WAIT_S
    while time.monotonic() < deadline and pending.thread.is_alive():
        new = worker_pids() - before
        if new:
            pending.worker_pid = new.pop()
            return pending
        time.sleep(0.01)
    if not pending.thread.is_alive():
        finish_load(pending)
    raise AssertionError("the analysis worker was not spawned")


def finish_load(pending: PendingLoad) -> UtteranceAnalyzer:
    pending.thread.join(SPAWN_WAIT_S)
    if pending.thread.is_alive():
        raise AssertionError(f"the analyser did not load within {SPAWN_WAIT_S} s")
    if pending.errors:
        raise pending.errors[0]
    return pending.result[0]


def call_bounded[T](
    call: Callable[[], T], *, limit_s: float, on_expiry: Callable[[], None]
) -> tuple[T, float]:
    """Runs ``call`` in a thread; returns its result and duration, or fails after ``limit_s``.

    ``on_expiry`` must unblock the call (for example by killing its worker).
    """
    outcome: list[T] = []
    errors: list[BaseException] = []
    times: list[float] = []

    def run() -> None:
        started = time.monotonic()
        try:
            outcome.append(call())
        except BaseException as error:
            errors.append(error)
        finally:
            times.append(time.monotonic() - started)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(limit_s)
    if thread.is_alive():
        on_expiry()
        thread.join(limit_s)
        raise AssertionError(f"the call did not return within the {limit_s} s watchdog")
    if errors:
        raise errors[0]
    return outcome[0], times[0]


def close_bounded(analyzer: UtteranceAnalyzer, *, limit_s: float = 10.0) -> None:
    closer = threading.Thread(target=analyzer.close, daemon=True)
    closer.start()
    closer.join(limit_s)


def peak_and_current_rss_bytes(pid: int) -> tuple[int, int]:
    """``VmHWM`` and ``VmRSS`` of one Linux process, in bytes."""
    fields: dict[str, int] = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("VmHWM", "VmRSS"):
            fields[name] = int(value.split()[0]) * 1024
    return fields["VmHWM"], fields["VmRSS"]


def read_only_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o555)
    return path


def ser_command(*args: str) -> list[str]:
    return [sys.executable, "-m", "ser", *args]


def clean_environment() -> dict[str, str]:
    """This process's environment without anything that would load the probe."""
    env = dict(os.environ)
    env.pop("SER_CONTRACT_PROBE_LOG", None)
    env.pop("SER_CONTRACT_COUNT_CLASS", None)
    if str(PROBE_DIR) in env.get("PYTHONPATH", ""):
        env.pop("PYTHONPATH")
    return env


class NotOnMain(Exception):
    """A prerequisite of a contract line has not landed; the only reason a strict xfail may fail."""


ROOT_HELP_TITLE = "Speech Emotion Recognition Tool"


def _help_text(*args: str) -> str:
    """``ser ARGS --help``; any failure to print help fails the calling test."""
    result = subprocess.run(
        ser_command(*args, "--help"),
        env=clean_environment(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    command = " ".join(("ser", *args, "--help"))
    assert result.returncode == 0, f"`{command}` exited {result.returncode}: {result.stderr[-500:]}"
    return result.stdout


class CliProbe:
    """Decides whether ``ser`` subcommands exist; each help text is read once.

    On main an unknown subcommand falls through to the top-level parser and prints
    the root help. A subcommand is missing only when the root help is recognised and
    its own help is exactly that text. A crash, or help that is neither the root help
    nor names the options a test needs, fails the test.
    """

    def __init__(self) -> None:
        self._texts: dict[tuple[str, ...], str] = {}

    def _text(self, *args: str) -> str:
        if args not in self._texts:
            self._texts[args] = _help_text(*args)
        return self._texts[args]

    def require(self, words: tuple[str, ...], options: tuple[str, ...], prerequisite: str) -> None:
        root = self._text()
        assert root.startswith("usage:") and ROOT_HELP_TITLE in root, "unrecognised `ser --help`"
        own = self._text(*words)
        if own == root:
            raise NotOnMain(f"`ser {' '.join(words)}` is not available: {prerequisite}")
        missing = [
            option
            for option in options
            if not re.search(rf"(?<![\w-]){re.escape(option)}(?![\w-])", own)
        ]
        assert not missing, f"`ser {' '.join(words)} --help` does not name {missing}"


def write_manifest(path: Path, rows: Sequence[Mapping[str, str]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def batch_rows(path: Path) -> list[tuple[str, Mapping[str, object]]]:
    """``(id, record)`` for each output row of ``ser analyze``.

    The row is exactly ``{"id": ..., "record": <ser.utterance/v1 record>}`` (brief
    A1-3's ADR 0002); every record must validate against the published v1 schema.
    """
    rows: list[tuple[str, Mapping[str, object]]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        assert isinstance(row, dict) and set(row) == {"id", "record"}, f"row {number}: {row}"
        record = row["record"]
        assert isinstance(record, dict) and schema_errors(record) == [], f"row {number}: {row}"
        rows.append((str(row["id"]), record))
    return rows
