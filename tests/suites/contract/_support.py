"""Shared helpers for the contract suite.

The tests exercise SER only through ``ser.api`` and the ``ser`` command. Data-only
fast model files come from ``_safe_model.py``. Only ``_model_files.py`` uses private code,
to write legacy pickles and safe medium heads.

The shared stand-ins use the handcrafted features without tonnetz: tonnetz alone
costs about half a second per call here, which the 100-call U6 check cannot afford.
A data-only file names its feature groups; a legacy pickle gets them from the
public ``settings`` argument.

Worker processes are observed from outside: while an analyser spawns its worker,
the worker's stdout and stderr are pointed at a tap file, its working directory and
``TMPDIR`` at read-only directories, its user cache directory at a fresh one, and
``_probe/sitecustomize.py`` onto its ``PYTHONPATH``. A restarted worker is spawned
without these.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import re
import signal
import stat
import sys
import sysconfig
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import psutil
from numpy.typing import NDArray
from tests.suites.contract._audio import CANONICAL_RATE_HZ, tone, write_wav
from tests.suites.contract._blocking import BlockingClassifier
from tests.suites.unit.analysis._json_schema_subset import validate

from ser.api import (
    AnalysisConfig,
    AppConfig,
    FeatureFlags,
    LanguageHint,
    ModelManifest,
    UtteranceAnalyzer,
    UtteranceRecord,
    reload_settings,
    utterance_record_json_schema,
)

SCHEMA_V1: Final = "ser.utterance/v1"
SCHEMA_V2: Final = "ser.utterance/v2"
POLICY_FIELDS: Final = ("confidence_floor", "proven_language_set_id")
MARKER = "ctr-marker-5e1d9a"
MODEL_MARKER = "ctr-model-marker-0b77c4"
PROBE_DIR = Path(__file__).with_name("_probe")
# Beyond the default worker_start_timeout_s (60 s), so a slow start ends in load's own error.
SPAWN_WAIT_S = 70.0
COUNTED_CLASS = f"{BlockingClassifier.__module__}:{BlockingClassifier.__qualname__}"
FRAME_S, STRIDE_S = 3.0, 1.0


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe_onnx_sessions(watch: WorkerWatch, pid: int) -> int:
    return sum(
        line.endswith(" ser.contract.onnx_session")
        for line in probe_lines(watch.probe.read_text(), "AUDIT", pid)
    )


def path_digest(path: str | os.PathLike[str]) -> str:
    """How the worker probe names a file it opened for reading: by its resolved path, so
    a relative name, a symlink or ``/proc/self/root`` cannot hide the read."""
    return hashlib.sha256(os.fsencode(os.path.realpath(path))).hexdigest()


def schema_errors(
    record: Mapping[str, object],
    version: Literal["ser.utterance/v1", "ser.utterance/v2"] = SCHEMA_V2,
) -> list[str]:
    """Violations of a published record schema, ``ser.utterance/v2`` unless named,
    requested by its literal id."""
    return validate(record, utterance_record_json_schema(version))


def without_timing(record: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in record.items() if key != "timing_ms"}


def proven_language(manifest: ModelManifest) -> LanguageHint | None:
    """First proven language hint declared by ``manifest``, or ``None`` if unrestricted."""
    return manifest.proven_languages[0] if manifest.proven_languages else None


def scored_statuses(manifest: ModelManifest) -> frozenset[str]:
    """Statuses a valid clip with a proven language can produce under ``manifest``'s policy.

    A model without a confidence floor must return ``"ok"``. A model declaring a
    ``confidence_floor`` may legitimately withhold a reading on synthetic test audio
    (tones or white noise) with ``"low_confidence"`` after running full inference.
    """
    if manifest.confidence_floor is not None:
        return frozenset({"ok", "low_confidence"})
    return frozenset({"ok"})


def record_scores(record: UtteranceRecord) -> Mapping[str, float]:
    """Class probability mapping produced by a scored record, accepted or withheld."""
    if record["status"] == "ok":
        labels = record["labels"]
        assert labels is not None
        return labels
    withheld = record.get("unaccepted_model_output")
    assert withheld is not None, record
    return withheld["scores"]


def record_top_label(record: UtteranceRecord) -> str:
    """Highest-scoring label of a scored record (using tie-break by label name)."""
    if record["status"] == "ok":
        top = record["top_label"]
        assert top is not None
        return top
    scores = record_scores(record)
    return min(scores, key=lambda name: (-scores[name], name))


def assert_scored_record(
    record: UtteranceRecord,
    manifest: ModelManifest,
    *,
    language: LanguageHint | None = None,
) -> None:
    """Asserts ``record`` completed scoring consistently with ``manifest``'s policy."""
    allowed = scored_statuses(manifest)
    assert record["status"] in allowed, record
    if record["status"] == "ok":
        assert "unaccepted_model_output" not in record
        assert record["labels"] is not None
        assert record["top_label"] is not None
        assert record["confidence"] is not None
        assert record["frames"] is not None
        if manifest.confidence_floor is not None:
            assert record["confidence"] >= manifest.confidence_floor
    else:
        assert record["status"] == "low_confidence"
        assert manifest.confidence_floor is not None
        assert (record["labels"], record["top_label"], record["confidence"], record["frames"]) == (
            None,
        ) * 4
        withheld = record.get("unaccepted_model_output")
        assert withheld is not None
        assert withheld["language"] == language
        assert withheld["confidence"] < manifest.confidence_floor


def assert_different_scores(
    first: UtteranceRecord,
    second: UtteranceRecord,
    manifest: ModelManifest | None = None,
) -> None:
    allowed = frozenset({"ok"}) if manifest is None else scored_statuses(manifest)
    assert first["status"] in allowed and second["status"] in allowed
    assert record_scores(first) != record_scores(second)


def expected_frames(
    duration_s: float,
    *,
    frame_size_s: float = FRAME_S,
    frame_stride_s: float = STRIDE_S,
) -> list[tuple[float, float]]:
    """The pooling windows covering ``[0.0, duration_s]`` without a gap.

    Defaults to the ``fast`` windows (ADR 0001, ADR 0004: 3 s long, 1 s apart).
    """
    spans: list[tuple[float, float]] = []
    while not spans or spans[-1][1] != duration_s:
        start = len(spans) * frame_stride_s
        spans.append((start, min(start + frame_size_s, duration_s)))
    return spans


def frame_spans(record: UtteranceRecord) -> list[tuple[float, float]]:
    frames = record["frames"]
    assert frames is not None
    return [(frame["start_s"], frame["end_s"]) for frame in frames]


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
    """Files a spawned worker writes to: its stdout and stderr, and the probe log; and
    the user cache directory it is given."""

    tap: Path
    probe: Path
    cache_home: Path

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
    ``DECODE``, ``AUDIT``), optionally of one process; each line is ``KIND PID ...``."""
    prefix = f"{kind} " if pid is None else f"{kind} {pid} "
    return [line for line in probe_text.splitlines() if line.startswith(prefix)]


@dataclass(frozen=True)
class Write:
    """One ``VIOLATION`` line: when, what, and the paths involved."""

    ns: int
    event: str
    paths: tuple[str, ...]


@dataclass(frozen=True)
class Measurement:
    """Coverage measurement in one observed process, from its probe's ``MEASURED`` line."""

    pid: int
    host: str
    data_file: str

    def owns(self, write: Write) -> bool:
        """Whether ``write`` is the measurement's own: the creation of exactly its data
        file's directory, or a removal or rename of the data file or of this process's
        per-process data file, named as coverage names it."""
        if write.event == "os.mkdir":
            return write.paths == (os.path.dirname(self.data_file),)
        if write.event in ("os.remove", "os.rename"):
            return bool(write.paths) and all(map(self._is_data_file, write.paths))
        return False

    def _is_data_file(self, path: str) -> bool:
        own = re.escape(f"{self.data_file}.{self.host}.pid{self.pid}.X")
        return path == self.data_file or (
            re.fullmatch(own + r"[A-Za-z0-9]{6}x(\.H[A-Za-z0-9]{10}h)?", path) is not None
        )


def measurement(probe_text: str, pid: int) -> Measurement | None:
    lines = probe_lines(probe_text, "MEASURED", pid)
    if not lines:
        return None
    _, _, host, data_file = lines[0].split(" ", 3)
    return Measurement(pid, host, ast.literal_eval(data_file))


def writes(probe_text: str, pid: int, *, kind: str = "VIOLATION") -> list[Write]:
    """The writes and network use the probe recorded for ``pid``; when coverage
    measurement was active in that process, without the measurement's own writes."""
    measured = measurement(probe_text, pid)
    found: list[Write] = []
    for line in probe_lines(probe_text, kind, pid):
        _, _, ns, event, target = line.split(" ", 4)
        value = None if target == "-" else ast.literal_eval(target)
        values = value if isinstance(value, tuple) else (value,)
        paths = tuple(os.fsdecode(v) for v in values if isinstance(v, (str, bytes)))
        write = Write(int(ns), event, paths)
        if measured is None or not measured.owns(write):
            found.append(write)
    return found


def user_cache_home() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")


_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_PATH_EVENTS = frozenset({"os.remove", "os.mkdir", "os.rmdir", "os.truncate"})
_TWO_PATH_EVENTS = frozenset({"os.rename", "os.link", "os.symlink"})
_NETWORK_EVENTS = frozenset(
    {"socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}
)


class CallerWrites:
    """File writes and network use in this process while watching, as ``Write``s, the
    way the worker probe records them. Audit hooks cannot be removed, so one hook is
    installed per process and does nothing while no block is watching."""

    _hooked: CallerWrites | None = None

    def __init__(self) -> None:
        self.found: list[Write] = []
        self._active = False

    @classmethod
    def get(cls) -> CallerWrites:
        if cls._hooked is None:
            cls._hooked = cls()
            sys.addaudithook(cls._hooked._hook)
        return cls._hooked

    @contextmanager
    def watching(self) -> Iterator[list[Write]]:
        self.found = []
        self._active = True
        try:
            yield self.found
        finally:
            self._active = False

    def _hook(self, event: str, args: tuple[object, ...]) -> None:
        if not self._active:
            return
        targets: tuple[object, ...] | None = None
        if event == "open":
            path, mode, flags = args
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & _WRITE_FLAGS
            )
            if isinstance(path, int) and writing:
                try:
                    path = (
                        os.readlink(f"/proc/self/fd/{path}")
                        if stat.S_ISREG(os.fstat(path).st_mode)
                        else None
                    )
                except OSError:
                    path = None
            if writing and isinstance(path, (str, bytes)) and path != os.devnull:
                targets = (path,)
        elif event in _PATH_EVENTS:
            targets = args[:1]
        elif event in _TWO_PATH_EVENTS:
            targets = args[:2]
        elif event in _NETWORK_EVENTS:
            targets = ()
        if targets is not None:
            paths = tuple(os.fsdecode(v) for v in targets if isinstance(v, (str, bytes)))
            self.found.append(Write(time.monotonic_ns(), event, paths))


def is_compile_cache_write(write: Write, cache_home: Path) -> bool:
    """Whether every path of ``write`` is a compile cache file or location; network use
    is not."""
    directory = True if write.event in ("os.mkdir", "os.rmdir") else None
    return bool(write.paths) and all(
        is_compile_cache_path(path, cache_home, directory=directory) for path in write.paths
    )


def outside_compile_cache(found: Sequence[Write], cache_home: Path) -> list[Write]:
    """The writes that are not all to a compile cache file, and all network use."""
    return [w for w in found if not is_compile_cache_write(w, cache_home)]


_COMPILED_FILE = re.compile(r".+\.(pyc|nbi|nbc)(\.\d+|\.tmp\.[0-9a-f]+)?")
_NUMBA_FILE = re.compile(r".+\.(nbi|nbc)(\.tmp\.[0-9a-f]+)?")


def _numba_roots(cache_home: Path) -> list[Path]:
    roots = [cache_home / "numba"]
    if os.environ.get("NUMBA_CACHE_DIR"):
        roots.append(Path(os.environ["NUMBA_CACHE_DIR"]))
    return roots


def is_compile_cache_path(path: str, cache_home: Path, *, directory: bool | None = None) -> bool:
    """Whether ``path`` is a compile cache file of SER's numerical dependencies, in its
    own location, or one of those locations.

    The files are bytecode (``*.pyc``) and compiled functions (``*.nbi``, ``*.nbc``),
    with the temporary names they are written under, in the ``__pycache__`` directories
    of installed packages other than SER; and compiled functions in the compiler's
    directory in the user cache, ``$XDG_CACHE_HOME/numba`` (or ``NUMBA_CACHE_DIR``). A
    directory there is allowed: the compiler creates them and opens them to test that
    they are writable. Any other name, in those locations too, is not a compile cache.
    ``directory`` says what ``path`` is when it need not exist; by default, what it is now.
    """
    target = Path(os.path.abspath(path))
    if directory is None:
        directory = target.is_dir()
    if any(target.is_relative_to(root) for root in _numba_roots(cache_home)):
        return directory or _NUMBA_FILE.fullmatch(target.name) is not None
    for name in ("purelib", "platlib"):
        site = Path(sysconfig.get_paths()[name])
        if target.is_relative_to(site):
            parts = target.relative_to(site).parts
            if len(parts) < 2 or parts[0] == "ser":
                return False
            if directory:
                return parts[-1] == "__pycache__"
            return parts[-2] == "__pycache__" and _COMPILED_FILE.fullmatch(parts[-1]) is not None
    return False


def files_not_compile_cache(root: Path, cache_home: Path) -> list[Path]:
    """Every file under ``root`` that is not a compile cache file.

    The audit hooks see writes made through Python; this sees what native code wrote
    there too.
    """
    return sorted(
        path
        for path in root.rglob("*")
        if not path.is_dir() and not is_compile_cache_path(str(path), cache_home)
    )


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
    ready_ns: int = 0


@contextmanager
def observed_spawns(
    watch: WorkerWatch,
    quiet_dir: Path,
    *,
    payload_sha256: str = "",
    deny_writes: bool = False,
    onnx_observation: str = "",
) -> Iterator[None]:
    """Points fds 1 and 2, the environment and the working directory at the observers.

    Only spawns made inside this block inherit them; everything is restored on exit.
    The probe counts deserialisations of ``COUNTED_CLASS`` and of the payload
    ``payload_sha256``; with ``deny_writes`` it refuses every file write.
    """
    probe_env = {
        "PYTHONPATH": os.pathsep.join(
            [str(PROBE_DIR), *filter(None, [os.environ.get("PYTHONPATH")])]
        ),
        "SER_CONTRACT_PROBE_LOG": str(watch.probe),
        "SER_CONTRACT_COUNT_CLASS": COUNTED_CLASS,
        "SER_CONTRACT_COUNT_PAYLOAD": payload_sha256,
        "SER_CONTRACT_ONNX": onnx_observation,
        "SER_CONTRACT_DENY_WRITES": "1" if deny_writes else "",
        "TMPDIR": str(quiet_dir),
        "XDG_CACHE_HOME": str(watch.cache_home),
    }
    saved_env = {name: os.environ.get(name) for name in probe_env}
    saved_cwd = os.getcwd()
    sys.stdout.flush()
    sys.stderr.flush()
    saved_fds = (os.dup(1), os.dup(2))
    tap_fd = os.open(watch.tap, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.dup2(tap_fd, 1)
        os.dup2(tap_fd, 2)
        os.environ.update(probe_env)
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
    model_path: Path,
    config: AnalysisConfig,
    settings: AppConfig | None = None,
    *,
    legacy: bool = False,
    profile: Literal["fast", "medium"] = "fast",
    expected_sha256: str | None = None,
) -> PendingLoad:
    """Starts ``UtteranceAnalyzer.load`` in a thread; returns once its worker exists, or
    once ``load`` ended without one (``finish_load`` then raises its error).

    ``ready_ns`` is ``time.monotonic_ns()`` as soon as ``load`` returned.
    """
    before = worker_pids()
    pending = PendingLoad(threading.Thread(target=lambda: None), [], [], 0)

    def run() -> None:
        try:
            analyzer = UtteranceAnalyzer.load(
                profile=profile,
                expected_sha256=expected_sha256,
                model_path=model_path,
                allow_legacy_baseline=legacy,
                config=config,
                settings=settings,
            )
            pending.ready_ns = time.monotonic_ns()
            pending.result.append(analyzer)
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
        return pending
    raise AssertionError("the analysis worker was not spawned")


def finish_load(pending: PendingLoad) -> UtteranceAnalyzer:
    pending.thread.join(SPAWN_WAIT_S)
    if pending.thread.is_alive():
        raise AssertionError(f"the analyser did not load within {SPAWN_WAIT_S} s")
    if pending.errors:
        raise pending.errors[0]
    return pending.result[0]


class CallerDeserialisations:
    """Counts, in this process, unpickler resolutions of ``COUNTED_CLASS`` and
    ``json.loads`` calls on one weights payload, while active.

    Audit hooks cannot be removed, so ``close`` leaves the hook idle and puts the
    original ``json.loads`` back.
    """

    def __init__(self, payload_sha256: str) -> None:
        self.classes = 0
        self.payloads = 0
        self._active = True
        self._loads = json.loads
        loads = self._loads

        def counting_loads(
            text: str | bytes | bytearray, *args: object, **kwargs: object
        ) -> object:
            data = text.encode() if isinstance(text, str) else bytes(text)
            if self._active and hashlib.sha256(data).hexdigest() == payload_sha256:
                self.payloads += 1
            return loads(text, *args, **kwargs)  # type: ignore[arg-type]

        def hook(event: str, args: tuple[object, ...]) -> None:
            if self._active and event == "pickle.find_class":
                if f"{args[0]}:{args[1]}" == COUNTED_CLASS:
                    self.classes += 1

        sys.addaudithook(hook)
        json.loads = counting_loads  # type: ignore[assignment]

    def close(self) -> None:
        self._active = False
        json.loads = self._loads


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
    env = {key: value for key, value in os.environ.items() if not key.startswith("SER_CONTRACT_")}
    if str(PROBE_DIR) in env.get("PYTHONPATH", ""):
        env.pop("PYTHONPATH")
    return env


def probe_environment(probe: Path) -> dict[str, str]:
    """``clean_environment`` plus the probe, for the ``ser`` command and the worker it
    spawns; both append to ``probe``."""
    env = clean_environment()
    env["PYTHONPATH"] = os.pathsep.join([str(PROBE_DIR), *filter(None, [env.get("PYTHONPATH")])])
    env["SER_CONTRACT_PROBE_LOG"] = str(probe)
    return env


def write_manifest(path: Path, rows: Sequence[Mapping[str, str]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def batch_rows(path: Path, *, profile: str = "fast") -> list[tuple[str, Mapping[str, object]]]:
    """``(id, record)`` for each output row of ``ser analyze``.

    Medium rows also include the profile. Every record must validate against the published schema.
    """
    keys = {"id", "record"} if profile == "fast" else {"id", "record", "profile"}
    rows: list[tuple[str, Mapping[str, object]]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        assert isinstance(row, dict) and set(row) == keys, f"row {number}: {row}"
        assert row.get("profile", "fast") == profile, f"row {number}: {row}"
        record = row["record"]
        assert isinstance(record, dict) and schema_errors(record) == [], f"row {number}: {row}"
        rows.append((str(row["id"]), record))
    return rows
