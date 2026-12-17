"""Persistent worker process that holds one loaded model (ADR 0001, D3).

Reused from ``ser._internal.runtime``: the spawn context of the fast public boundary
and ``worker_lifecycle.terminate_worker_process``, on the supervisor thread only. Not
reused: the blocking ``recv_worker_message`` (a caller's wait must be bounded), the
per-call setup/compute handshake (one process per call breaks load-once), and the
thread-based ``run_with_timeout`` (it cannot stop native code).
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
import shutil
import signal
import sys
import tempfile
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from queue import SimpleQueue
from threading import Condition, Thread
from typing import Literal

from threadpoolctl import threadpool_limits

from ser._internal.analysis import cache_policy
from ser._internal.analysis.backend import AnalysisBackend, BackendLoader, BackendLoadRequest
from ser._internal.analysis.errors import (
    AnalysisClosedError,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    _BackendExtraRequired,
    _MediumOnnxRefused,
)
from ser._internal.analysis.pipeline import (
    AnalysisJob,
    PipelineOutcome,
    analysis_deadline_s,
    run_pipeline,
)
from ser._internal.runtime.worker_lifecycle import terminate_worker_process
from ser._internal.utils.numerical import silence_fnv_hashing_warning
from ser.runtime.contracts import MAX_WORKER_START_TIMEOUT_S, AnalysisConfig

_LOGGER = logging.getLogger(__name__)
_JOB_ALARM_GRACE_S = 1
_MAX_JOB_ALARM_S = 2**31 - 1  # signal.alarm takes a signed C int.
_GLIBC_M_TRIM_THRESHOLD = -1
_GLIBC_M_MMAP_THRESHOLD = -3
_GLIBC_M_ARENA_MAX = -8
_WORKER_GLIBC_MMAP_THRESHOLD_BYTES = 131_072
_WORKER_GLIBC_TRIM_THRESHOLD_BYTES = 131_072
_WORKER_GLIBC_ARENA_MAX = 2

type WorkerState = Literal["starting", "ready", "busy", "restarting", "failed", "closing", "closed"]


@dataclass(frozen=True)
class WorkerSettings:
    """Process settings applied in the child before the loader runs.

    The child also hides every GPU; analysis is CPU-only.
    """

    max_threads: int
    nice: int
    start_timeout_s: float


@dataclass(frozen=True)
class WorkerEvent:
    """One message from the child about the job in flight.

    ``ready``: started; ``notices`` says why a compile-cache location was not used.
    ``refused``: not started; ``notices`` carries the public startup refusal.
    ``source``: the source duration and rate, sent as soon as the child knows them.
    ``features``: decode, conversion and extraction finished. ``outcome``: the result.
    """

    kind: Literal["ready", "refused", "nonconforming", "started", "source", "features", "outcome"]
    duration_s: float | None = None
    input_sample_rate_hz: int | None = None
    outcome: PipelineOutcome | None = None
    stage_started_ns: int | None = None
    features_ms: int = 0
    received_at: float | None = None
    notices: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Work:
    job: AnalysisJob
    entry: float
    deadline: float
    config: AnalysisConfig


def _exit_on_parent_death(parent_sentinel: int) -> None:
    from multiprocessing.connection import wait

    wait([parent_sentinel])
    os._exit(1)


def _arm_linux_parent_death(expected_parent_pid: int) -> None:
    import ctypes

    # The pipe watcher cannot run while native code holds the interpreter lock.
    pr_set_pdeathsig = 1
    if ctypes.CDLL(None).prctl(pr_set_pdeathsig, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError("Could not arm the Linux worker parent-death signal.")
    if os.getppid() != expected_parent_pid:
        os._exit(1)


def _configure_linux_glibc_allocator() -> None:
    """Pins glibc worker malloc thresholds so large transient buffers use mmap/munmap.

    Runs strictly inside the spawned worker child process before model or ONNX session
    loading (never inline), preventing glibc's dynamic mmap-threshold escalation from
    trapping large transient startup allocations on the brk heap.
    """
    if sys.platform != "linux":
        return
    try:
        libc_version = os.confstr("CS_GNU_LIBC_VERSION")
        if not libc_version or not libc_version.startswith("glibc "):
            return
        import ctypes

        mallopt = ctypes.CDLL(None).mallopt
        if hasattr(mallopt, "argtypes"):
            mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
            mallopt.restype = ctypes.c_int
        mallopt(_GLIBC_M_MMAP_THRESHOLD, _WORKER_GLIBC_MMAP_THRESHOLD_BYTES)
        mallopt(_GLIBC_M_TRIM_THRESHOLD, _WORKER_GLIBC_TRIM_THRESHOLD_BYTES)
        mallopt(_GLIBC_M_ARENA_MAX, _WORKER_GLIBC_ARENA_MAX)
    except (AttributeError, OSError, ValueError):
        return


def _worker_main(
    connection: Connection,
    request: BackendLoadRequest,
    loader: BackendLoader,
    settings: WorkerSettings,
    start_deadline: float,
) -> None:
    silence_fnv_hashing_warning()
    sys.dont_write_bytecode = True
    try:
        parent = mp.parent_process()
        if parent is not None:
            # Spawn supplies a dedicated parent pipe, separate from the work connection.
            Thread(target=_exit_on_parent_death, args=(parent.sentinel,), daemon=True).start()
            if sys.platform == "linux" and parent.pid is not None:
                _arm_linux_parent_death(parent.pid)
        _configure_linux_glibc_allocator()
        threads = str(settings.max_threads)
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        ):
            os.environ[key] = threads
        if request.device == "cpu":
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "GPU_DEVICE_ORDINAL",
                "ZE_AFFINITY_MASK",
            ):
                os.environ[key] = ""
        if hasattr(os, "nice"):
            current_nice = os.nice(0)
            os.nice(max(0, settings.nice - current_nice))
        if hasattr(signal, "alarm"):
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
        with threadpool_limits(limits=settings.max_threads):
            try:
                compile_cache = _place_compile_cache()
            except cache_policy.UnsupportedCompiler as error:
                connection.send(WorkerEvent("refused", notices=(str(error),)))
                return
            cache_policy.disable_audio_cache(os.environ)
            try:
                backend = loader(replace(request, compile_cache_root=compile_cache.root))
            except _BackendExtraRequired as error:
                connection.send(WorkerEvent("refused", notices=(error.public_message,)))
                return
            except AnalysisModelNotConformingError as error:
                connection.send(WorkerEvent("nonconforming", notices=(str(error),)))
                return
            except _MediumOnnxRefused as error:
                connection.send(WorkerEvent("refused", notices=(str(error),)))
                return
            try:
                warm_up = getattr(backend, "warm_up", None)
                if callable(warm_up):
                    with ExitStack() as startup:
                        if (
                            request.artifact_format == "safe"
                            and request.manifest.identity.profile == "fast"
                        ):
                            from ser._internal.utils.dsp import defer_unused_fast_kernels

                            startup.enter_context(defer_unused_fast_kernels())
                        warm_up(deadline_monotonic_s=start_deadline)
                connection.send(WorkerEvent("ready", notices=compile_cache.notices()))
                while (work := connection.recv()) is not None:
                    if not isinstance(work, _Work):
                        return
                    _run_work(connection, backend, request.manifest.identity.labels, work)
            finally:
                backend.close()
    except (Exception, KeyboardInterrupt):
        _LOGGER.debug("Analysis worker ended before completing its operation.")
    finally:
        connection.close()


def _place_compile_cache() -> cache_policy.CompileCache:
    """Reads and keeps compiled code only where the trust decision allows (ADR 0001, D3).

    Its notices, for the parent to log, say why a location or a file was not used. Runs
    before the loader, so before the analyser's own numba code is imported.
    """
    compile_cache = cache_policy.compile_cache(os.environ)
    cache_policy.install(compile_cache)
    return compile_cache


def _run_work(
    connection: Connection,
    backend: AnalysisBackend,
    labels: tuple[str, ...],
    work: _Work,
) -> None:
    deadline = work.deadline
    alarm = getattr(signal, "alarm", None)

    def arm_alarm() -> None:
        if alarm is not None:
            remaining = max(0.0, deadline - time.monotonic())
            seconds = math.ceil(remaining) + _JOB_ALARM_GRACE_S
            alarm(seconds if seconds <= _MAX_JOB_ALARM_S else 0)

    def report_source(duration: float, rate: int) -> None:
        nonlocal deadline
        if time.monotonic() < deadline:
            deadline = work.entry + analysis_deadline_s(work.config, duration)
            arm_alarm()
        connection.send(WorkerEvent("source", duration_s=duration, input_sample_rate_hz=rate))

    def report_features(features_ms: int, predict_ns: int) -> None:
        connection.send(
            WorkerEvent("features", features_ms=features_ms, stage_started_ns=predict_ns)
        )

    arm_alarm()
    try:
        if time.monotonic() < deadline:
            connection.send(WorkerEvent("started", stage_started_ns=time.monotonic_ns()))
        result = run_pipeline(
            backend,
            work.job,
            work.config,
            deadline_monotonic_s=lambda: deadline,
            report_duration=report_source,
            labels=labels,
            report_features=report_features,
        )
        connection.send(WorkerEvent("outcome", outcome=result))
    finally:
        if alarm is not None:
            alarm(0)


class AnalysisWorker:
    """Handle on one spawned child that runs one job at a time; nothing here blocks
    longer than the time it is given."""

    def __init__(self, process: BaseProcess, connection: Connection) -> None:
        self._process = process
        self._connection = connection
        self._inbox = Condition()
        self._events: deque[WorkerEvent] = deque()
        self._outbox: SimpleQueue[_Work | None] = SimpleQueue()
        self._disconnected = False
        self._notify: Callable[[], None] = lambda: None
        self._reader = Thread(target=self._receive, daemon=True, name="ser-analysis-receive")
        self._writer = Thread(target=self._send, daemon=True, name="ser-analysis-send")
        self._reader.start()
        self._writer.start()

    def notify_on_event(self, notify: Callable[[], None]) -> None:
        self._notify = notify

    def _receive(self) -> None:
        try:
            while True:
                message = self._connection.recv()
                if not isinstance(message, WorkerEvent):
                    break
                with self._inbox:
                    self._events.append(replace(message, received_at=time.monotonic()))
                    self._inbox.notify_all()
                self._notify()
        except (EOFError, OSError):
            pass
        finally:
            self._disconnect()

    def _send(self) -> None:
        try:
            while True:
                work = self._outbox.get()
                self._connection.send(work)
                if work is None:
                    return
        except (EOFError, OSError, ValueError):
            self._disconnect()

    def _disconnect(self) -> None:
        with self._inbox:
            self._disconnected = True
            self._inbox.notify_all()
        self._notify()

    def submit(self, job: _Work) -> None:
        """Sends a job to the idle child; path decoding happens in the child."""
        self._outbox.put(job)

    def next_event(self, *, until_monotonic_s: float) -> WorkerEvent | None:
        """Waits on the pipe until ``until_monotonic_s``; ``None`` if nothing arrived.

        The reader owns blocking receives, including partial messages; this wait
        only sees fully received messages and never touches the pipe.
        """
        with self._inbox:
            while not self._events and not self._disconnected:
                remaining = until_monotonic_s - time.monotonic()
                if remaining <= 0:
                    break
                self._inbox.wait(timeout=remaining)
            return self._events.popleft() if self._events else None

    @property
    def alive(self) -> bool:
        """False once the child was killed or exited."""
        with self._inbox:
            return not self._disconnected and self._process.exitcode is None

    def kill(self) -> None:
        """Sends SIGKILL and returns at once; reaping is the supervisor's."""
        if self._process.exitcode is None:
            self._process.kill()

    def stop(self, *, graceful: bool) -> None:
        self._outbox.put(None)
        if graceful:
            self._process.join(timeout=0.1)
            if self._process.exitcode is None:
                terminate_worker_process(
                    process=self._process, terminate_grace_seconds=0.1, kill_grace_seconds=0.5
                )
        else:
            self.kill()
            self._process.join(timeout=0.5)
        self._connection.close()
        self._reader.join(timeout=0.5)
        self._writer.join(timeout=0.5)
        if self._process.exitcode is not None:
            self._process.close()


_NOT_READY = "The analysis worker did not become ready."
_FAILED_START_REAP_S = 5.0
START_TIMEOUT_MESSAGE = (
    "The analysis worker did not become ready within worker_start_timeout_s. A first start"
    " compiles the feature code: prepare the compile cache once with one worker load at"
    " deployment into a private, persistent NUMBA_CACHE_DIR, or raise"
    " AnalysisConfig.worker_start_timeout_s."
)


def start_worker(
    request: BackendLoadRequest,
    loader: BackendLoader,
    settings: WorkerSettings,
) -> AnalysisWorker:
    """Spawns a child, applies ``settings``, and loads the backend once.

    Raises ``AnalysisModelLoadError`` if the child does not report ready within
    ``settings.start_timeout_s``.
    """
    deadline = time.monotonic() + settings.start_timeout_s
    staging: str | None = None
    if request.encoder_runtime is not None:
        from ser._internal.repr.onnx_xlsr import staging_root

        # Owned here: a child killed at its start deadline cannot remove its staged graph.
        staging = tempfile.mkdtemp(prefix="ser-onnx-worker-", dir=staging_root())
        request = replace(request, onnx_staging_dir=staging)
    try:
        return _start_worker(request, loader, settings, deadline)
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _start_worker(
    request: BackendLoadRequest,
    loader: BackendLoader,
    settings: WorkerSettings,
    deadline: float,
) -> AnalysisWorker:
    with ExitStack() as cleanup:
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        cleanup.callback(parent.close)
        with child:
            process = context.Process(
                target=_worker_main, args=(child, request, loader, settings, deadline), daemon=True
            )
            process.start()
        cleanup.callback(_kill_failed_start, process)
        worker = AnalysisWorker(process, parent)
        cleanup.pop_all()
        started = False
        try:
            ready = worker.next_event(until_monotonic_s=deadline)
            started = (
                ready is not None
                and ready.kind == "ready"
                and ready.received_at is not None
                and ready.received_at < deadline
            )
            if started:
                assert ready is not None
                for notice in ready.notices:
                    _LOGGER.warning(notice)
                return worker
            if ready is not None and ready.kind == "refused" and ready.notices:
                raise AnalysisModelLoadError(ready.notices[0]) from None
            if ready is not None and ready.kind == "nonconforming" and ready.notices:
                raise AnalysisModelNotConformingError(ready.notices[0]) from None
            late = ready is not None and ready.received_at is not None
            if late or time.monotonic() >= deadline:
                raise AnalysisModelLoadError(START_TIMEOUT_MESSAGE) from None
            raise AnalysisModelLoadError(_NOT_READY) from None
        finally:
            if not started:
                worker.stop(graceful=False)


def _kill_failed_start(process: BaseProcess) -> None:
    if process.is_alive():
        process.kill()
    process.join(timeout=0.5)
    if not process.is_alive():
        process.close()


@dataclass(eq=False)
class _Pending:
    work: _Work
    duration: float | None
    rate: int | None
    features_started_ns: int | None = None
    predict_started_ns: int | None = None
    features_ms: int = 0
    result: PipelineOutcome | None = None
    closed: bool = False

    def interrupted(
        self, status: Literal["timeout", "model_error"], end_ns: int
    ) -> PipelineOutcome:
        def elapsed(start_ns: int | None) -> int:
            return 0 if start_ns is None else max(0, (end_ns - start_ns) // 1_000_000)

        return PipelineOutcome(
            status,
            None,
            self.duration,
            self.rate,
            (
                self.features_ms
                if self.predict_started_ns is not None
                else elapsed(self.features_started_ns)
            ),
            elapsed(self.predict_started_ns),
        )


class WorkerSupervisor:
    """Owns one analyser's worker, its state and its restarts (ADR 0001, D3).

    Transitions:

    ============  ==================================================  ============
    From          Event                                               To
    ============  ==================================================  ============
    starting      child ready (``load`` returns)                      ready
    starting      start fails or exceeds ``worker_start_timeout_s``   (``load`` raises)
    ready         next call admitted, child alive                     busy
    ready         next call admitted, child died while idle           restarting
    busy          outcome fully received before the deadline          ready
    busy          deadline passed: call returns ``timeout``           restarting
    busy          child died: call returns ``model_error``            restarting
    restarting    child ready                                         ready
    restarting    start fails or exceeds ``worker_start_timeout_s``   failed
    failed        next call admitted: one new start attempt           restarting
    any open      ``close()`` begins                                  closing
    closing       in-flight call ended, child stopped                 closed
    ============  ==================================================  ============

    Calls are admitted in arrival order. A call waiting on ``restarting`` gets its
    result if the child comes back, ``timeout`` if its own deadline passes first,
    and ``model_error`` if that start fails. A failed start with nobody waiting
    leaves ``failed``. Kill, reap and restart run on the supervisor's own thread,
    never on a caller's. ``clock`` is injectable for tests.
    """

    def __init__(
        self,
        request: BackendLoadRequest,
        loader: BackendLoader,
        settings: WorkerSettings,
        *,
        clock: Callable[[], float] = time.monotonic,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._request = request
        self._loader = loader
        self._settings = settings
        self._clock = clock
        self._clock_ns = clock_ns
        self._condition = Condition()
        self._state: WorkerState = "starting"
        self._closing = False
        self._worker: AnalysisWorker | None = None
        self._start_error = _NOT_READY
        self._start_refusal: type[AnalysisModelLoadError] = AnalysisModelLoadError
        self._active: _Pending | None = None
        self._queued: deque[_Pending] = deque()
        self._thread = Thread(target=self._supervise, daemon=True, name="ser-analysis-supervisor")
        self._thread.start()
        with self._condition:
            ready = self._condition.wait_for(
                lambda: self._state != "starting", timeout=settings.start_timeout_s
            )
            if ready and self.state == "ready":
                return
            message = self._start_error if ready else START_TIMEOUT_MESSAGE
            refusal = self._start_refusal if ready else AnalysisModelLoadError
            self._closing = True
            self._state = "closing"
            self._condition.notify_all()
        # Lets the failed start reap its child and remove the child's staged files.
        self._thread.join(timeout=_FAILED_START_REAP_S)
        raise refusal(message) from None

    @property
    def state(self) -> WorkerState:
        with self._condition:
            return self._state

    def check_open(self) -> None:
        with self._condition:
            if self._closing:
                raise AnalysisClosedError("The analyzer is closed.") from None

    def _wake(self) -> None:
        with self._condition:
            self._condition.notify_all()

    def run(
        self,
        job: AnalysisJob,
        *,
        entry_monotonic_s: float,
        known_duration_s: float | None,
        config: AnalysisConfig,
    ) -> PipelineOutcome:
        """Queues the job and waits for its outcome or its deadline, whichever is first.

        The deadline starts from ``known_duration_s`` when given (array input);
        otherwise from ``timeout_floor_s``, extended once when a ``source`` event
        brings the duration. Raises ``AnalysisClosedError`` if ``close()`` began
        before the job started.
        """
        pending = _Pending(
            _Work(
                job,
                entry_monotonic_s,
                entry_monotonic_s + analysis_deadline_s(config, known_duration_s),
                config,
            ),
            known_duration_s,
            job.sample_rate_hz,
        )
        with self._condition:
            self.check_open()
            self._queued.append(pending)
            self._condition.notify_all()
            while True:
                if pending.closed:
                    raise AnalysisClosedError("The analyzer is closed.") from None
                if self._active is pending:
                    self._drain_events()
                if pending.result is not None:
                    return pending.result
                remaining = pending.work.deadline - self._clock()
                if remaining <= 0:
                    pending.result = pending.interrupted("timeout", self._clock_ns())
                    if self._active is not pending:
                        self._queued.remove(pending)
                    self._condition.notify_all()
                    return pending.result
                # Long jobs can exceed a native wait. Recheck the same deadline on wake.
                self._condition.wait(timeout=min(remaining, MAX_WORKER_START_TIMEOUT_S))

    def _drain_events(self) -> None:
        pending = self._active
        worker = self._worker
        if pending is None or worker is None or pending.result is not None:
            return
        while (event := worker.next_event(until_monotonic_s=time.monotonic())) is not None:
            received = event.received_at if event.received_at is not None else self._clock()
            if received >= pending.work.deadline:
                break
            if event.kind == "started":
                pending.features_started_ns = event.stage_started_ns
            elif event.kind == "source" and event.duration_s is not None:
                pending.duration, pending.rate = event.duration_s, event.input_sample_rate_hz
                pending.work = replace(
                    pending.work,
                    deadline=pending.work.entry
                    + analysis_deadline_s(pending.work.config, event.duration_s),
                )
            elif event.kind == "features":
                pending.features_ms = event.features_ms
                pending.predict_started_ns = event.stage_started_ns
            elif event.kind == "outcome" and event.outcome is not None:
                pending.result = event.outcome
                if not self._closing and pending.result.status != "timeout":
                    self._state = "ready"
                self._condition.notify_all()
                return

    def _start(self, *, first: bool) -> None:
        worker: AnalysisWorker | None = None
        try:
            worker = start_worker(self._request, self._loader, self._settings)
            worker.notify_on_event(self._wake)
        except Exception as error:
            if isinstance(error, AnalysisModelLoadError):
                self._start_error = str(error)
                if isinstance(error, AnalysisModelNotConformingError):
                    self._start_refusal = AnalysisModelNotConformingError
            if worker is not None:
                worker.stop(graceful=False)
            if not first:
                _LOGGER.warning("Analysis worker restart failed.")
            with self._condition:
                if not self._closing:
                    self._state = "failed"
                while self._queued:
                    pending = self._queued.popleft()
                    now = self._clock()
                    if now >= pending.work.deadline:
                        pending.result = pending.interrupted("timeout", self._clock_ns())
                    else:
                        pending.result = pending.interrupted("model_error", self._clock_ns())
                self._condition.notify_all()
        else:
            with self._condition:
                self._worker = worker
                if not self._closing:
                    self._state = "ready"
                self._condition.notify_all()

    def _supervise(self) -> None:
        self._start(first=True)
        while True:
            with self._condition:
                self._drain_events()
                worker, pending = self._worker, self._active
                now = self._clock()
                reason: str | None
                if pending is not None:
                    assert worker is not None
                    dead = not worker.alive
                    if pending.result is None:
                        if now >= pending.work.deadline:
                            pending.result = pending.interrupted("timeout", self._clock_ns())
                        elif dead:
                            pending.result = pending.interrupted("model_error", self._clock_ns())
                        else:
                            self._condition.wait(
                                timeout=min(pending.work.deadline - now, MAX_WORKER_START_TIMEOUT_S)
                            )
                            continue
                    self._active = None
                    self._condition.notify_all()
                    evict = pending.result.status == "timeout" or dead
                    if not evict:
                        if not self._closing:
                            self._state = "ready"
                        continue
                    reason = "died" if dead else "was evicted"
                elif self._closing:
                    break
                elif not self._queued:
                    self._condition.wait()
                    continue
                elif now >= self._queued[0].work.deadline:
                    expired = self._queued.popleft()
                    expired.result = expired.interrupted("timeout", self._clock_ns())
                    self._condition.notify_all()
                    continue
                elif worker is not None and worker.alive:
                    self._active = self._queued.popleft()
                    self._state = "busy"
                    worker.submit(self._active.work)
                    continue
                else:
                    reason = "died" if worker is not None else None
                self._worker = None
                if not self._closing:
                    self._state = "restarting"
            if reason is not None:
                _LOGGER.warning("Analysis worker %s.", reason)
            if worker is not None:
                worker.stop(graceful=False)
            with self._condition:
                if self._closing:
                    break
            self._start(first=False)
        if self._worker is not None:
            self._worker.stop(graceful=True)
        with self._condition:
            self._worker = None
            self._state = "closed"
            self._condition.notify_all()

    def close(self) -> None:
        """Refuses queued and new calls, lets the call in flight end, stops the child.

        Idempotent.
        """
        self.close_nowait()
        self._thread.join()

    def close_nowait(self) -> None:
        """Ask the supervisor to stop without joining it on the caller's thread."""
        with self._condition:
            if not self._closing:
                self._closing = True
                self._state = "closing"
                while self._queued:
                    self._queued.popleft().closed = True
                self._condition.notify_all()


__all__ = [
    "AnalysisWorker",
    "WorkerEvent",
    "WorkerSettings",
    "WorkerState",
    "WorkerSupervisor",
    "start_worker",
]
