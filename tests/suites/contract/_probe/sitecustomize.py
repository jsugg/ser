"""Observer for analysis worker processes, active only when the contract suite asks.

The contract suite puts this directory on ``PYTHONPATH`` while a process it watches
starts (an analysis worker, or the ``ser`` command and its worker) and sets
``SER_CONTRACT_PROBE_LOG`` to a file it owns. In that process this module then writes
one line per observation, ``KIND PID ...``:

- ``LOG``: every log record, SER's at every level; WARNING and above also go to
  stderr as Python's last-resort handler would write them;
- ``VIOLATION PID NS EVENT PATH``: a file write or network use, at
  ``time.monotonic_ns()`` ``NS``;
- ``READ``: a ``.wav`` path opened for reading, as the SHA-256 of the path, so the
  path itself never reaches the log;
- ``FIND_CLASS``: the unpickler resolving the class ``SER_CONTRACT_COUNT_CLASS``
  (``module:name``), once per deserialisation of a legacy model of that class;
- ``DECODE``: ``json.loads`` given the weights payload whose SHA-256 is
  ``SER_CONTRACT_COUNT_PAYLOAD``, once per deserialisation of a data-only model;
- ``AUDIT``: an audit event of the suite's own stand-ins (``ser.contract.*``);
- ``MEASURED PID HOST DATA_FILE``: coverage measurement is active in this process
  (``coverage.Coverage.current()`` returns a started instance; ``DATA_FILE`` is its
  ``config.data_file``, ``HOST`` the host name as coverage puts it in its file names),
  reported once, at the first audit event after it started.

With ``SER_CONTRACT_DENY_WRITES=1`` every file write is also refused with
``EACCES``, as on a read-only file system. The probe file is opened before the
audit hook is installed, so the probe's own writes are not counted.
``SER_CONTRACT_SPAWN_GRAPH`` marks the first opening of that graph in the worker
and records subsequent Python audit events for child process creation. Native
process creation without a Python audit event is outside this probe's view.
``SER_CONTRACT_ONNX_PIN`` (``[repo, revision, sha256, size]``) approves the suite's generated
graph as the default pin once ``ser._internal.repr.onnx_xlsr`` is imported, in any process that
starts with this directory on ``PYTHONPATH``. Without it and ``SER_CONTRACT_PROBE_LOG`` this
module does nothing.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import socket
import stat
import sys
import time

_PROBE_LOG = os.environ.get("SER_CONTRACT_PROBE_LOG", "")
_COUNTED_CLASS = os.environ.get("SER_CONTRACT_COUNT_CLASS", "")
_COUNTED_PAYLOAD = os.environ.get("SER_CONTRACT_COUNT_PAYLOAD", "")
_DENY_WRITES = os.environ.get("SER_CONTRACT_DENY_WRITES") == "1"
_ONNX_OBSERVATION = os.environ.get("SER_CONTRACT_ONNX", "")
_ONNX_GRAPH = os.fsencode(os.environ.get("SER_CONTRACT_SPAWN_GRAPH", ""))
_PROCESS_EVENTS = frozenset(
    {
        "os.fork",
        "os.forkpty",
        "os.posix_spawn",
        "os.system",
        "subprocess.Popen",
        "_posixsubprocess.fork_exec",
    }
)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_WRITE_EVENTS = frozenset(
    {"os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.truncate", "os.link", "os.symlink"}
)
_TWO_PATHS = frozenset({"os.rename", "os.link", "os.symlink"})
_NETWORK_EVENTS = frozenset(
    {
        "socket.connect",
        "socket.bind",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.sendto",
    }
)


def _install(probe_path: str) -> None:
    sink = open(probe_path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    pid = os.getpid()

    def write(event: str, target: object) -> None:
        sink.write(f"VIOLATION {pid} {time.monotonic_ns()} {event} {target!r}\n")
        if _DENY_WRITES:
            raise PermissionError(errno.EACCES, "denied by the contract probe", target)

    measured: list[bool] = []
    watch_graph = bool(_ONNX_GRAPH and "--multiprocessing-fork" in sys.orig_argv)
    graph_started = False

    def report_measurement() -> None:
        current = getattr(getattr(sys.modules["coverage"], "Coverage", None), "current", None)
        started = current() if callable(current) else None
        if started is not None:
            measured.append(True)
            host = socket.gethostname().replace(".", "_")
            data_file = getattr(getattr(started, "config", None), "data_file", None)
            sink.write(f"MEASURED {pid} {host} {data_file!r}\n")

    def audit(event: str, args: tuple[object, ...]) -> None:
        nonlocal graph_started
        if not measured and "coverage" in sys.modules:
            report_measurement()
        if graph_started and event in _PROCESS_EVENTS:
            sink.write(f"AUDIT {pid} ser.contract.graph_child {event}\n")
        if event == "open":
            path, mode, flags = args
            if (
                watch_graph
                and not graph_started
                and isinstance(path, (str, bytes))
                and os.fsencode(path) == _ONNX_GRAPH
            ):
                graph_started = True
                sink.write(f"AUDIT {pid} ser.contract.graph_start\n")
            if isinstance(path, int):
                try:
                    if not stat.S_ISREG(os.fstat(path).st_mode):
                        return
                    path = os.readlink(f"/proc/self/fd/{path}")
                except OSError:
                    return
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & _WRITE_FLAGS
            )
            if writing and path != os.devnull:
                write("open-for-write", path)
            elif not writing and isinstance(path, (str, bytes)):
                real = os.fsencode(os.path.realpath(os.fsencode(path)))
                if real.lower().endswith(b".wav"):
                    sink.write(f"READ {pid} {hashlib.sha256(real).hexdigest()}\n")
        elif event == "pickle.find_class":
            if f"{args[0]}:{args[1]}" == _COUNTED_CLASS:
                sink.write(f"FIND_CLASS {pid} {_COUNTED_CLASS}\n")
        elif event.startswith("ser.contract."):
            sink.write(f"AUDIT {pid} {event}\n")
        elif event in _WRITE_EVENTS:
            write(event, tuple(args[:2]) if event in _TWO_PATHS else args[0])
        elif event in _NETWORK_EVENTS:
            sink.write(f"VIOLATION {pid} {time.monotonic_ns()} {event} -\n")

    if _COUNTED_PAYLOAD:
        loads = json.loads

        def counting_loads(
            text: str | bytes | bytearray, *args: object, **kwargs: object
        ) -> object:
            data = text.encode() if isinstance(text, str) else bytes(text)
            if hashlib.sha256(data).hexdigest() == _COUNTED_PAYLOAD:
                sink.write(f"DECODE {pid} {time.monotonic_ns()}\n")
            return loads(text, *args, **kwargs)  # type: ignore[arg-type]

        json.loads = counting_loads  # type: ignore[assignment]

    recorder = logging.StreamHandler(sink)
    recorder.setLevel(logging.DEBUG)
    recorder.setFormatter(logging.Formatter("LOG %(process)d %(levelname)s %(name)s %(message)s"))
    last_resort = logging.StreamHandler(sys.stderr)
    last_resort.setLevel(logging.WARNING)
    root = logging.getLogger()
    root.addHandler(recorder)
    root.addHandler(last_resort)
    logging.getLogger("ser").setLevel(logging.DEBUG)
    sys.addaudithook(audit)
    sink.write(f"START {pid} {time.monotonic_ns()}\n")


if _PROBE_LOG:
    _install(_PROBE_LOG)


def _install_onnx_observation() -> None:
    import threading
    from typing import Any

    from ser._internal.runtime.onnx_runtime import import_onnxruntime

    onnxruntime: Any = import_onnxruntime()
    _session_type: Any = onnxruntime.InferenceSession

    class ObservedSession(_session_type):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            sys.audit("ser.contract.onnx_session")

        def run(self, output_names: Any, input_feed: Any, *args: Any, **kwargs: Any) -> Any:
            is_long_clip = isinstance(input_feed, dict) and (
                ("input_values" in input_feed and input_feed["input_values"].shape[-1] >= 64_000)
                or (
                    "input_features" in input_feed
                    and len(input_feed["input_features"].shape) >= 2
                    and input_feed["input_features"].shape[1] >= 400
                )
            )
            if _ONNX_OBSERVATION == "block" and is_long_clip:
                sys.audit("ser.contract.scoring")
                threading.Event().wait(60)
            return super().run(output_names, input_feed, *args, **kwargs)

    onnxruntime.InferenceSession = ObservedSession


if _PROBE_LOG and _ONNX_OBSERVATION and "--multiprocessing-fork" in sys.orig_argv:
    _install_onnx_observation()

_ONNX_PIN = os.environ.get("SER_CONTRACT_ONNX_PIN", "")
if _ONNX_PIN:
    import dataclasses
    import importlib.abc
    import importlib.util
    from collections.abc import Sequence
    from importlib.machinery import ModuleSpec
    from types import MappingProxyType, ModuleType

    _PIN_MODULE = "ser._internal.repr.onnx_xlsr"

    class _ApproveGeneratedGraph(importlib.abc.MetaPathFinder):
        """Rebinds the read-only pin table right after the module that owns it executes."""

        def find_spec(
            self,
            fullname: str,
            path: Sequence[str] | None,
            target: ModuleType | None = None,
        ) -> ModuleSpec | None:
            if fullname != _PIN_MODULE:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            loader = spec.loader
            execute = loader.exec_module

            def approve(module: ModuleType) -> None:
                execute(module)
                repo, revision, sha256, size = json.loads(_ONNX_PIN)
                table = vars(module)["PINNED_ONNX_GRAPHS"]
                key = (repo, revision)
                vars(module)["PINNED_ONNX_GRAPHS"] = MappingProxyType(
                    {**table, key: dataclasses.replace(table[key], sha256=sha256, size_bytes=size)}
                )

            loader.exec_module = approve  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _ApproveGeneratedGraph())
