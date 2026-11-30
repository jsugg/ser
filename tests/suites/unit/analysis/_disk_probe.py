"""A fresh-interpreter file-system observer for the start-up and cache tests (ADR 0001, D14).

``PROBE`` is a ``sitecustomize`` module. Put its directory on ``PYTHONPATH`` and set
``SER_PROBE_LOG``: in that interpreter and in every worker it spawns, an audit hook logs
each file write made through Python with a system-wide monotonic time, and refuses with
``EACCES``, as a read-only file system would, each one outside ``SER_PROBE_ALLOW``.
Opens for reading below ``SER_PROBE_READS`` are logged too.
It does not see native writes (``/dev/shm``, mapped pages); the tests list their own
directories as well, which catches a write there by any means.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PROBE = r"""
import errno, json, os, sys, time

_LOG = os.environ.get("SER_PROBE_LOG")
_ALLOW = tuple(p for p in os.environ.get("SER_PROBE_ALLOW", "").split(os.pathsep) if p)
_READS = tuple(p for p in os.environ.get("SER_PROBE_READS", "").split(os.pathsep) if p)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_EVENTS = {"os.mkdir", "os.remove", "os.rename", "os.rmdir", "os.link", "os.symlink",
           "os.truncate"}


def _record(entry):
    entry["pid"] = os.getpid()
    entry["t"] = time.monotonic_ns()
    os.write(_FD, (json.dumps(entry) + "\n").encode())


def mark(name):
    _record({"mark": name})


def _under(path, roots):
    return any(path == root or path.startswith(root + os.sep) for root in roots)


def _allowed(path):
    return _under(path, _ALLOW)


def _hook(event, args):
    if event == "open":
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & _WRITE_FLAGS
        )
        if isinstance(path, int):
            return
        if not writing:
            absolute = os.path.abspath(os.fsdecode(path))
            if _under(absolute, _READS):
                _record({"read": absolute})
            return
        paths = [path]
    elif event in _EVENTS:
        paths = [a for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))]
    else:
        return
    paths = [os.path.abspath(os.fsdecode(p)) for p in paths]
    if paths == [os.devnull]:
        return
    refused = not all(_allowed(p) for p in paths)
    _record({"event": event, "paths": paths, "refused": refused})
    if refused:
        raise PermissionError(errno.EACCES, "refused by the start-up probe", paths[0])


if _LOG:
    _FD = os.open(_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    sys.addaudithook(_hook)
"""


def tree(root: Path) -> list[str]:
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def under(path: str, root: Path) -> bool:
    return path == str(root) or path.startswith(str(root) + os.sep)


def read_log(log: Path) -> list[dict[str, object]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]
