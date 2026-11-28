"""Observer for analysis worker processes, active only when the contract suite asks.

The contract suite puts this directory on ``PYTHONPATH`` while an analyser spawns its
worker and sets ``SER_CONTRACT_PROBE_LOG`` to a file it owns. In that worker this
module then:

- records every log record, SER's at every level, to the probe file, and writes
  WARNING and above to stderr as Python's last-resort handler would;
- records file writes and network use as ``VIOLATION`` lines.

The probe file is opened before the audit hook is installed, so the probe's own
writes are not counted. Without the variable this module does nothing.
"""

from __future__ import annotations

import logging
import os
import stat
import sys

_PROBE_LOG = os.environ.pop("SER_CONTRACT_PROBE_LOG", "")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_WRITE_EVENTS = frozenset(
    {"os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.truncate", "os.link", "os.symlink"}
)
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

    def audit(event: str, args: tuple[object, ...]) -> None:
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int):
                try:
                    if not stat.S_ISREG(os.fstat(path).st_mode):
                        return
                except OSError:
                    return
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & _WRITE_FLAGS
            )
            if writing and path != os.devnull:
                sink.write(f"VIOLATION open-for-write {path!r}\n")
        elif event in _WRITE_EVENTS or event in _NETWORK_EVENTS:
            sink.write(f"VIOLATION {event}\n")

    recorder = logging.StreamHandler(sink)
    recorder.setLevel(logging.DEBUG)
    recorder.setFormatter(logging.Formatter("LOG %(levelname)s %(name)s %(message)s"))
    last_resort = logging.StreamHandler(sys.stderr)
    last_resort.setLevel(logging.WARNING)
    root = logging.getLogger()
    root.addHandler(recorder)
    root.addHandler(last_resort)
    logging.getLogger("ser").setLevel(logging.DEBUG)
    sys.addaudithook(audit)
    sink.write(f"START {os.getpid()}\n")


if _PROBE_LOG:
    _install(_PROBE_LOG)
