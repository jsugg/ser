"""Observer for analysis worker processes, active only when the contract suite asks.

The contract suite puts this directory on ``PYTHONPATH`` while an analyser spawns its
worker and sets ``SER_CONTRACT_PROBE_LOG`` to a file it owns. In that worker this
module then writes one line per observation, ``KIND PID ...``:

- ``LOG``: every log record, SER's at every level; WARNING and above also go to
  stderr as Python's last-resort handler would write them;
- ``VIOLATION``: a file write or network use;
- ``READ``: a ``.wav`` path opened for reading, as the SHA-256 of the path, so the
  path itself never reaches the log;
- ``FIND_CLASS``: the unpickler resolving the class ``SER_CONTRACT_COUNT_CLASS``
  (``module:name``), once per model deserialisation;
- ``AUDIT``: an audit event of the suite's own stand-ins (``ser.contract.*``).

The probe file is opened before the audit hook is installed, so the probe's own
writes are not counted. Without the variable this module does nothing.
"""

from __future__ import annotations

import hashlib
import logging
import os
import stat
import sys

_PROBE_LOG = os.environ.pop("SER_CONTRACT_PROBE_LOG", "")
_COUNTED_CLASS = os.environ.pop("SER_CONTRACT_COUNT_CLASS", "")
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
    pid = os.getpid()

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
                sink.write(f"VIOLATION {pid} open-for-write {path!r}\n")
            elif not writing and isinstance(path, (str, bytes)):
                name = os.fsencode(path)
                if name.lower().endswith(b".wav"):
                    sink.write(f"READ {pid} {hashlib.sha256(name).hexdigest()}\n")
        elif event == "pickle.find_class":
            if f"{args[0]}:{args[1]}" == _COUNTED_CLASS:
                sink.write(f"FIND_CLASS {pid} {_COUNTED_CLASS}\n")
        elif event.startswith("ser.contract."):
            sink.write(f"AUDIT {pid} {event}\n")
        elif event in _WRITE_EVENTS or event in _NETWORK_EVENTS:
            sink.write(f"VIOLATION {pid} {event}\n")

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
    sink.write(f"START {pid}\n")


if _PROBE_LOG:
    _install(_PROBE_LOG)
