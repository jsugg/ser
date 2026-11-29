"""U5 under coverage measurement: the write checks leave out the measurement's own writes,
and only those.

Coverage measurement started in a worker (``make test-cov``: coverage patches
``multiprocessing``, so every spawned worker starts it in its bootstrap) creates the
directory of its data file and later removes and renames its own per-process data file.
The probe reports ``MEASURED PID HOST DATA_FILE`` when ``coverage.Coverage.current()``
in the observed process returns a started instance; ``DATA_FILE`` is its
``config.data_file``. Only for that process, ``writes`` then leaves out an ``os.mkdir``
of exactly the data file's directory and an ``os.remove`` or ``os.rename`` whose every
path is the data file or that process's own per-process data file as coverage names it
(``DATA_FILE.HOST.pidPID.X??????x``, optionally followed by ``.H??????????h``).
"""

from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

from tests.suites.contract._support import (
    Write,
    probe_environment,
    probe_lines,
    writes,
)

PID = 4242
HOST = "build-host"
DATA_FILE = "/work/ser/.coverage"
OWN = f"{DATA_FILE}.{HOST}.pid{PID}.XaB3dEfx"
OWN_HASHED = f"{OWN}.HNQIp837rWOh"
MEASURED = f"MEASURED {PID} {HOST} {DATA_FILE!r}\n"


def _line(event: str, target: object) -> str:
    return f"VIOLATION {PID} 1 {event} {target!r}\n"


MEASUREMENT_WRITES = [
    _line("os.mkdir", "/work/ser"),
    _line("os.remove", OWN),
    _line("os.rename", (OWN, OWN_HASHED)),
    _line("os.remove", DATA_FILE),
]
OTHER_WRITES = [
    _line("open-for-write", "/work/ser/.coverage-notes"),
    _line("open-for-write", OWN),
    _line("os.remove", "/work/ser/notes.txt"),
    _line("os.remove", f"{DATA_FILE}.{HOST}.pid4243.XaB3dEfx"),
    _line("os.remove", f"{DATA_FILE}.other-host.pid{PID}.XaB3dEfx"),
    _line("os.remove", f"{OWN}.tmp"),
    _line("os.rename", (OWN, "/work/ser/elsewhere")),
    _line("os.mkdir", "/work"),
    _line("os.mkdir", "/work/ser/sub"),
    _line("os.mkdir", "/tmp/cache"),
    f"VIOLATION {PID} 1 socket.connect -\n",
]


def _paths(found: list[Write]) -> list[tuple[str, tuple[str, ...]]]:
    return [(write.event, write.paths) for write in found]


def test_under_measurement_only_its_own_writes_are_left_out() -> None:
    probe = MEASURED + "".join(MEASUREMENT_WRITES + OTHER_WRITES)
    assert _paths(writes(probe, PID)) == _paths(writes("".join(OTHER_WRITES), PID))
    assert len(writes(probe, PID)) == len(OTHER_WRITES)


def test_without_measurement_nothing_is_left_out() -> None:
    probe = "".join(MEASUREMENT_WRITES + OTHER_WRITES)
    assert len(writes(probe, PID)) == len(MEASUREMENT_WRITES) + len(OTHER_WRITES)


def test_measurement_of_another_process_leaves_nothing_out() -> None:
    probe = f"MEASURED 4243 {HOST} {DATA_FILE!r}\n" + "".join(MEASUREMENT_WRITES)
    assert len(writes(probe, PID)) == len(MEASUREMENT_WRITES)


_MEASURED_PROCESS = """
import os, sys
data_file, other_dir, measure = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
if measure:
    import coverage
    cov = coverage.Coverage(data_file=data_file, data_suffix=True, config_file=False)
    cov.start()
open(os.path.join(os.path.dirname(data_file), "neighbour.txt"), "w").close()
open(data_file + ".look-alike", "w").close()
os.mkdir(other_dir)
if measure:
    cov.stop()
    cov.save()
"""


def _run(tmp_path: Path, measure: bool) -> tuple[str, int]:
    data_dir = tmp_path / "data"
    probe = tmp_path / "probe.txt"
    probe.touch()
    env = {
        key: value
        for key, value in probe_environment(probe).items()
        if not key.startswith("COVERAGE_")
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _MEASURED_PROCESS,
            str(data_dir / ".coverage"),
            str(tmp_path / "other"),
            "1" if measure else "0",
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    text = probe.read_text(encoding="utf-8")
    pid = int(probe_lines(text, "START")[0].split()[1])
    return text, pid


def test_a_measured_process_reports_its_measurement_and_keeps_its_other_writes(
    tmp_path: Path,
) -> None:
    text, pid = _run(tmp_path, measure=True)
    data_file = str(tmp_path / "data" / ".coverage")

    assert probe_lines(text, "MEASURED", pid) == [
        f"MEASURED {pid} {socket.gethostname().replace('.', '_')} {data_file!r}"
    ]
    events = [line.split(" ", 4)[3] for line in probe_lines(text, "VIOLATION", pid)]
    assert {"os.mkdir", "os.rename"} <= set(events)
    assert _paths(writes(text, pid)) == [
        ("open-for-write", (str(tmp_path / "data" / "neighbour.txt"),)),
        ("open-for-write", (data_file + ".look-alike",)),
        ("os.mkdir", (str(tmp_path / "other"),)),
    ]


def test_an_unmeasured_process_reports_no_measurement(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    text, pid = _run(tmp_path, measure=False)

    assert probe_lines(text, "MEASURED") == []
    assert len(writes(text, pid)) == 3
