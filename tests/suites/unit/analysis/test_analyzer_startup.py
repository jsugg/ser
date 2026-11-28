"""Start-up on a cold or read-only machine: the compile cache and warm-up (ADR 0001, D3, D14).

Each case runs a fresh caller process, so nothing is compiled or imported yet. A
``sitecustomize`` probe on ``PYTHONPATH`` runs in that process and in its worker. Its
audit hook logs every file write with a system-wide monotonic time and refuses, with
``EACCES`` as a read-only file system would, each one outside the allowed roots. The
hook sees writes made through Python only. After each run the test also lists every
directory the case owns, which catches a write there by any means, native code
included. Native writes elsewhere (the worker's ``/dev/shm`` semaphore) are not
covered.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_RUN_TIMEOUT_S = 600
_START_TIMEOUT_S = 300.0
# The first analysis may cost this many times the tenth in CPU time; CPU time is
# not inflated by other processes the way wall time is on a busy machine.
_FIRST_CALL_CPU_FACTOR = 3.0

_PROBE = r"""
import errno, json, os, sys, time

_LOG = os.environ.get("SER_PROBE_LOG")
_ALLOW = tuple(p for p in os.environ.get("SER_PROBE_ALLOW", "").split(os.pathsep) if p)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_EVENTS = {"os.mkdir", "os.remove", "os.rename", "os.rmdir", "os.link", "os.symlink",
           "os.truncate"}


def _record(entry):
    entry["pid"] = os.getpid()
    entry["t"] = time.monotonic_ns()
    os.write(_FD, (json.dumps(entry) + "\n").encode())


def mark(name):
    _record({"mark": name})


def _allowed(path):
    return any(path == root or path.startswith(root + os.sep) for root in _ALLOW)


def _hook(event, args):
    if event == "open":
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & _WRITE_FLAGS
        )
        if not writing or isinstance(path, int):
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

_DRIVER = r"""
import json, sys, time

import numpy as np
import numba.core.event as numba_event
import sitecustomize as probe

from ser.api import AnalysisConfig, UtteranceAnalyzer


class _Compiles(numba_event.Listener):
    count = 0

    def on_start(self, event):
        self.count += 1

    def on_end(self, event):
        pass


def _clip():
    t = np.arange(16_000, dtype=np.float64) / 16_000
    return (0.1 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def main(isolation, model_path, runs, start_timeout_s):
    compiles = _Compiles()
    numba_event.register("numba:compile", compiles)
    config = AnalysisConfig(isolation=isolation, worker_start_timeout_s=start_timeout_s)
    result = {"calls": []}
    probe.mark("load")
    try:
        analyzer = UtteranceAnalyzer.load(
            profile="fast", model_path=model_path, allow_legacy_baseline=True, config=config
        )
    except Exception as error:
        result["load_error"] = type(error).__name__
        return result
    probe.mark("ready")
    result["load_compiles"] = compiles.count
    clip = _clip()
    with analyzer:
        for index in range(runs):
            before = (compiles.count, set(sys.modules), time.process_time())
            probe.mark(f"analyze-{index}")
            record = analyzer.analyze(clip, sample_rate_hz=16_000)
            probe.mark(f"analysed-{index}")
            result["calls"].append(
                {
                    "status": record["status"],
                    "compiles": compiles.count - before[0],
                    "imports": sorted(set(sys.modules) - before[1]),
                    "cpu_s": time.process_time() - before[2],
                }
            )
    probe.mark("closed")
    return result


print(json.dumps(main(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))))
"""


def _tree(root: Path) -> list[str]:
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


class _Run:
    def __init__(self, tmp_path: Path, model_path: Path, *, allow: list[Path]) -> None:
        self.home = tmp_path / "home"
        self.cwd = tmp_path / "cwd"
        self.tmpdir = tmp_path / "tmpdir"
        self.xdg_cache = tmp_path / "xdg-cache"
        for directory in (self.home, self.cwd, self.tmpdir, self.xdg_cache):
            directory.mkdir()
        probe_dir = tmp_path / "probe"
        probe_dir.mkdir()
        (probe_dir / "sitecustomize.py").write_text(_PROBE)
        self.driver = probe_dir / "driver.py"
        self.driver.write_text(_DRIVER)
        self.log = tmp_path / "probe.log"
        self.model_path = model_path
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("NUMBA_", "COVERAGE_", "PYTHON", "XDG_", "SER_"))
        }
        self.env |= {
            "HOME": str(self.home),
            "TMPDIR": str(self.tmpdir),
            "XDG_CACHE_HOME": str(self.xdg_cache),
            "PYTHONPATH": str(probe_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "SER_PROBE_LOG": str(self.log),
            "SER_PROBE_ALLOW": os.pathsep.join(str(path) for path in allow),
        }

    def run(self, isolation: str, runs: int) -> dict[str, Any]:
        completed = subprocess.run(
            [sys.executable, str(self.driver), isolation, str(self.model_path), str(runs)]
            + [str(_START_TIMEOUT_S)],
            cwd=self.cwd,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=_RUN_TIMEOUT_S,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr[-4000:]
        result: dict[str, object] = json.loads(completed.stdout.splitlines()[-1])
        return result

    def entries(self) -> list[dict[str, object]]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def marks(self) -> dict[str, int]:
        return {str(e["mark"]): int(str(e["t"])) for e in self.entries() if "mark" in e}

    def writes(self) -> list[dict[str, object]]:
        return [e for e in self.entries() if "event" in e]

    def accepted_paths(self, start: str, end: str) -> list[str]:
        marks = self.marks()
        return [
            path
            for entry in self.writes()
            if not entry["refused"] and marks[start] <= int(str(entry["t"])) < marks[end]
            for path in entry["paths"]  # type: ignore[attr-defined]
        ]


def _under(path: str, root: Path) -> bool:
    return path == str(root) or path.startswith(str(root) + os.sep)


@pytest.mark.skipif(sys.platform != "linux", reason="the probe's O_TMPFILE refusal is Linux")
def test_a_worker_is_ready_when_no_cache_location_is_writable(
    tmp_path: Path, fast_model_path: Path
) -> None:
    run = _Run(tmp_path, fast_model_path, allow=[])

    result = run.run("worker", runs=2)

    assert result.get("load_error") is None
    assert [call["status"] for call in result["calls"]] == ["ok", "ok"]
    assert [e for e in run.writes() if not e["refused"]] == []
    assert any(e["refused"] for e in run.writes())
    for directory in (run.home, run.cwd, run.tmpdir, run.xdg_cache):
        assert _tree(directory) == []


@pytest.mark.skipif(sys.platform != "linux", reason="the probe's O_TMPFILE refusal is Linux")
def test_a_worker_falls_back_to_the_analyser_cache_when_the_caller_cache_is_read_only(
    tmp_path: Path, fast_model_path: Path
) -> None:
    run = _Run(tmp_path, fast_model_path, allow=[tmp_path / "xdg-cache"])
    caller_cache = tmp_path / "caller-cache"
    caller_cache.mkdir()
    caller_cache.chmod(0o555)
    run.env["NUMBA_CACHE_DIR"] = str(caller_cache)
    stated = run.xdg_cache / "ser" / "numba"

    result = run.run("worker", runs=2)

    assert result.get("load_error") is None
    assert [call["status"] for call in result["calls"]] == ["ok", "ok"]
    written = run.accepted_paths("load", "ready")
    assert written
    assert [p for p in written if not _under(p, stated) and p != str(stated.parent)] == []
    assert run.accepted_paths("ready", "closed") == []
    assert any(name.endswith(".nbi") for name in _tree(stated))
    assert {path.split(os.sep)[0] for path in _tree(run.xdg_cache)} == {"ser"}
    for directory in (run.home, run.cwd, run.tmpdir, caller_cache):
        assert _tree(directory) == []


def test_inline_warms_up_at_load_so_the_first_analysis_compiles_and_writes_nothing(
    tmp_path: Path, fast_model_path: Path
) -> None:
    caller_cache = tmp_path / "caller-cache"
    caller_cache.mkdir()
    run = _Run(tmp_path, fast_model_path, allow=[caller_cache])
    run.env["NUMBA_CACHE_DIR"] = str(caller_cache)

    result = run.run("inline", runs=10)

    calls: list[dict[str, object]] = result["calls"]
    first, tenth = calls[0], calls[9]
    assert result.get("load_error") is None
    assert int(str(result["load_compiles"])) > 0
    assert [call["status"] for call in calls] == ["ok"] * 10
    assert (first["compiles"], first["imports"]) == (0, [])
    assert (tenth["compiles"], tenth["imports"]) == (0, [])
    assert float(str(first["cpu_s"])) <= _FIRST_CALL_CPU_FACTOR * float(str(tenth["cpu_s"]))
    assert run.accepted_paths("ready", "closed") == []
    assert [p for p in run.accepted_paths("load", "ready") if not _under(p, caller_cache)] == []
    for directory in (run.home, run.cwd, run.tmpdir, run.xdg_cache):
        assert _tree(directory) == []
