"""Real starts on a cold machine, one per isolation mode (ADR 0001, D3, D14).

Each case runs a fresh caller process under the disk probe (``_disk_probe``), so
nothing is compiled or imported yet, and sets its own start budget. Placement, privacy
and the locator are decided without a real start in ``test_analyzer_cache_policy``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.suites.unit.analysis._disk_probe import PROBE, read_log, tree, under

_RUN_TIMEOUT_S = 900
# Set explicitly, generous enough for a cold start at nice 19 on a busy machine.
_START_TIMEOUT_S = 600.0
# The first analysis may cost this many times the tenth in CPU time; CPU time is
# not inflated by other processes the way wall time is on a busy machine.
_FIRST_CALL_CPU_FACTOR = 3.0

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


def _clip(rate):
    t = np.arange(rate, dtype=np.float64) / rate
    return (0.1 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def main(isolation, model_path, runs, start_timeout_s, rates):
    compiles = _Compiles()
    numba_event.register("numba:compile", compiles)
    config = AnalysisConfig(isolation=isolation, worker_start_timeout_s=start_timeout_s)
    result = {"calls": []}
    probe.mark("load")
    started = time.monotonic()
    try:
        analyzer = UtteranceAnalyzer.load(
            profile="fast", model_path=model_path, allow_legacy_baseline=True, config=config
        )
    except Exception as error:
        result["load_error"] = [type(error).__name__, str(error)]
        probe.mark("ready")
        probe.mark("closed")
        return result
    result["load_s"] = time.monotonic() - started
    probe.mark("ready")
    result["load_compiles"] = compiles.count
    with analyzer:
        for index in range(runs):
            rate = rates[index % len(rates)]
            clip = _clip(rate)
            before = (compiles.count, set(sys.modules), time.process_time())
            probe.mark(f"analyze-{index}")
            record = analyzer.analyze(clip, sample_rate_hz=rate)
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


rates = [int(rate) for rate in sys.argv[5].split(",")]
print(json.dumps(main(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), rates)))
"""


class _Run:
    def __init__(self, tmp_path: Path, model_path: Path, *, allow: list[Path]) -> None:
        self.home = tmp_path / "home"
        self.cwd = tmp_path / "cwd"
        self.tmpdir = tmp_path / "tmpdir"
        self.xdg_cache = tmp_path / "xdg-cache"
        self.audio_cache = tmp_path / "librosa-cache"
        for directory in (self.home, self.cwd, self.tmpdir, self.xdg_cache, self.audio_cache):
            directory.mkdir(mode=0o700)
        probe_dir = tmp_path / "probe"
        probe_dir.mkdir()
        (probe_dir / "sitecustomize.py").write_text(PROBE)
        self.driver = probe_dir / "driver.py"
        self.driver.write_text(_DRIVER)
        self.log = tmp_path / "probe.log"
        self.model_path = model_path
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("NUMBA_", "COVERAGE_", "PYTHON", "XDG_", "SER_", "LIBROSA_"))
        }
        self.env |= {
            "HOME": str(self.home),
            "TMPDIR": str(self.tmpdir),
            "XDG_CACHE_HOME": str(self.xdg_cache),
            "PYTHONPATH": str(probe_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "SER_PROBE_LOG": str(self.log),
            "SER_PROBE_ALLOW": os.pathsep.join(str(path) for path in allow),
            # Both would put data beside the sources or audio on disk if honoured.
            "NUMBA_CACHE_LOCATOR_CLASSES": "InTreeCacheLocator",
            "LIBROSA_CACHE_DIR": str(self.audio_cache),
            "LIBROSA_CACHE_LEVEL": "50",
        }

    def run(self, isolation: str, runs: int, rates: tuple[int, ...] = (16_000,)) -> dict[str, Any]:
        completed = subprocess.run(
            [sys.executable, str(self.driver), isolation, str(self.model_path), str(runs)]
            + [str(_START_TIMEOUT_S), ",".join(str(rate) for rate in rates)],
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

    def marks(self) -> dict[str, int]:
        return {str(e["mark"]): int(str(e["t"])) for e in read_log(self.log) if "mark" in e}

    def writes(self) -> list[dict[str, object]]:
        return [e for e in read_log(self.log) if "event" in e]

    def accepted_paths(self, start: str, end: str) -> list[str]:
        marks = self.marks()
        return [
            path
            for entry in self.writes()
            if not entry["refused"] and marks[start] <= int(str(entry["t"])) < marks[end]
            for path in entry["paths"]  # type: ignore[attr-defined]
        ]

    def untouched(self, *directories: Path) -> None:
        for directory in (self.home, self.cwd, self.tmpdir, self.xdg_cache, self.audio_cache):
            assert tree(directory) == [], directory
        for directory in directories:
            assert tree(directory) == [], directory


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="the worker caches only where it can check")
@pytest.mark.skipif(sys.platform != "linux", reason="the probe's O_TMPFILE refusal is Linux")
def test_a_worker_writes_compiled_code_only_to_its_private_cache_and_no_audio_data(
    tmp_path: Path, fast_model_path: Path
) -> None:
    caller_cache = tmp_path / "caller-cache"
    caller_cache.mkdir(mode=0o700)
    run = _Run(tmp_path, fast_model_path, allow=[caller_cache])
    run.env["NUMBA_CACHE_DIR"] = str(caller_cache)

    result = run.run("worker", runs=4, rates=(16_000, 22_050))

    assert result.get("load_error") is None
    assert [call["status"] for call in result["calls"]] == ["ok"] * 4
    assert [e for e in run.writes() if e["refused"]] == []
    written = run.accepted_paths("load", "ready")
    assert written
    assert [p for p in written if not under(p, caller_cache / "ser-compiled")] == []
    assert run.accepted_paths("ready", "closed") == []
    cached = [caller_cache / name for name in tree(caller_cache)]
    assert any(path.suffix == ".nbi" for path in cached)
    for path in cached:
        assert path.stat().st_mode & 0o077 == 0, path
    run.untouched()


def test_inline_warms_up_at_load_so_the_first_analysis_compiles_and_writes_nothing(
    tmp_path: Path, fast_model_path: Path
) -> None:
    caller_cache = tmp_path / "caller-cache"
    caller_cache.mkdir(mode=0o700)
    run = _Run(tmp_path, fast_model_path, allow=[caller_cache])
    run.env["NUMBA_CACHE_DIR"] = str(caller_cache)
    del run.env["NUMBA_CACHE_LOCATOR_CLASSES"], run.env["LIBROSA_CACHE_DIR"]

    result = run.run("inline", runs=10, rates=(16_000, 22_050))

    calls: list[dict[str, object]] = result["calls"]
    first, tenth = calls[0], calls[9]
    assert result.get("load_error") is None
    assert int(str(result["load_compiles"])) > 0
    assert [call["status"] for call in calls] == ["ok"] * 10
    assert (first["compiles"], first["imports"]) == (0, [])
    assert (tenth["compiles"], tenth["imports"]) == (0, [])
    assert float(str(first["cpu_s"])) <= _FIRST_CALL_CPU_FACTOR * float(str(tenth["cpu_s"]))
    assert run.accepted_paths("ready", "closed") == []
    written = run.accepted_paths("load", "ready")
    assert written
    assert [p for p in written if not under(p, caller_cache / "ser-compiled")] == []
    for path in [caller_cache / name for name in tree(caller_cache)]:
        assert path.stat().st_mode & 0o077 == 0, path
    run.untouched()


def test_inline_refuses_to_load_while_the_audio_cache_is_on(
    tmp_path: Path, fast_model_path: Path
) -> None:
    run = _Run(tmp_path, fast_model_path, allow=[])

    result = run.run("inline", runs=1)

    assert result["load_error"][0] == "AnalysisUsageError"
    assert "LIBROSA_CACHE_DIR" in result["load_error"][1]
    assert str(tmp_path) not in result["load_error"][1]
    assert run.writes() == []
    run.untouched()


def test_v3_warmup_uses_canonical_double_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from tests.suites.unit.analysis.test_analyzer_inputs import contrast_model

    from ser._internal.analysis.fast import FastBackend
    from ser._internal.utils.audio_utils import CanonicalAudio
    from ser.api import AnalysisConfig, UtteranceAnalyzer

    path = contrast_model(tmp_path / "v3.ser", 3)
    original = FastBackend.extract
    observed = []

    def extract(self: FastBackend, audio: CanonicalAudio, *, deadline_monotonic_s: float) -> object:
        observed.append(audio.samples.dtype)
        return original(self, audio, deadline_monotonic_s=deadline_monotonic_s)

    monkeypatch.setattr(FastBackend, "extract", extract)
    with UtteranceAnalyzer.load(
        profile="fast", model_path=path, config=AnalysisConfig(isolation="inline")
    ):
        assert observed == [np.dtype(np.float64)]
