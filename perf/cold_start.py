"""Time from ``UtteranceAnalyzer.load`` to the return of the first ``analyze`` call.

    uv run --frozen --extra dev python -B -m perf.cold_start --runs 7 [--cpus 0-3]

The interval is the one the contract fixture behind U7 times (``served.cold_start_s``):
``load`` of a data-only ``fast`` model, then ``analyze`` of a 0.5 s tone. Each run is a
fresh Python process pinned with ``taskset``; it prints the parent's import of
``ser.api`` and the interval split into the parent's part of ``load``, worker spawn to
ready, and the first call.

``--cache empty`` gives every run a new, empty user cache, so the worker compiles its
feature code in memory as the fixture's own worker does (its ``XDG_CACHE_HOME`` is a new
directory); ``--cache warm`` shares one user cache filled by an untimed load first.
The operating system's file cache stays warm across runs either way.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_PARTS = ("imports_s", "load_before_spawn_s", "spawn_to_ready_s", "first_call_s", "interval_s")


def _once(model: Path) -> None:
    started = time.monotonic()
    from ser.api import AnalysisConfig, UtteranceAnalyzer

    imported = time.monotonic()
    import numpy as np

    from ser._internal.analysis import worker  # noqa: TID251

    spans: list[tuple[float, float]] = []
    original = worker.start_worker

    def timed_start(*args: object, **kwargs: object) -> worker.AnalysisWorker:
        begun = time.monotonic()
        try:
            return original(*args, **kwargs)  # type: ignore[arg-type]
        finally:
            spans.append((begun, time.monotonic()))

    worker.start_worker = timed_start  # type: ignore[assignment]
    t = np.arange(8_000, dtype=np.float32) / 16_000
    tone = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    load_started = time.monotonic()
    with UtteranceAnalyzer.load(profile="fast", model_path=model, config=AnalysisConfig()) as an:
        loaded = time.monotonic()
        record = an.analyze(tone, sample_rate_hz=16_000)
        done = time.monotonic()
    assert record["status"] == "ok", record["status"]
    spawn_begun, spawn_ready = spans[0]
    print(
        json.dumps(
            {
                "imports_s": imported - started,
                "load_before_spawn_s": spawn_begun - load_started,
                "spawn_to_ready_s": spawn_ready - spawn_begun,
                "load_after_ready_s": loaded - spawn_ready,
                "first_call_s": done - loaded,
                "interval_s": done - load_started,
                "spawn_begun_monotonic_s": spawn_begun,
            }
        )
    )


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def _run(model: Path, cpus: str, cache_home: Path, extra_env: dict[str, str]) -> dict[str, float]:
    env = {**os.environ, "XDG_CACHE_HOME": str(cache_home), **extra_env}
    for key in [k for k in env if k.endswith("_NUM_THREADS") or k == "NUMBA_CACHE_DIR"]:
        del env[key]
    command = ["taskset", "-c", cpus, sys.executable, "-B", "-m", "perf.cold_start"]
    out = subprocess.run(
        [*command, "--once", str(model)], env=env, check=True, capture_output=True, text=True
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--once", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--cpus", default="0-3")
    parser.add_argument("--cache", choices=("warm", "empty"), default="empty")
    parser.add_argument("--model", type=Path, help="a data-only fast model (default: generated)")
    parser.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--json", type=Path, help="also write every run here")
    args = parser.parse_args()
    if args.once is not None:
        _once(args.once)
        return
    extra_env = dict(item.split("=", 1) for item in args.env)
    with tempfile.TemporaryDirectory(prefix="ser-cold-start-") as scratch:
        root = Path(scratch)
        model = args.model
        if model is None:
            from tests.suites.contract._safe_model import write_safe_model

            model = write_safe_model(root / "model.ser").path
        warm = root / "warm-cache"
        warm.mkdir(mode=0o700)
        if args.cache == "warm":
            _run(model, args.cpus, warm, extra_env)
        runs = []
        for index in range(args.runs):
            home = warm
            if args.cache == "empty":
                home = root / f"cache-{index}"
                home.mkdir(mode=0o700)
            runs.append(_run(model, args.cpus, home, extra_env))
            print(json.dumps({k: round(v, 3) for k, v in runs[-1].items()}), file=sys.stderr)
    summary = {part: _summary([run[part] for run in runs]) for part in _PARTS}
    for part, values in summary.items():
        print(f"{part:22} median {values['median']:7.3f}  min {values['min']:7.3f}"
              f"  max {values['max']:7.3f}")
    if args.json is not None:
        args.json.write_text(json.dumps({"runs": runs, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
