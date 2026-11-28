"""Performance harness for the utterance analyser.

    uv run --frozen --extra dev python -m perf.run --stand-in
    uv run --frozen --extra dev python -m perf.run --model-path fast.ser --allow-legacy
    uv run --frozen --extra dev python -m perf.run --stand-in --budget 30

Each (thread count, run) is measured in a fresh child process pinned with ``taskset``;
see perf/README.md.
"""

from __future__ import annotations

import argparse
import datetime
import getpass
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from perf import report, system
from perf.clips import DURATIONS_S, SAMPLE_RATE_HZ, make_clip
from perf.measure import ThreadedPeakSampler, measure_durations
from perf.stats import NOISY_LOAD_BEFORE, NOISY_OTHER_BUSY_CORES, assess_noise, check_budget

REPO_ROOT = Path(__file__).resolve().parent.parent
MARKER = "PERF-JSON "
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(MARKER + json.dumps(payload) + "\n")
    sys.stdout.flush()


def _load(cfg: dict[str, Any], threads: int) -> Any:
    from ser.api import AnalysisConfig, UtteranceAnalyzer

    return UtteranceAnalyzer.load(
        profile=cfg["profile"],
        model_path=cfg["model_path"],
        expected_sha256=cfg["model_sha256"],
        allow_legacy_baseline=cfg["allow_legacy"],
        config=AnalysisConfig(max_threads=threads),
    )


def run_cell_child(cfg: dict[str, Any]) -> int:
    """One process: load, first result (cold), idle memory, then all clip lengths."""
    pid = os.getpid()
    sampler = ThreadedPeakSampler(lambda: system.tree_rss_kib(pid))
    sampler.start()
    started = time.monotonic()
    analyzer = _load(cfg, cfg["threads"])
    load_s = time.monotonic() - started
    time.sleep(0.5)
    idle_kib = system.tree_rss_kib(pid)
    first = analyzer.analyze(make_clip(cfg["durations_s"][0]), sample_rate_hz=SAMPLE_RATE_HZ)
    _emit({"event": "first_result", "status": first["status"], "load_s": load_s})
    cells = measure_durations(
        analyzer,
        cfg["durations_s"],
        repeats=cfg["repeats"],
        warmup=cfg["warmup"],
        clock=time.monotonic,
        sampler=sampler,
    )
    analyzer.close()
    sampler.stop()
    times = os.times()
    _emit(
        {
            "event": "done",
            "load_s": load_s,
            "idle_rss_mib": round(idle_kib / 1024, 1),
            "peak_rss_mib": round(sampler.peak_kib() / 1024, 1),
            "cells": cells,
            "cpu_seconds": times.user + times.system + times.children_user + times.children_system,
        }
    )
    return 0


def _pin_prefix(threads: int, pin: bool) -> tuple[list[str], str | None]:
    if not pin:
        return [], None
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < threads:
        raise SystemExit(f"cannot pin {threads} threads: only {len(allowed)} CPUs are allowed")
    cpus = ",".join(str(c) for c in allowed[:threads])
    if shutil.which("taskset") is None:
        raise SystemExit("taskset not found; install util-linux or pass --no-pin")
    return ["taskset", "-c", cpus], cpus


def run_cell(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
    """Runs one child and returns its result with parent-side cold start and CPU use."""
    prefix, cpus = _pin_prefix(cfg["threads"], pin)
    command = [*prefix, sys.executable, "-m", "perf.run", "--cell-child", json.dumps(cfg)]
    busy_before = system.system_busy_cores_seconds()
    start = time.monotonic()
    process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    first: dict[str, Any] | None = None
    done: dict[str, Any] | None = None
    for line in process.stdout:
        if not line.startswith(MARKER):
            continue
        event = json.loads(line[len(MARKER) :])
        if event["event"] == "first_result":
            first = event
            first["cold_start_s"] = time.monotonic() - start
        elif event["event"] == "done":
            done = event
    process.wait()
    wall = time.monotonic() - start
    if process.returncode != 0 or first is None or done is None:
        raise RuntimeError(f"measurement process failed (exit {process.returncode})")
    other = (system.system_busy_cores_seconds() - busy_before - done["cpu_seconds"]) / wall
    done["cold_start_s"] = first["cold_start_s"]
    done["first_status"] = first["status"]
    done["other_busy_cores"] = max(other, 0.0)
    done["pinned_cpus"] = cpus
    return done


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "model"


def _csv_floats(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in text.split(",") if part)


def _csv_ints(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(",") if part)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="perf.run", description=__doc__)
    p.add_argument("--profile", default="fast")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--model-path", type=Path, help="model file to measure")
    source.add_argument("--stand-in", action="store_true", help="measure a tiny generated model")
    p.add_argument("--allow-legacy", action="store_true", help="accept a legacy baseline model")
    p.add_argument("--threads", type=_csv_ints, default=(1, 2, 4))
    p.add_argument("--durations", type=_csv_floats, default=DURATIONS_S)
    p.add_argument("--repeats", type=int, default=30, help="timed analyses per clip, at least 30")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--runs", type=int, default=3, help="repeated runs to compare, at least 3")
    p.add_argument("--no-pin", action="store_true", help="do not use taskset")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "perf" / "results")
    p.add_argument("--max-load-before", type=float, default=NOISY_LOAD_BEFORE)
    p.add_argument("--max-other-busy-cores", type=float, default=NOISY_OTHER_BUSY_CORES)
    p.add_argument("--budget", type=float, metavar="SECONDS", help="CI mode: one small clip")
    p.add_argument("--budget-clip", type=float, default=2.0, help="seconds of audio for --budget")
    p.add_argument("--render", type=Path, metavar="RESULT_JSON", help="print its Markdown table")
    p.add_argument("--cell-child", help=argparse.SUPPRESS)
    return p


def _budget_mode(args: argparse.Namespace, model_path: Path | None) -> int:
    from ser.api import AnalysisConfig, UtteranceAnalyzer

    def once() -> bool:
        with UtteranceAnalyzer.load(
            profile=args.profile,
            model_path=model_path,
            allow_legacy_baseline=args.allow_legacy,
            config=AnalysisConfig(max_threads=args.threads[0]),
        ) as analyzer:
            record = analyzer.analyze(make_clip(args.budget_clip), sample_rate_hz=SAMPLE_RATE_HZ)
        return bool(record["status"] == "ok")

    result = check_budget(once, args.budget, time.monotonic)
    verdict = "PASS" if result.passed else "FAIL"
    print(f"{verdict}: {result.elapsed_s:.2f} s of {result.limit_s:.2f} s ({result.detail})")
    return 0 if result.passed else 1


def _machine(cores: int) -> dict[str, Any]:
    return {
        "cpu_model": system.cpu_model(),
        "cores": cores,
        "mem_total_gib": system.mem_total_gib(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "thread_env": {k: os.environ[k] for k in THREAD_ENV if k in os.environ},
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.cell_child:
        return run_cell_child(json.loads(args.cell_child))
    if args.render:
        sys.stdout.write(report.render_markdown(json.loads(args.render.read_text())))
        return 0
    if args.budget is None and (args.repeats < 30 or args.runs < 3):
        print("warning: fewer than 30 repeats or 3 runs; the result is not a baseline")
    scratch = Path(tempfile.mkdtemp(prefix="ser-perf-"))
    try:
        model_path: Path | None = args.model_path
        if args.stand_in:
            from perf.stand_in import write_stand_in

            model_path = write_stand_in(scratch / "stand-in.pkl")
            args.allow_legacy = True
        if model_path is None:
            print("error: pass --model-path or --stand-in", file=sys.stderr)
            return 2
        if args.budget is not None:
            return _budget_mode(args, model_path)
        return _full_run(args, model_path)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _full_run(args: argparse.Namespace, model_path: Path) -> int:
    from ser.api import UtteranceAnalyzer

    manifest = UtteranceAnalyzer.inspect_model(
        profile=args.profile, model_path=model_path, allow_legacy_baseline=args.allow_legacy
    )
    identity = manifest.identity
    cfg_base = {
        "profile": args.profile,
        "model_path": str(model_path),
        "model_sha256": identity.model_sha256,
        "allow_legacy": args.allow_legacy,
        "durations_s": list(args.durations),
        "repeats": args.repeats,
        "warmup": args.warmup,
    }
    load_before = system.load_average()
    per_thread: list[dict[str, Any]] = []
    reasons = [
        f"before the run: {r}"
        for r in assess_noise(
            load_before=load_before,
            other_busy_cores=0.0,
            max_load_before=args.max_load_before,
        ).reasons
    ]
    non_ok = 0
    pinned: dict[str, str | None] = {}
    for threads in args.threads:
        runs = []
        for number in range(1, args.runs + 1):
            run = run_cell({**cfg_base, "threads": threads}, pin=not args.no_pin)
            noise = assess_noise(
                load_before=0.0,
                other_busy_cores=run["other_busy_cores"],
                max_load_before=args.max_load_before,
                max_other_busy_cores=args.max_other_busy_cores,
            )
            reasons += [f"threads={threads} run={number}: {r}" for r in noise.reasons]
            non_ok += sum(
                count
                for cell in run["cells"]
                for status, count in cell["statuses"].items()
                if status != "ok"
            )
            pinned[str(threads)] = run["pinned_cpus"]
            runs.append(run)
        per_thread.append({"threads": threads, **report.aggregate_runs(runs)})
    commit, dirty = system.git_commit(REPO_ROOT)
    host = _slug(socket.gethostname())
    document: dict[str, Any] = {
        "schema": report.SCHEMA,
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
        "host": host,
        "machine": _machine(os.cpu_count() or 0),
        "ser": {"commit": commit, "dirty": dirty},
        "model": {
            "profile": args.profile,
            "model_id": identity.model_id,
            "sha256": identity.model_sha256,
            "file_name": model_path.name,
            "stand_in": bool(args.stand_in),
        },
        "settings": {
            "clip": "generated band-limited noise, speech-like envelope, seed 0, -20 dBfs",
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "durations_s": list(args.durations),
            "threads": list(args.threads),
            "repeats": args.repeats,
            "warmup": args.warmup,
            "runs": args.runs,
            "pinned_cpus": pinned,
            "isolation": "worker",
            "worker_nice": 19,
            "memory": "sum of resident set of analyser process tree, sampled every 20 ms",
            "thresholds": {
                "max_load_before": args.max_load_before,
                "max_other_busy_cores": args.max_other_busy_cores,
                "stability_tolerance": 0.10,
            },
        },
        "load": {"before": load_before, "after": system.load_average()},
        "status": {**report.verdict(per_thread, reasons), "non_ok_records": non_ok},
        "results": per_thread,
    }
    report.assert_no_private_data(document, [str(Path.home()), getpass.getuser()])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{document['date']}-{host}-{_slug(str(identity.model_id))}"
    (args.out_dir / f"{stem}.json").write_text(report.to_json(document))
    (args.out_dir / f"{stem}.md").write_text(report.render_markdown(document))
    print(f"wrote {args.out_dir / stem}.json and .md")
    print(
        f"noisy={document['status']['noisy']} unstable={document['status']['unstable']}"
        f" non_ok_records={non_ok}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
