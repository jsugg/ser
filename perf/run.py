"""Performance harness for the utterance analyser.

    uv run --frozen --extra dev python -B -m perf.run --stand-in
    uv run --frozen --extra dev python -B -m perf.run --model-path fast.ser --allow-legacy
    uv run --frozen --extra dev python -B -m perf.run --stand-in --budget 30

Each (thread count, run) is measured in a fresh child process pinned with ``taskset``;
see perf/README.md.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import getpass
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from perf import report, system
from perf.clips import DURATIONS_S, SAMPLE_RATE_HZ, make_clip
from perf.load import contenders
from perf.measure import ThreadedPeakSampler, measure_durations
from perf.stats import (
    NOISY_LOAD_BEFORE,
    NOISY_OTHER_BUSY_CORES,
    assess_noise,
    check_budget,
    percentile,
)

if TYPE_CHECKING:
    from ser.api import ModelManifest


RELEASE_SCHEMA = "ser.perf.release/v1"
MEMORY_RELEASE_SCHEMA = "ser.perf.release/v2"
RELEASE_MEMORY_METRIC = "rss_per_address_space"
PROFILES = ("fast", "medium", "accurate")
# A withheld verdict still ran the whole computation and produced scores.
RELEASE_COMPLETED = frozenset({"ok", "low_confidence"})
RELEASE_LIBRARIES = ("numpy", "numba", "llvmlite", "scipy", "scikit-learn", "librosa")

REPO_ROOT = Path(__file__).resolve().parent.parent
MARKER = "PERF-JSON "
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
# A release run waits, up to this long, for the load of whatever ran before it (its own
# previous run included) to decay below the noise threshold before it reads the load.
SETTLE_LIMIT_S = 600.0
SETTLE_POLL_S = 5.0
CONTENTION_DURATIONS_S = (2.0, 10.0, 30.0, 60.0, 120.0)
CONTENTION_PROCESSES = (0, 1, 2, 4, 16)
NICE_WEIGHTS = (
    1024,
    820,
    655,
    526,
    423,
    335,
    272,
    215,
    172,
    137,
    110,
    87,
    70,
    56,
    45,
    36,
    29,
    23,
    18,
    15,
)


@contextmanager
def _scratch_environment(scratch: str) -> Iterator[None]:
    settings = {
        "NUMBA_CACHE_DIR": str(Path(scratch) / "numba"),
        "JOBLIB_TEMP_FOLDER": scratch,
        "TMPDIR": scratch,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    previous = {key: os.environ.get(key) for key in settings}
    bytecode = sys.dont_write_bytecode
    tempdir = tempfile.tempdir
    if "LIBROSA_CACHE_DIR" in os.environ:
        settings["LIBROSA_CACHE_DIR"] = str(Path(scratch) / "librosa")
        previous["LIBROSA_CACHE_DIR"] = os.environ["LIBROSA_CACHE_DIR"]
    os.environ.update(settings)
    sys.dont_write_bytecode = True
    tempfile.tempdir = scratch
    try:
        yield
    finally:
        tempfile.tempdir = tempdir
        sys.dont_write_bytecode = bytecode
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _core_share(threads: int, nice: int, neighbours: int) -> float:
    weight = NICE_WEIGHTS[nice]
    return weight / (weight + math.ceil(neighbours / threads) * NICE_WEIGHTS[0])


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(MARKER + json.dumps(payload) + "\n")
    sys.stdout.flush()


def _load(cfg: dict[str, Any], threads: int) -> Any:
    from ser.api import AnalysisConfig, UtteranceAnalyzer

    return UtteranceAnalyzer.load(
        profile=cfg["profile"],
        model_path=cfg["model_path"],
        expected_sha256=cfg.get("model_sha256"),
        allow_legacy_baseline=cfg["allow_legacy"],
        config=AnalysisConfig(
            max_threads=threads,
            worker_nice=cfg["worker_nice"],
            worker_start_timeout_s=cfg["worker_start_timeout_s"],
        ),
    )


def _load_attempt(cfg: dict[str, Any], phase: str, timeout_s: float) -> Any:
    from ser.api import AnalysisModelLoadError, AnalysisModelUnavailableError

    started = time.monotonic()
    try:
        analyzer = _load(cfg, cfg["threads"])
    except (AnalysisModelLoadError, AnalysisModelUnavailableError) as exc:
        elapsed = time.monotonic() - started
        status = (
            "timeout"
            if str(exc) == "The analysis worker did not become ready." and elapsed >= timeout_s
            else "error"
        )
        _emit({"event": phase, "status": status, "seconds": elapsed})
        return None
    _emit({"event": phase, "status": "ready", "seconds": time.monotonic() - started})
    return analyzer


def run_cell_child(cfg: dict[str, Any]) -> int:
    """One fresh caller, with an optional second worker start in the same caller."""
    pid = os.getpid()
    memory = system.ReleaseMemorySampler(pid) if cfg.get("deduplicate_address_spaces") else None
    sampler = ThreadedPeakSampler(
        memory if memory is not None else lambda: system.tree_rss_kib(pid)
    )
    idle_kib = None
    cells: list[dict[str, Any]] = []
    analyzer = None
    contention = cfg.get("contention", False)
    pcm16 = contention
    sampler.start()
    try:
        from ser.api import AnalysisConfig

        timeout_s = cfg.get("worker_start_timeout_s", AnalysisConfig().worker_start_timeout_s)
        first_clip = make_clip(cfg["durations_s"][0], pcm16=pcm16)
        analyzer = _load_attempt(cfg, "cold", timeout_s)
        if analyzer is not None:
            first = analyzer.analyze(
                first_clip, sample_rate_hz=SAMPLE_RATE_HZ, language=cfg.get("language")
            )
            _emit({"event": "first_result", "status": first["status"]})
        if contention:
            phase = "cold_retry" if analyzer is None else "warm"
            if analyzer is not None:
                analyzer.close()
                analyzer = None
            analyzer = _load_attempt(cfg, phase, timeout_s)
        if analyzer is not None:
            time.sleep(0.5)
            idle_kib = system.tree_rss_kib(pid)
            cells = measure_durations(
                analyzer,
                cfg["durations_s"],
                repeats=cfg["repeats"],
                warmup=cfg["warmup"],
                clock=time.monotonic,
                sampler=sampler,
                pcm16=pcm16,
                language=cfg.get("language"),
            )
    finally:
        sampler.stop()
        try:
            peak_kib = sampler.run_peak_kib()
        finally:
            if analyzer is not None:
                analyzer.close()
    times = os.times()
    rss_kib = peak_kib if memory is None else memory.peak_rss_kib
    memory_measurement = (
        {
            "peak_rss_per_address_space_bytes": peak_kib * 1024,
            "address_space_dedup_samples": memory.dedup_samples,
            "address_space_checks_unavailable": memory.checks_unavailable,
        }
        if memory is not None
        else {}
    )
    _emit(
        {
            "event": "done",
            "idle_rss_mib": None if idle_kib is None else idle_kib / 1024,
            "peak_rss_mib": rss_kib / 1024,
            "peak_rss_bytes": rss_kib * 1024,
            **memory_measurement,
            "cells": cells,
            "worker_start_timeout_s": timeout_s,
            "cpu_seconds": times.user + times.system + times.children_user + times.children_system,
        }
    )
    return 0


def _pin_prefix(threads: int, pin: bool) -> tuple[list[str], str | None]:
    if not pin:
        return [], None
    if sys.platform != "linux":
        raise SystemExit("pinning needs Linux")
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < threads:
        raise SystemExit(f"cannot pin {threads} threads: only {len(allowed)} CPUs are allowed")
    cpus = ",".join(str(c) for c in allowed[:threads])
    if shutil.which("taskset") is None:
        raise SystemExit("taskset not found; install util-linux or pass --no-pin")
    return ["taskset", "-c", cpus], cpus


def _settle(max_load: float, limit_s: float) -> dict[str, float]:
    started = time.monotonic()
    first = load = system.load_average()
    while load > max_load and time.monotonic() < started + limit_s:
        time.sleep(SETTLE_POLL_S)
        load = system.load_average()
    return {"load_before_wait": first, "settle_wait_s": time.monotonic() - started}


def run_cell(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
    """Runs one child and returns its result with parent-side cold start and CPU use."""
    settle = None
    if cfg.get("settle_load") is not None:
        settle = _settle(cfg["settle_load"], SETTLE_LIMIT_S)
    prefix, cpus = _pin_prefix(cfg["threads"], pin)
    child_cfg = {**cfg, "parent_pid": os.getpid()}
    command = [*prefix, sys.executable, "-m", "perf.run", "--cell-child", json.dumps(child_cfg)]
    env = {**os.environ, **dict.fromkeys(THREAD_ENV, str(cfg["threads"]))}
    before = system.load_snapshot()
    events: dict[str, dict[str, Any]] = {}
    with contenders(prefix, cfg.get("load_processes", 0)) as loads:
        load_cpu = sum(system.process_cpu_seconds(p.pid) for p in loads)
        busy_before = system.system_busy_cores_seconds()
        start = time.monotonic()
        with subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
            process_group=0,
        ) as process:
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    if line.startswith(MARKER):
                        event = json.loads(line[len(MARKER) :])
                        event["from_spawn_s"] = time.monotonic() - start
                        events[event.pop("event")] = event
                    else:
                        sys.stderr.write(line)
                process.wait()
            finally:
                if process.returncode is None:
                    os.killpg(process.pid, signal.SIGKILL)
            if process.returncode != 0 or "done" not in events:
                raise RuntimeError(f"measurement process failed (exit {process.returncode})")
        wall = time.monotonic() - start
        load_cpu = sum(system.process_cpu_seconds(p.pid) for p in loads) - load_cpu
        busy_s = system.system_busy_cores_seconds() - busy_before
    done = events["done"]
    first = events.get("first_result", {})
    cold = events["cold"]
    done["cold_start_s"] = first.get("from_spawn_s")
    done["first_status"] = first.get("status")
    done["load_s"] = cold["seconds"]
    done["starts"] = {
        "cold": {"status": cold["status"], "seconds": cold["from_spawn_s"]},
        **{phase: events[phase] for phase in ("cold_retry", "warm") if phase in events},
    }
    other = (busy_s - done["cpu_seconds"] - load_cpu) / wall
    done["other_busy_cores"] = max(other, 0.0)
    done["intentional_busy_cores"] = load_cpu / wall
    done["pinned_cpus"] = cpus
    done["settle"] = settle
    done["host_load"] = {"before": before, "after": system.load_snapshot()}
    return done


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "model"


def _csv_floats(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in text.split(",") if part)


def _csv_ints(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(",") if part)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="perf.run", description=__doc__)
    p.add_argument("--profile", choices=PROFILES, default="fast")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--model-path", type=Path, help="model file to measure")
    source.add_argument("--stand-in", action="store_true", help="measure a tiny generated model")
    p.add_argument("--model-sha256", help="SHA-256 from the release record")
    p.add_argument("--allow-legacy", action="store_true", help="accept a legacy baseline model")
    p.add_argument("--threads", type=_csv_ints)
    p.add_argument("--durations", type=_csv_floats)
    p.add_argument("--repeats", type=int, default=30, help="timed analyses per clip, at least 30")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--runs", type=int, default=3, help="repeated runs to compare, at least 3")
    p.add_argument("--no-pin", action="store_true", help="do not use taskset")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--worker-nice", type=int, choices=range(20))
    p.add_argument("--worker-start-timeout", type=float, default=60.0, metavar="SECONDS")
    p.add_argument("--max-load-before", type=float, default=NOISY_LOAD_BEFORE)
    p.add_argument("--max-other-busy-cores", type=float, default=NOISY_OTHER_BUSY_CORES)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--budget", type=float, metavar="SECONDS", help="CI mode: one small clip")
    mode.add_argument(
        "--release-check", choices=("u7", "u8"), help="print one JSON release verdict"
    )
    mode.add_argument(
        "--contention", action="store_true", help="measure beside 0, 1, 2, 4 and 16 busy neighbours"
    )
    mode.add_argument("--render", type=Path, metavar="RESULT_JSON", help="print its Markdown table")
    p.add_argument("--budget-clip", type=float, default=2.0, help="seconds of audio for --budget")
    p.add_argument("--cell-child", help=argparse.SUPPRESS)
    return p


def _budget_mode(args: argparse.Namespace, model_path: Path | None) -> int:
    from ser.api import AnalysisConfig, UtteranceAnalyzer

    def once() -> bool:
        with UtteranceAnalyzer.load(
            profile=args.profile,
            model_path=model_path,
            allow_legacy_baseline=args.allow_legacy,
            config=AnalysisConfig(
                max_threads=args.threads[0],
                worker_nice=args.worker_nice if args.worker_nice is not None else 19,
                worker_start_timeout_s=args.worker_start_timeout,
            ),
        ) as analyzer:
            manifest = getattr(analyzer, "model_manifest", None)
            proven = manifest.proven_languages if manifest is not None else None
            language = proven[0] if proven else None
            record = analyzer.analyze(
                make_clip(args.budget_clip),
                sample_rate_hz=SAMPLE_RATE_HZ,
                language=language,
            )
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
    parser = _parser()
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("the performance harness runs on Linux only")
    if args.cell_child:
        cfg = json.loads(args.cell_child)
        parent_pid = cfg["parent_pid"]
        if os.getppid() != parent_pid:
            raise SystemExit(1)
        pr_set_pdeathsig = 1
        if ctypes.CDLL(None, use_errno=True).prctl(pr_set_pdeathsig, signal.SIGKILL, 0, 0, 0):
            raise OSError(
                ctypes.get_errno(), "could not arm measurement process parent-death signal"
            )
        if os.getppid() != parent_pid:
            raise SystemExit(1)
        return run_cell_child(cfg)
    if args.render:
        sys.stdout.write(report.render_markdown(json.loads(args.render.read_text())))
        return 0
    if args.runs < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("runs and repeats must be positive and warmup must not be negative")
    if args.threads is None:
        args.threads = (2,) if args.contention else (1, 2, 4)
    if not math.isfinite(args.worker_start_timeout) or args.worker_start_timeout <= 0:
        parser.error("worker start timeout must be finite and positive")
    if not args.threads or min(args.threads) < 1:
        parser.error("threads must contain positive counts")
    if args.durations is not None and (
        not args.durations or any(not math.isfinite(d) or d <= 0 for d in args.durations)
    ):
        parser.error("durations must contain finite, positive seconds")
    if args.contention and (args.no_pin or os.nice(0) != 0):
        parser.error(
            "contention requires taskset pinning and a caller at normal OS priority (nice 0)"
        )
    if args.release_check and (args.no_pin or args.durations is not None):
        parser.error("release checks require pinning and the fixed 2–30 s clip suite")
    if args.release_check and (args.runs < 3 or args.repeats < 30):
        parser.error("release checks require at least 3 runs and 30 timed calls per clip per run")
    if args.contention and args.repeats < 30:
        parser.error("contention requires at least 30 timed calls per clip per run")
    if args.release_check and not args.stand_in:
        if args.model_path is None or not re.fullmatch(r"[a-fA-F0-9]{64}", args.model_sha256 or ""):
            parser.error("release checks require --model-path and a 64-digit --model-sha256")
        args.model_sha256 = args.model_sha256.lower()
    if args.release_check and (args.max_load_before, args.max_other_busy_cores) != (
        NOISY_LOAD_BEFORE,
        NOISY_OTHER_BUSY_CORES,
    ):
        parser.error("release noise thresholds are fixed")
    if args.release_check and args.stand_in:
        return _release_mode(args, None)
    if args.worker_nice is not None and args.worker_nice < os.nice(0):
        parser.error("worker nice cannot be lower than the caller's nice")
    temp_root = Path(tempfile.gettempdir()).resolve()
    if temp_root.is_relative_to(REPO_ROOT):
        temp_root = Path("/tmp")
    if args.out_dir is None:
        args.out_dir = temp_root / f"ser-perf-results-{os.getuid()}"
    args.durations = (
        args.durations
        if args.durations is not None
        else CONTENTION_DURATIONS_S if args.contention else DURATIONS_S
    )
    if args.budget is None and (args.repeats < 30 or args.runs < 3):
        print("warning: fewer than 30 repeats or 3 runs; not a baseline", file=sys.stderr)
    with (
        tempfile.TemporaryDirectory(prefix="ser-perf-", dir=temp_root) as scratch,
        _scratch_environment(scratch),
    ):
        model_path = args.model_path.resolve() if args.model_path is not None else None
        if args.stand_in:
            from perf.stand_in import write_stand_in

            suffix = "pkl" if args.profile == "fast" else "ser"
            model_path = write_stand_in(Path(scratch) / f"stand-in.{suffix}", profile=args.profile)
            args.allow_legacy = True
        if args.release_check:
            return _release_mode(args, model_path)
        if model_path is None:
            print("error: pass --model-path or --stand-in", file=sys.stderr)
            return 2
        if args.budget is not None:
            return _budget_mode(args, model_path)
        return _full_run(args, model_path)


def _release_model(manifest: ModelManifest) -> dict[str, Any]:
    identity = manifest.identity
    assert manifest.provenance is not None  # Required by inspection of safe artifacts.
    return {
        "model_id": identity.model_id,
        "model_sha256": identity.model_sha256,
        "profile": identity.profile,
        "label_set_id": identity.label_set_id,
        "artifact_format": manifest.artifact_format,
        "provenance": asdict(manifest.provenance),
        "policy": {
            "confidence_floor": manifest.confidence_floor,
            "proven_language_set_id": manifest.proven_language_set_id,
            "proven_languages": manifest.proven_languages,
        },
    }


def _inspect_release_model(
    args: argparse.Namespace, path: Path
) -> tuple[ModelManifest | None, str | None]:
    from ser._internal.analysis.errors import AnalysisFeatureVersionError
    from ser.api import AnalysisModelLoadError, AnalysisModelUnavailableError, UtteranceAnalyzer

    try:
        manifest = UtteranceAnalyzer.inspect_model(
            profile=args.profile, model_path=path, allow_legacy_baseline=False
        )
    except (AnalysisModelLoadError, AnalysisModelUnavailableError) as exc:
        if isinstance(exc, AnalysisFeatureVersionError):
            print(str(exc), file=sys.stderr)
        error = (
            "legacy_model"
            if str(exc) == "The legacy model requires baseline opt-in."
            else "model_inspection_failed"
        )
        return None, error
    if manifest.identity.model_sha256 != args.model_sha256:
        return None, "model_digest_mismatch"
    if manifest.artifact_format != "safe":
        return None, "legacy_model"
    return manifest, None


def _stand_in_manifest(manifest: ModelManifest) -> bool:
    identity = manifest.identity.model_id.casefold()
    if manifest.baseline or identity.startswith("baseline:"):
        return True
    if re.search(r"(^|[^a-z0-9])stand[-_]in([^a-z0-9]|$)", identity):
        return True
    provenance = manifest.provenance
    if provenance is None:
        return False
    records = provenance.datasets
    if not isinstance(provenance.encoder, str) and provenance.encoder is not None:
        records += (provenance.encoder,)
    return any(
        record.source.casefold() in {"generated", "fixture", "synthetic", "stand-in"}
        or record.name.casefold() in {"generated", "fixture", "synthetic", "stand-in"}
        for record in records
    )


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z")


def _print_release(result: dict[str, Any]) -> int:
    from tests.suites.unit.analysis._json_schema_subset import unsupported_keywords, validate

    result["ended_utc"] = _utc_now()
    report.assert_no_private_data(result, [str(Path.home()), getpass.getuser()])
    schema = json.loads(Path(__file__).with_name("release.schema.json").read_text())
    encoded = json.dumps(result, allow_nan=False)
    keywords = unsupported_keywords(schema)
    if keywords:
        raise ValueError(f"unsupported release schema keywords: {sorted(keywords)}")
    errors = validate(json.loads(encoded), schema)
    if errors:
        raise ValueError("invalid release verdict: " + "; ".join(errors))
    print(encoded)
    return 0 if result["passed"] else 1


def _release_measurement(number: int, run: dict[str, Any]) -> dict[str, Any]:
    cold = run.get("starts", {}).get("cold", {})
    measurement = {
        "run": number,
        "first_result_s": run["cold_start_s"],
        "first_status": run["first_status"],
        "peak_rss_bytes": run["peak_rss_bytes"],
        "pinned_cpus": run["pinned_cpus"],
        "cold_status": cold.get("status"),
        "cold_ready_s": cold.get("seconds"),
        "load_before_wait": run["settle"]["load_before_wait"],
        "settle_wait_s": run["settle"]["settle_wait_s"],
        "load_before": run["host_load"]["before"]["load_1m"],
        "load_after": run["host_load"]["after"]["load_1m"],
        "other_busy_cores": run["other_busy_cores"],
        "cells": [
            {
                "duration_s": cell["duration_s"],
                "calls": len(cell["times_s"]),
                "times_s": cell["times_s"],
                "statuses": [
                    {"status": status, "count": count} for status, count in cell["statuses"].items()
                ],
                "warmup_status_counts": cell["warmup_status_counts"],
            }
            for cell in run["cells"]
        ],
    }
    for field in (
        "peak_rss_per_address_space_bytes",
        "address_space_dedup_samples",
        "address_space_checks_unavailable",
    ):
        if field in run:
            measurement[field] = run[field]
    return measurement


def _release_mode(args: argparse.Namespace, model_path: Path | None) -> int:
    from ser import __version__
    from ser.api import UTTERANCE_SCHEMA_VERSION, AnalysisConfig

    started = _utc_now()
    commit, dirty = system.git_commit(REPO_ROOT, include_untracked=True)
    targets = AnalysisConfig().targets
    latency = args.release_check == "u7"
    machine = _machine(os.cpu_count() or 0)
    machine.pop("thread_env")
    libraries: dict[str, str | None] = {name: version(name) for name in RELEASE_LIBRARIES}
    if not latency:
        try:
            libraries["onnxruntime"] = version("onnxruntime")
        except PackageNotFoundError:
            libraries["onnxruntime"] = None
    result: dict[str, Any] = {
        "schema": RELEASE_SCHEMA if latency else MEMORY_RELEASE_SCHEMA,
        "check": args.release_check,
        "limit": targets.p95_real_time_factor if latency else targets.steady_memory_bytes,
        "unit": "real_time_factor" if latency else "bytes",
        "measured": None,
        "runs": 0,
        "requested_runs": args.runs,
        "passed": False,
        "model_source": "stand_in" if args.stand_in else "explicit",
        "requested_model_sha256": None if args.stand_in else args.model_sha256,
        "model": None,
        "ser": {"commit": commit, "dirty": dirty},
        "analyser": {"record_version": UTTERANCE_SCHEMA_VERSION, "version": __version__},
        "machine": machine,
        "libraries": libraries,
        "started_utc": started,
        "threads": 2,
        "pinned_cpus": None,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "max_load_before": args.max_load_before,
        "max_other_busy_cores": args.max_other_busy_cores,
        "clip_durations": DURATIONS_S,
        "noisy": False,
        "clean_host": None,
        "noisy_reasons": [],
        "measurements": [],
        "failures": [],
    }
    cfg = _cell_config(args, model_path, DURATIONS_S)
    if not latency:
        result["memory_metric"] = RELEASE_MEMORY_METRIC
        cfg["deduplicate_address_spaces"] = True
    result.update(
        worker_nice=cfg["worker_nice"],
        worker_start_timeout_s=cfg["worker_start_timeout_s"],
        clip_encoding="float32",
    )
    if args.stand_in:
        result.update(error="stand_in_model")
        return _print_release(result)
    assert model_path is not None
    manifest, error = _inspect_release_model(args, model_path)
    if manifest is None:
        result.update(error=error)
        return _print_release(result)
    result["model"] = _release_model(manifest)
    if _stand_in_manifest(manifest):
        result.update(error="stand_in_model")
        return _print_release(result)
    cfg.update(
        model_sha256=manifest.identity.model_sha256,
        allow_legacy=False,
        language=manifest.proven_languages[0] if manifest.proven_languages else None,
        settle_load=args.max_load_before,
    )
    runs: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    try:
        for _ in range(args.runs):
            runs.append(run_cell({**cfg, "threads": 2}, pin=True))
    except RuntimeError as exc:
        print(f"release measurement failed: {exc}", file=sys.stderr)
        result["error"] = "measurement_failed"
        failures.append({"run": len(runs) + 1, "phase": "measurement", "status": "error"})
    result["runs"] = len(runs)
    result["measurements"] = [_release_measurement(i, run) for i, run in enumerate(runs, 1)]
    if runs:
        result["pinned_cpus"] = runs[0]["pinned_cpus"]
    reasons = [
        f"run={number}: {reason}"
        for number, run in enumerate(runs, start=1)
        for reason in _noise_reasons(args, run)
    ]
    result.update(
        noisy=bool(reasons), clean_host=not reasons if runs else None, noisy_reasons=reasons
    )
    with_result = [r for r in runs if r["first_status"] is not None]
    for number, run in enumerate(runs, start=1):
        failures.extend(
            {"run": number, **failure}
            for failure in _analysis_failures(run, DURATIONS_S, args.repeats, RELEASE_COMPLETED)
        )
    valid = len(runs) == args.runs and not failures
    if not valid:
        result.setdefault("error", "incomplete_or_non_ok_analysis")
        result["failures"] = failures
    if latency:
        per_clip = []
        for duration in DURATIONS_S:
            times = [
                elapsed
                for r in runs
                for c in r["cells"]
                if c["duration_s"] == duration
                for elapsed in c["times_s"]
            ]
            if times:
                per_clip.append(
                    {"duration_s": duration, "p95_s": percentile(times, 95), "calls": len(times)}
                )
        worst = max((c["p95_s"] / c["duration_s"] for c in per_clip), default=None)
        first = max((r["cold_start_s"] for r in with_result), default=None)
        result.update(
            measured=worst,
            clips=per_clip,
            first_result_s=first,
            first_result_limit_s=targets.cold_start_s,
            passed=(
                valid
                and worst is not None
                and worst <= targets.p95_real_time_factor
                and first is not None
                and first <= targets.cold_start_s
            ),
        )
    else:
        peak = max((r["peak_rss_per_address_space_bytes"] for r in with_result), default=None)
        result.update(
            measured=peak,
            passed=valid and peak is not None and peak <= targets.steady_memory_bytes,
        )
    return _print_release(result)


def _analysis_failures(
    run: dict[str, Any],
    durations: tuple[float, ...],
    repeats: int,
    completed: frozenset[str] = frozenset({"ok"}),
    *,
    check_warmup: bool = True,
) -> Iterator[dict[str, Any]]:
    if run["first_status"] not in completed:
        status = run["first_status"] or run.get("starts", {}).get("cold", {}).get("status")
        yield {
            "phase": "first_result",
            "duration_s": durations[0],
            "status": status or "missing",
        }
    warm = run.get("starts", {}).get("warm")
    if warm and warm["status"] != "ready":
        yield {"phase": "warm_start", "duration_s": durations[0], "status": warm["status"]}
    cells = {cell["duration_s"]: cell for cell in run["cells"]}
    for duration in durations:
        cell = cells.get(duration)
        if cell is None or (
            len(cell["times_s"]) != repeats or sum(cell["statuses"].values()) != repeats
        ):
            yield {"phase": "timed", "duration_s": duration, "status": "incomplete"}
        if cell is not None:
            phases = [("timed", cell["statuses"])]
            if check_warmup:
                phases.append(("warmup", cell["warmup_status_counts"]))
            for phase, statuses in phases:
                for status, count in statuses.items():
                    if status not in completed:
                        yield {
                            "phase": phase,
                            "duration_s": duration,
                            "status": status,
                            "count": count,
                        }


def _cell_config(
    args: argparse.Namespace, model_path: Path | None, durations: tuple[float, ...]
) -> dict[str, Any]:
    return {
        "profile": args.profile,
        "model_path": None if model_path is None else str(model_path),
        "allow_legacy": args.allow_legacy,
        "durations_s": list(durations),
        "repeats": args.repeats,
        "warmup": args.warmup,
        "worker_nice": args.worker_nice if args.worker_nice is not None else 19,
        "worker_start_timeout_s": args.worker_start_timeout,
    }


def _noise_reasons(args: argparse.Namespace, run: dict[str, Any]) -> tuple[str, ...]:
    return assess_noise(
        load_before=run["host_load"]["before"]["load_1m"],
        other_busy_cores=run["other_busy_cores"],
        max_load_before=args.max_load_before,
        max_other_busy_cores=args.max_other_busy_cores,
    ).reasons


def _full_run(args: argparse.Namespace, model_path: Path) -> int:
    from ser.api import UtteranceAnalyzer

    manifest = UtteranceAnalyzer.inspect_model(
        profile=args.profile, model_path=model_path, allow_legacy_baseline=args.allow_legacy
    )
    identity = manifest.identity
    cfg_base = {
        **_cell_config(args, model_path, args.durations),
        "model_sha256": identity.model_sha256,
        "language": manifest.proven_languages[0] if manifest.proven_languages else None,
        "contention": args.contention,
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
    failures = 0
    pinned: dict[str, str | None] = {}
    priorities = (
        (0, 5, 19) if args.contention and args.worker_nice is None else (cfg_base["worker_nice"],)
    )
    conditions = [
        (threads, nice, load)
        for threads in args.threads
        for load in (CONTENTION_PROCESSES if args.contention else (0,))
        for nice in priorities
    ]
    for threads, nice, processes in conditions:
        runs = []
        for number in range(1, args.runs + 1):
            run = run_cell(
                {**cfg_base, "threads": threads, "worker_nice": nice, "load_processes": processes},
                pin=not args.no_pin,
            )
            condition = f"threads={threads} nice={nice} load={processes} run={number}"
            reasons += [f"{condition}: {r}" for r in _noise_reasons(args, run)]
            non_ok += sum(
                count
                for cell in run["cells"]
                for status, count in cell["statuses"].items()
                if status != "ok"
            )
            failures += any(
                _analysis_failures(run, args.durations, args.repeats, check_warmup=False)
            )
            pinned[str(threads)] = run["pinned_cpus"]
            runs.append(run)
            print(f"{condition}: measured", file=sys.stderr, flush=True)
        per_thread.append(
            {
                "threads": threads,
                "worker_nice": nice,
                "load_processes": processes,
                "estimated_core_share": (
                    _core_share(threads, nice, processes) if args.contention else None
                ),
                **report.aggregate_runs(runs, args.durations),
            }
        )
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
            "threads": sorted({threads for threads, _, _ in conditions}),
            "repeats": args.repeats,
            "warmup": args.warmup,
            "runs": args.runs,
            "pinned_cpus": pinned,
            "isolation": "worker",
            "contention": args.contention,
            "worker_nice": sorted({nice for _, nice, _ in conditions}),
            "load_processes": sorted({load for _, _, load in conditions}),
            "worker_start_timeout_s": args.worker_start_timeout,
            "clip_encoding": "pcm16_decoded_to_float32" if args.contention else "float32",
            "memory": "sum of resident set of analyser process tree, sampled every 20 ms",
            "thresholds": {
                "max_load_before": args.max_load_before,
                "max_other_busy_cores": args.max_other_busy_cores,
                "stability_tolerance": 0.10,
            },
        },
        "load": {"before": load_before, "after": system.load_average()},
        "status": {
            **report.verdict(per_thread, reasons),
            "non_ok_records": non_ok,
            "failed_runs": failures,
        },
        "results": per_thread,
    }
    report.assert_no_private_data(document, [str(Path.home()), getpass.getuser()])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{document['date']}-{host}-{_slug(str(identity.model_id))}"
    if args.contention:
        stem += "-contention"
    (args.out_dir / f"{stem}.json").write_text(report.to_json(document))
    (args.out_dir / f"{stem}.md").write_text(report.render_markdown(document))
    print(f"wrote {args.out_dir / stem}.json and .md")
    print(
        f"noisy={document['status']['noisy']} unstable={document['status']['unstable']}"
        f" non_ok_records={non_ok} failed_runs={failures}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
