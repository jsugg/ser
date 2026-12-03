"""Measure the Linux SER worker alone and beside a local CPU decoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from importlib import import_module
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from perf import system
from perf.clips import SAMPLE_RATE_HZ, make_clip
from perf.measure import ThreadedPeakSampler
from perf.stats import percentile, summarise

from ser.api import (
    AnalysisConfig,
    AnalysisModelLoadError,
    AnalysisModelUnavailableError,
    LanguageHint,
    UtteranceAnalyzer,
)

SCHEMA = "ser.perf.contention/v1"
DURATIONS = (5.0, 15.0, 30.0, 60.0)
SER_THREADS = 2
SER_NICE = 19
type Audio = NDArray[np.float32]
type Trial = tuple[float, float, float | None, float | None]


def summarize_cell(
    condition: str, duration: float, trials: list[Trial], idle_kib: int, peak_kib: int
) -> dict[str, object]:
    times = [end - start for start, end, _, _ in trials]
    decode_times = []
    overlaps = []
    fully_overlapped = 0
    for start, end, decode_start, decode_end in trials:
        if decode_start is not None and decode_end is not None:
            decode_times.append(decode_end - decode_start)
            overlaps.append(max(0.0, min(end, decode_end) - max(start, decode_start)))
            fully_overlapped += int(decode_start <= start and end <= decode_end)
    return {
        "condition": condition,
        "duration_s": duration,
        **summarise(times, duration),
        "rtf_max": max(times) / duration,
        "idle_rss_mib": idle_kib / 1024,
        "peak_rss_mib": peak_kib / 1024,
        "contender_p50_s": percentile(decode_times, 50) if decode_times else None,
        "contender_p95_s": percentile(decode_times, 95) if decode_times else None,
        "contender_max_s": max(decode_times) if decode_times else None,
        "fully_overlapped_calls": fully_overlapped,
        "overlap_fraction": sum(overlaps) / sum(times) if overlaps else None,
        "trials": trials,
    }


def whisper_snapshot(path: Path) -> Path:
    """Reject model IDs and snapshots that would trigger a tokenizer download."""
    if not path.is_dir():
        raise ValueError("--whisper-model must point to a local Whisper snapshot directory")
    for name in ("model.bin", "config.json", "vocabulary.json", "tokenizer.json"):
        if not (path / name).is_file():
            raise ValueError(f"local Whisper snapshot is missing {name}")
    return path.resolve()


def _whisper_decoder(snapshot: Path | None, threads: int) -> Callable[[Audio], None]:
    if snapshot is None:
        raise TypeError("Whisper requires a local model snapshot")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        TOKENIZERS_PARALLELISM="false",
    )
    whisper = import_module("faster_whisper")
    model = whisper.WhisperModel(
        str(whisper_snapshot(snapshot)),
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        num_workers=1,
        local_files_only=True,
    )

    def decode(audio: Audio) -> None:
        segments, _ = model.transcribe(
            audio, language="en", beam_size=1, vad_filter=False, no_speech_threshold=None
        )
        for _ in segments:
            pass

    return decode


def _burn_until(deadline: float, block: bytes) -> None:
    while time.monotonic() < deadline:
        hashlib.sha256(block).digest()


def _get_affinity() -> set[int]:
    getter = getattr(os, "sched_getaffinity", None)
    if getter is None:
        raise RuntimeError("CPU affinity is only supported on Linux")
    return set(getter(0))


def _set_affinity(cpus: set[int]) -> None:
    setter = getattr(os, "sched_setaffinity", None)
    if setter is None:
        raise RuntimeError("CPU affinity is only supported on Linux")
    setter(0, cpus)


def _contend(
    connection: Connection,
    kind: str,
    snapshot: Path | None,
    cpus: set[int] | None,
    threads: int,
    clips: dict[float, Audio],
    burn_s: float,
) -> None:
    with connection, ThreadPoolExecutor(max_workers=threads) as pool:
        try:
            if cpus is not None:
                _set_affinity(cpus)
            decode = _whisper_decoder(snapshot, threads) if kind == "whisper" else None
            if decode is not None:
                decode(clips[min(clips)])
            connection.send(0.0)
            block = bytes(64 * 1024)
            while True:
                duration = connection.recv()
                if duration is None:
                    return
                started = time.monotonic()
                connection.send(started)
                if decode is None:
                    jobs = [
                        pool.submit(_burn_until, started + burn_s, block) for _ in range(threads)
                    ]
                    for job in jobs:
                        job.result()
                else:
                    decode(clips[duration])
                connection.send(time.monotonic())
        except (EOFError, BrokenPipeError):
            return
        except Exception as exc:
            with suppress(EOFError, BrokenPipeError, OSError):
                connection.send(type(exc).__name__)


def receive(connection: Connection, timeout_s: float) -> float:
    if not connection.poll(timeout_s):
        raise RuntimeError("contender timed out")
    try:
        message = connection.recv()
    except EOFError as exc:
        raise RuntimeError("contender exited unexpectedly") from exc
    if not isinstance(message, float):
        raise RuntimeError(f"contender failed ({message})")
    return message


@contextmanager
def contender_process(
    kind: str,
    snapshot: Path | None,
    cpus: set[int] | None,
    threads: int,
    clips: dict[float, Audio],
    burn_s: float,
    timeout_s: float,
) -> Iterator[Connection]:
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    with parent:
        process = ctx.Process(
            target=_contend, args=(child, kind, snapshot, cpus, threads, clips, burn_s), daemon=True
        )
        with child:
            process.start()
        try:
            receive(parent, timeout_s)
            yield parent
            parent.send(None)
        finally:
            parent.close()
            process.join(1.0)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()


@contextmanager
def _affinity(cpus: set[int]) -> Iterator[None]:
    original = _get_affinity()
    _set_affinity(cpus)
    try:
        yield
    finally:
        _set_affinity(original)


def _rss_kib(pid: int) -> int:
    with Path(f"/proc/{pid}/status").open() as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    return 0


def _clips(source: Path | None, durations: tuple[float, ...]) -> dict[float, Audio]:
    if source is None:
        return {length: make_clip(length, pcm16=True) for length in durations}
    audio, rate = sf.read(source, dtype="float32")
    if rate != SAMPLE_RATE_HZ or audio.ndim != 1 or len(audio) < max(durations) * rate:
        raise ValueError("--audio needs a mono 16 kHz file at least as long as the longest clip")
    mono = np.asarray(audio, dtype=np.float32)
    return {length: mono[: round(length * rate)] for length in durations}


def _condition(
    args: argparse.Namespace,
    condition: str,
    connection: Connection | None,
    clips: dict[float, Audio],
    ser_cpus: set[int],
    digest: str,
    completed: set[tuple[str, float]],
    language: LanguageHint | None,
) -> Iterator[dict[str, object]]:
    existing = {p.pid for p in mp.active_children()}
    with _affinity(ser_cpus):
        analyzer = UtteranceAnalyzer.load(
            profile=args.profile,
            model_path=args.model,
            expected_sha256=digest,
            config=AnalysisConfig(max_threads=SER_THREADS, worker_nice=SER_NICE),
        )
    with analyzer:
        workers = [p for p in mp.active_children() if p.pid not in existing]
        if len(workers) != 1:
            raise RuntimeError("could not identify the SER worker")
        (worker,) = workers
        assert worker.pid is not None
        pid = worker.pid
        idle = _rss_kib(pid)
        if not idle or os.getpriority(os.PRIO_PROCESS, pid) != SER_NICE:
            raise RuntimeError("could not verify the SER worker RSS and priority")
        sampler = ThreadedPeakSampler(lambda: _rss_kib(pid))
        sampler.start()
        try:
            for duration, clip in clips.items():
                if (condition, duration) in completed:
                    continue
                trial: list[Trial] = []

                def analyze(clip: Audio, duration: float) -> tuple[float, float]:
                    start = time.monotonic()
                    result = analyzer.analyze(
                        clip, sample_rate_hz=SAMPLE_RATE_HZ, language=language
                    )
                    end = time.monotonic()
                    if result["status"] not in {"ok", "low_confidence"}:
                        raise RuntimeError(f"{condition} {duration:g}s returned {result['status']}")
                    return start, end

                analyze(clip, duration)
                sampler.reset()
                for _ in range(args.repeats):
                    decode_start = decode_end = None
                    if connection is not None:
                        connection.send(duration)
                        decode_start = receive(connection, args.contender_timeout)
                    start, end = analyze(clip, duration)
                    if connection is not None:
                        decode_end = receive(connection, args.contender_timeout)
                    trial.append((start, end, decode_start, decode_end))
                yield summarize_cell(condition, duration, trial, idle, sampler.peak_kib())
        finally:
            sampler.stop()


def _write_report(path: Path, document: dict[str, object]) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, delete_on_close=False) as staged:
        temporary = Path(staged.name)
        try:
            json.dump(document, staged, indent=2)
            staged.write("\n")
            staged.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _core_members(cpu: int) -> set[int]:
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    if not path.exists():
        return {cpu}
    members: set[int] = set()
    for group in path.read_text().strip().split(","):
        first, _, last = group.partition("-")
        members.update(range(int(first), int(last or first) + 1))
    return members


def _audio_digest(path: Path | None) -> str:
    if path is None:
        return "generated"
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _run(args: argparse.Namespace) -> None:
    allowed = _get_affinity()
    representatives = {min(_core_members(cpu) & allowed) for cpu in allowed}
    ser_cpus = set(args.ser_cpus or sorted(representatives)[:SER_THREADS])
    reserved = {sibling for cpu in ser_cpus & allowed for sibling in _core_members(cpu)}
    remaining = allowed - reserved
    if len(ser_cpus) != SER_THREADS or not ser_cpus <= allowed or not remaining:
        raise ValueError(
            "--ser-cpus must name two allowed CPUs and leave at least one for contention"
        )
    if args.contender_threads > len(remaining):
        raise ValueError("--contender-threads exceeds the number of CPUs outside --ser-cpus")
    if args.contender == "whisper":
        if args.whisper_model is None:
            raise ValueError("--contender whisper requires --whisper-model")
        args.whisper_model = whisper_snapshot(args.whisper_model)
    durations = tuple(sorted(set(args.durations)))
    clips = _clips(args.audio, durations)
    manifest = UtteranceAnalyzer.inspect_model(
        profile=args.profile, model_path=args.model, expected_sha256=args.model_sha256
    )
    commit, dirty = system.git_commit(
        Path(__file__).resolve().parent.parent, include_untracked=True
    )
    digest = manifest.identity.model_sha256
    language = (manifest.proven_languages or (None,))[0]
    layout = {"alone": None, "separate": sorted(remaining), "shared": sorted(allowed)}
    settings = {
        "ser_cpus": sorted(ser_cpus),
        "ser_nice": SER_NICE,
        "ser_threads": SER_THREADS,
        "contender": args.contender,
        "contender_threads": args.contender_threads,
        "contender_nice": os.getpriority(os.PRIO_PROCESS, 0),
        "contender_cpus": layout,
        "whisper_snapshot": args.whisper_model.name if args.whisper_model else None,
        "burn_s": args.burn_s if args.contender == "cpu-burn" else None,
        "durations_s": list(durations),
        "repeats": args.repeats,
        "audio": _audio_digest(args.audio),
    }
    identity = {
        "schema": SCHEMA,
        "profile": args.profile,
        "model_sha256": digest,
        "machine": {
            "cpu_model": system.cpu_model(),
            "logical_cpus": os.cpu_count(),
            "available_physical_cores": len(representatives),
            "kernel": platform.release(),
            "ram_gib": system.mem_total_gib(),
        },
        "settings": settings,
        "git_commit": commit,
        "git_dirty": dirty,
    }
    results: list[dict[str, object]] = []
    load_before = system.load_average()
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if args.resume:
            saved.setdefault("profile", "fast")
        if not args.resume or any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError("output exists and cannot be resumed with this configuration")
        results = saved["results"]
        load_before = saved["load_before_1m"]
    completed = {(str(row["condition"]), float(str(row["duration_s"]))) for row in results}
    for condition, cpus in layout.items():
        if all((condition, duration) in completed for duration in durations):
            continue
        with (
            contender_process(
                args.contender,
                args.whisper_model,
                set(cpus),
                args.contender_threads,
                clips,
                args.burn_s,
                args.contender_timeout,
            )
            if cpus is not None
            else nullcontext(None)
        ) as connection:
            for row in _condition(
                args, condition, connection, clips, ser_cpus, digest, completed, language
            ):
                results.append(row)
                _write_report(
                    args.output,
                    {
                        **identity,
                        "results": results,
                        "load_before_1m": load_before,
                        "load_after_1m": system.load_average(),
                    },
                )
                print(f"{condition} {row['duration_s']:g}s complete", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("fast", "medium", "accurate"), default="fast")
    parser.add_argument("--model", type=Path, required=True, help=".ser artifact for the profile")
    parser.add_argument("--model-sha256", help="expected SHA-256 of the artifact")
    parser.add_argument("--output", type=Path, required=True, help="JSON report path")
    parser.add_argument(
        "--resume", action="store_true", help="skip cells saved in a matching report"
    )
    parser.add_argument("--audio", type=Path, help="mono 16 kHz source for all durations")
    parser.add_argument("--durations", type=float, nargs="+", default=DURATIONS)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--ser-cpus", type=int, nargs=SER_THREADS)
    parser.add_argument("--contender", choices=("whisper", "cpu-burn"), default="cpu-burn")
    parser.add_argument(
        "--whisper-model", type=Path, help="local faster-whisper snapshot directory"
    )
    parser.add_argument("--contender-threads", type=int, default=2)
    parser.add_argument("--contender-timeout", type=float, default=120.0)
    parser.add_argument("--burn-s", type=float, default=1.0)
    args = parser.parse_args()
    if not hasattr(os, "sched_getaffinity") or not Path("/proc/self/status").is_file():
        parser.error("the benchmark requires Linux /proc and CPU affinity")
    if args.repeats < 1 or args.contender_threads < 1:
        parser.error("repeats and contender threads must be positive")
    if not all(0.3 <= duration <= 120 for duration in args.durations):
        parser.error("clip durations must be between 0.3 and 120 seconds")
    if not all(0 < value < float("inf") for value in (args.burn_s, args.contender_timeout)):
        parser.error("burn duration and contender timeout must be finite and positive")
    if args.whisper_model is not None and args.contender != "whisper":
        parser.error("--whisper-model requires --contender whisper")
    try:
        _run(args)
    except (
        AnalysisModelLoadError,
        AnalysisModelUnavailableError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        parser.exit(1, f"contention: {exc}\n")


if __name__ == "__main__":
    main()
