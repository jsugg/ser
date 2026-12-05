"""One measurement cell: repeated analyses of generated clips with an injectable clock."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from perf.clips import SAMPLE_RATE_HZ, make_clip
from perf.stats import summarise


class Analyzer(Protocol):
    def analyze(self, audio: Any, *, sample_rate_hz: int, language: Any = None) -> Any: ...


class PeakSampler(Protocol):
    def reset(self) -> None: ...

    def peak_kib(self) -> int: ...


class ThreadedPeakSampler:
    """Samples a memory reading on a thread and keeps the maximum."""

    def __init__(self, read_kib: Callable[[], int], interval_s: float = 0.02) -> None:
        self._read = read_kib
        self._interval = interval_s
        self._peak = 0
        self._run_peak = 0
        self._failure: Exception | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def reset(self) -> None:
        self._sample(reset=True)

    def peak_kib(self) -> int:
        return self._sample()

    def run_peak_kib(self) -> int:
        if self._failure is not None:
            raise self._failure
        self._sample()
        return self._run_peak

    def _sample(self, *, reset: bool = False) -> int:
        with self._lock:
            rss = self._read()
            self._run_peak = max(self._run_peak, rss)
            self._peak = rss if reset else max(self._peak, rss)
            return self._peak

    def _loop(self) -> None:
        try:
            while not self._stop.wait(self._interval):
                self._sample()
        except Exception as exc:
            self._failure = exc


def measure_cell(
    analyzer: Analyzer,
    *,
    duration_s: float,
    repeats: int,
    warmup: int,
    clock: Callable[[], float],
    sampler: PeakSampler,
    seed: int = 0,
    pcm16: bool = False,
    language: str | None = None,
) -> dict[str, Any]:
    """Times ``repeats`` analyses of one generated clip after ``warmup`` untimed ones."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    clip = make_clip(duration_s, seed=seed, pcm16=pcm16)
    warmup_status_counts: dict[str, int] = {}
    for _ in range(warmup):
        record = analyzer.analyze(clip, sample_rate_hz=SAMPLE_RATE_HZ, language=language)
        status = str(record["status"])
        warmup_status_counts[status] = warmup_status_counts.get(status, 0) + 1
    sampler.reset()
    statuses: dict[str, int] = {}
    times: list[float] = []
    for _ in range(repeats):
        start = clock()
        record = analyzer.analyze(clip, sample_rate_hz=SAMPLE_RATE_HZ, language=language)
        times.append(clock() - start)
        status = str(record["status"])
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "duration_s": duration_s,
        **summarise(times, duration_s),
        "peak_rss_mib": round(sampler.peak_kib() / 1024, 1),
        "statuses": statuses,
        "warmup_status_counts": warmup_status_counts,
        "times_s": times,
    }


def measure_durations(
    analyzer: Analyzer,
    durations_s: Sequence[float],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    return [measure_cell(analyzer, duration_s=d, **kwargs) for d in durations_s]
