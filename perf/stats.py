"""Statistics and run-quality rules for the performance harness. Pure functions, no timing."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

STABILITY_TOLERANCE = 0.10
NOISY_LOAD_BEFORE = 1.0
NOISY_OTHER_BUSY_CORES = 0.5


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile ``q`` (0 to 100) of a non-empty sample."""
    if not values:
        raise ValueError("percentile of an empty sample")
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be within 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarise(times_s: Sequence[float], audio_s: float) -> dict[str, float | int]:
    """Wall-time percentiles and real-time factors for repeated analyses of one clip."""
    if audio_s <= 0:
        raise ValueError("audio_s must be positive")
    p50 = percentile(times_s, 50)
    p95 = percentile(times_s, 95)
    return {
        "n": len(times_s),
        "p50_s": p50,
        "p95_s": p95,
        "p99_s": percentile(times_s, 99),
        "min_s": min(times_s),
        "max_s": max(times_s),
        "rtf_p50": p50 / audio_s,
        "rtf_p95": p95 / audio_s,
    }


def agreement(values: Sequence[float], tolerance: float = STABILITY_TOLERANCE) -> bool | None:
    """True when the spread of ``values`` is within ``tolerance`` of their median.

    Returns None when fewer than two values exist, so agreement cannot be judged.
    """
    if len(values) < 2:
        return None
    median = percentile(values, 50)
    if median <= 0:
        return all(value == 0 for value in values)
    return (max(values) - min(values)) / median <= tolerance


@dataclass(frozen=True)
class Noise:
    """Outcome of the noise check for one run."""

    noisy: bool
    reasons: tuple[str, ...]


def assess_noise(
    *,
    load_before: float,
    other_busy_cores: float | None,
    max_load_before: float = NOISY_LOAD_BEFORE,
    max_other_busy_cores: float = NOISY_OTHER_BUSY_CORES,
) -> Noise:
    """Marks a run noisy when other work was already running or ran during it.

    ``load_before`` is read before the harness starts anything, so it is other load.
    ``other_busy_cores`` is whole-machine CPU use minus the analyser's process tree.
    The load average after the run includes the harness; it is recorded, not judged.
    """
    reasons: list[str] = []
    if load_before > max_load_before:
        reasons.append(f"load average before the run {load_before:.2f} > {max_load_before:.2f}")
    if other_busy_cores is None:
        reasons.append("other CPU use could not be measured")
    elif other_busy_cores > max_other_busy_cores:
        reasons.append(
            f"other processes used {other_busy_cores:.2f} cores > {max_other_busy_cores:.2f}"
        )
    return Noise(bool(reasons), tuple(reasons))


@dataclass(frozen=True)
class BudgetResult:
    """Outcome of the budget check."""

    passed: bool
    elapsed_s: float
    limit_s: float
    detail: str


def check_budget(
    run_once: Callable[[], bool],
    limit_s: float,
    clock: Callable[[], float],
) -> BudgetResult:
    """Times ``run_once`` (load plus one analysis); it returns whether the record was ok."""
    start = clock()
    ok = run_once()
    elapsed = clock() - start
    if not ok:
        return BudgetResult(False, elapsed, limit_s, "analysis did not return status ok")
    if elapsed > limit_s:
        return BudgetResult(False, elapsed, limit_s, "over the time limit")
    return BudgetResult(True, elapsed, limit_s, "within the time limit")
