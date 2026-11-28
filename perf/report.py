"""Aggregation of repeated runs, the private-data check, and the Markdown table."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from typing import Any

from perf.stats import agreement, percentile

SCHEMA = "ser.perf/v1"


def _median(values: Sequence[float]) -> float | None:
    return percentile(values, 50) if values else None


def _stable(values: Sequence[float], runs: int) -> bool | None:
    return agreement(values) if len(values) == runs and runs >= 3 else None


def aggregate_runs(
    runs: Sequence[dict[str, Any]], durations_s: Sequence[float] | None = None
) -> dict[str, Any]:
    """Summarises one condition without treating missing calls as zero latency."""
    if not runs:
        raise ValueError("no runs to aggregate")
    durations: list[dict[str, Any]] = []
    if durations_s is None:
        durations_s = sorted({c["duration_s"] for run in runs for c in run["cells"]})
    for duration in durations_s:
        cells = [c for run in runs for c in run["cells"] if c["duration_s"] == duration]
        series = {
            metric: [float(c[metric]) for c in cells if metric in c]
            for metric in ("p50_s", "p95_s", "p99_s", "rtf_p50", "rtf_p95", "peak_rss_mib")
        }
        calls = [sum(c.get("statuses", {}).values()) for c in cells]
        timeouts = [c.get("statuses", {}).get("timeout", 0) for c in cells]
        rates = [t / n for t, n in zip(timeouts, calls, strict=True) if n]
        durations.append(
            {
                "duration_s": duration,
                "runs": len(cells),
                "calls": sum(calls),
                "timeouts": sum(timeouts),
                **{key: _median(values) for key, values in series.items()},
                "peak_rss_mib": max(series["peak_rss_mib"], default=None),
                "p50_s_per_run": series["p50_s"],
                "stable": _stable(series["p50_s"], len(runs)),
                "metric_stability": {
                    key: _stable(series[key], len(runs))
                    for key in ("p50_s", "p95_s", "p99_s", "peak_rss_mib")
                }
                | {"timeout_rate": _stable(rates, len(runs))},
            }
        )
    startup = {}
    for phase in ("cold", "cold_retry", "warm"):
        attempts = [run["starts"][phase] for run in runs if phase in run.get("starts", {})]
        if not attempts:
            continue
        ready = [a["seconds"] for a in attempts if a["status"] == "ready"]
        times = [float(a["status"] == "timeout") for a in attempts]
        startup[phase] = {
            "attempts": len(attempts),
            "ready": len(ready),
            "timeouts": sum(times),
            "errors": sum(a["status"] == "error" for a in attempts),
            "ready_s": _median(ready),
            "ready_stable": _stable(ready, len(runs)),
            "timeout_stable": _stable(times, len(runs)),
        }
    stability = [d["stable"] for d in durations]
    series = {
        key: [float(r[key]) for r in runs if r.get(key) is not None]
        for key in ("cold_start_s", "load_s", "idle_rss_mib", "peak_rss_mib")
    }
    return {
        "runs": len(runs),
        **{key: _median(values) for key, values in series.items()},
        "cold_start_s_per_run": series["cold_start_s"],
        "peak_rss_mib": max(series["peak_rss_mib"], default=None),
        "sample_counts": {key: len(values) for key, values in series.items()},
        "metric_stability": {key: _stable(values, len(runs)) for key, values in series.items()},
        "durations": durations,
        "stable": False if False in stability else None if None in stability else True,
        "startup": startup,
        "per_run": [
            r | {"cells": [{k: v for k, v in c.items() if k != "times_s"} for c in r["cells"]]}
            for r in runs
            if "host_load" in r
        ],
    }


def verdict(per_thread: Iterable[dict[str, Any]], noise_reasons: Sequence[str]) -> dict[str, Any]:
    """Run-level marks. ``unstable`` is true if any cell disagreed beyond tolerance.

    ``stability_checked`` is false when fewer than two runs were made.
    """
    stable = [t["stable"] for t in per_thread]
    return {
        "noisy": bool(noise_reasons),
        "noisy_reasons": list(noise_reasons),
        "unstable": any(s is False for s in stable),
        "stability_checked": None not in stable,
    }


def assert_no_private_data(document: Any, forbidden: Sequence[str]) -> None:
    """Raises if any string in ``document`` contains a home path or user name."""
    patterns = [
        re.compile(rf"(?<![\w.-]){re.escape(token)}(?![\w-])") for token in forbidden if token
    ]
    for text in _strings(document):
        for pattern in patterns:
            if pattern.search(text):
                raise ValueError("result contains a private path or user name")


def _strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _strings(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _strings(item)


def to_json(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def _mark(value: bool | None) -> str:
    return {True: "yes", False: "NO", None: "n/a"}[value]


def _number(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _ratio(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator} ({numerator / denominator:.1%})" if denominator else "0/0"


def render_markdown(document: dict[str, Any]) -> str:
    """Markdown report generated from the result JSON."""
    machine = document["machine"]
    model = document["model"]
    status = document["status"]
    marks = []
    if status["noisy"]:
        marks.append("**NOISY** (" + "; ".join(status["noisy_reasons"]) + ")")
    if status["unstable"]:
        marks.append("**UNSTABLE** (repeated runs disagree by more than 10%)")
    if status.get("non_ok_records"):
        marks.append(f"**{status['non_ok_records']} analyses returned a status other than ok**")
    if status.get("failed_runs"):
        marks.append(f"**{status['failed_runs']} runs failed**")
    if not status["stability_checked"]:
        marks.append("stability not checked (fewer than 3 runs)")
    settings = document.get("settings", {})
    contention = settings.get("contention", False)
    timeout = settings.get("worker_start_timeout_s")
    headline = (
        "Sharing a CPU with a busy process can delay worker startup and responses"
        if contention
        else f"Performance: {model['model_id']} ({model['profile']})"
    )
    lines = [
        f"# {headline}",
        "",
        *([f"- Model: {model['model_id']} ({model['profile']})"] if contention else []),
        f"- Date: {document['date']}; host: {document['host']}",
        f"- CPU: {machine['cpu_model']}, {machine['cores']} cores, {machine['mem_total_gib']} GiB,"
        f" kernel {machine['kernel']}",
        f"- SER commit: {document['ser']['commit']}"
        + (" (dirty tree)" if document["ser"]["dirty"] else ""),
        f"- Model SHA-256: {model['sha256']}"
        + (" (stand-in, meaningless output)" if model["stand_in"] else ""),
        *([f"- Worker start timeout: {timeout:g} s"] if timeout is not None else []),
        f"- Load average before/after: {document['load']['before']:.2f} / {document['load']['after']:.2f}",
        f"- Status: {'; '.join(marks) if marks else 'clean'}",
        "",
        "Stable = three runs agree within 10% (spread / median). Latencies include all returned statuses."
        " Each percentile is the median of the per-run percentiles.",
        "",
        *(
            [
                "A free CPU can let a worker thread run at full speed. Core share estimates use "
                "Linux nice weights for one busy worker thread on a shared CPU, with the "
                "neighbours spread as evenly as possible. They exclude other host activity.",
                "",
            ]
            if contention
            else []
        ),
        "| Threads | Load processes | Nice | Clip s | Runs | Calls | Timeouts | p50 s | p95 s |"
        " p99 s | RTF p50 | RTF p95 | Peak MiB | Stable p50 / p95 / p99 / timeout / peak |"
        " Estimated core share |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for entry in document["results"]:
        core_share = entry.get("estimated_core_share")
        share = "n/a" if core_share is None else f"{core_share:.2%}"
        for cell in entry["durations"]:
            stability = cell.get("metric_stability", {"p50_s": cell["stable"]})
            metric_marks = " / ".join(
                _mark(stability.get(k))
                for k in ("p50_s", "p95_s", "p99_s", "timeout_rate", "peak_rss_mib")
            )
            values = [
                _number(cell.get(k))
                for k in ("p50_s", "p95_s", "p99_s", "rtf_p50", "rtf_p95", "peak_rss_mib")
            ]
            lines.append(
                f"| {entry['threads']} | {entry.get('load_processes', 0)}"
                f" | {entry.get('worker_nice', 19)} | {cell['duration_s']:g}"
                f" | {cell.get('runs', entry['runs'])} | {cell.get('calls', 0)}"
                f" | {_ratio(cell.get('timeouts', 0), cell.get('calls', 0))}"
                f" | {' | '.join(values)} | {metric_marks} | {share} |"
            )
    lines.extend(
        [
            "",
            "| Threads | Load processes | Nice | Phase | Successful starts | Start timeouts |"
            " Other errors | Median ready s | Stable ready / timeout | Estimated core share |",
            "|---:|---:|---:|:---|---:|---:|---:|---:|:---:|---:|",
        ]
    )
    for entry in document["results"]:
        condition = f"{entry['threads']} | {entry.get('load_processes', 0)} | {entry.get('worker_nice', 19)}"
        core_share = entry.get("estimated_core_share")
        share = "n/a" if core_share is None else f"{core_share:.2%}"
        for phase, row in entry.get("startup", {}).items():
            lines.append(
                f"| {condition} | {phase.replace('_', ' ')} | {row['ready']}/{row['attempts']} |"
                f" {_ratio(int(row['timeouts']), row['attempts'])} | {row['errors']} |"
                f" {_number(row['ready_s'])} | {_mark(row['ready_stable'])}"
                f" / {_mark(row['timeout_stable'])} | {share} |"
            )
    lines.extend(
        [
            "",
            "| Threads | Load processes | Nice | First result s (n) | Idle MiB (n) |"
            " Whole-run peak MiB (n) | Stable first / idle / peak | Estimated core share |",
            "|---:|---:|---:|---:|---:|---:|:---:|---:|",
        ]
    )
    for entry in document["results"]:
        core_share = entry.get("estimated_core_share")
        share = "n/a" if core_share is None else f"{core_share:.2%}"
        keys = ("cold_start_s", "idle_rss_mib", "peak_rss_mib")
        samples = entry.get("sample_counts", {})
        stable = entry.get("metric_stability", {})
        values = [f"{_number(entry[k])} ({samples.get(k, entry['runs'])})" for k in keys]
        metric_marks = " / ".join(_mark(stable.get(k)) for k in keys)
        lines.append(
            f"| {entry['threads']} | {entry.get('load_processes', 0)}"
            f" | {entry.get('worker_nice', 19)} | {' | '.join(values)} | {metric_marks} | {share} |"
        )
    lines.append("")
    return "\n".join(lines)
