"""Aggregation of repeated runs, the private-data check, and the Markdown table."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from typing import Any

from perf.stats import agreement, percentile

SCHEMA = "ser.perf/v1"


def aggregate_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Combines repeated runs of one thread count: medians of medians, worst-case memory."""
    if not runs:
        raise ValueError("no runs to aggregate")
    durations: list[dict[str, Any]] = []
    for index, first in enumerate(runs[0]["cells"]):
        cells = [run["cells"][index] for run in runs]
        p50s = [float(c["p50_s"]) for c in cells]
        durations.append(
            {
                "duration_s": first["duration_s"],
                "p50_s": percentile(p50s, 50),
                "p95_s": percentile([float(c["p95_s"]) for c in cells], 50),
                "rtf_p50": percentile([float(c["rtf_p50"]) for c in cells], 50),
                "rtf_p95": percentile([float(c["rtf_p95"]) for c in cells], 50),
                "peak_rss_mib": max(float(c["peak_rss_mib"]) for c in cells),
                "p50_s_per_run": p50s,
                "stable": agreement(p50s),
            }
        )
    stability = [d["stable"] for d in durations]
    return {
        "runs": len(runs),
        "cold_start_s": percentile([float(r["cold_start_s"]) for r in runs], 50),
        "cold_start_s_per_run": [float(r["cold_start_s"]) for r in runs],
        "load_s": percentile([float(r["load_s"]) for r in runs], 50),
        "idle_rss_mib": percentile([float(r["idle_rss_mib"]) for r in runs], 50),
        "peak_rss_mib": max(float(r["peak_rss_mib"]) for r in runs),
        "durations": durations,
        "stable": None if None in stability else all(stability),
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
    if not status["stability_checked"]:
        marks.append("stability not checked (fewer than 3 runs)")
    lines = [
        f"# Performance: {model['model_id']} ({model['profile']})",
        "",
        f"- Date: {document['date']}; host: {document['host']}",
        f"- CPU: {machine['cpu_model']}, {machine['cores']} cores, {machine['mem_total_gib']} GiB,"
        f" kernel {machine['kernel']}",
        f"- SER commit: {document['ser']['commit']}"
        + (" (dirty tree)" if document["ser"]["dirty"] else ""),
        f"- Model SHA-256: {model['sha256']}"
        + (" (stand-in, meaningless output)" if model["stand_in"] else ""),
        f"- Load average before/after: {document['load']['before']:.2f} / {document['load']['after']:.2f}",
        f"- Status: {'; '.join(marks) if marks else 'clean'}",
        "",
        "| Threads | Clip s | p50 s | p95 s | RTF p50 | RTF p95 | Cold start s | Idle MiB |"
        " Peak MiB | Stable |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for entry in document["results"]:
        for cell in entry["durations"]:
            lines.append(
                f"| {entry['threads']} | {cell['duration_s']:g} | {cell['p50_s']:.3f} |"
                f" {cell['p95_s']:.3f} | {cell['rtf_p50']:.3f} | {cell['rtf_p95']:.3f} |"
                f" {entry['cold_start_s']:.2f} | {entry['idle_rss_mib']:.0f} |"
                f" {cell['peak_rss_mib']:.0f} | {_mark(cell['stable'])} |"
            )
    lines.append("")
    return "\n".join(lines)
