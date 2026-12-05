"""Validate and summarize a pair of release performance verdicts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tests.suites.unit.analysis._json_schema_subset import unsupported_keywords, validate


def _load(path: Path, schema: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, [f"{path.name}: cannot read JSON: {exc}"]
    if violations := validate(value, schema):
        return None, [f"{path.name}: schema: {error}" for error in violations]

    errors = []
    if value["check"] != path.stem:
        errors.append(f"check must be {path.stem}")
    if value["ser"]["dirty"]:
        errors.append("ser.dirty must be false")
    if value["clean_host"] is not True:
        errors.append("clean_host must be true")
    if not value["passed"]:
        errors.append("passed must be true")
    if path.stem == "u7":
        first, limit = value.get("first_result_s"), value.get("first_result_limit_s")
        if first is None or limit is None or first > limit:
            errors.append("first_result_s must be at most first_result_limit_s")
    return value, [f"{path.name}: {error}" for error in errors]


def summarize(directory: Path) -> tuple[dict[str, Any], list[str]]:
    schema_path = Path(__file__).with_name("release.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if keywords := unsupported_keywords(schema):
        raise ValueError(f"unsupported release schema keywords: {sorted(keywords)}")
    u7, errors7 = _load(directory / "u7.json", schema)
    u8, errors8 = _load(directory / "u8.json", schema)
    errors = errors7 + errors8
    if u7 is None or u8 is None:
        return {"verdict": "FAIL"}, errors
    for section, field in (
        ("ser", "commit"),
        ("analyser", "version"),
        ("model", "model_id"),
        ("model", "model_sha256"),
        ("model", "profile"),
    ):
        if (u7[section] or {}).get(field) != (u8[section] or {}).get(field):
            errors.append(f"{section}.{field}: u7 and u8 values differ")

    model = u7["model"] or {}
    machine = u7["machine"]
    peak = u8["measured"]
    deduplicated = u8.get("memory_metric") == "rss_per_address_space"
    peak_rss = (
        max((row["peak_rss_bytes"] for row in u8["measurements"]), default=None)
        if deduplicated
        else peak
    )
    summary = {
        "verdict": "PASS" if not errors else "FAIL",
        "commit": u7["ser"]["commit"],
        "version": u7["analyser"]["version"],
        "model_id": model.get("model_id"),
        "model_sha256": model.get("model_sha256"),
        "first_result_s": u7.get("first_result_s"),
        "p95_rtf": u7["measured"],
        "peak_rss_mib": peak_rss / (1024 * 1024) if peak_rss is not None else None,
        "host_cpu": machine["cpu_model"],
        "host_ram_gib": machine["mem_total_gib"],
    }
    if deduplicated:
        summary["peak_rss_per_address_space_mib"] = (
            peak / (1024 * 1024) if peak is not None else None
        )
    return summary, errors


def _markdown(summary: dict[str, Any]) -> str:
    labels = {
        "verdict": "Verdict",
        "commit": "Commit",
        "version": "Analyser version",
        "model_id": "Model ID",
        "model_sha256": "Model SHA-256",
        "first_result_s": "first_result_s",
        "p95_rtf": "p95 RTF",
        "peak_rss_mib": "Peak RSS (MiB)",
        "peak_rss_per_address_space_mib": "Peak RSS per address space (MiB)",
        "host_cpu": "Host CPU",
        "host_ram_gib": "Host RAM (GiB)",
    }
    rows = [
        (label, summary.get(key))
        for key, label in labels.items()
        if key != "peak_rss_per_address_space_mib" or key in summary
    ]
    return (
        "| Field | Value |\n|---|---|\n"
        + "\n".join(f"| {key} | {value if value is not None else 'n/a'} |" for key, value in rows)
        + "\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        summary, errors = summarize(args.directory)
    except (OSError, ValueError) as exc:
        print(f"release summary: cannot load schema: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(summary, indent=2) if args.as_json else _markdown(summary),
        end="\n" if args.as_json else "",
    )
    for error in errors:
        print(f"FAIL: {error}", file=sys.stderr)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
