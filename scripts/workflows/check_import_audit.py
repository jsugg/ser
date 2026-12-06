"""Read the log ``install_import_audit.py`` wrote and fail on any forbidden heavy import.

Usage: ``check_import_audit.py LOG --process ROLE [--process ROLE ...] [--worker-of ROLE]
[--summary PATH]``

It fails, naming each problem on stderr, when a logged process imported a forbidden
module, when a ``--process`` role never started under the audit, or when no analysis
worker whose parent has the ``--worker-of`` role was identified under the audit. With
``--summary`` it also writes, as JSON, every audited process with its final role and the
problems found.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path


def _records(lines: Sequence[str]) -> list[list[str]]:
    # Every line is "pid ppid role event detail"; detail is empty for start and identified.
    return [(line.split(" ", 4) + [""] * 5)[:5] for line in lines if line.strip()]


def audited(lines: Sequence[str]) -> list[str]:
    """``role pid`` of every process that started under the audit, in log order."""
    return [f"{role} {pid}" for pid, _, role, event, _ in _records(lines) if event == "start"]


def summary(lines: Sequence[str], found: Sequence[str]) -> dict[str, object]:
    """Every audited process with its final role, and the problems found."""
    records = _records(lines)
    roles = {pid: role for pid, _, role, _, _ in records}
    started = [pid for pid, _, _, event, _ in records if event == "start"]
    return {
        "processes": [{"pid": int(pid), "role": roles[pid]} for pid in started],
        "problems": list(found),
    }


def problems(lines: Sequence[str], processes: Sequence[str], worker_of: str | None) -> list[str]:
    """What the log shows wrong; empty when the audited run imported nothing forbidden."""
    records = _records(lines)
    roles = {pid: role for pid, _, role, _, _ in records}
    starts = {pid: ppid for pid, ppid, _, event, _ in records if event == "start"}
    found = [
        f"heavy module {detail.split()[0]} imported by the {role} process {pid}"
        f" (parent {ppid}, via {detail.split()[1]})"
        for pid, ppid, role, event, detail in records
        if event == "import"
    ]
    for top in processes:
        if top not in roles.values():
            found.append(f"the {top} process did not start under the import audit")
    if worker_of is not None:
        parents = {pid for pid, role in roles.items() if role == worker_of}
        if not any(
            event == "identified" and role == "analysis-worker" and starts.get(pid) in parents
            for pid, _, role, event, _ in records
        ):
            found.append(
                f"no analysis worker of the {worker_of} process started under the import audit"
            )
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check an install import-audit log.")
    parser.add_argument("log", type=Path)
    parser.add_argument("--process", action="append", default=[])
    parser.add_argument("--worker-of")
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    log: Path = args.log
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    print("audited processes: " + ", ".join(audited(lines)))
    found = problems(lines, args.process, args.worker_of)
    if args.summary is not None:
        args.summary.write_text(json.dumps(summary(lines, found)), encoding="utf-8")
    for problem in found:
        print(problem, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
