"""Machine facts read from /proc: CPU model, load, CPU use, process-tree memory."""

from __future__ import annotations

import os
import platform
import re
import subprocess
from pathlib import Path

CLOCK_TICKS = os.sysconf("SC_CLK_TCK")


def cpu_model(proc: Path = Path("/proc")) -> str:
    for line in (proc / "cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def mem_total_gib(proc: Path = Path("/proc")) -> float:
    for line in (proc / "meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return round(int(line.split()[1]) / (1024 * 1024), 2)
    return 0.0


def load_average(proc: Path = Path("/proc")) -> float:
    """One-minute load average."""
    return float((proc / "loadavg").read_text().split()[0])


def system_busy_cores_seconds(proc: Path = Path("/proc")) -> float:
    """Cumulative non-idle CPU seconds of the whole machine, summed over cores."""
    fields = (proc / "stat").read_text().splitlines()[0].split()[1:]
    user, nice, system, _idle, _iowait, irq, softirq, steal = (int(x) for x in fields[:8])
    return (user + nice + system + irq + softirq + steal) / CLOCK_TICKS


def _children_map(proc: Path) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        ppid = int(stat[stat.rindex(")") + 2 :].split()[1])
        children.setdefault(ppid, []).append(int(entry.name))
    return children


def process_tree(pid: int, proc: Path = Path("/proc")) -> list[int]:
    """``pid`` and all of its live descendants."""
    children = _children_map(proc)
    found = [pid]
    for current in found:
        found.extend(children.get(current, []))
    return found


def tree_rss_kib(pid: int, proc: Path = Path("/proc")) -> int:
    """Resident memory of ``pid`` and its descendants, in KiB."""
    total = 0
    for member in process_tree(pid, proc):
        try:
            status = (proc / str(member) / "status").read_text()
        except OSError:
            continue
        match = re.search(r"^VmRSS:\s+(\d+)\s+kB", status, re.MULTILINE)
        if match:
            total += int(match.group(1))
    return total


def git_commit(repo: Path) -> tuple[str, bool]:
    """HEAD commit and whether the work tree has uncommitted changes."""
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return head, bool(dirty)
