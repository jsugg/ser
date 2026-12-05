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


def process_cpu_seconds(pid: int) -> float:
    stat = Path(f"/proc/{pid}/stat").read_text()
    fields = stat[stat.rindex(")") + 2 :].split()
    return (int(fields[11]) + int(fields[12])) / CLOCK_TICKS


def load_snapshot() -> dict[str, object]:
    uptime = subprocess.check_output(["uptime"], text=True).strip()
    busiest = subprocess.check_output(
        ["ps", "-eo", "pid,pcpu,comm", "--sort=-pcpu"], text=True
    ).splitlines()[:9]
    return {"load_1m": load_average(), "uptime": uptime, "busiest": busiest}


def _children(pid: int, proc: Path) -> list[int]:
    children: list[int] = []
    try:
        for thread in (proc / str(pid) / "task").iterdir():
            try:
                children.extend(int(c) for c in (thread / "children").read_text().split())
            except (FileNotFoundError, ProcessLookupError):
                continue
    except (FileNotFoundError, ProcessLookupError):
        pass  # The process exited while sampling.
    return children


def process_tree(pid: int, proc: Path = Path("/proc")) -> list[int]:
    """``pid`` and all of its live descendants."""
    found = [pid]
    seen = {pid}
    for current in found:
        for child in _children(current, proc):
            if child not in seen:
                found.append(child)
                seen.add(child)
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


def tree_rss_pss_kib(pid: int, proc: Path = Path("/proc")) -> tuple[int, int]:
    """Sum RSS and proportional RSS over one snapshot of the process tree."""
    rss = pss = 0
    for member in process_tree(pid, proc):
        try:
            rollup = (proc / str(member) / "smaps_rollup").read_text()
        except (FileNotFoundError, ProcessLookupError):
            if member == pid:
                raise
            continue  # The descendant exited or became a zombie.
        resident = re.search(r"^Rss:\s+(\d+)\s+kB", rollup, re.MULTILINE)
        proportional = re.search(r"^Pss:\s+(\d+)\s+kB", rollup, re.MULTILINE)
        if resident is None or proportional is None:
            raise RuntimeError(f"RSS or PSS missing from smaps_rollup for PID {member}.")
        rss += int(resident.group(1))
        pss += int(proportional.group(1))
    return rss, pss


def git_commit(repo: Path, *, include_untracked: bool = False) -> tuple[str, bool]:
    """HEAD commit and whether the work tree has uncommitted changes."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()
    dirty = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "status",
            "--porcelain",
            "--untracked-files=all" if include_untracked else "--untracked-files=no",
            "--ignore-submodules=none",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()
    return head, bool(dirty)
