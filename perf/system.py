"""Machine facts read from /proc: CPU model, load, CPU use, process-tree memory."""

from __future__ import annotations

import ctypes
import errno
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


def process_tree(
    pid: int, proc: Path = Path("/proc"), *, skip_unreadable_descendants: bool = False
) -> list[int]:
    """``pid`` and all of its live descendants."""
    found = [pid]
    seen = {pid}
    for current in found:
        try:
            children = _children(current, proc)
        except PermissionError:
            if current == pid or not skip_unreadable_descendants:
                raise
            continue
        for child in children:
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


_PF_FORKNOEXEC = 0x40
_KCMP_VM = 1
_KCMP_SYSCALL_64 = {"x86_64": 312, "aarch64": 272}


def _same_address_space(parent: int, child: int) -> bool:
    number = _KCMP_SYSCALL_64.get(os.uname().machine)
    if number is None or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise OSError(errno.ENOSYS, "kcmp unavailable for this architecture")
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.restype = ctypes.c_long
    comparison = int(syscall(number, parent, child, _KCMP_VM, 0, 0))
    if comparison == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return comparison == 0


def _process_stat(pid_dir: Path) -> tuple[int, int, str]:
    stat = (pid_dir / "stat").read_text().rsplit(")", 1)[1].split()
    return int(stat[1]), int(stat[6]), stat[19]  # PPID, flags and start time.


class ReleaseMemorySampler:
    """Count private RSS and one RSS observation per shared address space."""

    def __init__(self, pid: int, proc: Path = Path("/proc")) -> None:
        self._pid = pid
        self._proc = proc
        self.peak_rss_kib = 0
        self.dedup_samples = 0
        self.checks_unavailable = 0

    def __call__(self) -> int:
        root = self._proc / str(self._pid)
        match = re.search(r"^VmRSS:\s+(\d+)\s+kB", (root / "status").read_text(), re.MULTILINE)
        if match is None:
            raise RuntimeError(f"VmRSS missing for the measurement process {self._pid}.")
        rss = int(match.group(1))
        addresses = {self._pid: self._pid}
        resident = {self._pid: rss}
        dedup = False

        tree = process_tree(self._pid, self._proc, skip_unreadable_descendants=True)
        for pid in tree[1:]:
            base = self._proc / str(pid)
            try:
                observed = _process_stat(base)
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                observed = None
            try:
                status = (base / "status").read_text()
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            match = re.search(r"^VmRSS:\s+(\d+)\s+kB", status, re.MULTILINE)
            if match is None:
                continue
            child_rss = int(match.group(1))
            rss += child_rss
            address = self._owner(pid, base, observed, addresses)
            addresses[pid] = address
            # Sequential RSS reads of an active shared address space can differ.
            resident[address] = max(resident.get(address, 0), child_rss)
            dedup |= address != pid

        self.peak_rss_kib = max(self.peak_rss_kib, rss)
        self.dedup_samples += int(dedup)
        return sum(resident.values())

    def _owner(
        self,
        pid: int,
        base: Path,
        observed: tuple[int, int, str] | None,
        addresses: dict[int, int],
    ) -> int:
        if observed is None:
            return pid
        parent, flags, _ = observed
        if not flags & _PF_FORKNOEXEC or parent not in addresses:
            return pid
        try:
            if _same_address_space(parent, pid) and observed == _process_stat(base):
                return addresses[parent]
        except OSError:
            self.checks_unavailable += 1
        return pid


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
