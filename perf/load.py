"""Disposable, pinned CPU contention; workers also exit on deadline or parent loss."""

from __future__ import annotations

import os
import selectors
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

WATCHDOG_S = 3600


def _burn(parent: int, deadline: float) -> None:
    if os.getppid() != parent or time.monotonic() >= deadline:
        return
    print("ready", flush=True)
    state = 1
    while os.getppid() == parent and time.monotonic() < deadline:
        for _ in range(8192):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF


@contextmanager
def contenders(prefix: list[str], count: int) -> Iterator[list[subprocess.Popen[str]]]:
    if not prefix and count:
        raise ValueError("contention requires taskset pinning")
    workers: list[subprocess.Popen[str]] = []
    deadline = time.monotonic() + WATCHDOG_S
    try:
        for _ in range(count):
            workers.append(
                subprocess.Popen(
                    [*prefix, sys.executable, "-m", "perf.load", str(os.getpid()), str(deadline)],
                    cwd=Path(__file__).resolve().parent.parent,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
        for worker in workers:
            assert worker.stdout is not None
            with selectors.DefaultSelector() as selector:
                selector.register(worker.stdout, selectors.EVENT_READ)
                if not selector.select(timeout=15) or worker.stdout.readline().strip() != "ready":
                    raise RuntimeError("CPU load generator did not become ready")
        yield workers
        if any(worker.poll() is not None for worker in workers):
            raise RuntimeError("CPU load stopped before the measurement ended")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
        for worker in workers:
            worker.wait()
            if worker.stdout is not None:
                worker.stdout.close()


if __name__ == "__main__":
    _burn(int(sys.argv[1]), float(sys.argv[2]))
