#!/usr/bin/env python3
"""Supervise a command in its own session with a hard time cap and process-group cleanup.

Starts the target command with ``start_new_session=True`` so it leads a dedicated
process group (``pgid == proc.pid``). On cap expiry or on ``SIGINT`` / ``SIGTERM`` /
``SIGHUP`` received by the supervisor, it signals ``SIGTERM`` to the whole process
group, waits up to ``--kill-after`` seconds while reaping the leader, sends ``SIGKILL``
to the whole process group if anything remains, and polls until no process in the
group is left (bounded, reporting any stragglers to stderr) before exiting.

Exit codes:
  - Normal command exit: the command's exit code.
  - Hard cap reached: 124.
  - Signal received by supervisor: 128 + signal number.

The final exit status is appended as one line to ``--status-file`` when provided.
"""

from __future__ import annotations

import argparse
import errno
import os
import signal
import subprocess
import sys
import time
from types import FrameType

POLL_INTERVAL_SECONDS = 0.05
POST_KILL_WAIT_SECONDS = 5.0
TIMEOUT_EXIT_CODE = 124


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value!r}")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value!r}")
    return parsed


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a command in its own session with cap and process-group cleanup."
    )
    parser.add_argument(
        "--cap-seconds",
        type=_positive_float,
        required=True,
        help="Hard wall-clock cap in seconds.",
    )
    parser.add_argument(
        "--kill-after",
        type=_non_negative_float,
        default=15.0,
        help="Grace period in seconds between SIGTERM and SIGKILL (default: 15).",
    )
    parser.add_argument(
        "--status-file",
        default="",
        help="Optional file to append the final numeric exit status to.",
    )
    parser.add_argument(
        "--pid-file",
        default="",
        help="Optional file to write the supervisor PID to before starting the command.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command and arguments to execute (preceded by --).",
    )
    args = parser.parse_args(argv)
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("missing command after --")
    args.command = cmd
    return args


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return False
        return True
    return True


def _signal_pgid(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except OSError as exc:
        if exc.errno != errno.ESRCH:
            print(f"supervise: failed to send signal {sig} to pgid {pgid}: {exc}", file=sys.stderr)


def _reap_if_done(proc: subprocess.Popen[bytes]) -> int | None:
    return proc.poll()


def _terminate_group(proc: subprocess.Popen[bytes], pgid: int, kill_after: float) -> None:
    """Terminate the entire process group and wait until no member remains."""
    _signal_pgid(pgid, signal.SIGTERM)

    term_deadline = time.monotonic() + kill_after
    while time.monotonic() < term_deadline:
        _reap_if_done(proc)
        if not _pgid_alive(pgid):
            return
        time.sleep(POLL_INTERVAL_SECONDS)

    _reap_if_done(proc)
    if _pgid_alive(pgid):
        _signal_pgid(pgid, signal.SIGKILL)

    kill_deadline = time.monotonic() + POST_KILL_WAIT_SECONDS
    while time.monotonic() < kill_deadline:
        _reap_if_done(proc)
        if not _pgid_alive(pgid):
            return
        time.sleep(POLL_INTERVAL_SECONDS)

    _reap_if_done(proc)
    if _pgid_alive(pgid):
        print(
            f"supervise: warning: process group {pgid} still has live processes after SIGKILL",
            file=sys.stderr,
        )


def _append_status(status_file: str, rc: int) -> None:
    if not status_file:
        return
    with open(status_file, "a", encoding="utf-8") as handle:
        handle.write(f"{rc}\n")
        handle.flush()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    received_signal: list[int] = []

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        if not received_signal:
            received_signal.append(signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _handle_signal)

    if args.pid_file:
        with open(args.pid_file, "w", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n")
            handle.flush()

    try:
        proc = subprocess.Popen(args.command, start_new_session=True)
    except OSError as exc:
        print(f"supervise: failed to start {args.command[0]!r}: {exc}", file=sys.stderr)
        _append_status(args.status_file, 127)
        return 127

    pgid = proc.pid
    deadline = time.monotonic() + args.cap_seconds
    final_rc: int | None = None

    while True:
        polled = _reap_if_done(proc)
        if received_signal:
            _terminate_group(proc, pgid, args.kill_after)
            final_rc = 128 + received_signal[0]
            break
        if polled is not None:
            # Ensure no orphan descendant in the group outlives the leader.
            if _pgid_alive(pgid):
                _terminate_group(proc, pgid, args.kill_after)
            final_rc = polled if polled >= 0 else 128 + (-polled)
            break
        if time.monotonic() >= deadline:
            _terminate_group(proc, pgid, args.kill_after)
            final_rc = TIMEOUT_EXIT_CODE
            break
        time.sleep(POLL_INTERVAL_SECONDS)

    if proc.poll() is None:
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass

    _append_status(args.status_file, final_rc)
    return final_rc


if __name__ == "__main__":
    raise SystemExit(main())
