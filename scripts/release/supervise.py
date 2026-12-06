#!/usr/bin/env python3
"""Supervise a command in its own session with a hard time cap and process-group cleanup.

Starts the target command with ``start_new_session=True`` and ``close_fds=False`` so it
leads a dedicated process group (``pgid == proc.pid``) while inheriting any open lock
file descriptors (such as ``flock`` descriptors from an outer lock wrapper). On cap
expiry, when ``--cancel-file`` appears, or on ``SIGINT`` / ``SIGTERM`` / ``SIGHUP``
received by the supervisor, it signals ``SIGTERM`` to the whole process group, waits up
to ``--kill-after`` seconds while reaping the leader, sends ``SIGKILL`` to the whole
process group if anything remains, and polls until no process in the group is left
(bounded, reporting any stragglers to stderr) before exiting.

Process-group boundary: supervision covers the command and every descendant that stays
in the supervised process group. A descendant that calls ``setsid()`` or moves into a
different process group escapes group supervision and will not be signalled or waited on;
wrappers and gated commands must remain in the supervised process group.

Exit codes:
  - Normal command exit: the command's exit code.
  - Hard cap reached: 124.
  - Signal received by supervisor (or recorded in ``--cancel-file``): 128 + signal number.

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
from pathlib import Path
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
        description=(
            "Run a command in its own session with cap and process-group cleanup. "
            "Wrappers and descendants must remain in the supervised process group; "
            "processes that call setsid() leave the group and are not supervised."
        )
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
        "--child-pgid-file",
        default="",
        help="Optional file to write the child process group ID to immediately after spawn.",
    )
    parser.add_argument(
        "--cancel-file",
        default="",
        help=(
            "Optional cancellation flag file. If it exists before spawn, the command is "
            "not started; if it appears mid-run, the child process group is terminated."
        ),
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


def _write_text_atomic(path: str, content: str) -> None:
    if not path:
        return
    target = Path(path)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
    os.replace(tmp, target)


def _append_status(status_file: str, rc: int) -> None:
    if not status_file:
        return
    with open(status_file, "a", encoding="utf-8") as handle:
        handle.write(f"{rc}\n")
        handle.flush()


def _read_cancel_rc(cancel_file: str) -> int | None:
    if not cancel_file or not os.path.exists(cancel_file):
        return None
    try:
        tokens = Path(cancel_file).read_text(encoding="utf-8").strip().split()
        if len(tokens) >= 2 and tokens[1].isdigit():
            return int(tokens[1])
        if len(tokens) == 1 and tokens[0].isdigit():
            return int(tokens[0])
    except OSError:
        pass
    return 143


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    received_signal: list[int] = []

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        if not received_signal:
            received_signal.append(signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _handle_signal)

    if args.pid_file:
        _write_text_atomic(args.pid_file, f"{os.getpid()}\n")

    cancel_rc = _read_cancel_rc(args.cancel_file)
    if cancel_rc is not None:
        _append_status(args.status_file, cancel_rc)
        return cancel_rc
    if received_signal:
        rc = 128 + received_signal[0]
        _append_status(args.status_file, rc)
        return rc

    try:
        # Preserve open lock file descriptors (e.g. flock) into the supervised group so
        # an orphaned child cannot silently drop the outer lock if the supervisor is KILLed.
        proc = subprocess.Popen(args.command, start_new_session=True, close_fds=False)
    except OSError as exc:
        print(f"supervise: failed to start {args.command[0]!r}: {exc}", file=sys.stderr)
        _append_status(args.status_file, 127)
        return 127

    pgid = proc.pid
    if args.child_pgid_file:
        _write_text_atomic(args.child_pgid_file, f"{pgid}\n")

    deadline = time.monotonic() + args.cap_seconds
    final_rc: int | None = None

    while True:
        polled = _reap_if_done(proc)
        if received_signal:
            _terminate_group(proc, pgid, args.kill_after)
            final_rc = 128 + received_signal[0]
            break
        cancel_rc = _read_cancel_rc(args.cancel_file)
        if cancel_rc is not None:
            _terminate_group(proc, pgid, args.kill_after)
            final_rc = cancel_rc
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
