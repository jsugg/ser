"""Unit tests for scripts/release/supervise.py with real processes and locks."""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SUPERVISE_SCRIPT_REL = Path("scripts/release/supervise.py")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _assert_flock_free(lock_path: Path) -> None:
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _wait_for_file(path: Path, timeout: float = 10.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {path}")


@pytest.mark.parametrize("exit_code", [0, 7])
def test_supervise_normal_exit_records_exact_status(
    repo_root: Path, tmp_path: Path, exit_code: int
) -> None:
    status_file = tmp_path / "status.rc"
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / SUPERVISE_SCRIPT_REL),
            "--cap-seconds",
            "10",
            "--kill-after",
            "1",
            "--status-file",
            str(status_file),
            "--",
            sys.executable,
            "-c",
            f"raise SystemExit({exit_code})",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == exit_code, result.stderr
    assert status_file.read_text(encoding="utf-8").splitlines() == [str(exit_code)]


def test_supervise_enforces_cap_on_sleeping_child(repo_root: Path, tmp_path: Path) -> None:
    status_file = tmp_path / "status.rc"
    pid_file = tmp_path / "child.pid"
    cap_s = 1.0
    kill_after_s = 1.0

    start = time.monotonic()
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / SUPERVISE_SCRIPT_REL),
            "--cap-seconds",
            str(cap_s),
            "--kill-after",
            str(kill_after_s),
            "--status-file",
            str(status_file),
            "--",
            sys.executable,
            "-c",
            (
                f"import os, pathlib, time; "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                f"time.sleep(30)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - start

    assert result.returncode == 124, result.stderr
    assert status_file.read_text(encoding="utf-8").splitlines() == ["124"]
    assert elapsed <= cap_s + kill_after_s + 2.0, f"elapsed={elapsed:.2f}s"
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert not _pid_alive(child_pid)


def test_supervise_kills_term_ignoring_child_after_kill_after(
    repo_root: Path, tmp_path: Path
) -> None:
    status_file = tmp_path / "status.rc"
    pid_file = tmp_path / "child.pid"
    cap_s = 1.0
    kill_after_s = 1.0

    start = time.monotonic()
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / SUPERVISE_SCRIPT_REL),
            "--cap-seconds",
            str(cap_s),
            "--kill-after",
            str(kill_after_s),
            "--status-file",
            str(status_file),
            "--",
            sys.executable,
            "-c",
            (
                "import os, pathlib, signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "signal.signal(signal.SIGINT, signal.SIG_IGN); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                "time.sleep(30)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - start

    assert result.returncode == 124, result.stderr
    assert status_file.read_text(encoding="utf-8").splitlines() == ["124"]
    assert elapsed <= cap_s + kill_after_s + 2.0, f"elapsed={elapsed:.2f}s"
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert not _pid_alive(child_pid)


def test_supervise_kills_term_ignoring_grandchild_when_child_exits_on_term(
    repo_root: Path, tmp_path: Path
) -> None:
    status_file = tmp_path / "status.rc"
    child_pid_file = tmp_path / "child.pid"
    grandchild_pid_file = tmp_path / "grandchild.pid"
    cap_s = 1.0
    kill_after_s = 1.0

    child_code = f"""
import os, pathlib, subprocess, sys, time
pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid()))
gc = subprocess.Popen([
    sys.executable, "-c",
    "import os, pathlib, signal, time; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "signal.signal(signal.SIGINT, signal.SIG_IGN); "
    "pathlib.Path(" + repr({str(grandchild_pid_file)!r}) + ").write_text(str(os.getpid())); "
    "time.sleep(30)"
])
time.sleep(30)
"""
    start = time.monotonic()
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / SUPERVISE_SCRIPT_REL),
            "--cap-seconds",
            str(cap_s),
            "--kill-after",
            str(kill_after_s),
            "--status-file",
            str(status_file),
            "--",
            sys.executable,
            "-c",
            child_code,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - start

    assert result.returncode == 124, result.stderr
    assert status_file.read_text(encoding="utf-8").splitlines() == ["124"]
    assert elapsed <= cap_s + kill_after_s + 2.0, f"elapsed={elapsed:.2f}s"
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
    assert not _pid_alive(child_pid)
    assert not _pid_alive(grandchild_pid)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
@pytest.mark.parametrize("with_lock", [False, True])
def test_supervise_signals_mid_run_stop_term_ignoring_child_and_release_lock(
    repo_root: Path, tmp_path: Path, sig: signal.Signals, with_lock: bool
) -> None:
    status_file = tmp_path / "status.rc"
    child_pid_file = tmp_path / "child.pid"
    lock_file = tmp_path / "child.lock"

    child_code = f"""
import fcntl, os, pathlib, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGHUP, signal.SIG_IGN)
handle = None
if {with_lock!r}:
    handle = open({str(lock_file)!r}, "a+", encoding="utf-8")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid()))
time.sleep(30)
"""
    proc = subprocess.Popen(
        [
            sys.executable,
            str(repo_root / SUPERVISE_SCRIPT_REL),
            "--cap-seconds",
            "30",
            "--kill-after",
            "0.5",
            "--status-file",
            str(status_file),
            "--",
            sys.executable,
            "-c",
            child_code,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    child_pid: int | None = None
    try:
        child_pid = int(_wait_for_file(child_pid_file, timeout=10.0))
        if with_lock:
            with pytest.raises(BlockingIOError):
                _assert_flock_free(lock_file)

        proc.send_signal(sig)
        _stdout, stderr = proc.communicate(timeout=10.0)

        expected_rc = 128 + int(sig)
        assert proc.returncode == expected_rc, stderr
        assert status_file.read_text(encoding="utf-8").splitlines() == [str(expected_rc)]
        assert not _pid_alive(child_pid)
        if with_lock:
            _assert_flock_free(lock_file)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if child_pid is not None and _pid_alive(child_pid):
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_supervise_preserves_inherited_flock_fd_on_supervisor_sigkill(
    repo_root: Path, tmp_path: Path
) -> None:
    """Child inherits outer flock FD so supervisor SIGKILL cannot silently drop the lock."""
    lock_file = tmp_path / "outer.lock"
    child_pid_file = tmp_path / "child.pid"
    sup_pid_file = tmp_path / "sup.pid"

    lock_fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
    os.set_inheritable(lock_fd, True)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    proc = subprocess.Popen(
        [
            sys.executable,
            str(repo_root / SUPERVISE_SCRIPT_REL),
            "--cap-seconds",
            "30",
            "--kill-after",
            "1",
            "--pid-file",
            str(sup_pid_file),
            "--",
            sys.executable,
            "-c",
            (
                f"import os, pathlib, time; "
                f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid())); "
                f"time.sleep(30)"
            ),
        ],
        close_fds=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # Drop parent's copy of lock_fd so only supervisor + child hold it.
    os.close(lock_fd)

    child_pid: int | None = None
    try:
        child_pid = int(_wait_for_file(child_pid_file, timeout=10.0))
        sup_pid = int(_wait_for_file(sup_pid_file, timeout=10.0))
        os.kill(sup_pid, signal.SIGKILL)
        proc.wait(timeout=10.0)

        # Even after supervisor is dead, the orphaned child still holds the flock.
        assert _pid_alive(child_pid)
        with pytest.raises(BlockingIOError):
            _assert_flock_free(lock_file)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if child_pid is not None and _pid_alive(child_pid):
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 5.0
            while _pid_alive(child_pid) and time.monotonic() < deadline:
                time.sleep(0.05)

    _assert_flock_free(lock_file)


def test_supervise_cancel_file_prevents_spawn(repo_root: Path, tmp_path: Path) -> None:
    """If --cancel-file already exists before spawn, the command is never started."""
    cancel_file = tmp_path / "cancel.flag"
    cancel_file.write_text("TERM 143\n", encoding="utf-8")
    status_file = tmp_path / "status.rc"
    ran_marker = tmp_path / "ran.txt"

    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / SUPERVISE_SCRIPT_REL),
            "--cap-seconds",
            "10",
            "--cancel-file",
            str(cancel_file),
            "--status-file",
            str(status_file),
            "--",
            sys.executable,
            "-c",
            f"import pathlib; pathlib.Path({str(ran_marker)!r}).write_text('ran')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 143
    assert status_file.read_text(encoding="utf-8").splitlines() == ["143"]
    assert not ran_marker.exists()
