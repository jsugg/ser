"""Contracts for versioned release-gate setup and runner shell scripts."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import signal
import stat
import subprocess
import time
from pathlib import Path

import pytest

SETUP_SCRIPT_REL = Path("scripts/release/setup_reference_host.sh")
GATE_SCRIPT_REL = Path("scripts/release/run_release_gate.sh")


def _new_session_default_signals() -> None:
    os.setsid()
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.SIG_DFL)


def _future_utc(minutes: int = 45) -> str:
    return (dt.datetime.now(dt.UTC) + dt.timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _non_overlapping_avoid_window() -> str:
    """Return a 10-minute UTC window safely 12 hours away from now."""
    center = dt.datetime.now(dt.UTC) + dt.timedelta(hours=12)
    start = center.strftime("%H:%M")
    end = (center + dt.timedelta(minutes=10)).strftime("%H:%M")
    return f"{start}-{end}"


def _write_executable(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_model_bundle(bundle_dir: Path, *, include_onnx: bool = True) -> tuple[Path, Path]:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    model_path = bundle_dir / "ser_model_medium_test.ser"
    model_bytes = b"fake-safe-model-payload"
    model_path.write_bytes(model_bytes)
    model_sha = hashlib.sha256(model_bytes).hexdigest()

    record: dict[str, object] = {
        "schema": "ser.release.record/v1",
        "profile": "medium" if include_onnx else "fast",
        "model_path": str(model_path),
        "model_sha256": model_sha,
    }
    checksum_targets = [model_path]
    if include_onnx:
        graph_path = bundle_dir / "onnx" / "medium-test.onnx"
        graph_path.parent.mkdir(parents=True, exist_ok=True)
        graph_bytes = b"fake-onnx-graph-bytes"
        graph_path.write_bytes(graph_bytes)
        record["onnx_graph"] = {
            "path": str(graph_path),
            "sha256": hashlib.sha256(graph_bytes).hexdigest(),
            "size_bytes": len(graph_bytes),
        }
        checksum_targets.append(graph_path)

    record_path = bundle_dir / "record.json"
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    checksum_targets.append(record_path)

    lines = [
        f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {target.relative_to(bundle_dir)}"
        for target in checksum_targets
    ]
    (bundle_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return model_path, record_path


def _make_fake_repo(repo_dir: Path, *, version: str = "1.5.0", extra_pyproject: str = "") -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "pyproject.toml").write_text(
        f'[project]\nname = "ser"\n{extra_pyproject}version = "{version}"\n',
        encoding="utf-8",
    )
    _write_executable(
        repo_dir / "scripts/workflows/check_core_install.sh",
        """#!/usr/bin/env bash
set -euo pipefail
mode="plain"
if [[ "${1:-}" == "--reference" ]]; then
  mode="reference"
fi
offline="${UV_OFFLINE:-0}"
if [[ "${STUB_FAIL_STEP:-}" == "core_install_online" && "$offline" != "1" && "$mode" == "plain" ]]; then
  exit 17
fi
if [[ "${STUB_FAIL_STEP:-}" == "core_install_reference_online" && "$offline" != "1" && "$mode" == "reference" ]]; then
  exit 18
fi
if [[ "${STUB_FAIL_STEP:-}" == "core_install_offline" && "$offline" == "1" && "$mode" == "plain" ]]; then
  exit 19
fi
if [[ "${STUB_FAIL_STEP:-}" == "core_install_reference_offline" && "$offline" == "1" && "$mode" == "reference" ]]; then
  exit 20
fi
printf 'check_core_install ok (%s offline=%s)\\n' "$mode" "$offline"
""",
    )


def _make_stub_bin(stub_dir: Path) -> Path:
    stub_dir.mkdir(parents=True, exist_ok=True)

    _write_executable(
        stub_dir / "git",
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "-C" ]]; then
  shift 2
fi
cmd="${1:-}"
case "$cmd" in
  fetch)
    [[ "${STUB_FAIL_STEP:-}" == "git_fetch" ]] && exit 11
    exit 0
    ;;
  checkout)
    [[ "${STUB_FAIL_STEP:-}" == "git_checkout" ]] && exit 12
    exit 0
    ;;
  rev-parse)
    printf 'deadbeefcafebabe1234567890abcdef12345678\\n'
    ;;
  status)
    if [[ "${STUB_FAIL_STEP:-}" == "verify_clean_tree" ]]; then
      printf ' M dirty.py\\n'
    fi
    exit 0
    ;;
  *)
    exit 0
    ;;
esac
""",
    )

    _write_executable(
        stub_dir / "sha256sum",
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${STUB_FAIL_STEP:-}" == "verify_checksums" || "${STUB_FAIL_STEP:-}" == "verify_bundle_checksums" ]]; then
  printf 'stub sha256sum failure\\n' >&2
  exit 13
fi
if [[ "${STUB_FAIL_STEP:-}" == "write_manifest" && "$PWD" == *"evidence"* ]]; then
  printf 'stub manifest verification failure\\n' >&2
  exit 31
fi
python3 - "$@" <<'PY'
import hashlib
import pathlib
import sys

args = sys.argv[1:]
if args and args[0] == "-c":
    manifest = pathlib.Path(args[1])
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        expected, rel = raw.split("  ", 1)
        actual = hashlib.sha256(pathlib.Path(rel).read_bytes()).hexdigest()
        if actual != expected:
            print(f"{rel}: FAILED", file=sys.stderr)
            sys.exit(1)
        print(f"{rel}: OK")
else:
    for item in args:
        p = pathlib.Path(item)
        print(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {item}")
PY
""",
    )

    _write_executable(
        stub_dir / "uv",
        """#!/usr/bin/env bash
set -euo pipefail
sub="${1:-}"
offline="${UV_OFFLINE:-0}"
if [[ "$sub" == "sync" ]]; then
  if [[ "${STUB_FAIL_STEP:-}" == "uv_sync_online" && "$offline" != "1" ]]; then
    exit 14
  fi
  if [[ "${STUB_FAIL_STEP:-}" == "uv_sync_offline" && "$offline" == "1" ]]; then
    exit 15
  fi
  printf 'uv sync ok (offline=%s)\\n' "$offline"
  exit 0
fi
if [[ "$sub" == "run" ]]; then
  joined="$*"
  if [[ "$joined" == *"release_record"* ]]; then
    [[ "${STUB_FAIL_STEP:-}" == "check_release_record" ]] && exit 21
    printf 'ReleaseRecord(ok)\\n'
    exit 0
  fi
  if [[ "$joined" == *"ser models show"* ]]; then
    [[ "${STUB_FAIL_STEP:-}" == "show_model" ]] && exit 22
    printf 'model: ser_model_medium_test.ser\\n'
    exit 0
  fi
  if [[ "$joined" == *"ser.__version__"* ]]; then
    [[ "${STUB_FAIL_STEP:-}" == "check_version" ]] && exit 23
    printf 'version 1.5.0\\n'
    exit 0
  fi
fi
exit 0
""",
    )

    _write_executable(
        stub_dir / "make",
        """#!/usr/bin/env bash
set -euo pipefail
mkdir -p reports/release-gate
printf '{"passed": true, "clean_host": true}\\n' > reports/release-gate/u7.json
printf '{"passed": true, "clean_host": true}\\n' > reports/release-gate/u8.json
printf 'u7 ok\\n' > reports/release-gate/u7.log
if [[ "${STUB_OLD_MTIME:-}" == "1" ]]; then
  touch -t 202001010000 reports/release-gate/u7.json
fi
if [[ "${STUB_PLANT_SUBDIR:-}" == "1" ]]; then
  mkdir -p reports/release-gate/nested_dir
fi
if [[ "${STUB_IGNORE_SIGNALS:-}" == "1" ]]; then
  trap '' TERM INT HUP
fi
if [[ "${STUB_MAKE_SLEEP_SECONDS:-0}" != "0" ]]; then
  if [[ -n "${STUB_MAKE_PID_FILE:-}" ]]; then
    printf '%s\\n' "$$" > "$STUB_MAKE_PID_FILE"
  fi
  sleep "${STUB_MAKE_SLEEP_SECONDS}"
fi
if [[ -n "${STUB_FAIL_FIRST_MARKER:-}" && ! -e "${STUB_FAIL_FIRST_MARKER}" ]]; then
  touch "${STUB_FAIL_FIRST_MARKER}"
  exit 24
fi
if [[ "${STUB_FAIL_STEP:-}" == "release_gate" ]]; then
  printf 'stub make test-release-gate failure\\n' >&2
  exit 24
fi
printf 'make %s ok\\n' "$*"
""",
    )

    _write_executable(
        stub_dir / "ps",
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "$*" == *"args"* ]]; then
  printf '  PID  %%CPU     ELAPSED COMMAND\\n'
  printf '99999 %s   00:10:00 busy-worker --profile test\\n' "${STUB_PS_OTHER_PCPU:-5.0}"
  exit 0
fi
if [[ -n "${STUB_PS_OTHER_PCPU:-}" ]]; then
  printf '999999 %s\\n' "$STUB_PS_OTHER_PCPU"
else
  printf '999999 5.0\\n'
fi
""",
    )

    return stub_dir


def _stub_env(stub_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{stub_dir}:{env.get('PATH', '')}"
    env["SER_RELEASE_OTHER_CPU_SOURCE"] = "ps"
    if extra:
        env.update(extra)
    return env


def test_release_scripts_exist_have_strict_mode_and_valid_syntax(repo_root: Path) -> None:
    for rel in (SETUP_SCRIPT_REL, GATE_SCRIPT_REL):
        script_path = repo_root / rel
        assert script_path.is_file(), f"missing script: {script_path}"
        subprocess.run(["bash", "-n", str(script_path)], check=True)
        text = script_path.read_text(encoding="utf-8")
        assert text.startswith("#!/usr/bin/env bash\n")
        assert "set -euo pipefail" in text


def test_setup_script_dry_run_prints_plan_and_runs_nothing(repo_root: Path, tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    _make_fake_repo(repo_dir)
    _, record_path = _make_model_bundle(bundle_dir)
    before_record = record_path.read_text(encoding="utf-8")

    result = subprocess.run(
        [
            "bash",
            str(repo_root / SETUP_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "DRY_RUN_OK" in result.stdout
    assert "SETUP_OK" not in result.stdout
    assert "v1.5.0" in result.stdout
    assert str(record_path) in result.stdout
    assert record_path.read_text(encoding="utf-8") == before_record


def test_setup_script_happy_path_emits_single_success_marker_and_wraps_all_nine_steps(
    repo_root: Path, tmp_path: Path
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir)
    _, record_path = _make_model_bundle(bundle_dir)
    wrapper_log = tmp_path / "wrapper.log"
    wrapper = _write_executable(
        tmp_path / "wrapper.sh",
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{wrapper_log}"\nexec "$@"\n',
    )

    result = subprocess.run(
        [
            "bash",
            str(repo_root / SETUP_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            "repo",
            "--model-dir",
            "bundle",
            "--release-record",
            "bundle/record.json",
            "--wrapper",
            str(wrapper),
            "--nice",
            "0",
        ],
        cwd=tmp_path,
        env=_stub_env(stub_dir),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    non_empty_lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert non_empty_lines[-1].startswith("SETUP_OK ")
    assert "FAILED " not in result.stderr
    wrapped_calls = [line for line in wrapper_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(wrapped_calls) == 9
    assert any("release_record" in line for line in wrapped_calls)


def test_setup_script_sigterm_emits_failed_interrupted(repo_root: Path, tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir)
    _, record_path = _make_model_bundle(bundle_dir)
    ready_file = tmp_path / "uv-ready"
    _write_executable(
        stub_dir / "uv",
        f'#!/usr/bin/env bash\ntouch "{ready_file}"\nsleep 30\n',
    )

    proc = subprocess.Popen(
        [
            "bash",
            str(repo_root / SETUP_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--nice",
            "0",
        ],
        env=_stub_env(stub_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_new_session_default_signals,
    )
    try:
        deadline = time.monotonic() + 30.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert ready_file.exists(), "stub uv did not start in time"

        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=20)
    finally:
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait()
    combined = stdout + "\n" + stderr
    assert proc.returncode == 143
    assert "FAILED interrupted" in combined
    assert "SETUP_OK" not in combined


@pytest.mark.parametrize(
    "failing_step",
    [
        "verify_record",
        "verify_checksums",
        "git_fetch",
        "git_checkout",
        "uv_sync_online",
        "core_install_online",
        "core_install_reference_online",
        "uv_sync_offline",
        "core_install_offline",
        "core_install_reference_offline",
        "check_release_record",
        "show_model",
        "check_version",
    ],
)
def test_setup_script_injected_step_failure_exits_nonzero_without_success_marker(
    repo_root: Path, tmp_path: Path, failing_step: str
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir)
    model_path, record_path = _make_model_bundle(bundle_dir)

    if failing_step == "verify_record":
        model_path.write_bytes(b"corrupted-model-bytes")

    result = subprocess.run(
        [
            "bash",
            str(repo_root / SETUP_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--nice",
            "0",
        ],
        env=_stub_env(stub_dir, {"STUB_FAIL_STEP": failing_step}),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert f"FAILED {failing_step}" in combined
    assert "SETUP_OK" not in combined


def test_gate_script_dry_run_prints_plan_and_writes_nothing(
    repo_root: Path, tmp_path: Path
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    _make_fake_repo(repo_dir)
    _, record_path = _make_model_bundle(bundle_dir)

    result = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(evidence_dir),
            "--now-utc",
            "2026-12-06T05:05:00Z",
            "--window-end",
            "2026-12-06T05:55:00Z",
            "--max-duration-minutes",
            "60",
            "--avoid",
            "02:55-03:10",
            "--avoid",
            "05:58-06:05",
            "--quiet-marker",
            str(quiet_file),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "DRY_RUN_OK" in result.stdout
    assert "RELEASE_GATE_OK" not in result.stdout
    assert "make test-release-gate" in result.stdout
    assert "02:55-03:10" in result.stdout
    assert not evidence_dir.exists()
    assert not quiet_file.exists()


@pytest.mark.parametrize("via_env", [False, True])
def test_gate_script_refuses_clock_override_on_real_run(
    repo_root: Path, tmp_path: Path, via_env: bool
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    _make_fake_repo(repo_dir)
    _, record_path = _make_model_bundle(bundle_dir)

    cmd = [
        "bash",
        str(repo_root / GATE_SCRIPT_REL),
        "--ref",
        "v1.5.0",
        "--repo-dir",
        str(repo_dir),
        "--model-dir",
        str(bundle_dir),
        "--release-record",
        str(record_path),
        "--evidence-dir",
        str(evidence_dir),
        "--window-end",
        _future_utc(45),
        "--max-duration-minutes",
        "60",
    ]
    env = os.environ.copy()
    if via_env:
        env["SER_RELEASE_NOW_UTC"] = "2026-12-06T05:05:00Z"
    else:
        cmd.extend(["--now-utc", "2026-12-06T05:05:00Z"])

    result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert "FAILED argument_validation" in combined
    assert "SER_RELEASE_NOW_UTC" in combined
    assert "RELEASE_GATE_OK" not in combined


@pytest.mark.parametrize(
    ("now_utc", "window_end", "avoid_windows"),
    [
        ("2026-12-06T02:30:00Z", "2026-12-06T03:15:00Z", ["02:55-03:10"]),
        ("2026-12-06T03:05:00Z", "2026-12-06T03:50:00Z", ["02:55-03:10"]),
        ("2026-12-06T23:40:00Z", "2026-12-07T00:15:00Z", ["23:55-00:05"]),
    ],
)
def test_gate_script_refuses_blocked_window(
    repo_root: Path,
    tmp_path: Path,
    now_utc: str,
    window_end: str,
    avoid_windows: list[str],
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    _make_fake_repo(repo_dir)
    _, record_path = _make_model_bundle(bundle_dir)

    cmd = [
        "bash",
        str(repo_root / GATE_SCRIPT_REL),
        "--ref",
        "v1.5.0",
        "--repo-dir",
        str(repo_dir),
        "--model-dir",
        str(bundle_dir),
        "--release-record",
        str(record_path),
        "--evidence-dir",
        str(evidence_dir),
        "--now-utc",
        now_utc,
        "--window-end",
        window_end,
        "--max-duration-minutes",
        "60",
        "--dry-run",
    ]
    for window in avoid_windows:
        cmd.extend(["--avoid", window])

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert "FAILED blocked_window" in combined
    assert "RELEASE_GATE_OK" not in combined


def test_gate_script_refuses_window_exceeding_time_cap(repo_root: Path, tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    _make_fake_repo(repo_dir)
    _, record_path = _make_model_bundle(bundle_dir)

    result = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(evidence_dir),
            "--now-utc",
            "2026-12-06T05:00:00Z",
            "--window-end",
            "2026-12-06T06:30:00Z",
            "--max-duration-minutes",
            "60",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert "FAILED time_cap" in combined
    assert "RELEASE_GATE_OK" not in combined


def test_gate_script_refuses_evidence_dir_overlapping_model_dir(
    repo_root: Path, tmp_path: Path
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    _make_fake_repo(repo_dir)
    _, record_path = _make_model_bundle(bundle_dir)

    result = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(bundle_dir),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "FAILED argument_validation" in (result.stdout + result.stderr)
    assert record_path.is_file()


def test_gate_script_happy_path_writes_verified_evidence_manifest_with_lock_and_relative_paths(
    repo_root: Path, tmp_path: Path
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.25 0.20 0.15 1/100 1234\n", encoding="utf-8")
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir, version="1.5.0")
    _, _ = _make_model_bundle(bundle_dir)

    lock_script = _write_executable(
        tmp_path / "lock.sh",
        f'#!/usr/bin/env bash\nprintf "0.42 0.35 0.30 1/100 1234\\n" > "{loadavg_file}"\nexec "$@"\n',
    )

    result = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            "repo",
            "--model-dir",
            "bundle",
            "--release-record",
            "bundle/record.json",
            "--evidence-dir",
            "evidence",
            "--expected-version",
            "1.5.0",
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
            "--avoid",
            _non_overlapping_avoid_window(),
            "--quiet-marker",
            str(quiet_file),
            "--lock-cmd",
            str(lock_script),
            "--max-load",
            "1.0",
            "--max-other-cpu",
            "0.5",
            "--load-wait-seconds",
            "0",
        ],
        cwd=tmp_path,
        env=_stub_env(stub_dir, {"SER_RELEASE_LOADAVG_FILE": str(loadavg_file)}),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    non_empty_lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert non_empty_lines[-1].startswith("RELEASE_GATE_OK ")
    assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"

    # Fresh post-lock load reading must be recorded in lock-acquired.txt (MAJOR 2)
    lock_acquired = (evidence_dir / "lock-acquired.txt").read_text(encoding="utf-8")
    assert "0.42 0.35 0.30" in lock_acquired

    manifest = evidence_dir / "SHA256SUMS"
    assert manifest.is_file()
    entries = dict(
        line.split("  ", 1)[::-1]
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    assert "u7.json" in entries
    assert "u8.json" in entries
    assert "record.json" in entries
    assert "release-gate.log" in entries
    assert "lock-acquired.txt" in entries
    assert "quiet-cleared.txt" in entries
    for filename, digest in entries.items():
        actual = hashlib.sha256((evidence_dir / filename).read_bytes()).hexdigest()
        assert actual == digest


@pytest.mark.parametrize(
    "mode",
    ["lock_swallow_gatefail", "lock_noop_exit0", "wrapper_noop_stale_verdict"],
)
def test_gate_script_rejects_lock_or_wrapper_that_swallows_or_skips_gate(
    repo_root: Path, tmp_path: Path, mode: str
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    # Plant a stale verdict in reports/release-gate before the run
    stale_dir = repo_dir / "reports" / "release-gate"
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / "stale.json").write_text('{"passed": true}\n', encoding="utf-8")

    cmd = [
        "bash",
        str(repo_root / GATE_SCRIPT_REL),
        "--ref",
        "v1.5.0",
        "--repo-dir",
        str(repo_dir),
        "--model-dir",
        str(bundle_dir),
        "--release-record",
        str(record_path),
        "--evidence-dir",
        str(evidence_dir),
        "--window-end",
        _future_utc(45),
        "--max-duration-minutes",
        "60",
        "--quiet-marker",
        str(quiet_file),
        "--load-wait-seconds",
        "0",
    ]
    extra_env: dict[str, str] = {"SER_RELEASE_LOADAVG_FILE": str(loadavg_file)}

    if mode == "lock_swallow_gatefail":
        lock_sh = _write_executable(
            tmp_path / "lock_swallow.sh", '#!/usr/bin/env bash\n"$@" || true\nexit 0\n'
        )
        cmd.extend(["--lock-cmd", str(lock_sh)])
        extra_env["STUB_FAIL_STEP"] = "release_gate"
    elif mode == "lock_noop_exit0":
        lock_sh = _write_executable(tmp_path / "lock_noop.sh", "#!/usr/bin/env bash\nexit 0\n")
        cmd.extend(["--lock-cmd", str(lock_sh)])
    else:
        wrapper_sh = _write_executable(
            tmp_path / "wrapper_noop.sh", "#!/usr/bin/env bash\nexit 0\n"
        )
        cmd.extend(["--wrapper", str(wrapper_sh)])

    result = subprocess.run(
        cmd,
        env=_stub_env(stub_dir, extra_env),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert "FAILED release_gate" in combined
    assert "RELEASE_GATE_OK" not in combined
    assert not (evidence_dir / "SHA256SUMS").exists()
    assert not (evidence_dir / "stale.json").exists()
    assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"


@pytest.mark.parametrize(
    ("failing_step", "extra_env"),
    [
        ("git_fetch", {}),
        ("git_checkout", {}),
        ("verify_clean_tree", {}),
        ("verify_version", {}),
        ("verify_bundle_checksums", {}),
        ("clean_host_check", {"STUB_HIGH_LOAD": "2.50"}),
        ("clean_host_check", {"STUB_PS_OTHER_PCPU": "80.0"}),
        ("release_gate", {}),
        ("post_check", {}),
        ("collect_evidence", {"STUB_PLANT_SUBDIR": "1"}),
        ("write_manifest", {}),
    ],
)
def test_gate_script_injected_step_failure_exits_nonzero_and_clears_quiet_marker(
    repo_root: Path, tmp_path: Path, failing_step: str, extra_env: dict[str, str]
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    loadavg_file = tmp_path / "loadavg"
    load_val = extra_env.get("STUB_HIGH_LOAD", "0.25")
    loadavg_file.write_text(f"{load_val} 0.20 0.15 1/100 1234\n", encoding="utf-8")
    stub_dir = _make_stub_bin(tmp_path / "bin")
    # Include minimum_version = "1.5.0" when version is "1.6.0" to test anchored grep (MINOR 6)
    if failing_step == "verify_version":
        _make_fake_repo(repo_dir, version="1.6.0", extra_pyproject='minimum_version = "1.5.0"\n')
    else:
        _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    post_check_script = _write_executable(
        tmp_path / "post_check.sh",
        (
            "#!/usr/bin/env bash\nexit 29\n"
            if failing_step == "post_check"
            else "#!/usr/bin/env bash\nexit 0\n"
        ),
    )

    env_vars = {
        "STUB_FAIL_STEP": failing_step,
        "SER_RELEASE_LOADAVG_FILE": str(loadavg_file),
        **extra_env,
    }

    result = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(evidence_dir),
            "--expected-version",
            "1.5.0",
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
            "--quiet-marker",
            str(quiet_file),
            "--max-load",
            "1.0",
            "--max-other-cpu",
            "0.5",
            "--load-wait-seconds",
            "0",
            "--post-check-cmd",
            str(post_check_script),
        ],
        env=_stub_env(stub_dir, env_vars),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert f"FAILED {failing_step}" in combined
    assert "RELEASE_GATE_OK" not in combined
    assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"
    assert not (evidence_dir / "SHA256SUMS").exists()
    if failing_step == "clean_host_check":
        not_started = (evidence_dir / "not-started.txt").read_text(encoding="utf-8")
        assert "busy-worker" in not_started


def test_gate_script_fails_when_cp_verdict_fails(repo_root: Path, tmp_path: Path) -> None:
    """Fails if cp of a verdict file in collect_evidence is unchecked (seed S1)."""
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _write_executable(
        stub_dir / "cp",
        """#!/usr/bin/env bash
if [[ "$*" == *"u7.json"* ]]; then
  printf 'stub cp failure on u7.json\\n' >&2
  exit 1
fi
exec /bin/cp "$@"
""",
    )
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    result = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(evidence_dir),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
            "--quiet-marker",
            str(quiet_file),
            "--load-wait-seconds",
            "0",
        ],
        env=_stub_env(stub_dir, {"SER_RELEASE_LOADAVG_FILE": str(loadavg_file)}),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert "FAILED collect_evidence" in combined
    assert "RELEASE_GATE_OK" not in combined
    assert not (evidence_dir / "SHA256SUMS").exists()
    assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"


def test_gate_script_rejects_verdict_with_old_mtime(repo_root: Path, tmp_path: Path) -> None:
    """Fails if collect_evidence skips the stale-verdict mtime check (seed S7)."""
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    result = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(evidence_dir),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
            "--load-wait-seconds",
            "0",
        ],
        env=_stub_env(
            stub_dir,
            {"SER_RELEASE_LOADAVG_FILE": str(loadavg_file), "STUB_OLD_MTIME": "1"},
        ),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert "FAILED collect_evidence" in combined
    assert "RELEASE_GATE_OK" not in combined
    assert not (evidence_dir / "SHA256SUMS").exists()


def test_gate_script_refuses_symlink_evidence_dir_and_non_empty_evidence_dir(
    repo_root: Path, tmp_path: Path
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    ev_symlink = tmp_path / "ev-link"
    ev_symlink.symlink_to(bundle_dir)
    res_symlink = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(ev_symlink),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_symlink.returncode != 0
    assert "FAILED argument_validation" in (res_symlink.stdout + res_symlink.stderr)
    assert record_path.is_file()
    assert (bundle_dir / "SHA256SUMS").is_file()

    non_empty = tmp_path / "existing-ev"
    non_empty.mkdir()
    sentinel = non_empty / "keep.txt"
    sentinel.write_text("do-not-delete\n", encoding="utf-8")
    res_non_empty = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(non_empty),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_non_empty.returncode != 0
    assert "FAILED argument_validation" in (res_non_empty.stdout + res_non_empty.stderr)
    assert sentinel.read_text(encoding="utf-8") == "do-not-delete\n"


def test_gate_script_works_with_bin_sh_lock_wrapper_and_rejects_double_run_wrapper(
    repo_root: Path, tmp_path: Path
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    sh_lock = _write_executable(tmp_path / "sh_lock.sh", '#!/bin/sh\nexec "$@"\n')
    ev_ok = tmp_path / "ev-sh-lock"
    res_ok = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(ev_ok),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
            "--lock-cmd",
            str(sh_lock),
            "--load-wait-seconds",
            "0",
        ],
        env=_stub_env(stub_dir, {"SER_RELEASE_LOADAVG_FILE": str(loadavg_file)}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert "RELEASE_GATE_OK " in res_ok.stdout

    double_wrapper = _write_executable(
        tmp_path / "double_wrapper.sh", '#!/usr/bin/env bash\n"$@" || true\n"$@"\n'
    )
    ev_double = tmp_path / "ev-double"
    res_double = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(ev_double),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
            "--wrapper",
            str(double_wrapper),
            "--load-wait-seconds",
            "0",
        ],
        env=_stub_env(
            stub_dir,
            {
                "SER_RELEASE_LOADAVG_FILE": str(loadavg_file),
                "STUB_FAIL_FIRST_MARKER": str(tmp_path / "failed-once"),
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_double.returncode != 0
    assert "FAILED release_gate" in (res_double.stdout + res_double.stderr)
    assert "RELEASE_GATE_OK" not in res_double.stdout


def test_gate_script_enforces_real_cap_on_term_ignoring_gate(
    repo_root: Path, tmp_path: Path
) -> None:
    """Real supervisor enforces cap + kill-after on a TERM-ignoring make (BLOCKER A & B)."""
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    make_pid_file = tmp_path / "make.pid"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    # Window end 72s in the future with 60s margin -> ~8-10s cap, plenty of startup headroom.
    window_end = (dt.datetime.now(dt.UTC) + dt.timedelta(seconds=72)).strftime("%Y-%m-%dT%H:%M:%SZ")
    start = time.monotonic()
    result = subprocess.run(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(evidence_dir),
            "--window-end",
            window_end,
            "--release-margin-seconds",
            "60",
            "--max-duration-minutes",
            "2",
            "--kill-after-seconds",
            "1",
            "--quiet-marker",
            str(quiet_file),
            "--load-wait-seconds",
            "0",
        ],
        env=_stub_env(
            stub_dir,
            {
                "SER_RELEASE_LOADAVG_FILE": str(loadavg_file),
                "STUB_MAKE_SLEEP_SECONDS": "45",
                "STUB_MAKE_PID_FILE": str(make_pid_file),
                "STUB_IGNORE_SIGNALS": "1",
            },
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - start

    assert result.returncode == 124, result.stderr
    assert elapsed < 25.0, f"cap did not stop gate promptly: elapsed={elapsed:.2f}s"
    combined = result.stdout + "\n" + result.stderr
    assert "FAILED release_gate" in combined
    assert "RELEASE_GATE_OK" not in combined
    assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"
    make_pid = int(make_pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(make_pid, 0)


def test_gate_script_signal_keeps_quiet_armed_until_term_ignoring_gate_is_dead(
    repo_root: Path, tmp_path: Path
) -> None:
    """Polls quiet marker while TERM-ignoring child is still alive (BLOCKER B & seed S6)."""
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    make_pid_file = tmp_path / "make.pid"
    lock_held_file = tmp_path / "lock.held"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    lock_sh = _write_executable(
        tmp_path / "lock_hold.sh",
        f"""#!/usr/bin/env bash
set -euo pipefail
touch "{lock_held_file}"
cleanup() {{ rm -f "{lock_held_file}"; }}
trap cleanup EXIT
"$@"
""",
    )

    proc = subprocess.Popen(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(evidence_dir),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
            "--kill-after-seconds",
            "1.5",
            "--quiet-marker",
            str(quiet_file),
            "--lock-cmd",
            str(lock_sh),
            "--load-wait-seconds",
            "0",
        ],
        env=_stub_env(
            stub_dir,
            {
                "SER_RELEASE_LOADAVG_FILE": str(loadavg_file),
                "STUB_MAKE_SLEEP_SECONDS": "30",
                "STUB_MAKE_PID_FILE": str(make_pid_file),
                "STUB_IGNORE_SIGNALS": "1",
            },
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_new_session_default_signals,
    )

    make_pid: int | None = None
    try:
        deadline = time.monotonic() + 30.0
        while not make_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert make_pid_file.exists(), "stub make did not start in time"
        make_pid = int(make_pid_file.read_text(encoding="utf-8").strip())

        proc.send_signal(signal.SIGTERM)

        # Poll while make is still alive during the 1.5s kill-after grace period:
        # quiet marker must NOT be cleared to "0 0" while make is alive!
        observed_alive_with_armed_quiet = False
        poll_end = time.monotonic() + 10.0
        while proc.poll() is None and time.monotonic() < poll_end:
            try:
                os.kill(make_pid, 0)
                make_alive = True
            except ProcessLookupError:
                make_alive = False
            if make_alive:
                quiet_val = quiet_file.read_text(encoding="utf-8").strip()
                assert quiet_val != "0 0", "quiet marker was cleared while gate was still alive!"
                observed_alive_with_armed_quiet = True
            time.sleep(0.05)

        stdout, stderr = proc.communicate(timeout=15)
        combined = stdout + "\n" + stderr
        assert observed_alive_with_armed_quiet
        assert proc.returncode == 143, combined
        assert "FAILED interrupted" in combined
        assert "RELEASE_GATE_OK" not in combined
        assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"
        assert not lock_held_file.exists()
        with pytest.raises(ProcessLookupError):
            os.kill(make_pid, 0)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        if make_pid is not None:
            try:
                os.kill(make_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_gate_script_startup_interruption_never_leaves_surviving_make(
    repo_root: Path, tmp_path: Path, sig: signal.Signals
) -> None:
    """Interrupting during the body's clean-host sample never leaves a surviving make (BLOCKER 1)."""
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    make_pid_file = tmp_path / "make.pid"
    ps_count_file = tmp_path / "ps.count"
    body_sample_started = tmp_path / "body-sample.started"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _write_executable(
        stub_dir / "ps",
        f"""#!/usr/bin/env bash
set -euo pipefail
n=0
if [[ -f "{ps_count_file}" ]]; then
  n="$(cat "{ps_count_file}")"
fi
n=$((n + 1))
printf '%d\\n' "$n" > "{ps_count_file}"
if [[ "$n" -ge 2 ]]; then
  touch "{body_sample_started}"
  sleep 1
fi
printf '999999 5.0\\n'
""",
    )
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    proc = subprocess.Popen(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(evidence_dir),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
            "--kill-after-seconds",
            "1",
            "--quiet-marker",
            str(quiet_file),
            "--load-wait-seconds",
            "0",
        ],
        env=_stub_env(
            stub_dir,
            {
                "SER_RELEASE_LOADAVG_FILE": str(loadavg_file),
                "STUB_MAKE_SLEEP_SECONDS": "30",
                "STUB_MAKE_PID_FILE": str(make_pid_file),
                "STUB_IGNORE_SIGNALS": "1",
            },
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_new_session_default_signals,
    )

    try:
        deadline = time.monotonic() + 20.0
        while not body_sample_started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert body_sample_started.exists(), "body clean-host sample did not start in time"

        proc.send_signal(sig)
        stdout, stderr = proc.communicate(timeout=15)
        combined = stdout + "\n" + stderr
        assert proc.returncode == 128 + int(sig), combined
        assert "FAILED interrupted" in combined
        assert "RELEASE_GATE_OK" not in combined
        assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"
        if make_pid_file.exists():
            make_pid = int(make_pid_file.read_text(encoding="utf-8").strip())
            with pytest.raises(ProcessLookupError):
                os.kill(make_pid, 0)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        if make_pid_file.exists():
            try:
                os.kill(int(make_pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass


def test_gate_script_supervisor_sigkill_drains_make_and_blocks_concurrent_run(
    repo_root: Path, tmp_path: Path
) -> None:
    """After supervisor SIGKILL, lock stays held until make is drained (BLOCKER 2)."""
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    lock_file = tmp_path / "gate.lock"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    make_pid_file = tmp_path / "make.pid"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    flock_wrapper = _write_executable(
        tmp_path / "flock_lock.py",
        f"""#!/usr/bin/env python3
import fcntl, os, sys
fd = os.open({str(lock_file)!r}, os.O_CREAT | os.O_RDWR, 0o600)
os.set_inheritable(fd, True)
fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.execvp(sys.argv[1], sys.argv[1:])
""",
    )

    proc = subprocess.Popen(
        [
            "bash",
            str(repo_root / GATE_SCRIPT_REL),
            "--ref",
            "v1.5.0",
            "--repo-dir",
            str(repo_dir),
            "--model-dir",
            str(bundle_dir),
            "--release-record",
            str(record_path),
            "--evidence-dir",
            str(evidence_dir),
            "--window-end",
            _future_utc(45),
            "--max-duration-minutes",
            "60",
            "--kill-after-seconds",
            "1",
            "--quiet-marker",
            str(quiet_file),
            "--lock-cmd",
            str(flock_wrapper),
            "--load-wait-seconds",
            "0",
        ],
        env=_stub_env(
            stub_dir,
            {
                "SER_RELEASE_LOADAVG_FILE": str(loadavg_file),
                "STUB_MAKE_SLEEP_SECONDS": "30",
                "STUB_MAKE_PID_FILE": str(make_pid_file),
                "STUB_IGNORE_SIGNALS": "1",
            },
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_new_session_default_signals,
    )

    make_pid: int | None = None
    try:
        deadline = time.monotonic() + 20.0
        while not make_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert make_pid_file.exists(), "stub make did not start in time"
        make_pid = int(make_pid_file.read_text(encoding="utf-8").strip())

        sup_pid_files = list(evidence_dir.glob(".sup-pid.*"))
        assert sup_pid_files, "missing supervisor pid file"
        sup_pid = int(sup_pid_files[0].read_text(encoding="utf-8").strip())
        os.kill(sup_pid, signal.SIGKILL)

        stdout, stderr = proc.communicate(timeout=15)
        combined = stdout + "\n" + stderr
        assert proc.returncode == 137, combined
        assert "FAILED release_gate" in combined
        assert "RELEASE_GATE_OK" not in combined
        assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"
        # make must already be dead when run 1 exits and releases the lock.
        with pytest.raises(ProcessLookupError):
            os.kill(make_pid, 0)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        if make_pid is not None:
            try:
                os.kill(make_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_gate_script_refuses_evidence_dir_under_protected_roots_and_preserves_operator_note(
    repo_root: Path, tmp_path: Path
) -> None:
    """Descendant evidence paths under protected roots are rejected without deleting files (BLOCKER 3)."""
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    reports_dir = repo_dir / "reports" / "release-gate"
    reports_dir.mkdir(parents=True, exist_ok=True)
    operator_note = reports_dir / "operator-note.txt"
    operator_note.write_text("keep-this-operator-note\n", encoding="utf-8")

    for bad_ev in (
        reports_dir / "evidence",
        repo_dir / "nested-evidence",
        bundle_dir / "nested-evidence",
    ):
        res = subprocess.run(
            [
                "bash",
                str(repo_root / GATE_SCRIPT_REL),
                "--ref",
                "v1.5.0",
                "--repo-dir",
                str(repo_dir),
                "--model-dir",
                str(bundle_dir),
                "--release-record",
                str(record_path),
                "--evidence-dir",
                str(bad_ev),
                "--window-end",
                _future_utc(45),
                "--max-duration-minutes",
                "60",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2, res.stderr
        assert "FAILED argument_validation" in (res.stdout + res.stderr)
        assert not bad_ev.exists()
        assert operator_note.read_text(encoding="utf-8") == "keep-this-operator-note\n"


def test_gate_script_logs_failed_before_releasing_lock_on_signal(
    repo_root: Path, tmp_path: Path
) -> None:
    """FAILED interrupted is written to stderr strictly before the lock releases (MAJOR)."""
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    make_pid_file = tmp_path / "make.pid"
    order_log = tmp_path / "order.log"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    lock_sh = _write_executable(
        tmp_path / "lock_order.sh",
        """#!/usr/bin/env bash
rc=0
"$@" || rc=$?
printf 'PROBE_LOCK_RELEASED\\n' >&2
exit "$rc"
""",
    )

    with order_log.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            [
                "bash",
                str(repo_root / GATE_SCRIPT_REL),
                "--ref",
                "v1.5.0",
                "--repo-dir",
                str(repo_dir),
                "--model-dir",
                str(bundle_dir),
                "--release-record",
                str(record_path),
                "--evidence-dir",
                str(evidence_dir),
                "--window-end",
                _future_utc(45),
                "--max-duration-minutes",
                "60",
                "--kill-after-seconds",
                "1",
                "--quiet-marker",
                str(quiet_file),
                "--lock-cmd",
                str(lock_sh),
                "--load-wait-seconds",
                "0",
            ],
            env=_stub_env(
                stub_dir,
                {
                    "SER_RELEASE_LOADAVG_FILE": str(loadavg_file),
                    "STUB_MAKE_SLEEP_SECONDS": "30",
                    "STUB_MAKE_PID_FILE": str(make_pid_file),
                    "STUB_IGNORE_SIGNALS": "1",
                },
            ),
            stdout=subprocess.PIPE,
            stderr=log_handle,
            text=True,
            preexec_fn=_new_session_default_signals,
        )

        make_pid: int | None = None
        try:
            deadline = time.monotonic() + 20.0
            while not make_pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert make_pid_file.exists(), "stub make did not start in time"
            make_pid = int(make_pid_file.read_text(encoding="utf-8").strip())

            proc.send_signal(signal.SIGTERM)
            proc.communicate(timeout=15)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            if make_pid is not None:
                try:
                    os.kill(make_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    assert proc.returncode == 143
    lines = [line.strip() for line in order_log.read_text(encoding="utf-8").splitlines() if line]
    failed_idx = next(i for i, line in enumerate(lines) if "FAILED interrupted" in line)
    unlock_idx = next(i for i, line in enumerate(lines) if "PROBE_LOCK_RELEASED" in line)
    assert failed_idx < unlock_idx, f"lock released before FAILED logged: {lines}"


def test_help_text_documents_setsid_supervision_boundary(repo_root: Path) -> None:
    """Supervision boundary (descendants calling setsid) is documented in help output (MINOR)."""
    gate_help = subprocess.run(
        ["bash", str(repo_root / GATE_SCRIPT_REL), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "setsid" in gate_help.stdout

    sup_help = subprocess.run(
        ["python3", str(repo_root / "scripts/release/supervise.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "setsid" in sup_help.stdout


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
@pytest.mark.parametrize("target", ["pid", "pgrp"])
@pytest.mark.parametrize("with_lock", [False, True])
def test_gate_script_signals_mid_gate_stop_child_free_lock_and_emit_failed(
    repo_root: Path, tmp_path: Path, sig: signal.Signals, target: str, with_lock: bool
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    evidence_dir = tmp_path / "evidence"
    quiet_file = tmp_path / "quiet.marker"
    loadavg_file = tmp_path / "loadavg"
    loadavg_file.write_text("0.20 0.20 0.20 1/100 1234\n", encoding="utf-8")
    make_pid_file = tmp_path / "make.pid"
    lock_held_file = tmp_path / "lock.held"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir, version="1.5.0")
    _, record_path = _make_model_bundle(bundle_dir)

    cmd = [
        "bash",
        str(repo_root / GATE_SCRIPT_REL),
        "--ref",
        "v1.5.0",
        "--repo-dir",
        str(repo_dir),
        "--model-dir",
        str(bundle_dir),
        "--release-record",
        str(record_path),
        "--evidence-dir",
        str(evidence_dir),
        "--window-end",
        _future_utc(45),
        "--max-duration-minutes",
        "60",
        "--kill-after-seconds",
        "1",
        "--quiet-marker",
        str(quiet_file),
        "--load-wait-seconds",
        "0",
    ]
    if with_lock:
        lock_sh = _write_executable(
            tmp_path / "lock_hold.sh",
            f"""#!/usr/bin/env bash
set -euo pipefail
touch "{lock_held_file}"
cleanup() {{ rm -f "{lock_held_file}"; }}
trap cleanup EXIT
"$@"
""",
        )
        cmd.extend(["--lock-cmd", str(lock_sh)])

    proc = subprocess.Popen(
        cmd,
        env=_stub_env(
            stub_dir,
            {
                "SER_RELEASE_LOADAVG_FILE": str(loadavg_file),
                "STUB_MAKE_SLEEP_SECONDS": "30",
                "STUB_MAKE_PID_FILE": str(make_pid_file),
            },
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_new_session_default_signals,
    )

    make_pid: int | None = None
    try:
        deadline = time.monotonic() + 30.0
        while not make_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert make_pid_file.exists(), "stub make did not start in time"
        make_pid = int(make_pid_file.read_text(encoding="utf-8").strip())

        if target == "pgrp":
            os.killpg(os.getpgid(proc.pid), sig)
        else:
            proc.send_signal(sig)

        stdout, stderr = proc.communicate(timeout=20)
        combined = stdout + "\n" + stderr
        expected_rc = 128 + int(sig)
        assert proc.returncode == expected_rc, combined
        assert "FAILED interrupted" in combined
        assert "RELEASE_GATE_OK" not in combined
        assert not (evidence_dir / "SHA256SUMS").exists()
        assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"

        # Confirm the child make process is gone and any lock is released
        time.sleep(0.2)
        with pytest.raises(ProcessLookupError):
            os.kill(make_pid, 0)
        if with_lock:
            assert not lock_held_file.exists()
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        if make_pid is not None:
            try:
                os.kill(make_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
