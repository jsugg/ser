"""Contracts for versioned release-gate setup and runner shell scripts."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

SETUP_SCRIPT_REL = Path("scripts/release/setup_reference_host.sh")
GATE_SCRIPT_REL = Path("scripts/release/run_release_gate.sh")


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


def _make_fake_repo(repo_dir: Path, *, version: str = "1.5.0") -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "pyproject.toml").write_text(
        f'[project]\nname = "ser"\nversion = "{version}"\n',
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
if [[ "${STUB_FAIL_STEP:-}" == "release_gate" ]]; then
  printf 'stub make test-release-gate failure\\n' >&2
  exit 24
fi
printf 'make %s ok\\n' "$*"
""",
    )

    _write_executable(
        stub_dir / "timeout",
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "-s" ]]; then
  shift 2
fi
shift 1
exec "$@"
""",
    )

    _write_executable(
        stub_dir / "ps",
        """#!/usr/bin/env bash
set -euo pipefail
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


def test_setup_script_happy_path_emits_single_success_marker(
    repo_root: Path, tmp_path: Path
) -> None:
    repo_dir = tmp_path / "repo"
    bundle_dir = tmp_path / "bundle"
    stub_dir = _make_stub_bin(tmp_path / "bin")
    _make_fake_repo(repo_dir)
    _, record_path = _make_model_bundle(bundle_dir)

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
        env=_stub_env(stub_dir),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    non_empty_lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert non_empty_lines[-1].startswith("SETUP_OK ")
    assert "FAILED " not in result.stderr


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
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert "FAILED time_cap" in combined
    assert "RELEASE_GATE_OK" not in combined


def test_gate_script_happy_path_writes_verified_evidence_manifest(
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
            "--expected-version",
            "1.5.0",
            "--now-utc",
            "2026-12-06T05:05:00Z",
            "--window-end",
            "2026-12-06T05:55:00Z",
            "--max-duration-minutes",
            "60",
            "--avoid",
            "02:55-03:10",
            "--quiet-marker",
            str(quiet_file),
            "--max-load",
            "1.0",
            "--max-other-cpu",
            "0.5",
            "--load-wait-seconds",
            "0",
        ],
        env=_stub_env(stub_dir, {"SER_RELEASE_LOADAVG_FILE": str(loadavg_file)}),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    non_empty_lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert non_empty_lines[-1].startswith("RELEASE_GATE_OK ")
    assert quiet_file.read_text(encoding="utf-8").strip() == "0 0"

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
    for filename, digest in entries.items():
        actual = hashlib.sha256((evidence_dir / filename).read_bytes()).hexdigest()
        assert actual == digest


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

    expected_version = "9.9.9" if failing_step == "verify_version" else "1.5.0"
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
            expected_version,
            "--now-utc",
            "2026-12-06T05:05:00Z",
            "--window-end",
            "2026-12-06T05:55:00Z",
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
