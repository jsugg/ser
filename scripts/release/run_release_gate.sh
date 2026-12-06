#!/usr/bin/env bash
# Run the SER release gate (make test-release-gate) within a bounded UTC window on a clean host.
# Every input is supplied via CLI flags or SER_RELEASE_* environment variables.
# Refuses to start if the window crosses any blocked UTC window or exceeds the hard time cap.
# Any failing step or signal exits non-zero, prints "FAILED <step>", stops any running gate
# process group before clearing the quiet marker, and never prints RELEASE_GATE_OK.
#
# Error-handling convention:
# Bash disables `set -e` inside any function invoked on the left of `||`, `&&`, or `if`.
# Never rely on `set -e` inside helper functions; every command whose failure matters checks
# its own exit status explicitly with `|| return $?` or `|| fail_step`.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: run_release_gate.sh [OPTIONS]

Run make test-release-gate RELEASE_RECORD=... inside a bounded UTC window, enforcing
blocked-window refusal, a hard duration cap, clean-host thresholds, and a SHA-256
evidence manifest.

Options (or corresponding environment variables):
  --ref REF                        Git commit SHA or tag to gate (SER_RELEASE_REF, required)
  --repo-dir DIR                   Repository checkout directory (SER_RELEASE_REPO_DIR, default: .)
  --model-dir DIR                  Model bundle directory containing SHA256SUMS (SER_RELEASE_MODEL_DIR, required)
  --release-record PATH            Release record JSON path (SER_RELEASE_RECORD, default: <model-dir>/record.json)
  --evidence-dir DIR               Evidence output directory (SER_RELEASE_EVIDENCE_DIR, required)
  --window-end UTC_ISO             UTC window end, e.g. 2026-12-31T05:57:00Z (SER_RELEASE_WINDOW_END, required)
  --window-start UTC_ISO           Optional UTC window start (SER_RELEASE_WINDOW_START)
  --max-duration-minutes MIN       Hard time cap in minutes (SER_RELEASE_MAX_DURATION_MINUTES, required)
  --avoid HH:MM-HH:MM              Blocked UTC window, repeatable (SER_RELEASE_AVOID_WINDOWS, comma-separated)
  --expected-version VER           Optional expected version in pyproject.toml (SER_RELEASE_EXPECTED_VERSION)
  --quiet-marker PATH              Optional quiet-marker file written before start and cleared to "0 0" on exit (SER_RELEASE_QUIET_MARKER)
  --max-load FLOAT                 Maximum 1-minute load average before start (SER_RELEASE_MAX_LOAD, default: 1.0)
  --max-other-cpu FLOAT            Maximum other-process CPU cores before start (SER_RELEASE_MAX_OTHER_CPU, default: 0.5;
                                   samples /proc/stat over 1s on Linux, falls back to ps lifetime average on macOS)
  --load-wait-seconds N            Seconds to wait for clean host before refusing (SER_RELEASE_LOAD_WAIT_SECONDS, default: 300)
  --load-poll-seconds N            Seconds between clean-host polls (SER_RELEASE_LOAD_POLL_SECONDS, default: 15)
  --lock-cmd CMD                   Optional single-executable exclusive lock wrapper (SER_RELEASE_LOCK_CMD; no inline args;
                                   callers using a quiet-aware lock must arrange any exemption in the wrapper/env)
  --lock-acquire-deadline UTC_ISO  Optional UTC deadline for lock acquisition (SER_RELEASE_LOCK_ACQUIRE_DEADLINE)
  --wrapper CMD                    Optional single-executable resource-cap wrapper prefix (SER_RELEASE_WRAPPER; no inline args)
  --post-check-cmd CMD             Optional post-run health-check shell command run inside the lock (SER_RELEASE_POST_CHECK_CMD)
  --release-margin-seconds N       Seconds reserved before window-end for teardown (SER_RELEASE_MARGIN_SECONDS, default: 60)
  --now-utc UTC_ISO                Override current UTC clock (ONLY allowed with --dry-run; SER_RELEASE_NOW_UTC)
  --skip-fetch                     Skip git fetch origin (SER_RELEASE_SKIP_FETCH=true)
  --dry-run                        Validate arguments, window, cap, and blocked windows; print plan and exit
  -h, --help                       Show this help message and exit
EOF
}

ref="${SER_RELEASE_REF:-}"
repo_dir="${SER_RELEASE_REPO_DIR:-.}"
model_dir="${SER_RELEASE_MODEL_DIR:-}"
release_record="${SER_RELEASE_RECORD:-}"
evidence_dir="${SER_RELEASE_EVIDENCE_DIR:-}"
window_end="${SER_RELEASE_WINDOW_END:-}"
window_start="${SER_RELEASE_WINDOW_START:-}"
max_duration_minutes="${SER_RELEASE_MAX_DURATION_MINUTES:-}"
expected_version="${SER_RELEASE_EXPECTED_VERSION:-}"
quiet_marker="${SER_RELEASE_QUIET_MARKER:-}"
max_load="${SER_RELEASE_MAX_LOAD:-1.0}"
max_other_cpu="${SER_RELEASE_MAX_OTHER_CPU:-0.5}"
load_wait_seconds="${SER_RELEASE_LOAD_WAIT_SECONDS:-300}"
load_poll_seconds="${SER_RELEASE_LOAD_POLL_SECONDS:-15}"
lock_cmd="${SER_RELEASE_LOCK_CMD:-}"
lock_acquire_deadline="${SER_RELEASE_LOCK_ACQUIRE_DEADLINE:-}"
wrapper_cmd="${SER_RELEASE_WRAPPER:-}"
post_check_cmd="${SER_RELEASE_POST_CHECK_CMD:-}"
release_margin_seconds="${SER_RELEASE_MARGIN_SECONDS:-60}"
now_utc_override="${SER_RELEASE_NOW_UTC:-}"
skip_fetch="${SER_RELEASE_SKIP_FETCH:-false}"
dry_run="false"

declare -a avoid_windows=()
if [[ -n "${SER_RELEASE_AVOID_WINDOWS:-}" ]]; then
  IFS=',' read -r -a avoid_windows <<< "${SER_RELEASE_AVOID_WINDOWS}"
fi

current_step="argument_validation"
failed_reported="false"
quiet_marker_armed="false"
active_child_pid=""
gate_status_file=""
post_status_file=""
gate_marker_file=""

clear_quiet_marker() {
  if [[ "$quiet_marker_armed" == "true" && -n "$quiet_marker" ]]; then
    mkdir -p "$(dirname "$quiet_marker")" || return $?
    printf '0 0\n' > "$quiet_marker" || return $?
    if [[ -n "$evidence_dir" && -d "$evidence_dir" ]]; then
      date -u +%FT%TZ > "$evidence_dir/quiet-cleared.txt" || return $?
    fi
    quiet_marker_armed="false"
  fi
  return 0
}

cleanup_temp_files() {
  if [[ -n "$gate_status_file" && -e "$gate_status_file" ]]; then
    rm -f "$gate_status_file" || true
  fi
  if [[ -n "$post_status_file" && -e "$post_status_file" ]]; then
    rm -f "$post_status_file" || true
  fi
  if [[ -n "$gate_marker_file" && -e "$gate_marker_file" ]]; then
    rm -f "$gate_marker_file" || true
  fi
}

terminate_active_child() {
  if [[ -n "${active_child_pid:-}" ]]; then
    # Signal the child's entire process group (pgid == active_child_pid from os.setsid()).
    kill -TERM -- "-${active_child_pid}" 2>/dev/null || kill -TERM "$active_child_pid" 2>/dev/null || true
    local waited=0
    while kill -0 "$active_child_pid" 2>/dev/null && [[ "$waited" -lt 50 ]]; do
      python3 -c 'import time; time.sleep(0.1)' 2>/dev/null || sleep 1
      waited=$((waited + 1))
    done
    if kill -0 "$active_child_pid" 2>/dev/null; then
      kill -KILL -- "-${active_child_pid}" 2>/dev/null || kill -KILL "$active_child_pid" 2>/dev/null || true
    fi
    wait "$active_child_pid" 2>/dev/null || true
    active_child_pid=""
  fi
}

fail_step() {
  local step="$1"
  local rc="$2"
  local detail="${3:-}"
  failed_reported="true"
  if [[ -n "$detail" ]]; then
    printf 'FAILED %s (rc=%d): %s\n' "$step" "$rc" "$detail" >&2
  else
    printf 'FAILED %s (rc=%d)\n' "$step" "$rc" >&2
  fi
  exit "$rc"
}

on_signal() {
  local sig_name="$1"
  local exit_code="$2"
  trap '' INT TERM HUP
  terminate_active_child
  cleanup_temp_files
  failed_reported="true"
  printf 'FAILED interrupted (step=%s signal=%s rc=%d)\n' "$current_step" "$sig_name" "$exit_code" >&2
  clear_quiet_marker || true
  exit "$exit_code"
}

on_exit() {
  local rc=$?
  terminate_active_child
  cleanup_temp_files
  clear_quiet_marker || true
  if [[ "$rc" -ne 0 && "$failed_reported" != "true" ]]; then
    printf 'FAILED %s (rc=%d)\n' "$current_step" "$rc" >&2
  fi
}
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap 'on_signal HUP 129' HUP
trap on_exit EXIT

resolve_abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1" || return $?
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ref)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--ref requires a value"
      ref="$2"
      shift 2
      ;;
    --repo-dir)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--repo-dir requires a value"
      repo_dir="$2"
      shift 2
      ;;
    --model-dir)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--model-dir requires a value"
      model_dir="$2"
      shift 2
      ;;
    --release-record)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--release-record requires a value"
      release_record="$2"
      shift 2
      ;;
    --evidence-dir)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--evidence-dir requires a value"
      evidence_dir="$2"
      shift 2
      ;;
    --window-end)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--window-end requires a value"
      window_end="$2"
      shift 2
      ;;
    --window-start)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--window-start requires a value"
      window_start="$2"
      shift 2
      ;;
    --max-duration-minutes)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--max-duration-minutes requires a value"
      max_duration_minutes="$2"
      shift 2
      ;;
    --avoid)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--avoid requires HH:MM-HH:MM"
      avoid_windows+=("$2")
      shift 2
      ;;
    --expected-version)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--expected-version requires a value"
      expected_version="$2"
      shift 2
      ;;
    --quiet-marker)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--quiet-marker requires a value"
      quiet_marker="$2"
      shift 2
      ;;
    --max-load)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--max-load requires a value"
      max_load="$2"
      shift 2
      ;;
    --max-other-cpu)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--max-other-cpu requires a value"
      max_other_cpu="$2"
      shift 2
      ;;
    --load-wait-seconds)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--load-wait-seconds requires a value"
      load_wait_seconds="$2"
      shift 2
      ;;
    --load-poll-seconds)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--load-poll-seconds requires a value"
      load_poll_seconds="$2"
      shift 2
      ;;
    --lock-cmd)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--lock-cmd requires a value"
      lock_cmd="$2"
      shift 2
      ;;
    --lock-acquire-deadline)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--lock-acquire-deadline requires a value"
      lock_acquire_deadline="$2"
      shift 2
      ;;
    --wrapper)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--wrapper requires a value"
      wrapper_cmd="$2"
      shift 2
      ;;
    --post-check-cmd)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--post-check-cmd requires a value"
      post_check_cmd="$2"
      shift 2
      ;;
    --release-margin-seconds)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--release-margin-seconds requires a value"
      release_margin_seconds="$2"
      shift 2
      ;;
    --now-utc)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--now-utc requires a value"
      now_utc_override="$2"
      shift 2
      ;;
    --skip-fetch)
      skip_fetch="true"
      shift
      ;;
    --dry-run)
      dry_run="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail_step "argument_validation" 2 "unknown option: $1"
      ;;
  esac
done

[[ -n "$ref" ]] || fail_step "argument_validation" 2 "--ref (or SER_RELEASE_REF) is required"
[[ -n "$model_dir" ]] || fail_step "argument_validation" 2 "--model-dir (or SER_RELEASE_MODEL_DIR) is required"
[[ -n "$evidence_dir" ]] || fail_step "argument_validation" 2 "--evidence-dir (or SER_RELEASE_EVIDENCE_DIR) is required"
[[ -n "$window_end" ]] || fail_step "argument_validation" 2 "--window-end (or SER_RELEASE_WINDOW_END) is required"
[[ -n "$max_duration_minutes" ]] || fail_step "argument_validation" 2 "--max-duration-minutes (or SER_RELEASE_MAX_DURATION_MINUTES) is required"

if [[ -n "$now_utc_override" && "$dry_run" != "true" ]]; then
  fail_step "argument_validation" 2 "--now-utc / SER_RELEASE_NOW_UTC is only permitted with --dry-run"
fi

[[ "$max_duration_minutes" =~ ^[1-9][0-9]*$ ]] || fail_step "argument_validation" 2 "--max-duration-minutes must be a positive integer, got: $max_duration_minutes"
[[ "$load_wait_seconds" =~ ^[0-9]+$ ]] || fail_step "argument_validation" 2 "--load-wait-seconds must be a non-negative integer"
[[ "$load_poll_seconds" =~ ^[1-9][0-9]*$ ]] || fail_step "argument_validation" 2 "--load-poll-seconds must be a positive integer"
[[ "$release_margin_seconds" =~ ^[0-9]+$ ]] || fail_step "argument_validation" 2 "--release-margin-seconds must be a non-negative integer"
[[ "$max_load" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail_step "argument_validation" 2 "--max-load must be a non-negative number"
[[ "$max_other_cpu" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail_step "argument_validation" 2 "--max-other-cpu must be a non-negative number"
[[ "$skip_fetch" == "true" || "$skip_fetch" == "false" ]] || fail_step "argument_validation" 2 "SER_RELEASE_SKIP_FETCH must be true or false"

if [[ -z "$release_record" ]]; then
  release_record="${model_dir}/record.json"
fi

# Validate UTC timestamps, hard time cap, and blocked windows.
current_step="window_validation"
window_eval="$(
  python3 - "$now_utc_override" "$window_start" "$window_end" "$max_duration_minutes" "$release_margin_seconds" "$lock_acquire_deadline" ${avoid_windows[@]+"${avoid_windows[@]}"} <<'PY'
import datetime as dt
import re
import sys


def parse_utc(value: str, label: str) -> int:
    text = value.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S+00:00", "%Y-%m-%dT%H:%MZ"):
        try:
            parsed = dt.datetime.strptime(text, fmt).replace(tzinfo=dt.timezone.utc)
            return int(parsed.timestamp())
        except ValueError:
            continue
    print(f"ERROR window_validation invalid UTC timestamp for {label}: {value}")
    sys.exit(2)


def parse_avoid(spec: str) -> tuple[int, int]:
    match = re.fullmatch(r"([01][0-9]|2[0-3]):([0-5][0-9])-([01][0-9]|2[0-3]):([0-5][0-9])", spec.strip())
    if not match:
        print(f"ERROR argument_validation invalid --avoid window (expected HH:MM-HH:MM): {spec}")
        sys.exit(2)
    s_min = int(match.group(1)) * 60 + int(match.group(2))
    e_min = int(match.group(3)) * 60 + int(match.group(4))
    if s_min == e_min:
        print(f"ERROR argument_validation zero-length --avoid window: {spec}")
        sys.exit(2)
    return s_min, e_min


now_override = sys.argv[1]
win_start_raw = sys.argv[2]
win_end_raw = sys.argv[3]
max_dur_min = int(sys.argv[4])
margin_s = int(sys.argv[5])
acquire_raw = sys.argv[6]
avoid_specs = [s for s in sys.argv[7:] if s.strip()]

now_ts = parse_utc(now_override, "--now-utc") if now_override else int(dt.datetime.now(dt.timezone.utc).timestamp())
end_ts = parse_utc(win_end_raw, "--window-end")
start_ts = parse_utc(win_start_raw, "--window-start") if win_start_raw else now_ts
acquire_ts = parse_utc(acquire_raw, "--lock-acquire-deadline") if acquire_raw else 0

effective_start = max(now_ts, start_ts)
if end_ts <= effective_start:
    print(f"ERROR window_validation window end ({win_end_raw}) is not after effective start")
    sys.exit(2)

planned_s = end_ts - effective_start
cap_s = max_dur_min * 60
if planned_s > cap_s:
    print(f"ERROR time_cap planned window ({planned_s}s) exceeds hard cap ({cap_s}s / {max_dur_min}m)")
    sys.exit(2)

effective_timeout_s = min(planned_s - margin_s, cap_s)
if effective_timeout_s <= 0:
    print(f"ERROR window_validation remaining timeout ({effective_timeout_s}s) after margin ({margin_s}s) is not positive")
    sys.exit(2)

for spec in avoid_specs:
    s_min, e_min = parse_avoid(spec)
    start_day = dt.datetime.fromtimestamp(effective_start, tz=dt.timezone.utc).date() - dt.timedelta(days=1)
    end_day = dt.datetime.fromtimestamp(end_ts, tz=dt.timezone.utc).date() + dt.timedelta(days=1)
    day = start_day
    while day <= end_day:
        day_start = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc)
        b_start = int((day_start + dt.timedelta(minutes=s_min)).timestamp())
        if e_min > s_min:
            b_end = int((day_start + dt.timedelta(minutes=e_min)).timestamp())
        else:
            b_end = int((day_start + dt.timedelta(days=1, minutes=e_min)).timestamp())
        if effective_start < b_end and end_ts > b_start:
            print(f"ERROR blocked_window run window crosses blocked UTC window {spec}")
            sys.exit(2)
        day += dt.timedelta(days=1)

print(f"OK {now_ts} {effective_start} {end_ts} {effective_timeout_s} {acquire_ts}")
PY
)" || {
  rc=$?
  if [[ "$window_eval" == ERROR\ * ]]; then
    read -r _ err_step err_msg <<< "$window_eval"
    fail_step "$err_step" "$rc" "$err_msg"
  fi
  fail_step "window_validation" "$rc" "$window_eval"
}

read -r eval_status _ effective_start_ts window_end_ts planned_timeout_s acquire_deadline_ts <<< "$window_eval"
[[ "$eval_status" == "OK" ]] || fail_step "window_validation" 2 "$window_eval"

avoid_display="<none>"
if [[ ${#avoid_windows[@]} -gt 0 ]]; then
  avoid_display="$(IFS=','; printf '%s' "${avoid_windows[*]}")"
fi

if [[ "$dry_run" == "true" ]]; then
  cat <<EOF
=== run_release_gate.sh dry-run plan ===
ref: ${ref}
repo_dir: ${repo_dir}
model_dir: ${model_dir}
release_record: ${release_record}
evidence_dir: ${evidence_dir}
expected_version: ${expected_version:-<unchecked>}
effective_start_epoch: ${effective_start_ts}
window_end: ${window_end} (epoch ${window_end_ts})
max_duration_minutes: ${max_duration_minutes}
planned_timeout_seconds: ${planned_timeout_s}
avoid_windows_utc: ${avoid_display}
quiet_marker: ${quiet_marker:-<none>}
max_load: ${max_load}
max_other_cpu: ${max_other_cpu}
load_wait_seconds: ${load_wait_seconds}
lock_cmd: ${lock_cmd:-<none>}
wrapper_cmd: ${wrapper_cmd:-<none>}
post_check_cmd: ${post_check_cmd:-<none>}
gate_command: UV_OFFLINE=1 make test-release-gate RELEASE_RECORD=${release_record}
evidence_manifest: ${evidence_dir}/SHA256SUMS
DRY_RUN_OK
EOF
  exit 0
fi

current_step="argument_validation"
repo_dir="$(resolve_abs_path "$repo_dir")" || fail_step "argument_validation" "$?" "cannot resolve --repo-dir"
model_dir="$(resolve_abs_path "$model_dir")" || fail_step "argument_validation" "$?" "cannot resolve --model-dir"
release_record="$(resolve_abs_path "$release_record")" || fail_step "argument_validation" "$?" "cannot resolve --release-record"
evidence_dir="$(resolve_abs_path "$evidence_dir")" || fail_step "argument_validation" "$?" "cannot resolve --evidence-dir"
if [[ -n "$quiet_marker" ]]; then
  quiet_marker="$(resolve_abs_path "$quiet_marker")" || fail_step "argument_validation" "$?" "cannot resolve --quiet-marker"
fi

[[ -d "$repo_dir" ]] || fail_step "argument_validation" 2 "repo directory does not exist: $repo_dir"
[[ -d "$model_dir" ]] || fail_step "argument_validation" 2 "model directory does not exist: $model_dir"
[[ -f "$release_record" ]] || fail_step "argument_validation" 2 "release record does not exist: $release_record"

if [[ "$evidence_dir" == "$model_dir" || "$(dirname "$release_record")" == "$evidence_dir" ]]; then
  fail_step "argument_validation" 2 "--evidence-dir must not equal --model-dir or contain --release-record"
fi

if [[ -n "$lock_cmd" ]]; then
  command -v "$lock_cmd" >/dev/null 2>&1 || [[ -x "$lock_cmd" ]] || fail_step "argument_validation" 2 "--lock-cmd is not an executable: $lock_cmd"
fi
if [[ -n "$wrapper_cmd" ]]; then
  command -v "$wrapper_cmd" >/dev/null 2>&1 || [[ -x "$wrapper_cmd" ]] || fail_step "argument_validation" 2 "--wrapper is not an executable: $wrapper_cmd"
fi

mkdir -p "$evidence_dir" || fail_step "argument_validation" "$?" "cannot create evidence directory"
rm -f "$evidence_dir"/*.json "$evidence_dir"/*.log "$evidence_dir"/*.txt "$evidence_dir"/*.rc "$evidence_dir/SHA256SUMS" || fail_step "argument_validation" "$?" "cannot clean evidence directory"

if [[ -n "$quiet_marker" ]]; then
  mkdir -p "$(dirname "$quiet_marker")" || fail_step "argument_validation" "$?" "cannot create quiet-marker directory"
  printf '%s %s\n' "$effective_start_ts" "$window_end_ts" > "$quiet_marker" || fail_step "argument_validation" "$?" "cannot write quiet marker"
  quiet_marker_armed="true"
fi

run_step() {
  local step="$1"
  shift
  current_step="$step"
  local rc=0
  "$@" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    fail_step "$step" "$rc"
  fi
}

if [[ "$skip_fetch" == "false" ]]; then
  run_step "git_fetch" git -C "$repo_dir" fetch -q origin
fi

run_step "git_checkout" git -C "$repo_dir" checkout -q --detach "$ref"

current_step="verify_clean_tree"
dirty_tree="$(git -C "$repo_dir" status --porcelain)" || fail_step "verify_clean_tree" "$?"
if [[ -n "$dirty_tree" ]]; then
  printf 'tree not clean\n' > "$evidence_dir/not-started.txt" || true
  fail_step "verify_clean_tree" 2 "checkout has uncommitted or untracked changes"
fi
head_sha="$(git -C "$repo_dir" rev-parse HEAD)" || fail_step "verify_clean_tree" "$?"

if [[ -n "$expected_version" ]]; then
  current_step="verify_version"
  version_ok="$(
    python3 - "$repo_dir/pyproject.toml" "$expected_version" <<'PY'
import pathlib
import sys

lines = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
target = f'version = "{sys.argv[2]}"'
print("yes" if any(line.strip() == target and not line.startswith((" ", "\t")) for line in lines) else "no")
PY
  )" || fail_step "verify_version" "$?"
  if [[ "$version_ok" != "yes" ]]; then
    printf 'version is not %s\n' "$expected_version" > "$evidence_dir/not-started.txt" || true
    fail_step "verify_version" 2 "pyproject.toml does not declare version = \"${expected_version}\""
  fi
fi

verify_bundle_checksums_fn() {
  [[ -f "$model_dir/SHA256SUMS" ]] || return 2
  (
    cd "$model_dir" || exit 1
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum -c SHA256SUMS >/dev/null || exit $?
    else
      shasum -a 256 -c SHA256SUMS >/dev/null || exit $?
    fi
  ) || return $?
}
run_step "verify_bundle_checksums" verify_bundle_checksums_fn

# Wait until window_start if scheduled in the future (interruptible by signals).
current_step="wait_window_start"
current_now="$(date -u +%s)"
if [[ "$current_now" -lt "$effective_start_ts" ]]; then
  sleep "$((effective_start_ts - current_now))" &
  active_child_pid=$!
  wait "$active_child_pid"
  active_child_pid=""
fi

read_loadavg_full() {
  local load_file="${SER_RELEASE_LOADAVG_FILE:-/proc/loadavg}"
  if [[ -r "$load_file" ]]; then
    cut -d' ' -f1-3 "$load_file" || return $?
  elif command -v sysctl >/dev/null 2>&1; then
    sysctl -n vm.loadavg | awk '{print $2, $3, $4}' || return $?
  else
    printf '0.0 0.0 0.0\n'
  fi
}

read_loadavg_1m() {
  local full
  full="$(read_loadavg_full)" || return $?
  printf '%s\n' "$full" | awk '{print $1}'
}

read_other_cpu_cores() {
  if [[ "${SER_RELEASE_OTHER_CPU_SOURCE:-auto}" != "ps" && -r /proc/stat ]]; then
    python3 -c '
import pathlib, time
def read_cpu():
    parts = pathlib.Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
    nums = [int(x) for x in parts]
    return sum(nums), nums[3] + (nums[4] if len(nums) > 4 else 0)
t1, i1 = read_cpu()
time.sleep(1.0)
t2, i2 = read_cpu()
dt_total = max(t2 - t1, 1)
dt_busy = max((t2 - t1) - (i2 - i1), 0)
cores = len([line for line in pathlib.Path("/proc/stat").read_text(encoding="utf-8").splitlines() if line.startswith("cpu") and line[3:4].isdigit()])
print(f"{(dt_busy / dt_total) * max(cores, 1):.4f}")
' || return $?
    return 0
  fi
  local self_pid="$$"
  ps -eo pid=,pcpu= | awk -v me="$self_pid" '$1 != me { sum += $2 } END { printf "%.4f\n", sum / 100.0 }' || return $?
}

host_is_busy() {
  local load_1m="$1"
  local other_cpu="$2"
  awk -v l="$load_1m" -v ml="$max_load" -v c="$other_cpu" -v mc="$max_other_cpu" \
    'BEGIN { exit !((l + 0 > ml + 0) || (c + 0 > mc + 0)) }'
}

current_step="clean_host_check"
wait_elapsed=0
load_1m="$(read_loadavg_1m)" || fail_step "clean_host_check" "$?"
other_cpu="$(read_other_cpu_cores)" || fail_step "clean_host_check" "$?"
while host_is_busy "$load_1m" "$other_cpu" && [[ "$wait_elapsed" -lt "$load_wait_seconds" ]]; do
  sleep "$load_poll_seconds" &
  active_child_pid=$!
  wait "$active_child_pid"
  active_child_pid=""
  wait_elapsed=$((wait_elapsed + load_poll_seconds))
  load_1m="$(read_loadavg_1m)" || fail_step "clean_host_check" "$?"
  other_cpu="$(read_other_cpu_cores)" || fail_step "clean_host_check" "$?"
done

if host_is_busy "$load_1m" "$other_cpu"; then
  {
    date -u +%FT%TZ
    printf 'host busy: load1=%s (max=%s), other_cpu=%s cores (max=%s)\n' \
      "$load_1m" "$max_load" "$other_cpu" "$max_other_cpu"
    ps -eo pid,pcpu,etime,args | awk 'NR == 1 { print; next } { print | "sort -k2,2nr" }' | head -n 16 | cut -c1-160 || true
  } > "$evidence_dir/not-started.txt"
  fail_step "clean_host_check" 3 \
    "load1=${load_1m} (max=${max_load}), other_cpu=${other_cpu} (max=${max_other_cpu})"
fi

run_with_timeout() {
  local cap_s="$1"
  shift
  if command -v timeout >/dev/null 2>&1; then
    if timeout --help 2>&1 | grep -q -- '--foreground'; then
      timeout --foreground -s INT "$cap_s" "$@"
    else
      timeout -s INT "$cap_s" "$@"
    fi
  else
    python3 -c '
import signal, subprocess, sys
cap_s = int(sys.argv[1])
proc = subprocess.Popen(sys.argv[2:])
try:
    sys.exit(proc.wait(timeout=cap_s))
except subprocess.TimeoutExpired:
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    sys.exit(124)
' "$cap_s" "$@"
  fi
}

execute_gate_body() {
  local now_exec
  now_exec="$(date -u +%s)" || return $?

  local fresh_load_full
  fresh_load_full="$(read_loadavg_full)" || return $?
  local fresh_other_cpu
  fresh_other_cpu="$(read_other_cpu_cores)" || return $?

  if [[ "$acquire_deadline_ts" -gt 0 && "$now_exec" -gt "$acquire_deadline_ts" ]]; then
    printf 'lock acquired after deadline (%s): abandoned\n' "$lock_acquire_deadline" > "$evidence_dir/not-started.txt" || true
    return 4
  fi

  local remaining_s=$(( window_end_ts - now_exec - release_margin_seconds ))
  local cap_limit_s=$(( max_duration_minutes * 60 ))
  local cap_s="$remaining_s"
  if [[ "$cap_s" -gt "$cap_limit_s" ]]; then
    cap_s="$cap_limit_s"
  fi
  if [[ "$cap_s" -le 0 ]]; then
    printf 'no time remaining before window end\n' > "$evidence_dir/not-started.txt" || true
    return 5
  fi

  {
    date -u +%FT%TZ
    printf 'load=%s other_cpu=%s cap=%ss\n' "$fresh_load_full" "$fresh_other_cpu" "$cap_s"
  } > "$evidence_dir/lock-acquired.txt" || return $?
  cp -p "$evidence_dir/lock-acquired.txt" "$evidence_dir/gate-started.txt" || return $?

  # The gate writes its own exit status to gate_status_file from inside any wrapper/lock,
  # so a no-op or status-swallowing wrapper cannot fake a passing run.
  # shellcheck disable=SC2016
  local -a inner_cmd=(
    bash -c 'rc=0; make test-release-gate "RELEASE_RECORD=$1" || rc=$?; printf "%d\n" "$rc" > "$2"; exit "$rc"'
    _ "$release_record" "$gate_status_file"
  )
  local -a gate_cmd=()
  if [[ -n "$wrapper_cmd" ]]; then
    gate_cmd+=("$wrapper_cmd")
  fi
  gate_cmd+=("${inner_cmd[@]}")

  local gate_rc=0
  (
    cd "$repo_dir" || exit 1
    UV_OFFLINE=1 run_with_timeout "$cap_s" "${gate_cmd[@]}"
  ) > "$evidence_dir/release-gate.log" 2>&1 || gate_rc=$?

  if [[ -n "$post_check_cmd" ]]; then
    local post_rc=0
    bash -c "$post_check_cmd" > "$evidence_dir/post-check.log" 2>&1 || post_rc=$?
    printf '%d\n' "$post_rc" > "$post_status_file" || return $?
  fi

  date -u +%FT%TZ > "$evidence_dir/gate-finished.txt" || return $?
  return "$gate_rc"
}

# Remove any stale reports/release-gate before invoking the gate so stale verdicts cannot be copied.
current_step="prepare_gate"
rm -rf "$repo_dir/reports/release-gate" || fail_step "prepare_gate" "$?"
gate_status_file="$(mktemp "$evidence_dir/.gate-status.XXXXXX")" || fail_step "prepare_gate" "$?"
post_status_file="$(mktemp "$evidence_dir/.post-status.XXXXXX")" || fail_step "prepare_gate" "$?"
gate_marker_file="$(mktemp "$evidence_dir/.gate-marker.XXXXXX")" || fail_step "prepare_gate" "$?"

current_step="release_gate"
export evidence_dir repo_dir release_record wrapper_cmd window_end_ts max_duration_minutes \
  release_margin_seconds acquire_deadline_ts lock_acquire_deadline gate_status_file \
  post_status_file post_check_cmd
export -f read_loadavg_full read_loadavg_1m read_other_cpu_cores run_with_timeout execute_gate_body

wrapper_rc=0
if [[ -n "$lock_cmd" ]]; then
  date -u +%FT%TZ > "$evidence_dir/requested-lock.txt" || fail_step "release_gate" "$?"
  python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
    "$lock_cmd" bash -c 'execute_gate_body' &
  active_child_pid=$!
  wait "$active_child_pid" || wrapper_rc=$?
  active_child_pid=""
else
  python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
    bash -c 'execute_gate_body' &
  active_child_pid=$!
  wait "$active_child_pid" || wrapper_rc=$?
  active_child_pid=""
fi

recorded_gate_rc=""
if [[ -s "$gate_status_file" ]]; then
  recorded_gate_rc="$(tr -d '[:space:]' < "$gate_status_file")"
  printf '%s\n' "$recorded_gate_rc" > "$evidence_dir/gate.rc" || true
fi
rm -f "$gate_status_file"
gate_status_file=""

collect_best_effort_on_failure() {
  if [[ -d "$repo_dir/reports/release-gate" ]]; then
    local item
    for item in "$repo_dir"/reports/release-gate/*; do
      if [[ -f "$item" ]]; then
        cp -p "$item" "$evidence_dir/" 2>/dev/null || true
      fi
    done
  fi
  cp -p "$release_record" "$evidence_dir/record.json" 2>/dev/null || true
}

if [[ "$wrapper_rc" -ne 0 || ! "$recorded_gate_rc" =~ ^[0-9]+$ || "$recorded_gate_rc" -ne 0 || ! -s "$evidence_dir/gate-finished.txt" ]]; then
  collect_best_effort_on_failure
  final_gate_rc="$wrapper_rc"
  if [[ "$recorded_gate_rc" =~ ^[0-9]+$ && "$recorded_gate_rc" -ne 0 ]]; then
    final_gate_rc="$recorded_gate_rc"
  elif [[ "$final_gate_rc" -eq 0 ]]; then
    final_gate_rc=1
  fi
  fail_step "release_gate" "$final_gate_rc" "gate did not succeed (wrapper_rc=${wrapper_rc}, recorded_rc=${recorded_gate_rc:-missing}; see $evidence_dir/release-gate.log)"
fi

if [[ -n "$post_check_cmd" ]]; then
  current_step="post_check"
  recorded_post_rc=""
  if [[ -s "$post_status_file" ]]; then
    recorded_post_rc="$(tr -d '[:space:]' < "$post_status_file")"
  fi
  rm -f "$post_status_file"
  post_status_file=""
  if [[ ! "$recorded_post_rc" =~ ^[0-9]+$ || "$recorded_post_rc" -ne 0 ]]; then
    collect_best_effort_on_failure
    fail_step "post_check" "${recorded_post_rc:-1}" "see $evidence_dir/post-check.log"
  fi
else
  rm -f "$post_status_file"
  post_status_file=""
fi

collect_evidence_fn() {
  local reports_dir="$repo_dir/reports/release-gate"
  [[ -d "$reports_dir" ]] || return 1

  # Verify every entry in reports/release-gate is a regular file created during this run.
  python3 - "$reports_dir" "$gate_marker_file" <<'PY' || return $?
import pathlib
import sys

reports_dir = pathlib.Path(sys.argv[1])
marker_mtime_ns = pathlib.Path(sys.argv[2]).stat().st_mtime_ns
entries = sorted(reports_dir.iterdir())
if not entries:
    raise SystemExit("reports/release-gate is empty")
for entry in entries:
    if not entry.is_file():
        raise SystemExit(f"non-regular entry in reports/release-gate: {entry.name}")
    if entry.stat().st_mtime_ns < marker_mtime_ns:
        raise SystemExit(f"stale verdict file older than run start: {entry.name}")
PY

  local entry
  for entry in "$reports_dir"/*; do
    cp -p "$entry" "$evidence_dir/" || return $?
  done
  cp -p "$release_record" "$evidence_dir/record.json" || return $?
  return 0
}
run_step "collect_evidence" collect_evidence_fn
rm -f "$gate_marker_file"
gate_marker_file=""

# Clear quiet marker before hashing so quiet-cleared.txt is included in SHA256SUMS.
current_step="clear_quiet_marker"
clear_quiet_marker || fail_step "clear_quiet_marker" "$?"

write_manifest_fn() {
  python3 - "$evidence_dir" <<'PY' || return $?
import hashlib
import pathlib
import sys

evidence_dir = pathlib.Path(sys.argv[1]).resolve()
entries = []
for path in sorted(evidence_dir.iterdir()):
    if not path.is_file() or path.name == "SHA256SUMS" or path.name.startswith("."):
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    entries.append(f"{digest}  {path.name}")
if not entries:
    raise SystemExit("no evidence files found to hash")
(evidence_dir / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")
PY
  (
    cd "$evidence_dir" || exit 1
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum -c SHA256SUMS >/dev/null || exit $?
    else
      shasum -a 256 -c SHA256SUMS >/dev/null || exit $?
    fi
  ) || return $?
  [[ -s "$evidence_dir/SHA256SUMS" ]] || return 1
  return 0
}
run_step "write_manifest" write_manifest_fn

printf 'RELEASE_GATE_OK ref=%s record=%s evidence=%s manifest=%s/SHA256SUMS\n' \
  "$head_sha" "$release_record" "$evidence_dir" "$evidence_dir"
