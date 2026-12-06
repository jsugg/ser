#!/usr/bin/env bash
# Run the SER release gate (make test-release-gate) within a bounded UTC window on a clean host.
# Every input is supplied via CLI flags or SER_RELEASE_* environment variables.
# Refuses to start if the window crosses any blocked UTC window or exceeds the hard time cap.
# Process supervision (time cap, signal forwarding, process-group SIGTERM/SIGKILL, and waiting
# until no process remains) is delegated to scripts/release/supervise.py.
# Process-group boundary: wrappers and gated commands must remain in the supervised process
# group; descendants calling setsid() leave the group and escape group supervision.
# Any failing step or signal exits non-zero, prints "FAILED <step>", stops the gate process
# group before logging failure, releasing any lock, and clearing the quiet marker, and never
# prints RELEASE_GATE_OK.
#
# Error-handling convention:
# Bash disables `set -e` inside any function invoked on the left of `||`, `&&`, or `if`.
# Never rely on `set -e` inside helper functions; every command whose failure matters checks
# its own exit status explicitly with `|| return $?` or `|| fail_step`.
set -euo pipefail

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
  local cancel_path="${1:-}"
  if [[ "${SER_RELEASE_OTHER_CPU_SOURCE:-auto}" != "ps" && -r /proc/stat ]]; then
    python3 -c '
import os, pathlib, sys, time
cancel_path = sys.argv[1]
def read_cpu():
    parts = pathlib.Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
    nums = [int(x) for x in parts]
    return sum(nums), nums[3] + (nums[4] if len(nums) > 4 else 0)
t1, i1 = read_cpu()
end = time.monotonic() + 1.0
while time.monotonic() < end:
    if cancel_path and os.path.exists(cancel_path):
        sys.exit(143)
    time.sleep(0.05)
t2, i2 = read_cpu()
dt_total = max(t2 - t1, 1)
dt_busy = max((t2 - t1) - (i2 - i1), 0)
cores = len([line for line in pathlib.Path("/proc/stat").read_text(encoding="utf-8").splitlines() if line.startswith("cpu") and line[3:4].isdigit()])
print(f"{(dt_busy / dt_total) * max(cores, 1):.4f}")
' "$cancel_path" || return $?
    return 0
  fi
  local self_pid="$$"
  ps -eo pid=,pcpu= | awk -v me="$self_pid" '$1 != me { sum += $2 } END { printf "%.4f\n", sum / 100.0 }' || return $?
}

drain_pgid() {
  local pgid="$1"
  local kill_after="${2:-15}"
  [[ "$pgid" =~ ^[0-9]+$ ]] || return 0
  kill -0 -- "-${pgid}" 2>/dev/null || return 0

  kill -TERM -- "-${pgid}" 2>/dev/null || true
  local deadline_steps
  deadline_steps="$(awk -v s="$kill_after" 'BEGIN { n = int(s * 20); print (n > 0 ? n : 1) }')"
  local waited=0
  while kill -0 -- "-${pgid}" 2>/dev/null && [[ "$waited" -lt "$deadline_steps" ]]; do
    sleep 0.05
    waited=$((waited + 1))
  done
  if kill -0 -- "-${pgid}" 2>/dev/null; then
    kill -KILL -- "-${pgid}" 2>/dev/null || true
    local post=0
    while kill -0 -- "-${pgid}" 2>/dev/null && [[ "$post" -lt 100 ]]; do
      sleep 0.05
      post=$((post + 1))
    done
  fi
  return 0
}

# Internal entry point invoked inside --lock-cmd (or directly) so lock wrappers running
# under /bin/sh (dash) do not need bash exported functions. Because this process runs
# inside the lock, draining any orphaned gate process group and printing FAILED before
# exiting guarantees: gate group gone -> FAILED logged -> lock released.
if [[ "${1:-}" == "--internal-gate-body" ]]; then
  printf '%d\n' "$$" > "$SER_GATE_BODY_STARTED_FILE"

  body_log_interrupted_and_exit() {
    local sig_name="$1"
    local exit_code="$2"
    if [[ -n "${SER_GATE_BODY_CHILD_PGID:-}" && -s "$SER_GATE_BODY_CHILD_PGID" ]]; then
      local cpgid
      cpgid="$(tr -d '[:space:]' < "$SER_GATE_BODY_CHILD_PGID" 2>/dev/null || true)"
      if [[ -n "$cpgid" ]]; then
        drain_pgid "$cpgid" "${SER_GATE_BODY_KILL_AFTER:-15}"
      fi
    fi
    if [[ ! -e "$SER_GATE_BODY_FAILED_LOGGED" ]]; then
      printf 'FAILED interrupted (step=release_gate signal=%s rc=%d)\n' "$sig_name" "$exit_code" >&2
      printf '%s %d\n' "$sig_name" "$exit_code" > "$SER_GATE_BODY_FAILED_LOGGED"
    fi
    exit "$exit_code"
  }

  body_check_cancel() {
    if [[ -e "$SER_GATE_BODY_CANCEL_FILE" ]]; then
      local c_sig="TERM"
      local c_rc="143"
      read -r c_sig c_rc < "$SER_GATE_BODY_CANCEL_FILE" || true
      [[ "$c_rc" =~ ^[0-9]+$ ]] || c_rc="143"
      body_log_interrupted_and_exit "$c_sig" "$c_rc"
    fi
  }

  # shellcheck disable=SC2329
  body_on_signal() {
    local sig_name="$1"
    local exit_code="$2"
    trap '' INT TERM HUP
    if [[ ! -e "$SER_GATE_BODY_CANCEL_FILE" ]]; then
      printf '%s %d\n' "$sig_name" "$exit_code" > "$SER_GATE_BODY_CANCEL_FILE"
    fi
    if [[ -n "${SER_GATE_BODY_SUPERVISOR_PID:-}" && -s "$SER_GATE_BODY_SUPERVISOR_PID" ]]; then
      local spid
      spid="$(tr -d '[:space:]' < "$SER_GATE_BODY_SUPERVISOR_PID" 2>/dev/null || true)"
      if [[ "$spid" =~ ^[0-9]+$ ]] && kill -0 "$spid" 2>/dev/null; then
        kill -TERM "$spid" 2>/dev/null || true
        while kill -0 "$spid" 2>/dev/null; do
          sleep 0.05
        done
      fi
    fi
    body_log_interrupted_and_exit "$sig_name" "$exit_code"
  }
  trap 'body_on_signal INT 130' INT
  trap 'body_on_signal TERM 143' TERM
  trap 'body_on_signal HUP 129' HUP

  body_check_cancel

  now_exec="$(date -u +%s)"
  fresh_load_full="$(read_loadavg_full)"
  body_check_cancel
  fresh_other_cpu=""
  fresh_other_cpu="$(read_other_cpu_cores "$SER_GATE_BODY_CANCEL_FILE")" || body_check_cancel
  body_check_cancel

  if [[ "${SER_GATE_BODY_ACQUIRE_DEADLINE_TS:-0}" -gt 0 && "$now_exec" -gt "$SER_GATE_BODY_ACQUIRE_DEADLINE_TS" ]]; then
    printf 'lock acquired after deadline (%s): abandoned\n' "$SER_GATE_BODY_ACQUIRE_DEADLINE_RAW" \
      > "$SER_GATE_BODY_EVIDENCE_DIR/not-started.txt" || true
    exit 4
  fi

  remaining_s=$(( SER_GATE_BODY_WINDOW_END_TS - now_exec - SER_GATE_BODY_MARGIN_S ))
  cap_limit_s=$(( SER_GATE_BODY_MAX_DUR_MIN * 60 ))
  cap_s="$remaining_s"
  if [[ "$cap_s" -gt "$cap_limit_s" ]]; then
    cap_s="$cap_limit_s"
  fi
  if [[ "$cap_s" -le 0 ]]; then
    printf 'no time remaining before window end\n' > "$SER_GATE_BODY_EVIDENCE_DIR/not-started.txt" || true
    exit 5
  fi

  {
    date -u +%FT%TZ
    printf 'load=%s other_cpu=%s cap=%ss\n' "$fresh_load_full" "$fresh_other_cpu" "$cap_s"
  } > "$SER_GATE_BODY_EVIDENCE_DIR/lock-acquired.txt"
  cp -p "$SER_GATE_BODY_EVIDENCE_DIR/lock-acquired.txt" "$SER_GATE_BODY_EVIDENCE_DIR/gate-started.txt"

  body_check_cancel

  # The inner command appends make's real exit status to SER_GATE_BODY_MAKE_STATUS
  # from inside any --wrapper, while supervise.py enforces the hard cap and group cleanup
  # and appends its own exit status to SER_GATE_BODY_SUPERVISOR_STATUS.
  # shellcheck disable=SC2016
  inner_cmd=(
    bash -c 'rc=0; make test-release-gate "RELEASE_RECORD=$1" || rc=$?; printf "%d\n" "$rc" >> "$2"; exit "$rc"'
    _ "$SER_GATE_BODY_RELEASE_RECORD" "$SER_GATE_BODY_MAKE_STATUS"
  )
  gate_cmd=()
  if [[ -n "${SER_GATE_BODY_WRAPPER:-}" ]]; then
    gate_cmd+=("$SER_GATE_BODY_WRAPPER")
  fi
  gate_cmd+=("${inner_cmd[@]}")

  gate_rc=0
  (
    cd "$SER_GATE_BODY_REPO_DIR" || exit 1
    UV_OFFLINE=1 python3 "$SER_GATE_BODY_SUPERVISE" \
      --cap-seconds "$cap_s" \
      --kill-after "$SER_GATE_BODY_KILL_AFTER" \
      --status-file "$SER_GATE_BODY_SUPERVISOR_STATUS" \
      --pid-file "$SER_GATE_BODY_SUPERVISOR_PID" \
      --child-pgid-file "$SER_GATE_BODY_CHILD_PGID" \
      --cancel-file "$SER_GATE_BODY_CANCEL_FILE" \
      -- "${gate_cmd[@]}"
  ) > "$SER_GATE_BODY_EVIDENCE_DIR/release-gate.log" 2>&1 || gate_rc=$?

  # If the supervisor itself was killed (e.g. SIGKILL -> 137) or any member of the gate
  # process group survived, drain the group BEFORE releasing the lock.
  if [[ -n "${SER_GATE_BODY_CHILD_PGID:-}" && -s "$SER_GATE_BODY_CHILD_PGID" ]]; then
    cpgid="$(tr -d '[:space:]' < "$SER_GATE_BODY_CHILD_PGID" 2>/dev/null || true)"
    if [[ -n "$cpgid" ]]; then
      drain_pgid "$cpgid" "${SER_GATE_BODY_KILL_AFTER:-15}"
    fi
  fi

  # If cancelled by signal, emit FAILED interrupted BEFORE releasing the lock.
  body_check_cancel

  # Skip post-check if interrupted by a signal so the lock is released immediately.
  if [[ -n "${SER_GATE_BODY_POST_CHECK:-}" && "$gate_rc" -lt 128 ]]; then
    post_rc=0
    bash -c "$SER_GATE_BODY_POST_CHECK" > "$SER_GATE_BODY_EVIDENCE_DIR/post-check.log" 2>&1 || post_rc=$?
    printf '%d\n' "$post_rc" >> "$SER_GATE_BODY_POST_STATUS"
  fi

  date -u +%FT%TZ > "$SER_GATE_BODY_EVIDENCE_DIR/gate-finished.txt"
  exit "$gate_rc"
fi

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
  --evidence-dir DIR               Evidence output directory; must be absent or empty and outside protected roots (SER_RELEASE_EVIDENCE_DIR, required)
  --window-end UTC_ISO             UTC window end, e.g. 2026-12-31T05:57:00Z (SER_RELEASE_WINDOW_END, required)
  --window-start UTC_ISO           Optional UTC window start (SER_RELEASE_WINDOW_START)
  --max-duration-minutes MIN       Hard time cap in minutes (SER_RELEASE_MAX_DURATION_MINUTES, required)
  --kill-after-seconds SEC         Grace period between SIGTERM and SIGKILL on cap/signal (SER_RELEASE_KILL_AFTER_SECONDS, default: 15)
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

Supervision limit:
  Process supervision tracks the gate's process group via scripts/release/supervise.py.
  Wrappers and gated commands must remain in the supervised process group; any descendant
  that calls setsid() leaves the group and cannot be signalled or waited on.
EOF
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
self_script="${script_dir}/$(basename "${BASH_SOURCE[0]}")"
supervise_script="${script_dir}/supervise.py"

ref="${SER_RELEASE_REF:-}"
repo_dir="${SER_RELEASE_REPO_DIR:-.}"
model_dir="${SER_RELEASE_MODEL_DIR:-}"
release_record="${SER_RELEASE_RECORD:-}"
evidence_dir="${SER_RELEASE_EVIDENCE_DIR:-}"
window_end="${SER_RELEASE_WINDOW_END:-}"
window_start="${SER_RELEASE_WINDOW_START:-}"
max_duration_minutes="${SER_RELEASE_MAX_DURATION_MINUTES:-}"
kill_after_seconds="${SER_RELEASE_KILL_AFTER_SECONDS:-15}"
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
supervisor_status_file=""
make_status_file=""
post_status_file=""
supervisor_pid_file=""
child_pgid_file=""
cancel_flag_file=""
body_started_file=""
failed_logged_file=""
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
  local f
  for f in \
    "$supervisor_status_file" "$make_status_file" "$post_status_file" \
    "$supervisor_pid_file" "$child_pgid_file" "$cancel_flag_file" \
    "$body_started_file" "$failed_logged_file" "$gate_marker_file"; do
    if [[ -n "$f" && -e "$f" ]]; then
      rm -f "$f" || true
    fi
  done
}

write_cancel_flag() {
  local sig_name="$1"
  local exit_code="$2"
  if [[ -n "${cancel_flag_file:-}" ]]; then
    local tmp_cancel="${cancel_flag_file}.tmp.$$"
    printf '%s %d\n' "$sig_name" "$exit_code" > "$tmp_cancel" 2>/dev/null || true
    mv -f "$tmp_cancel" "$cancel_flag_file" 2>/dev/null || true
  fi
}

drain_recorded_child_pgid() {
  if [[ -n "${child_pgid_file:-}" && -s "$child_pgid_file" ]]; then
    local cpgid
    cpgid="$(tr -d '[:space:]' < "$child_pgid_file" 2>/dev/null || true)"
    if [[ -n "$cpgid" ]]; then
      drain_pgid "$cpgid" "$kill_after_seconds"
    fi
  fi
}

stop_active_child_for_signal() {
  if [[ -z "${active_child_pid:-}" ]]; then
    drain_recorded_child_pgid
    return 0
  fi

  # If the gate body has not started yet (e.g. lock_cmd is blocked waiting for flock,
  # or we are in sleep during wait_window_start/clean_host_check), signal the child directly.
  if [[ -z "${body_started_file:-}" || ! -e "$body_started_file" ]]; then
    kill -TERM -- "-${active_child_pid}" 2>/dev/null || kill -TERM "$active_child_pid" 2>/dev/null || true
  elif [[ -n "${supervisor_pid_file:-}" && -s "$supervisor_pid_file" ]]; then
    local spid
    spid="$(tr -d '[:space:]' < "$supervisor_pid_file" 2>/dev/null || true)"
    if [[ "$spid" =~ ^[0-9]+$ ]] && kill -0 "$spid" 2>/dev/null; then
      kill -TERM "$spid" 2>/dev/null || true
    fi
  fi

  # Wait up to kill_after + 6s for the gate body (which observes cancel_flag_file) to drain
  # the gate group, log FAILED interrupted, and release the lock cleanly.
  local max_steps
  max_steps="$(awk -v s="$kill_after_seconds" 'BEGIN { print int((s + 6) * 20) }')"
  local waited=0
  while kill -0 "$active_child_pid" 2>/dev/null && [[ "$waited" -lt "$max_steps" ]]; do
    # Re-check supervisor_pid_file in case supervise.py started right as signal arrived.
    if [[ -n "${supervisor_pid_file:-}" && -s "$supervisor_pid_file" ]]; then
      local spid2
      spid2="$(tr -d '[:space:]' < "$supervisor_pid_file" 2>/dev/null || true)"
      if [[ "$spid2" =~ ^[0-9]+$ ]] && kill -0 "$spid2" 2>/dev/null; then
        kill -TERM "$spid2" 2>/dev/null || true
      fi
    fi
    sleep 0.05
    waited=$((waited + 1))
  done

  if kill -0 -- "-${active_child_pid}" 2>/dev/null || kill -0 "$active_child_pid" 2>/dev/null; then
    kill -TERM -- "-${active_child_pid}" 2>/dev/null || kill -TERM "$active_child_pid" 2>/dev/null || true
    local w2=0
    while (kill -0 -- "-${active_child_pid}" 2>/dev/null || kill -0 "$active_child_pid" 2>/dev/null) && [[ "$w2" -lt 40 ]]; do
      sleep 0.05
      w2=$((w2 + 1))
    done
    if kill -0 -- "-${active_child_pid}" 2>/dev/null || kill -0 "$active_child_pid" 2>/dev/null; then
      kill -KILL -- "-${active_child_pid}" 2>/dev/null || kill -KILL "$active_child_pid" 2>/dev/null || true
    fi
  fi
  wait "$active_child_pid" 2>/dev/null || true
  active_child_pid=""
  drain_recorded_child_pgid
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

# Order on every signal path:
#   1. cancel_flag_file written atomically
#   2. gate process group drained (supervise.py + body)
#   3. FAILED interrupted printed BEFORE lock release (inside --internal-gate-body when active)
#   4. lock released (active_child_pid exits)
#   5. quiet marker cleared
on_signal() {
  local sig_name="$1"
  local exit_code="$2"
  trap '' INT TERM HUP
  write_cancel_flag "$sig_name" "$exit_code"
  stop_active_child_for_signal
  failed_reported="true"
  if [[ -z "${failed_logged_file:-}" || ! -e "$failed_logged_file" ]]; then
    printf 'FAILED interrupted (step=%s signal=%s rc=%d)\n' "$current_step" "$sig_name" "$exit_code" >&2
  fi
  cleanup_temp_files
  clear_quiet_marker || true
  exit "$exit_code"
}

on_exit() {
  local rc=$?
  stop_active_child_for_signal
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

resolve_real_path() {
  python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1" || return $?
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
    --kill-after-seconds)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--kill-after-seconds requires a value"
      kill_after_seconds="$2"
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
[[ "$kill_after_seconds" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail_step "argument_validation" 2 "--kill-after-seconds must be a non-negative number, got: $kill_after_seconds"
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
kill_after_seconds: ${kill_after_seconds}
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
[[ -f "$supervise_script" ]] || fail_step "argument_validation" 2 "missing supervisor script: $supervise_script"
repo_dir="$(resolve_real_path "$repo_dir")" || fail_step "argument_validation" "$?" "cannot resolve --repo-dir"
model_dir="$(resolve_real_path "$model_dir")" || fail_step "argument_validation" "$?" "cannot resolve --model-dir"
release_record="$(resolve_real_path "$release_record")" || fail_step "argument_validation" "$?" "cannot resolve --release-record"
evidence_dir_raw="$evidence_dir"
evidence_dir="$(resolve_real_path "$evidence_dir_raw")" || fail_step "argument_validation" "$?" "cannot resolve --evidence-dir"
if [[ -n "$quiet_marker" ]]; then
  quiet_marker="$(resolve_real_path "$quiet_marker")" || fail_step "argument_validation" "$?" "cannot resolve --quiet-marker"
fi

[[ -d "$repo_dir" ]] || fail_step "argument_validation" 2 "repo directory does not exist: $repo_dir"
[[ -d "$model_dir" ]] || fail_step "argument_validation" 2 "model directory does not exist: $model_dir"
[[ -f "$release_record" ]] || fail_step "argument_validation" 2 "release record does not exist: $release_record"

# Reject --evidence-dir equal to or beneath any protected root (model dir, release record dir,
# repository checkout, or reports/release-gate) before creating or modifying anything.
record_parent="$(dirname "$release_record")"
overlap_msg="$(
  python3 - "$evidence_dir" "$model_dir" "$record_parent" "$repo_dir" "$repo_dir/reports/release-gate" <<'PY'
import pathlib
import sys

ev = pathlib.Path(sys.argv[1])
roots = [
    ("model directory", pathlib.Path(sys.argv[2])),
    ("release record directory", pathlib.Path(sys.argv[3])),
    ("repository checkout", pathlib.Path(sys.argv[4])),
    ("reports/release-gate", pathlib.Path(sys.argv[5])),
]
for label, root in roots:
    if ev == root or ev.is_relative_to(root):
        print(f"--evidence-dir ({ev}) overlaps or lies inside {label} ({root})")
        sys.exit(2)
PY
)" || fail_step "argument_validation" 2 "$overlap_msg"

# Require --evidence-dir to be absent or empty; never delete pre-existing files.
if [[ -e "$evidence_dir_raw" || -L "$evidence_dir_raw" ]]; then
  if [[ ! -d "$evidence_dir" ]]; then
    fail_step "argument_validation" 2 "--evidence-dir exists and is not a directory: $evidence_dir_raw"
  fi
  if [[ -n "$(ls -A "$evidence_dir")" ]]; then
    fail_step "argument_validation" 2 "--evidence-dir must be absent or empty: $evidence_dir_raw"
  fi
else
  mkdir -p "$evidence_dir" || fail_step "argument_validation" "$?" "cannot create evidence directory"
fi

if [[ -n "$lock_cmd" ]]; then
  command -v "$lock_cmd" >/dev/null 2>&1 || [[ -x "$lock_cmd" ]] || fail_step "argument_validation" 2 "--lock-cmd is not an executable: $lock_cmd"
fi
if [[ -n "$wrapper_cmd" ]]; then
  command -v "$wrapper_cmd" >/dev/null 2>&1 || [[ -x "$wrapper_cmd" ]] || fail_step "argument_validation" 2 "--wrapper is not an executable: $wrapper_cmd"
fi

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

# Prepare per-run coordination files inside evidence_dir without deleting anything in
# reports/release-gate (stale files there are rejected by the gate_marker_file mtime check).
current_step="prepare_gate"
supervisor_status_file="$(mktemp "$evidence_dir/.sup-status.XXXXXX")" || fail_step "prepare_gate" "$?"
make_status_file="$(mktemp "$evidence_dir/.make-status.XXXXXX")" || fail_step "prepare_gate" "$?"
post_status_file="$(mktemp "$evidence_dir/.post-status.XXXXXX")" || fail_step "prepare_gate" "$?"
supervisor_pid_file="$(mktemp "$evidence_dir/.sup-pid.XXXXXX")" || fail_step "prepare_gate" "$?"
child_pgid_file="$(mktemp "$evidence_dir/.child-pgid.XXXXXX")" || fail_step "prepare_gate" "$?"
gate_marker_file="$(mktemp "$evidence_dir/.gate-marker.XXXXXX")" || fail_step "prepare_gate" "$?"
cancel_flag_file="${evidence_dir}/.gate-cancel.$$"
body_started_file="${evidence_dir}/.body-started.$$"
failed_logged_file="${evidence_dir}/.failed-logged.$$"
rm -f "$cancel_flag_file" "$body_started_file" "$failed_logged_file" || fail_step "prepare_gate" "$?"

current_step="release_gate"
export SER_GATE_BODY_EVIDENCE_DIR="$evidence_dir"
export SER_GATE_BODY_REPO_DIR="$repo_dir"
export SER_GATE_BODY_RELEASE_RECORD="$release_record"
export SER_GATE_BODY_WRAPPER="$wrapper_cmd"
export SER_GATE_BODY_WINDOW_END_TS="$window_end_ts"
export SER_GATE_BODY_MAX_DUR_MIN="$max_duration_minutes"
export SER_GATE_BODY_MARGIN_S="$release_margin_seconds"
export SER_GATE_BODY_KILL_AFTER="$kill_after_seconds"
export SER_GATE_BODY_ACQUIRE_DEADLINE_TS="$acquire_deadline_ts"
export SER_GATE_BODY_ACQUIRE_DEADLINE_RAW="$lock_acquire_deadline"
export SER_GATE_BODY_SUPERVISE="$supervise_script"
export SER_GATE_BODY_SUPERVISOR_STATUS="$supervisor_status_file"
export SER_GATE_BODY_MAKE_STATUS="$make_status_file"
export SER_GATE_BODY_SUPERVISOR_PID="$supervisor_pid_file"
export SER_GATE_BODY_CHILD_PGID="$child_pgid_file"
export SER_GATE_BODY_CANCEL_FILE="$cancel_flag_file"
export SER_GATE_BODY_STARTED_FILE="$body_started_file"
export SER_GATE_BODY_FAILED_LOGGED="$failed_logged_file"
export SER_GATE_BODY_POST_STATUS="$post_status_file"
export SER_GATE_BODY_POST_CHECK="$post_check_cmd"

wrapper_rc=0
if [[ -n "$lock_cmd" ]]; then
  date -u +%FT%TZ > "$evidence_dir/requested-lock.txt" || fail_step "release_gate" "$?"
  python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
    "$lock_cmd" bash "$self_script" --internal-gate-body &
  active_child_pid=$!
  wait "$active_child_pid" || wrapper_rc=$?
  active_child_pid=""
else
  python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
    bash "$self_script" --internal-gate-body &
  active_child_pid=$!
  wait "$active_child_pid" || wrapper_rc=$?
  active_child_pid=""
fi

drain_recorded_child_pgid

read_single_rc() {
  local path="$1"
  python3 - "$path" <<'PY' || return $?
import pathlib
import sys

p = pathlib.Path(sys.argv[1])
if not p.is_file():
    print("missing")
    sys.exit(0)
lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
if len(lines) == 0:
    print("missing")
elif len(lines) > 1:
    print(f"multiple:{','.join(lines)}")
else:
    print(lines[0])
PY
}

sup_rc="$(read_single_rc "$supervisor_status_file")" || fail_step "release_gate" "$?"
make_rc="$(read_single_rc "$make_status_file")" || fail_step "release_gate" "$?"
rm -f "$supervisor_status_file" "$make_status_file" "$supervisor_pid_file" \
  "$child_pgid_file" "$cancel_flag_file" "$body_started_file" "$failed_logged_file"
supervisor_status_file=""
make_status_file=""
supervisor_pid_file=""
child_pgid_file=""
cancel_flag_file=""
body_started_file=""
failed_logged_file=""

if [[ "$sup_rc" =~ ^[0-9]+$ ]]; then
  printf '%s\n' "$sup_rc" > "$evidence_dir/gate.rc" || fail_step "release_gate" "$?"
elif [[ "$make_rc" =~ ^[0-9]+$ ]]; then
  printf '%s\n' "$make_rc" > "$evidence_dir/gate.rc" || fail_step "release_gate" "$?"
fi

collect_best_effort_on_failure() {
  local reports_dir="$repo_dir/reports/release-gate"
  if [[ -d "$reports_dir" && -n "${gate_marker_file:-}" && -e "$gate_marker_file" ]]; then
    python3 - "$reports_dir" "$gate_marker_file" "$evidence_dir" <<'PY' 2>/dev/null || true
import pathlib
import shutil
import sys

reports_dir = pathlib.Path(sys.argv[1])
marker_mtime_ns = pathlib.Path(sys.argv[2]).stat().st_mtime_ns
evidence_dir = pathlib.Path(sys.argv[3])
for entry in sorted(reports_dir.iterdir()):
    if entry.is_file() and entry.stat().st_mtime_ns >= marker_mtime_ns:
        shutil.copy2(entry, evidence_dir / entry.name)
PY
  fi
  cp -p "$release_record" "$evidence_dir/record.json" 2>/dev/null || true
}

if [[ "$wrapper_rc" -ne 0 || "$sup_rc" != "0" || "$make_rc" != "0" || ! -s "$evidence_dir/gate-finished.txt" ]]; then
  collect_best_effort_on_failure
  final_gate_rc="$wrapper_rc"
  if [[ "$sup_rc" =~ ^[0-9]+$ && "$sup_rc" -ne 0 ]]; then
    final_gate_rc="$sup_rc"
  elif [[ "$make_rc" =~ ^[0-9]+$ && "$make_rc" -ne 0 ]]; then
    final_gate_rc="$make_rc"
  elif [[ "$final_gate_rc" -eq 0 ]]; then
    final_gate_rc=1
  fi
  fail_step "release_gate" "$final_gate_rc" \
    "gate did not succeed (wrapper_rc=${wrapper_rc}, supervisor_rc=${sup_rc}, make_rc=${make_rc}; see $evidence_dir/release-gate.log)"
fi

if [[ -n "$post_check_cmd" ]]; then
  current_step="post_check"
  recorded_post_rc="$(read_single_rc "$post_status_file")" || fail_step "post_check" "$?"
  rm -f "$post_status_file"
  post_status_file=""
  if [[ "$recorded_post_rc" != "0" ]]; then
    collect_best_effort_on_failure
    if [[ "$recorded_post_rc" =~ ^[0-9]+$ && "$recorded_post_rc" -ne 0 ]]; then
      fail_step "post_check" "$recorded_post_rc" "see $evidence_dir/post-check.log"
    fi
    fail_step "post_check" 1 "post-check did not succeed (rc=${recorded_post_rc}; see $evidence_dir/post-check.log)"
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
  local tmp_manifest="$evidence_dir/.SHA256SUMS.tmp"
  rm -f "$tmp_manifest" || return $?
  python3 - "$evidence_dir" "$tmp_manifest" <<'PY' || return $?
import hashlib
import pathlib
import sys

evidence_dir = pathlib.Path(sys.argv[1]).resolve()
tmp_manifest = pathlib.Path(sys.argv[2])
entries = []
for path in sorted(evidence_dir.iterdir()):
    if not path.is_file() or path.name == "SHA256SUMS" or path.name.startswith("."):
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    entries.append(f"{digest}  {path.name}")
if not entries:
    raise SystemExit("no evidence files found to hash")
tmp_manifest.write_text("\n".join(entries) + "\n", encoding="utf-8")
PY
  local verify_rc=0
  (
    cd "$evidence_dir" || exit 1
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum -c .SHA256SUMS.tmp >/dev/null || exit $?
    else
      shasum -a 256 -c .SHA256SUMS.tmp >/dev/null || exit $?
    fi
  ) || verify_rc=$?
  if [[ "$verify_rc" -ne 0 ]]; then
    rm -f "$tmp_manifest" || true
    return "$verify_rc"
  fi
  [[ -s "$tmp_manifest" ]] || { rm -f "$tmp_manifest" || true; return 1; }
  mv -f "$tmp_manifest" "$evidence_dir/SHA256SUMS" || return $?
  return 0
}
run_step "write_manifest" write_manifest_fn

printf 'RELEASE_GATE_OK ref=%s record=%s evidence=%s manifest=%s/SHA256SUMS\n' \
  "$head_sha" "$release_record" "$evidence_dir" "$evidence_dir"
