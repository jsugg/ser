#!/usr/bin/env bash
# Prepare a reference host checkout and release model bundle for the SER release gate.
# Every input is supplied via CLI flags or SER_RELEASE_* environment variables.
# Any failing step exits non-zero, prints "FAILED <step>", and never prints SETUP_OK.
#
# Error-handling convention:
# Bash disables `set -e` inside any function invoked on the left of `||`, `&&`, or `if`.
# Never rely on `set -e` inside helper functions; every command whose failure matters checks
# its own exit status explicitly with `|| return $?` or `|| fail_step`.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: setup_reference_host.sh [OPTIONS]

Prepare a reference host checkout and verify a release model bundle before running
the release gate.

Options (or corresponding environment variables):
  --ref REF                        Git commit SHA or tag to check out (SER_RELEASE_REF, required)
  --repo-dir DIR                   Repository checkout directory (SER_RELEASE_REPO_DIR, default: .)
  --model-dir DIR                  Model bundle directory (SER_RELEASE_MODEL_DIR, required)
  --release-record PATH            Release record JSON path (SER_RELEASE_RECORD, default: <model-dir>/record.json)
  --python-version VER             Python version for check_core_install.sh (SER_RELEASE_PYTHON_VERSION, default: 3.12)
  --nice N                         Nice increment for heavy steps, 0 to disable (SER_RELEASE_NICE, default: 10)
  --wrapper CMD                    Optional single-executable resource-cap wrapper prefix (SER_RELEASE_WRAPPER)
  --log-file PATH                  Optional log file path to capture stdout/stderr (SER_RELEASE_LOG_FILE)
  --wait-for-bundle-seconds N      Wait up to N seconds for bundle files (SER_RELEASE_WAIT_BUNDLE_SECONDS, default: 0)
  --rewrite-record                 Rewrite model_path (and onnx_graph.path) in release record to --model-dir
  --skip-fetch                     Skip git fetch origin (SER_RELEASE_SKIP_FETCH=true)
  --dry-run                        Validate arguments, print the resolved plan, and run nothing
  -h, --help                       Show this help message and exit
EOF
}

ref="${SER_RELEASE_REF:-}"
repo_dir="${SER_RELEASE_REPO_DIR:-.}"
model_dir="${SER_RELEASE_MODEL_DIR:-}"
release_record="${SER_RELEASE_RECORD:-}"
python_version="${SER_RELEASE_PYTHON_VERSION:-3.12}"
nice_level="${SER_RELEASE_NICE:-10}"
wrapper_cmd="${SER_RELEASE_WRAPPER:-}"
log_file="${SER_RELEASE_LOG_FILE:-}"
wait_bundle_seconds="${SER_RELEASE_WAIT_BUNDLE_SECONDS:-0}"
rewrite_record="${SER_RELEASE_REWRITE_RECORD:-false}"
skip_fetch="${SER_RELEASE_SKIP_FETCH:-false}"
dry_run="false"

current_step="argument_validation"
failed_reported="false"
active_child_pid=""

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

terminate_active_child() {
  if [[ -n "${active_child_pid:-}" ]]; then
    kill -TERM -- "-${active_child_pid}" 2>/dev/null || kill -TERM "$active_child_pid" 2>/dev/null || true
    local waited=0
    while (kill -0 -- "-${active_child_pid}" 2>/dev/null || kill -0 "$active_child_pid" 2>/dev/null) && [[ "$waited" -lt 50 ]]; do
      sleep 0.1
      waited=$((waited + 1))
    done
    if kill -0 -- "-${active_child_pid}" 2>/dev/null || kill -0 "$active_child_pid" 2>/dev/null; then
      kill -KILL -- "-${active_child_pid}" 2>/dev/null || kill -KILL "$active_child_pid" 2>/dev/null || true
    fi
    wait "$active_child_pid" 2>/dev/null || true
    active_child_pid=""
  fi
}

on_signal() {
  local sig_name="$1"
  local exit_code="$2"
  trap '' INT TERM HUP
  terminate_active_child
  failed_reported="true"
  printf 'FAILED interrupted (step=%s signal=%s rc=%d)\n' "$current_step" "$sig_name" "$exit_code" >&2
  exit "$exit_code"
}

on_exit() {
  local rc=$?
  terminate_active_child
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
    --python-version)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--python-version requires a value"
      python_version="$2"
      shift 2
      ;;
    --nice)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--nice requires a value"
      nice_level="$2"
      shift 2
      ;;
    --wrapper)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--wrapper requires a value"
      wrapper_cmd="$2"
      shift 2
      ;;
    --log-file)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--log-file requires a value"
      log_file="$2"
      shift 2
      ;;
    --wait-for-bundle-seconds)
      [[ $# -ge 2 ]] || fail_step "argument_validation" 2 "--wait-for-bundle-seconds requires a value"
      wait_bundle_seconds="$2"
      shift 2
      ;;
    --rewrite-record)
      rewrite_record="true"
      shift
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
[[ "$nice_level" =~ ^[0-9]+$ ]] || fail_step "argument_validation" 2 "--nice must be a non-negative integer, got: $nice_level"
[[ "$wait_bundle_seconds" =~ ^[0-9]+$ ]] || fail_step "argument_validation" 2 "--wait-for-bundle-seconds must be a non-negative integer, got: $wait_bundle_seconds"
[[ "$rewrite_record" == "true" || "$rewrite_record" == "false" ]] || fail_step "argument_validation" 2 "SER_RELEASE_REWRITE_RECORD must be true or false"
[[ "$skip_fetch" == "true" || "$skip_fetch" == "false" ]] || fail_step "argument_validation" 2 "SER_RELEASE_SKIP_FETCH must be true or false"
[[ "$python_version" =~ ^[0-9]+\.[0-9]+$ ]] || fail_step "argument_validation" 2 "--python-version must look like X.Y, got: $python_version"

if [[ -z "$release_record" ]]; then
  release_record="${model_dir}/record.json"
fi

if [[ "$dry_run" == "true" ]]; then
  cat <<EOF
=== setup_reference_host.sh dry-run plan ===
ref: ${ref}
repo_dir: ${repo_dir}
model_dir: ${model_dir}
release_record: ${release_record}
python_version: ${python_version}
nice_level: ${nice_level}
wrapper_cmd: ${wrapper_cmd:-<none>}
log_file: ${log_file:-<stdout>}
wait_for_bundle_seconds: ${wait_bundle_seconds}
rewrite_record: ${rewrite_record}
skip_fetch: ${skip_fetch}
steps:
  1. verify_record (check model and optional onnx_graph digests; write SHA256SUMS)
  2. verify_checksums (sha256sum -c SHA256SUMS)
  3. git_fetch (unless --skip-fetch)
  4. git_checkout (detach at ${ref}, verify clean working tree)
  5. uv_sync_online (uv sync --locked --extra dev --compile-bytecode)
  6. core_install_online (scripts/workflows/check_core_install.sh ${python_version})
  7. core_install_reference_online (scripts/workflows/check_core_install.sh --reference ${python_version})
  8. uv_sync_offline (UV_OFFLINE=1 uv sync --locked --extra dev --compile-bytecode)
  9. core_install_offline (UV_OFFLINE=1 scripts/workflows/check_core_install.sh ${python_version})
  10. core_install_reference_offline (UV_OFFLINE=1 scripts/workflows/check_core_install.sh --reference ${python_version})
  11. check_release_record (UV_OFFLINE=1 SER_RELEASE_RECORD=${release_record}, wrapped/niced)
  12. show_model (UV_OFFLINE=1 ser models show <model_path>)
  13. check_version (UV_OFFLINE=1 import ser)
  14. verify_clean_after (git status --porcelain empty)
DRY_RUN_OK
EOF
  exit 0
fi

repo_dir="$(resolve_abs_path "$repo_dir")" || fail_step "argument_validation" "$?" "cannot resolve --repo-dir"
model_dir="$(resolve_abs_path "$model_dir")" || fail_step "argument_validation" "$?" "cannot resolve --model-dir"
release_record="$(resolve_abs_path "$release_record")" || fail_step "argument_validation" "$?" "cannot resolve --release-record"
if [[ -n "$log_file" ]]; then
  log_file="$(resolve_abs_path "$log_file")" || fail_step "argument_validation" "$?" "cannot resolve --log-file"
  mkdir -p "$(dirname "$log_file")" || fail_step "argument_validation" "$?" "cannot create log directory"
  exec >"$log_file" 2>&1
fi

[[ -d "$repo_dir" ]] || fail_step "argument_validation" 2 "repo directory does not exist: $repo_dir"
[[ -d "$model_dir" ]] || fail_step "argument_validation" 2 "model directory does not exist: $model_dir"

if [[ -n "$wrapper_cmd" ]]; then
  command -v "$wrapper_cmd" >/dev/null 2>&1 || [[ -x "$wrapper_cmd" ]] || fail_step "argument_validation" 2 "wrapper command is not an executable: $wrapper_cmd"
fi

run_external_step() {
  local step="$1"
  shift
  current_step="$step"
  local rc=0
  python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$@" &
  active_child_pid=$!
  wait "$active_child_pid" || rc=$?
  active_child_pid=""
  if [[ "$rc" -ne 0 ]]; then
    fail_step "$step" "$rc"
  fi
}

run_fn_step() {
  local step="$1"
  shift
  current_step="$step"
  local rc=0
  "$@" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    fail_step "$step" "$rc"
  fi
}

run_wrapped_step() {
  local step="$1"
  shift
  local -a cmd=()
  if [[ -n "$wrapper_cmd" ]]; then
    cmd+=("$wrapper_cmd")
  fi
  if [[ "$nice_level" -gt 0 ]]; then
    cmd+=(nice -n "$nice_level")
  fi
  cmd+=("$@")
  run_external_step "$step" "${cmd[@]}"
}

run_offline_wrapped_step() {
  local step="$1"
  shift
  local -a cmd=(env UV_OFFLINE=1)
  if [[ -n "$wrapper_cmd" ]]; then
    cmd+=("$wrapper_cmd")
  fi
  if [[ "$nice_level" -gt 0 ]]; then
    cmd+=(nice -n "$nice_level")
  fi
  cmd+=("$@")
  run_external_step "$step" "${cmd[@]}"
}

printf 'setup start utc=%s\n' "$(date -u +%FT%TZ)"

if [[ "$wait_bundle_seconds" -gt 0 ]]; then
  current_step="wait_for_bundle"
  waited=0
  while [[ ! -s "$release_record" && "$waited" -lt "$wait_bundle_seconds" ]]; do
    sleep 5 &
    active_child_pid=$!
    wait "$active_child_pid"
    active_child_pid=""
    waited=$((waited + 5))
  done
  [[ -s "$release_record" ]] || fail_step "wait_for_bundle" 2 "release record not ready after ${wait_bundle_seconds}s: $release_record"
fi

verify_record_fn() {
  python3 - "$model_dir" "$release_record" "$rewrite_record" <<'PY' || return $?
import hashlib
import json
import pathlib
import sys

model_dir = pathlib.Path(sys.argv[1]).resolve()
record_path = pathlib.Path(sys.argv[2]).resolve()
rewrite = sys.argv[3] == "true"

if not record_path.is_file():
    raise SystemExit(f"release record missing: {record_path}")

record = json.loads(record_path.read_text(encoding="utf-8"))
if "model_path" not in record or "model_sha256" not in record:
    raise SystemExit("release record must contain model_path and model_sha256")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


model_path = pathlib.Path(record["model_path"])
if rewrite:
    candidate = model_dir / model_path.name
    if not candidate.is_file():
        matches = sorted(model_dir.glob("*.ser"))
        if len(matches) != 1:
            raise SystemExit(f"expected one .ser file in {model_dir}, found {len(matches)}")
        candidate = matches[0]
    model_path = candidate.resolve()
    record["model_path"] = str(model_path)

if not model_path.is_file():
    raise SystemExit(f"model file missing: {model_path}")

actual_model_sha = sha256_file(model_path)
if actual_model_sha != record["model_sha256"]:
    raise SystemExit(
        f"model digest mismatch: expected {record['model_sha256']}, got {actual_model_sha}"
    )

checksum_targets = [model_path]
graph_info = record.get("onnx_graph")
if graph_info is not None:
    graph_path = pathlib.Path(graph_info["path"])
    if rewrite:
        candidate = model_dir / "onnx" / graph_path.name
        if not candidate.is_file():
            candidate = model_dir / graph_path.name
        if not candidate.is_file():
            matches = sorted((model_dir / "onnx").glob("*.onnx")) if (model_dir / "onnx").is_dir() else []
            if len(matches) != 1:
                raise SystemExit(f"expected one .onnx file under {model_dir}/onnx, found {len(matches)}")
            candidate = matches[0]
        graph_path = candidate.resolve()
        graph_info["path"] = str(graph_path)
    if not graph_path.is_file():
        raise SystemExit(f"onnx graph missing: {graph_path}")
    actual_graph_sha = sha256_file(graph_path)
    if actual_graph_sha != graph_info["sha256"]:
        raise SystemExit(
            f"onnx graph digest mismatch: expected {graph_info['sha256']}, got {actual_graph_sha}"
        )
    actual_graph_size = graph_path.stat().st_size
    if actual_graph_size != graph_info["size_bytes"]:
        raise SystemExit(
            f"onnx graph size mismatch: expected {graph_info['size_bytes']}, got {actual_graph_size}"
        )
    checksum_targets.append(graph_path)

if rewrite:
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

checksum_targets.append(record_path)
lines = []
for target in checksum_targets:
    resolved = target.resolve()
    try:
        display = str(resolved.relative_to(model_dir))
    except ValueError:
        display = str(resolved)
    lines.append(f"{sha256_file(resolved)}  {display}")

(model_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(str(model_path))
PY
}

current_step="verify_record"
model_path="$(verify_record_fn)" || fail_step "verify_record" "$?"

verify_checksums_fn() {
  (
    cd "$model_dir" || exit 1
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum -c SHA256SUMS || exit $?
    else
      shasum -a 256 -c SHA256SUMS || exit $?
    fi
  ) || return $?
}
run_fn_step "verify_checksums" verify_checksums_fn

if [[ "$skip_fetch" == "false" ]]; then
  run_external_step "git_fetch" git -C "$repo_dir" fetch -q origin
fi

run_external_step "git_checkout" git -C "$repo_dir" checkout -q --detach "$ref"

current_step="verify_clean_tree"
dirty_before="$(git -C "$repo_dir" status --porcelain)" || fail_step "verify_clean_tree" "$?"
if [[ -n "$dirty_before" ]]; then
  fail_step "verify_clean_tree" 2 "checkout is not clean before setup"
fi
head_sha="$(git -C "$repo_dir" rev-parse HEAD)" || fail_step "verify_clean_tree" "$?"
printf 'checkout head=%s\n' "$head_sha"

cd "$repo_dir" || fail_step "git_checkout" "$?" "cannot enter $repo_dir"

run_wrapped_step "uv_sync_online" uv sync --locked --extra dev --compile-bytecode
run_wrapped_step "core_install_online" scripts/workflows/check_core_install.sh "$python_version"
run_wrapped_step "core_install_reference_online" scripts/workflows/check_core_install.sh --reference "$python_version"

run_offline_wrapped_step "uv_sync_offline" uv sync --locked --extra dev --compile-bytecode
run_offline_wrapped_step "core_install_offline" scripts/workflows/check_core_install.sh "$python_version"
run_offline_wrapped_step "core_install_reference_offline" scripts/workflows/check_core_install.sh --reference "$python_version"

SER_RELEASE_RECORD="$release_record" run_offline_wrapped_step "check_release_record" \
  uv run --frozen --extra dev python -c \
  'from tests.suites.contract._release_checks import release_record; print(release_record())'

run_offline_wrapped_step "show_model" uv run --frozen --extra dev ser models show "$model_path"
run_offline_wrapped_step "check_version" uv run --frozen --extra dev python -c \
  'import ser; print("version", ser.__version__)'

current_step="verify_clean_after"
dirty_after="$(git -C "$repo_dir" status --porcelain)" || fail_step "verify_clean_after" "$?"
if [[ -n "$dirty_after" ]]; then
  fail_step "verify_clean_after" 2 "checkout became dirty during setup"
fi

printf 'setup end utc=%s\n' "$(date -u +%FT%TZ)"
printf 'SETUP_OK ref=%s record=%s\n' "$head_sha" "$release_record"
