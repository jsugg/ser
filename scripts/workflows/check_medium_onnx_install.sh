#!/usr/bin/env bash
# Install the built wheel with only the medium-onnx extra, resolved from the
# package index rather than uv.lock, and check that ONNX Runtime is usable
# without PyTorch or Transformers (ADR 0009), and that analysis stays local.
set -euo pipefail

python_request="${1:-3.12}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

if ! python="$(uv python find --system --no-python-downloads "$python_request")"; then
  printf 'Python %s is not installed; this check does not download interpreters.\n' "$python_request" >&2
  exit 1
fi
echo "build interpreter: $python ($("$python" -I -c 'import platform; print(platform.python_version())'))"
uv build --wheel --python "$python" --no-python-downloads --out-dir "$work_dir/dist" "$repo_root"
shopt -s nullglob
wheels=("$work_dir"/dist/*.whl)
shopt -u nullglob
if [[ ${#wheels[@]} -ne 1 ]]; then
  printf 'Expected one wheel, found %s\n' "${#wheels[@]}" >&2
  exit 1
fi

cd "$work_dir"

onnx_requirement="$("$python" -I -c '
import sys, tomllib
extras = tomllib.load(open(sys.argv[1], "rb"))["project"]["optional-dependencies"]
(requirement,) = [item for item in extras["medium"] if item.startswith("onnx>=")]
print(requirement)
' "$repo_root/pyproject.toml")"
uv venv --no-config --python "$python" --no-python-downloads "$work_dir/fixture-venv"
fixture_python="$work_dir/fixture-venv/bin/python"
uv pip install --no-config --python "$fixture_python" "${wheels[0]}" "$onnx_requirement" 'pytest>=9.1.1,<10'
"$fixture_python" -I -B - "$repo_root" "$work_dir/fixture" <<'PY'
import sys
from pathlib import Path

sys.path.append(sys.argv[1])
from tests.suites.contract.conftest import generated_medium

directory = Path(sys.argv[2])
directory.mkdir()


class FixturePaths:
    def mktemp(self, name):
        return directory


generated_medium.__wrapped__(FixturePaths())
PY

uv venv --no-config --python "$python" --no-python-downloads "$work_dir/venv"
venv_python="$work_dir/venv/bin/python"
uv pip install --no-config --python "$venv_python" "ser[medium-onnx] @ ${wheels[0]}"

export HOME="$work_dir/home"
export SER_DATA_DIR="$work_dir/data"
export SER_CACHE_DIR="$work_dir/cache"
export DATASET_FOLDER="$work_dir/dataset"
export SER_MEDIUM_ONNX_PATH="$work_dir/fixture/encoder.onnx"
export XDG_CACHE_HOME="$work_dir/xdg/cache"
export XDG_DATA_HOME="$work_dir/xdg/data"
export XDG_STATE_HOME="$work_dir/xdg/state"
export XDG_CONFIG_HOME="$work_dir/xdg/config"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$XDG_CONFIG_HOME"
unset ORT_DISABLE_TELEMETRY

cat > "$work_dir/probe.py" <<'PY'
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    for name in ("ser", "onnxruntime", "numpy"):
        print(f"{name} {md.version(name)}", flush=True)

    for name in ("torch", "transformers", "onnx"):
        assert importlib.util.find_spec(name) is None, f"{name} is installed by ser[medium-onnx]"

    import ser.api

    assert Path(ser.api.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), ser.api.__file__
    assert "onnxruntime" not in sys.modules, "import ser.api imported onnxruntime"
    print("import ser.api: onnxruntime not imported", flush=True)

    doctor = subprocess.run(
        [str(Path(sys.executable).with_name("ser")), "doctor", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert doctor.returncode in (0, 2), (doctor.returncode, doctor.stdout, doctor.stderr)
    assert "Traceback" not in doctor.stderr, doctor.stderr
    findings = {item["code"]: item["message"] for item in json.loads(doctor.stdout)["findings"]}
    onnx_status = findings["optional_profile_runtime_medium_onnx"]
    torch_status = findings["optional_profile_runtime_medium"]
    assert onnx_status == "medium-onnx runtime dependencies: available.", onnx_status
    assert "missing" in torch_status and "torch" in torch_status, torch_status
    print(f"ser doctor --json: {onnx_status} {torch_status}", flush=True)

    import numpy as np
    import soundfile as sf

    rate = 16_000
    t = np.arange(3 * rate, dtype=np.float64) / rate
    wav = Path("tone.wav")
    sf.write(wav, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate)
    head = Path("fixture/head.ser")
    head_sha256 = hashlib.sha256(head.read_bytes()).hexdigest()
    # Start the worker before the inline import so the worker must set its own default.
    for isolation in ("worker", "inline"):
        assert "ORT_DISABLE_TELEMETRY" not in os.environ
        config = ser.api.AnalysisConfig(
            isolation=isolation, timeout_floor_s=120, worker_start_timeout_s=120
        )
        with ser.api.UtteranceAnalyzer.load(
            profile="medium", model_path=head, expected_sha256=head_sha256, config=config
        ) as analyzer:
            record = analyzer.analyze(wav)
            assert record["status"] == "ok" and record["top_label"] == "calm", record
            # Telemetry can attempt its first connection several seconds after import.
            time.sleep(15)
        print(f"medium {isolation} analysis: ok", flush=True)

    providers = sys.modules["onnxruntime"].get_available_providers()
    assert "CPUExecutionProvider" in providers, providers
    print(f"onnxruntime providers: {', '.join(providers)}", flush=True)


if __name__ == "__main__":
    main()
PY

probe_prefix=()
if command -v unshare >/dev/null && unshare -rn true 2>/dev/null; then
  probe_prefix=(unshare -rn)
fi
calls=connect,sendto,sendmsg,sendmmsg
trace_options=(-f -qq -s 0 -e "trace=$calls" -e "inject=$calls:error=ENETUNREACH")
trace_log="$work_dir/network.log"
if command -v strace >/dev/null &&
  "${probe_prefix[@]}" strace "${trace_options[@]}" -o /dev/null true 2>/dev/null; then
  probe_prefix+=(strace "${trace_options[@]}" -o "$trace_log")
else
  echo "Post-install connection tracing not enforced on this platform (strace unavailable)."
fi

probe_status=0
"${probe_prefix[@]}" "$venv_python" -I probe.py || probe_status=$?
if [[ -f "$trace_log" ]] && grep -Eq '(connect|sendto|sendmsg|sendmmsg)\(' "$trace_log"; then
  echo "Post-install connection attempt during medium-onnx probe." >&2
  exit 1
fi
if [[ -n "$(find "$HOME" "$work_dir/xdg" -type d -name .onnxruntime -print -quit)" ]]; then
  echo "ONNX Runtime created a telemetry directory during the install probe." >&2
  exit 1
fi
if [[ "$probe_status" -ne 0 ]]; then
  exit "$probe_status"
fi
if [[ -f "$trace_log" ]]; then
  echo "No post-install connection attempts traced."
fi
echo "medium-onnx install check passed."
