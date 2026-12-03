#!/usr/bin/env bash
# Install the built wheel with only the medium-onnx extra, resolved from the
# package index rather than uv.lock, and check that ONNX Runtime is usable
# without PyTorch or Transformers (ADR 0009).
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
uv venv --no-config --python "$python" --no-python-downloads "$work_dir/venv"
venv_python="$work_dir/venv/bin/python"
uv pip install --no-config --python "$venv_python" "ser[medium-onnx] @ ${wheels[0]}"

export HOME="$work_dir/home"
export SER_DATA_DIR="$work_dir/data"
export SER_CACHE_DIR="$work_dir/cache"
export DATASET_FOLDER="$work_dir/dataset"
mkdir -p "$HOME"

cat > "$work_dir/probe.py" <<'PY'
import importlib.metadata as md
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

for name in ("ser", "onnxruntime", "numpy"):
    print(f"{name} {md.version(name)}")

for name in ("torch", "transformers"):
    assert importlib.util.find_spec(name) is None, f"{name} is installed by ser[medium-onnx]"

import ser.api

assert Path(ser.api.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), ser.api.__file__
assert "onnxruntime" not in sys.modules, "import ser.api imported onnxruntime"
print("import ser.api: onnxruntime not imported")

import onnxruntime

providers = onnxruntime.get_available_providers()
assert "CPUExecutionProvider" in providers, providers
print(f"onnxruntime providers: {', '.join(providers)}")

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
print(f"ser doctor --json: {onnx_status} {torch_status}")
PY

"$venv_python" -I probe.py
echo "medium-onnx install check passed."
