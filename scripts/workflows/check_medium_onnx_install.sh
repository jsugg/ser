#!/usr/bin/env bash
# Install the built wheel with only the medium-onnx extra, resolved from the
# package index rather than uv.lock, and check that ONNX Runtime is usable
# without PyTorch or Transformers (ADR 0009): a medium ONNX model loads through
# the public API and analyses a WAV inline and in a worker process, and no
# audited process imports a heavy module other than onnxruntime.
#
# With MEDIUM_ONNX_INSTALL_RESULT set, a passing run writes there, last, a completion
# record: MEDIUM_ONNX_INSTALL_NONCE, the inline and worker analysis results and the
# audit summary. The release gate supplies a fresh nonce and validates the record, so
# an exit status alone never passes it.
set -euo pipefail

python_request="${1:-3.12}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

export ORT_DISABLE_TELEMETRY=1
probe_prefix=(env)
if command -v unshare >/dev/null && unshare -rn true 2>/dev/null; then
  probe_prefix=(unshare -rn)
fi
calls=connect,sendto,sendmsg,sendmmsg
trace_options=(-f -qq -s 0 -e "trace=$calls" -e "inject=$calls:error=ENETUNREACH")
trace_log="$work_dir/network.log"
if command -v strace >/dev/null &&
  "${probe_prefix[@]}" strace "${trace_options[@]}" -o /dev/null true 2>/dev/null; then
  probe_prefix+=(strace "${trace_options[@]}" -o "$trace_log")
fi
if [[ ${#probe_prefix[@]} -gt 1 ]]; then
  probe_prefix+=(env -u ORT_DISABLE_TELEMETRY)
elif [[ ${CI:-} == true ]]; then
  echo "No usable network sandbox for the medium-onnx install check. Enable strace or unshare -rn." >&2
  exit 1
else
  echo "NOT ENFORCED: no usable network sandbox. Running analysis with telemetry disabled."
fi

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

# The stand-in model is written in a build venv of its own (the wheel and onnx, as the
# medium extra pins it), so the checked venv never holds onnx or a model writer.
onnx_requirement="$("$python" -I -c '
import sys, tomllib
extras = tomllib.load(open(sys.argv[1], "rb"))["project"]["optional-dependencies"]
(requirement,) = [r for r in extras["medium"] if r.split(">")[0].split("=")[0] == "onnx"]
print(requirement)
' "$repo_root/pyproject.toml")"
uv venv --no-config --python "$python" --no-python-downloads "$work_dir/build-venv"
uv pip install --no-config --python "$work_dir/build-venv/bin/python" "${wheels[0]}" "$onnx_requirement"
"$work_dir/build-venv/bin/python" -I -B "$repo_root/scripts/workflows/write_medium_onnx_stand_in.py" \
  "$repo_root" "$work_dir/stand-in"

uv venv --no-config --python "$python" --no-python-downloads "$work_dir/venv"
venv_python="$work_dir/venv/bin/python"
uv pip install --no-config --python "$venv_python" "ser[medium-onnx] @ ${wheels[0]}"

# The shared import audit registers every interpreter of the venv through a .pth line, whatever
# its environment, and logs to the venv (install_import_audit.py, which names what escapes).
site_packages="$("$venv_python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
cp "$repo_root/scripts/workflows/install_import_audit.py" "$site_packages/_install_import_audit.py"
echo "import _install_import_audit; _install_import_audit.start(allowed=('onnxruntime',))" \
  > "$site_packages/_install_import_audit.pth"
import_log="$work_dir/venv/install-import-audit.log"

# Analysis enforces PINNED_ONNX_GRAPHS; lazily approve the generated stand-in graph in every
# interpreter of this temporary check venv without modifying ser/ or eagerly importing ser.
cp "$work_dir/stand-in/pin.json" "$site_packages/_stand_in_onnx_pin.json"
cat > "$site_packages/_stand_in_onnx_pin.py" <<'PY'
from __future__ import annotations

import dataclasses
import importlib.abc
import importlib.util
import json
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import MappingProxyType, ModuleType

_PIN_MODULE = "ser._internal.repr.onnx_xlsr"
_PIN_FILE = Path(__file__).with_suffix(".json")


class _ApproveStandInGraph(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname != _PIN_MODULE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        execute = loader.exec_module

        def approve(module: ModuleType) -> None:
            execute(module)
            repo, revision, sha256, size = json.loads(_PIN_FILE.read_text(encoding="utf-8"))
            table = vars(module)["PINNED_ONNX_GRAPHS"]
            key = (repo, revision)
            vars(module)["PINNED_ONNX_GRAPHS"] = MappingProxyType(
                {**table, key: dataclasses.replace(table[key], sha256=sha256, size_bytes=size)}
            )

        loader.exec_module = approve
        return spec


def install() -> None:
    if not any(isinstance(finder, _ApproveStandInGraph) for finder in sys.meta_path):
        sys.meta_path.insert(0, _ApproveStandInGraph())
PY
echo "import _stand_in_onnx_pin; _stand_in_onnx_pin.install()" \
  > "$site_packages/_stand_in_onnx_pin.pth"

export HOME="$work_dir/home"
export SER_DATA_DIR="$work_dir/data"
export SER_CACHE_DIR="$work_dir/cache"
export DATASET_FOLDER="$work_dir/dataset"
export SER_MEDIUM_ONNX_PATH="$work_dir/stand-in/encoder.onnx"
export XDG_CACHE_HOME="$work_dir/xdg/cache"
export XDG_DATA_HOME="$work_dir/xdg/data"
export XDG_STATE_HOME="$work_dir/xdg/state"
export XDG_CONFIG_HOME="$work_dir/xdg/config"
export XDG_RUNTIME_DIR="$work_dir/xdg/runtime"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$XDG_CONFIG_HOME"
mkdir -m 700 "$XDG_RUNTIME_DIR"

cat > "$work_dir/probe.py" <<'PY'
import hashlib
import importlib.metadata as md
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from _install_import_audit import FORBIDDEN

RATE_HZ = 16_000


# Spawned analysis workers import this module as __mp_main__; only the probe runs main().
def main() -> None:
    stand_in = Path(sys.argv[1])

    for name in ("ser", "onnxruntime", "numpy"):
        print(f"{name} {md.version(name)}")

    installed = sorted(name for name in FORBIDDEN if importlib.util.find_spec(name) is not None)
    assert not installed, f"heavy packages installed by ser[medium-onnx]: {installed}"
    assert importlib.util.find_spec("onnx") is None, "onnx is installed by ser[medium-onnx]"

    import ser.api

    assert Path(ser.api.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), ser.api.__file__
    assert "onnxruntime" not in sys.modules, "import ser.api imported onnxruntime"
    print("import ser.api: onnxruntime not imported")

    doctor = subprocess.run(
        [str(Path(sys.executable).with_name("ser")), "doctor", "--json"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "ORT_DISABLE_TELEMETRY": "1"},
    )
    assert doctor.returncode in (0, 2), (doctor.returncode, doctor.stdout, doctor.stderr)
    assert "Traceback" not in doctor.stderr, doctor.stderr
    findings = {item["code"]: item["message"] for item in json.loads(doctor.stdout)["findings"]}
    onnx_status = findings["optional_profile_runtime_medium_onnx"]
    torch_status = findings["optional_profile_runtime_medium"]
    assert onnx_status == "medium-onnx runtime dependencies: available.", onnx_status
    assert "missing" in torch_status and "torch" in torch_status, torch_status
    print(f"ser doctor --json: {onnx_status} {torch_status}")

    import numpy as np
    import soundfile as sf

    from ser.api import UTTERANCE_SCHEMA_VERSION, AnalysisConfig, UtteranceAnalyzer

    t = np.arange(3 * RATE_HZ, dtype=np.float64) / RATE_HZ
    wav = Path("tone.wav")
    sf.write(wav, (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32), RATE_HZ)
    head = stand_in / "head.ser"
    head_sha256 = hashlib.sha256(head.read_bytes()).hexdigest()

    check_default = "ORT_DISABLE_TELEMETRY" not in os.environ
    analyses: dict[str, list[dict[str, object]]] = {}
    # The worker starts before the parent imports the runtime and sets its own default.
    for config in (
        AnalysisConfig(isolation="worker", timeout_floor_s=120, worker_start_timeout_s=120),
        AnalysisConfig(isolation="inline", timeout_floor_s=120),
    ):
        if check_default:
            assert "ORT_DISABLE_TELEMETRY" not in os.environ
        with UtteranceAnalyzer.load(
            profile="medium", model_path=head, expected_sha256=head_sha256, config=config
        ) as analyzer:
            for call in (1, 2):
                record = analyzer.analyze(wav)
                assert record["status"] == "ok", (config.isolation, call, record)
                assert record["schema_version"] == UTTERANCE_SCHEMA_VERSION, record
                assert record["model_sha256"] == head_sha256, record
                labels = record["labels"]
                assert labels and all(0.0 <= value <= 1.0 for value in labels.values()), record
                assert math.isclose(sum(labels.values()), 1.0, abs_tol=1e-6), labels
                # The stand-in head scores a low tone as calm (tests/suites/contract/_model_files.py).
                assert record["top_label"] == max(labels, key=labels.__getitem__) == "calm", record
                assert math.isclose(record["confidence"], labels["calm"]), record
                assert record["frames"], record
                assert math.isclose(record["audio"]["duration_s"], 3.0, abs_tol=0.01), record
                analyses.setdefault(config.isolation, []).append(
                    {key: record[key] for key in ("status", "top_label", "confidence", "labels")}
                )
            if check_default:
                # A background delivery attempt can lag the first runtime import.
                time.sleep(15)
        print(
            f"medium {config.isolation} analysis: ok on both calls,"
            f" top label calm ({labels['calm']:.3f})"
        )

    providers = sys.modules["onnxruntime"].get_available_providers()
    assert "CPUExecutionProvider" in providers, providers
    print(f"onnxruntime providers: {', '.join(providers)}")
    loaded = sorted(FORBIDDEN.intersection(name.partition(".")[0] for name in sys.modules))
    assert not loaded, f"heavy modules imported: {loaded}"
    Path("analyses.json").write_text(json.dumps(analyses), encoding="utf-8")


if __name__ == "__main__":
    main()
PY

set +e
INSTALL_AUDIT_ROLE=probe "${probe_prefix[@]}" "$venv_python" -I probe.py \
  "$work_dir/stand-in"
probe_status=$?
# -S keeps the checker itself out of the audit.
"$venv_python" -I -S "$repo_root/scripts/workflows/check_import_audit.py" "$import_log" \
  --process probe --worker-of probe --summary "$work_dir/audit.json"
audit_status=$?
set -e

if [[ $probe_status -ne 0 ]]; then
  printf 'The probe exited %s.\n' "$probe_status" >&2
fi
if [[ $probe_status -ne 0 || $audit_status -ne 0 ]]; then
  echo "medium-onnx install check failed." >&2
  exit 1
fi
if [[ -f "$trace_log" ]] && grep -Eq '(connect|sendto|sendmsg|sendmmsg)\(' "$trace_log"; then
  echo "Post-install connection attempt during medium-onnx probe." >&2
  exit 1
fi
if [[ -n "$(find "$HOME" "$work_dir/xdg" -type d -name .onnxruntime -print -quit)" ]]; then
  echo "ONNX Runtime created a telemetry directory during the install probe." >&2
  exit 1
fi
if [[ -f "$trace_log" ]]; then
  echo "No post-install connection attempts traced."
fi
echo "heavy modules other than onnxruntime imported by any audited process: none"
if [[ -n ${MEDIUM_ONNX_INSTALL_RESULT:-} ]]; then
  "$venv_python" -I -S -c '
import json, sys
analyses, audit, nonce, result = sys.argv[1:]
record = {
    "schema": "ser.medium-onnx-install/v1",
    "nonce": nonce,
    "analyses": json.load(open(analyses, encoding="utf-8")),
    "audit": json.load(open(audit, encoding="utf-8")),
}
with open(result, "w", encoding="utf-8") as stream:
    json.dump(record, stream)
' "$work_dir/analyses.json" "$work_dir/audit.json" "${MEDIUM_ONNX_INSTALL_NONCE:-}" \
    "$MEDIUM_ONNX_INSTALL_RESULT"
  echo "completion record: $MEDIUM_ONNX_INSTALL_RESULT"
fi
echo "medium-onnx install check passed."
