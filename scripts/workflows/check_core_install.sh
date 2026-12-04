#!/usr/bin/env bash
# Install the built wheel with its core dependencies only, resolved from the
# package index rather than uv.lock, and check that utterance analysis works.
# With --reference, compare instead the scores of a stored clip with those the
# locked environment gives.
set -euo pipefail

# Written by generate_core_install_reference.py together with the files it names.
reference_sha256=(
  clip_8k.npy=75f00efbd134089e6a47c1622e372260abb6a5b9d78648a60d78c0f306256fdc
  clip_16k.npy=096ba2450c4a1b41ab098ee44540657c3847873a416a64b9d2a8c3394ae30b3b
  model.ser=78f9e39a9bb356c5a0a6be1c8d3f03429e355a4172c97a0a475c5d2d37546a4d
  expected.json=e57137b85493bbf8842bbe9c796d6141ad331d21d17b940113d0f80752145ef4
)

mode=check
if [[ ${1:-} == --reference ]]; then
  mode=reference
  shift
fi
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
uv pip install --no-config --python "$venv_python" "${wheels[0]}"

export HOME="$work_dir/home"
export SER_DATA_DIR="$work_dir/data"
export SER_CACHE_DIR="$work_dir/cache"
export DATASET_FOLDER="$work_dir/dataset"
mkdir -p "$HOME"

if [[ $mode == reference ]]; then
  cat > "$work_dir/reference.py" <<'PY'
import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
from pathlib import Path

PLATFORM = (platform.system(), platform.machine())
# Linux x86_64 generated the reference. Elsewhere the resampler rounds differently and,
# on this stand-in model, moved the resampled clip's scores by 9.4e-3 on an Intel Mac.
EXACT_PLATFORM = ("Linux", "x86_64")
TOLERANCE = 1e-9
RESAMPLED_BOUND = 0.1
REGENERATE = "regenerate the reference with scripts/workflows/generate_core_install_reference.py."
reference = Path(sys.argv[1])


def finish(passed: bool, summary: str) -> None:
    result = os.environ.get("CORE_INSTALL_REFERENCE_RESULT")
    if result:
        Path(result).write_text(summary + "\n", encoding="utf-8")
    if not passed:
        sys.exit(summary)
    print(summary)


for name, digest in (entry.split("=", 1) for entry in sys.argv[2:]):
    if hashlib.sha256((reference / name).read_bytes()).hexdigest() != digest:
        finish(
            False,
            f"Refused: {name} does not match its digest in check_core_install.sh; {REGENERATE}",
        )

import numpy as np

from ser._internal.models.artifact_safe import verify_artifact
from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE
from ser._internal.utils.feature_version import CURRENT_FEATURE_VERSION, PORTABLE_FEATURE_VERSION
from ser.api import AnalysisConfig, UtteranceAnalyzer

version = verify_artifact((reference / "model.ser").read_bytes()).manifest["features"]["version"]
if version not in (CURRENT_FEATURE_VERSION, PORTABLE_FEATURE_VERSION):
    finish(
        False,
        f"Refused: model.ser uses handcrafted feature version {version}, whose scores depend on"
        f" the machine; the reference needs version {CURRENT_FEATURE_VERSION} or"
        f" {PORTABLE_FEATURE_VERSION}; {REGENERATE}",
    )

expected = json.loads((reference / "expected.json").read_text(encoding="utf-8"))
print(
    f"numpy {md.version('numpy')} on {' '.join(PLATFORM)}; reference from {expected['source']}"
)
results: list[tuple[bool, bool, str]] = []
config = AnalysisConfig(isolation="inline", timeout_floor_s=120)
with UtteranceAnalyzer.load(
    profile="fast", model_path=reference / "model.ser", config=config
) as analyzer:
    for name, want in expected["clips"].items():
        rate = want["sample_rate_hz"]
        clip = np.load(reference / name, allow_pickle=False).astype(np.float32) / 32768
        record = analyzer.analyze(clip, sample_rate_hz=rate)
        exact = (
            version == PORTABLE_FEATURE_VERSION
            or rate == CANONICAL_SAMPLE_RATE
            or PLATFORM == EXACT_PLATFORM
        )
        limit = TOLERANCE if exact else RESAMPLED_BOUND
        print(f"{name} ({rate} Hz):")
        print(f"  status {record['status']} (expected {want['status']})")
        print(f"  top label {record['top_label']} (expected {want['top_label']})")
        scores = record["labels"] or {}
        largest = float("inf") if scores.keys() != want["labels"].keys() else 0.0
        for label, value in want["labels"].items():
            got = scores.get(label)
            print(f"    {label}: {got} (expected {value})")
            if got is not None and largest != float("inf"):
                largest = max(largest, abs(got - value))
        allowed = "tolerance" if exact else "bound for resampled input off Linux x86_64"
        print(f"  largest per-label difference {largest:.3e} ({allowed} {limit:g})")
        same = (record["status"], record["top_label"]) == (want["status"], want["top_label"])
        results.append(
            (
                same and largest <= limit,
                exact,
                f"{name}: largest per-label difference {largest:.3e} ({allowed} {limit:g}),"
                f" status {record['status']} (expected {want['status']}),"
                f" top label {record['top_label']} (expected {want['top_label']})",
            )
        )

details = "; ".join(summary for _, _, summary in results)
if all(passed for passed, _, _ in results):
    finish(True, f"Scores match the locked environment: {details}.")
elif any(not passed and exact for passed, exact, _ in results):
    finish(
        False,
        f"Scores differ from the locked environment: {details}."
        f" If the change is intended, {REGENERATE}",
    )
else:
    finish(
        False,
        f"Scores of resampled input differ from the locked environment by more than"
        f" resampling rounding on {' '.join(PLATFORM)} explains: {details}. The reference"
        " is still valid; compare the resampled audio with Linux x86_64 (docs/adr/0006).",
    )
PY
  "$venv_python" -I reference.py "$repo_root/scripts/workflows/core_install_reference" \
    "${reference_sha256[@]}"
  exit
fi

site_packages="$("$venv_python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
cat > "$site_packages/_core_install_import_audit.py" <<'PY'
import importlib
import importlib.util
import os
import sys

HEAVY = {
    "torch", "torchaudio", "transformers", "whisper", "stable_whisper",
    "faster_whisper", "ctranslate2", "onnxruntime", "funasr", "demucs",
    "huggingface_hub",
}
_log = os.environ.get("CORE_INSTALL_IMPORT_LOG")
_role = "subprocess"


def _record(event: str, detail: str = "") -> None:
    try:
        with open(_log, "a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()} {os.getppid()} {_role} {event} {detail}\n")
    except OSError:
        pass


def _check(name: object, how: str) -> None:
    if isinstance(name, str) and name.partition(".")[0] in HEAVY:
        _record("import", f"{name} {how}")


def _audit(event: str, args: tuple) -> None:
    global _role
    if event != "import":
        return
    if _role == "spawn-child" and args[0] == "ser._internal.analysis.worker":
        _role = "analysis-worker"
        _record("identified")
    _check(args[0], "import-statement")


def _wrap_import_module(original):
    def import_module(name, package=None):
        resolved = name
        if isinstance(name, str) and name.startswith("."):
            try:
                resolved = importlib.util.resolve_name(name, package)
            except (ImportError, ValueError):
                pass
        _check(resolved, "importlib.import_module")
        return original(name, package)

    return import_module


def _wrap_dunder_import(original):
    def __import__(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0:
            _check(name, "importlib.__import__")
        return original(name, globals, locals, fromlist, level)

    return __import__


if _log:
    if os.environ.get("CORE_INSTALL_ROLE") and not os.environ.get("CORE_INSTALL_AUDITED"):
        _role = os.environ["CORE_INSTALL_ROLE"]
        os.environ["CORE_INSTALL_AUDITED"] = "1"
    else:
        command = " ".join(getattr(sys, "orig_argv", ()))
        if "multiprocessing.resource_tracker" in command:
            _role = "resource-tracker"
        elif "multiprocessing.spawn" in command:
            _role = "spawn-child"
    _record("start")
    sys.addaudithook(_audit)
    importlib.import_module = _wrap_import_module(importlib.import_module)
    importlib.__import__ = _wrap_dunder_import(importlib.__import__)
PY
echo "import _core_install_import_audit" > "$site_packages/_core_install_import_audit.pth"

cat > "$work_dir/audit_check.py" <<'PY'
import sys
from pathlib import Path

log = Path(sys.argv[1])
lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
records = [line.split(" ", 4) for line in lines]
roles = {pid: role for pid, _, role, _, _ in records}
starts = {pid: ppid for pid, ppid, _, event, _ in records if event == "start"}
problems = [
    f"heavy module {detail.split()[0]} imported by the {role} process {pid}"
    f" (parent {ppid}, via {detail.split()[1]})"
    for pid, ppid, role, event, detail in records
    if event == "import"
]
for top in ("probe", "doctor"):
    if top not in roles.values():
        problems.append(f"the {top} process did not start under the import audit")
probes = {pid for pid, role in roles.items() if role == "probe"}
workers = [
    pid
    for pid, role, event in ((r[0], r[2], r[3]) for r in records)
    if event == "identified" and role == "analysis-worker" and starts.get(pid) in probes
]
if not workers:
    problems.append("no analysis worker of the probe started under the import audit")
print("audited processes: " + ", ".join(f"{roles[pid]} {pid}" for pid in starts))
for problem in problems:
    print(problem, file=sys.stderr)
sys.exit(1 if problems else 0)
PY

cat > "$work_dir/probe.py" <<'PY'
import importlib.metadata as md
import importlib.util
import sys
import warnings
from dataclasses import fields
from pathlib import Path

from _core_install_import_audit import HEAVY

RATE_HZ = 16_000


def main() -> None:
    print(f"probe interpreter: {sys.executable} ({sys.version.split()[0]}, base {sys.base_prefix})")
    for name in ("ser", "numpy", "numba", "scipy", "scikit-learn", "librosa", "llvmlite"):
        print(f"{name} {md.version(name)}")

    installed = sorted(name for name in HEAVY if importlib.util.find_spec(name) is not None)
    assert not installed, f"heavy packages installed by the core install: {installed}"

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier

    import ser
    from ser._internal.config.schema import FeatureFlags
    from ser._internal.features.feature_extractor import extract_feature_from_signal
    from ser._internal.models.artifact_safe import encode_model
    from ser.api import AnalysisConfig, UtteranceAnalyzer, load_profile
    from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

    assert Path(ser.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), ser.__file__

    t = np.arange(2 * RATE_HZ, dtype=np.float64) / RATE_HZ
    clip = (np.sin(2 * np.pi * 220.0 * t) + 0.5 * np.sin(2 * np.pi * 1330.0 * t)) * 0.07
    clip = clip.astype(np.float32)
    width = extract_feature_from_signal(clip, RATE_HZ).size

    labels = ("angry", "calm", "happy", "sad")
    rng = np.random.default_rng(0)
    features = rng.normal(size=(4 * len(labels), width))
    targets = [labels[index % len(labels)] for index in range(len(features))]
    classifier = MLPClassifier(hidden_layer_sizes=(8,), max_iter=50, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        classifier.fit(features, targets)
    model_path = Path("stand-in.ser")
    model_path.write_bytes(
        encode_model(
            classifier,
            model_id="core-install-stand-in",
            feature_version=1,
            enabled_features=tuple(
                field.name for field in fields(FeatureFlags) if field.default is True
            ),
            training_audio=TrainingAudioForm(RATE_HZ, 1, True),
            datasets=(LicenceRecord("generated", "MIT", "open", "generated"),),
        )
    )

    for config in (
        AnalysisConfig(isolation="inline", timeout_floor_s=120),
        AnalysisConfig(isolation="worker", timeout_floor_s=120, worker_start_timeout_s=120),
    ):
        with UtteranceAnalyzer.load(
            profile="fast", model_path=model_path, config=config
        ) as analyzer:
            for call in (1, 2):
                record = analyzer.analyze(clip, sample_rate_hz=RATE_HZ)
                assert record["status"] == "ok", (call, record)
        print(f"{config.isolation} analysis: ok on both calls")

    try:
        load_profile("medium")
    except Exception as error:
        message = str(error)
        assert "ser[medium]" in message, message
        print(f"medium profile: {type(error).__name__} names ser[medium]")
    else:
        raise AssertionError("load_profile('medium') succeeded without the medium extra")

    loaded = sorted(HEAVY.intersection(name.partition(".")[0] for name in sys.modules))
    assert not loaded, f"heavy modules imported: {loaded}"


if __name__ == "__main__":
    main()
PY

import_log="$work_dir/imports.log"
set +e
CORE_INSTALL_IMPORT_LOG="$import_log" CORE_INSTALL_ROLE=probe "$venv_python" -I probe.py
probe_status=$?
doctor_output="$(CORE_INSTALL_IMPORT_LOG="$import_log" CORE_INSTALL_ROLE=doctor \
  "$work_dir/venv/bin/ser" doctor --profile fast 2>&1)"
doctor_status=$?
"$venv_python" -I audit_check.py "$import_log"
audit_status=$?
set -e

failed=$audit_status
if [[ $probe_status -ne 0 ]]; then
  printf 'The probe exited %s.\n' "$probe_status" >&2
  failed=1
fi
if [[ $doctor_status -ne 2 ]] \
  || ! grep -Fq 'requires `ser[transcript]`' <<<"$doctor_output" \
  || grep -Eq 'Traceback|No module named' <<<"$doctor_output"; then
  printf 'ser doctor exited %s without naming ser[transcript] cleanly:\n%s\n' \
    "$doctor_status" "$doctor_output" >&2
  failed=1
else
  echo "ser doctor: exit 2, names ser[transcript]"
fi
if [[ $failed -ne 0 ]]; then
  echo "Core install check failed." >&2
  exit 1
fi
echo "heavy modules imported by any audited process: none"
echo "Core install check passed."
