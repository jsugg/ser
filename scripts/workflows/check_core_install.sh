#!/usr/bin/env bash
# Install the built wheel with its core dependencies only, resolved from the
# package index rather than uv.lock, and check that utterance analysis works.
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
uv pip install --no-config --python "$venv_python" "${wheels[0]}"

site_packages="$("$venv_python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
cat > "$site_packages/_core_install_import_audit.py" <<'PY'
import os
import sys

HEAVY = {
    "torch", "torchaudio", "transformers", "whisper", "stable_whisper",
    "faster_whisper", "ctranslate2", "onnxruntime", "funasr", "demucs",
    "huggingface_hub",
}
_log = os.environ.get("CORE_INSTALL_IMPORT_LOG")


def _record(line: str) -> None:
    with open(_log, "a", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()} {line}\n")


def _audit(event: str, args: tuple) -> None:
    if event == "import" and args[0].partition(".")[0] in HEAVY:
        _record(f"import {args[0]}")


if _log:
    _record("started")
    sys.addaudithook(_audit)
PY
echo "import _core_install_import_audit" > "$site_packages/_core_install_import_audit.pth"

cat > "$work_dir/probe.py" <<'PY'
import importlib.metadata as md
import importlib.util
import os
import sys
import warnings
from dataclasses import fields
from pathlib import Path

from _core_install_import_audit import HEAVY

RATE_HZ = 16_000
IMPORT_LOG = Path(os.environ["CORE_INSTALL_IMPORT_LOG"])


def check_imports() -> None:
    entries = [line.split(" ", 1) for line in IMPORT_LOG.read_text(encoding="utf-8").splitlines()]
    me = str(os.getpid())
    workers = {pid for pid, event in entries if event == "started" and pid != me}
    assert workers, "the import audit did not run in an analysis worker"
    found = sorted(
        f"{event.removeprefix('import ')} ({'probe' if pid == me else f'worker {pid}'})"
        for pid, event in entries
        if event.startswith("import ")
    )
    assert not found, f"heavy modules imported: {', '.join(found)}"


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
            enabled_features=tuple(field.name for field in fields(FeatureFlags)),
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
            record = analyzer.analyze(clip, sample_rate_hz=RATE_HZ)
        assert record["status"] == "ok", record
        print(f"{config.isolation} analysis: {record['status']}")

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
    check_imports()
    print("heavy modules imported in the probe or the worker: none")


if __name__ == "__main__":
    main()
PY

export HOME="$work_dir/home"
export SER_DATA_DIR="$work_dir/data"
export SER_CACHE_DIR="$work_dir/cache"
export DATASET_FOLDER="$work_dir/dataset"
mkdir -p "$HOME"
CORE_INSTALL_IMPORT_LOG="$work_dir/imports.log" "$venv_python" -I probe.py

set +e
doctor_output="$("$work_dir/venv/bin/ser" doctor --profile fast 2>&1)"
doctor_status=$?
set -e
if [[ $doctor_status -ne 2 ]] \
  || ! grep -Fq 'requires `ser[transcript]`' <<<"$doctor_output" \
  || grep -Eq 'Traceback|No module named' <<<"$doctor_output"; then
  printf 'ser doctor exited %s without naming ser[transcript] cleanly:\n%s\n' \
    "$doctor_status" "$doctor_output" >&2
  exit 1
fi
echo "ser doctor: exit 2, names ser[transcript]"
echo "Core install check passed."
