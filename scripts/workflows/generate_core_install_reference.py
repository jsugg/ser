"""Regenerate the reference that `check_core_install.sh --reference` compares against.

Writes into `scripts/workflows/core_install_reference/`:
- `clip_8k.npy` and `clip_16k.npy`: a 0.3 s voiced tone with vibrato at 8 kHz, which
  analysis resamples, and at the canonical 16 kHz, which it does not, int16;
- `model.ser`: a stand-in StandardScaler and MLP model in the data-only format, fitted on
  the handcrafted feature version that training writes, extracted per analysis window as
  training extracts it;
- `expected.json`: the record the locked environment gives for each clip and that model;
and the SHA-256 of all four into the `reference_sha256` block of
`check_core_install.sh`, which refuses files that do not match it.

Run it in the locked Python 3.12 environment, from the repository root:

    uv run --isolated --frozen --no-dev --python 3.12 python scripts/workflows/generate_core_install_reference.py

It refuses any other environment or platform. Rerun it, and commit the four files and the
script, when the feature code or `uv.lock` changes on purpose. With `--verify` it
writes nothing and exits non-zero unless it reproduces the stored files and digests
byte for byte. Expect that in the locked environment on the machine that generated
them. On another CPU the BLAS kernels chosen for it can change the last bits of the
features and of the fitted weights, so `--verify` can fail there while
`check_core_install.sh --reference` passes.

The stored scores are those of Linux x86_64, and the script refuses other platforms.
An Intel Mac gave the 16 kHz clip's scores to 1e-16. The 8 kHz clip goes through the
single-precision resampler, whose rounding differs by platform, so elsewhere the check
only bounds its scores.

Version 2 features do not depend on the BLAS thread count: with four and with eight
threads per native pool this script wrote the same bytes as with one. Every pool is
still limited to one thread because fitting the stand-in classifier sums
double-precision BLAS products, whose order can depend on the thread count.
"""

import os

for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_variable] = "1"

import hashlib  # noqa: E402
import importlib.metadata as md  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import tomllib  # noqa: E402
from pathlib import Path  # noqa: E402

from packaging.markers import Marker  # noqa: E402
from packaging.utils import canonicalize_name  # noqa: E402

from ser._internal.utils.feature_version import (  # noqa: E402
    CURRENT_FEATURE_VERSION,
    PORTABLE_FEATURE_VERSION,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "scripts" / "workflows" / "core_install_reference"
SCRIPT = ROOT / "scripts" / "workflows" / "check_core_install.sh"
CLIP_RATES = {"clip_8k.npy": 8_000, "clip_16k.npy": 16_000}
FILES = (*CLIP_RATES, "model.ser", "expected.json")
DIGESTS = re.compile(r"(?ms)^reference_sha256=\(\n.*?^\)\n")


def check_locked_environment() -> None:
    if sys.version_info[:2] != (3, 12):
        sys.exit(f"Run this with Python 3.12, not {sys.version.split()[0]}.")
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        sys.exit(f"Run this on Linux x86_64, not {platform.system()} {platform.machine()}.")
    locked: dict[str, set[str]] = {}
    for package in tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]:
        markers = package.get("resolution-markers")
        if markers is None or any(Marker(marker).evaluate() for marker in markers):
            locked.setdefault(canonicalize_name(package["name"]), set()).add(package["version"])
    differences = []
    for dist in md.distributions():
        name = canonicalize_name(dist.metadata["Name"])
        if name == "ser":
            continue
        if name not in locked:
            differences.append(f"{name} {dist.version} is not in uv.lock")
        elif dist.version not in locked[name]:
            differences.append(
                f"{name} is {dist.version}, uv.lock has {', '.join(sorted(locked[name]))}"
            )
    if differences:
        sys.exit("Not the locked environment:\n  " + "\n  ".join(sorted(differences)))


def digest_block(directory: Path) -> str:
    lines = "".join(
        f"  {name}={hashlib.sha256((directory / name).read_bytes()).hexdigest()}\n"
        for name in FILES
    )
    return f"reference_sha256=(\n{lines})\n"


def build(out: Path, *, feature_version: int = CURRENT_FEATURE_VERSION) -> None:
    import warnings
    from dataclasses import fields

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    from ser._internal.analysis.audio_input import DecodedAudio, canonicalize
    from ser._internal.analysis.fast import extract_fast_windows
    from ser._internal.config.schema import FeatureFlags
    from ser._internal.features.feature_extractor import fast_feature_contract
    from ser._internal.models.artifact_safe import encode_model
    from ser._internal.repr.handcrafted import HandcraftedBackend
    from ser.api import AnalysisConfig, UtteranceAnalyzer
    from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

    rng = np.random.default_rng(20261128)

    def voiced(rate: int, seconds: float, f0: float, vibrato: float = 5.0) -> np.ndarray:
        t = np.arange(int(rate * seconds)) / rate
        pitch = f0 * (1 + 0.03 * np.sin(2 * np.pi * vibrato * t))
        phase = 2 * np.pi * np.cumsum(pitch) / rate
        signal = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 9) if k * f0 < rate / 2)
        return np.asarray(0.3 * signal * np.clip(np.minimum(t, seconds - t) / 0.02, 0.0, 1.0))

    def pink(rate: int, seconds: float) -> np.ndarray:
        white = rng.normal(size=int(rate * seconds))
        spectrum = np.fft.rfft(white) / np.sqrt(np.maximum(np.arange(white.size // 2 + 1), 1))
        signal = np.fft.irfft(spectrum, white.size)
        return np.asarray(0.1 * signal / np.abs(signal).max())

    flags = FeatureFlags()
    extractor = HandcraftedBackend(feature_flags=flags, feature_version=feature_version)
    dtype = np.float64 if feature_version == PORTABLE_FEATURE_VERSION else np.float32
    with threadpool_limits(limits=1):
        labels = ("angry", "calm", "happy", "sad")
        train: list[np.ndarray] = []
        for index in range(64):
            kind = index % 4
            if kind == 0:
                signal = np.clip(10 * voiced(16_000, 1.5, rng.uniform(150, 260)), -1, 1)
            elif kind == 1:
                signal = voiced(16_000, 1.5, rng.uniform(90, 140), vibrato=2.0)
            elif kind == 2:
                signal = voiced(16_000, 1.5, rng.uniform(250, 380), vibrato=7.0)
            else:
                signal = 0.3 * pink(16_000, 1.5) + 0.2 * voiced(16_000, 1.5, 100.0)
            audio = canonicalize(
                DecodedAudio(signal.astype(dtype)[:, None], 16_000),
                feature_version=feature_version,
            )
            train.extend(
                extract_fast_windows(audio, extractor, deadline_monotonic_s=float("inf")).vectors
            )
        classifier = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(4,), alpha=3.0, max_iter=400, random_state=0),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            classifier.fit(np.stack(train), [labels[i % 4] for i in range(64)])
        (out / "model.ser").write_bytes(
            encode_model(
                classifier,
                model_id=fast_feature_contract(flags, feature_version=feature_version),
                feature_version=feature_version,
                enabled_features=tuple(
                    field.name for field in fields(flags) if getattr(flags, field.name)
                ),
                training_audio=TrainingAudioForm(16_000, 1, True),
                datasets=(LicenceRecord("generated", "MIT", "open", "generated"),),
                created_at="2026-11-28T00:00:00+00:00",
            )
        )

        records = {}
        config = AnalysisConfig(isolation="inline", timeout_floor_s=120)
        with UtteranceAnalyzer.load(
            profile="fast", model_path=out / "model.ser", config=config
        ) as analyzer:
            for name, rate in CLIP_RATES.items():
                clip = np.round(voiced(rate, 0.3, 180.0) * 32767).astype(np.int16)
                np.save(out / name, clip, allow_pickle=False)
                record = analyzer.analyze(clip.astype(np.float32) / 32768, sample_rate_hz=rate)
                records[name] = {
                    "sample_rate_hz": rate,
                    "status": record["status"],
                    "top_label": record["top_label"],
                    "labels": record["labels"],
                }
    expected = {"source": f"uv.lock, Python 3.12, numpy {md.version('numpy')}", "clips": records}
    (out / "expected.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    check_locked_environment()
    script = SCRIPT.read_text(encoding="utf-8")
    block = DIGESTS.search(script)
    if block is None or len(DIGESTS.findall(script)) != 1:
        sys.exit(f"{SCRIPT.name} must hold exactly one reference_sha256 block.")
    if sys.argv[1:] == ["--verify"]:
        with tempfile.TemporaryDirectory() as scratch:
            build(Path(scratch))
            differs = [
                name
                for name in FILES
                if (Path(scratch) / name).read_bytes() != (OUT / name).read_bytes()
            ]
            if block.group(0) != digest_block(Path(scratch)):
                differs.append(f"the reference_sha256 block of {SCRIPT.name}")
        if differs:
            sys.exit("Not reproduced: " + ", ".join(differs))
        print("Reproduced the stored reference byte for byte.")
        return
    if sys.argv[1:]:
        sys.exit("Usage: generate_core_install_reference.py [--verify]")
    build(OUT)
    SCRIPT.write_text(DIGESTS.sub(digest_block(OUT), script), encoding="utf-8")
    print((OUT / "expected.json").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
