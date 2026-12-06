"""Generate version 3 feature references in the locked numerical environment."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import math
import sys
from pathlib import Path

from generate_core_install_reference import ROOT, check_locked_environment

OUTPUT = ROOT / "tests/suites/unit/utils/handcrafted_vectors_v3.json"
CANDIDATE = "F 1e-5"
ORACLE_TOLERANCE = 2.3e-13
VERIFY_TOLERANCE = 1e-9
GROUPS = {
    "mfcc": slice(0, 40),
    "chroma": slice(40, 52),
    "mel": slice(52, 180),
    "contrast": slice(180, 187),
    "tonnetz": slice(187, 193),
}
DEPENDENCIES = (
    "librosa",
    "llvmlite",
    "numba",
    "numpy",
    "scipy",
    "soundfile",
    "soxr",
    "threadpoolctl",
)


def numerical_versions() -> dict[str, str]:
    versions = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            sys.exit(f"Missing locked numerical dependency: {name}")
    return versions


def build(versions: dict[str, str], oracle_path: Path | None) -> bytes:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import numpy as np
    from tests.suites.unit.utils._handcrafted_v3_signals import pcm_sha256, signals
    from threadpoolctl import threadpool_limits

    from ser._internal.utils.audio_utils import to_canonical_audio
    from ser._internal.utils.dsp import extract_feature_from_signal
    from ser._internal.utils.feature_version import PORTABLE_FEATURE_VERSION

    oracle = json.loads(oracle_path.read_text(encoding="utf-8")) if oracle_path else None
    rows = {}
    with threadpool_limits(limits=1):
        for key, rate, seed, pcm in signals():
            digest = pcm_sha256(pcm)
            expected: np.ndarray | None = None
            if oracle is not None:
                candidate = oracle.get(key, {}).get(CANDIDATE)
                if candidate is None:
                    sys.exit(f"Oracle has no {CANDIDATE} vectors for {key}.")
                if candidate.get("input_sha256") != digest:
                    sys.exit(f"Oracle PCM SHA-256 mismatch for {key}.")
                expected = np.asarray(candidate["features"], dtype=np.float64)
                if expected.shape != (193,) or not np.isfinite(expected).all():
                    sys.exit(f"Oracle needs 193 finite features for {key}.")
            audio = to_canonical_audio(pcm, rate, feature_version=PORTABLE_FEATURE_VERSION)
            vector = extract_feature_from_signal(
                audio.samples, audio.sample_rate, feature_version=PORTABLE_FEATURE_VERSION
            )
            if vector.shape != (193,):
                sys.exit(f"Expected 193 production features for {key}.")
            if expected is not None:
                difference = float(np.abs(vector - expected).max())
                if difference > ORACLE_TOLERANCE:
                    sys.exit(
                        f"{key} differs from {CANDIDATE} by {difference:.17g}; "
                        f"limit is {ORACLE_TOLERANCE:g}."
                    )
            rows[key] = {
                "rate": rate,
                "seed": seed,
                "pcm_sha256": digest,
                "features": vector.tolist(),
            }
    result = {"candidate": CANDIDATE, "dependencies": versions, "signals": rows}
    return (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()


def verify(data: bytes) -> None:
    actual = json.loads(data)
    expected = json.loads(OUTPUT.read_bytes())
    rows = actual["signals"]
    saved = expected["signals"]
    if actual["candidate"] != expected["candidate"] or rows.keys() != saved.keys():
        sys.exit("Fixture candidate or signal names differ.")

    maxima = dict.fromkeys(GROUPS, 0.0)
    for key, row in rows.items():
        reference = saved[key]
        if any(row[field] != reference[field] for field in ("rate", "seed", "pcm_sha256")):
            sys.exit(f"Fixture input metadata differs for {key}.")
        vector = row["features"]
        golden = reference["features"]
        if len(vector) != 193 or len(golden) != 193 or not all(map(math.isfinite, golden)):
            sys.exit(f"Expected 193 finite features for {key}.")
        differences = [abs(value - want) for value, want in zip(vector, golden, strict=True)]
        for name, bounds in GROUPS.items():
            maxima[name] = max(maxima[name], max(differences[bounds]))
    for name, difference in maxima.items():
        print(f"{name}: {difference:.17g}")
    if max(maxima.values()) > VERIFY_TOLERANCE:
        sys.exit(f"Fixture difference exceeds {VERIFY_TOLERANCE:g}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--oracle", type=Path)
    args = parser.parse_args()
    if args.write != (args.oracle is not None):
        parser.error("--write requires --oracle PATH.")
    if args.write:
        check_locked_environment()
    data = build(numerical_versions(), args.oracle)
    if args.write:
        from ser._internal.models.artifact_persistence import atomic_write_bytes

        atomic_write_bytes(OUTPUT, data)
        print(f"Wrote {OUTPUT.name} against oracle {CANDIDATE}.")
    else:
        verify(data)


if __name__ == "__main__":
    main()
