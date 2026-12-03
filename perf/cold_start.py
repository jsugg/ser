"""Time from ``UtteranceAnalyzer.load`` to the return of the first ``analyze`` call.

    uv run --frozen --extra dev python -B -m perf.cold_start --runs 7 [--cpus 0-3] [--profile fast]

The interval is the one the contract fixture behind U7 times (``served.cold_start_s``):
``load`` of a data-only model, then ``analyze`` of a 0.5 s tone. Each run is a
fresh Python process pinned with ``taskset``; it prints the parent's import of
``ser.api`` and the interval split into the parent's part of ``load``, worker spawn to
ready, and the first call.

``--cache warm`` (the default) shares one private compile cache, filled by an untimed load
first, as the contract suite's session cache is filled before U7; ``--cache empty`` gives
every run a new private one, so the worker compiles its feature code. The operating
system's file cache stays warm across runs either way.
"""

from __future__ import annotations

import argparse
import getpass
import inspect
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal, cast

type ColdStartProfile = Literal["fast", "medium", "accurate"]
PROFILES: tuple[ColdStartProfile, ...] = ("fast", "medium", "accurate")
_PARTS = ("imports_s", "load_before_spawn_s", "spawn_to_ready_s", "first_call_s", "interval_s")


def _once(
    model: Path,
    language: str | None = None,
    profile: ColdStartProfile = "fast",
) -> None:
    started = time.monotonic()
    from ser.api import AnalysisConfig, LanguageHint, UtteranceAnalyzer

    imported = time.monotonic()
    import numpy as np

    from ser._internal.analysis import worker  # noqa: TID251
    from ser._internal.analysis.backend import BackendLoader, BackendLoadRequest  # noqa: TID251

    spans: list[tuple[float, float]] = []
    original = worker.start_worker

    def timed_start(
        request: BackendLoadRequest, loader: BackendLoader, settings: worker.WorkerSettings
    ) -> worker.AnalysisWorker:
        begun = time.monotonic()
        try:
            return original(request, loader, settings)
        finally:
            spans.append((begun, time.monotonic()))

    worker.start_worker = timed_start
    t = np.arange(8_000, dtype=np.float32) / 16_000
    tone = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    load_started = time.monotonic()
    with UtteranceAnalyzer.load(profile=profile, model_path=model, config=AnalysisConfig()) as an:
        loaded = time.monotonic()
        record = an.analyze(
            tone, sample_rate_hz=16_000, language=cast(LanguageHint | None, language)
        )
        done = time.monotonic()
    assert record["status"] == "ok", record["status"]
    spawn_begun, spawn_ready = spans[0]
    print(
        json.dumps(
            {
                "imports_s": imported - started,
                "load_before_spawn_s": spawn_begun - load_started,
                "spawn_to_ready_s": spawn_ready - spawn_begun,
                "load_after_ready_s": loaded - spawn_ready,
                "first_call_s": done - loaded,
                "interval_s": done - load_started,
                "spawn_begun_monotonic_s": spawn_begun,
            }
        )
    )


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def _run(
    model: Path,
    cpus: str,
    cache_home: Path,
    language: str | None = None,
    profile: ColdStartProfile = "fast",
) -> dict[str, float]:
    env = {**os.environ, "XDG_CACHE_HOME": str(cache_home)}
    for key in [k for k in env if k.endswith("_NUM_THREADS") or k == "NUMBA_CACHE_DIR"]:
        del env[key]
    command = ["taskset", "-c", cpus, sys.executable, "-B", "-m", "perf.cold_start"]
    try:
        child = [*command, "--once", str(model), "--profile", profile]
        if language is not None:
            child.extend(("--language", language))
        out = subprocess.run(child, env=env, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        lines = (error.stderr or "").strip().splitlines()
        detail = lines[-1] if lines else "no stderr"
        detail = detail.replace(str(Path.home()), "~").replace(getpass.getuser(), "<user>")
        print(f"cold start child exited {error.returncode}: {detail}", file=sys.stderr)
        raise SystemExit(1) from None
    result: dict[str, float] = json.loads(out.stdout.strip().splitlines()[-1])
    return result


def _invoke_run(
    model: Path,
    cpus: str,
    cache_home: Path,
    language: str | None,
    profile: ColdStartProfile,
) -> dict[str, float]:
    if len(inspect.signature(_run).parameters) == 4 and profile == "fast":
        return _run(model, cpus, cache_home, language)
    return _run(model, cpus, cache_home, language, profile)


def _write_generated_model(path: Path, profile: ColdStartProfile) -> Path:
    if profile == "fast":
        from tests.suites.contract._safe_model import write_safe_model

        return write_safe_model(path).path

    import warnings

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier

    from ser._internal.config.schema import default_profile_model_id  # noqa: TID251
    from ser._internal.models.artifact_safe import encode_model  # noqa: TID251
    from ser.api import LicenceRecord, TrainingAudioForm

    dimension = 2048 if profile == "medium" else 2560
    labels = ("angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised")
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(4 * len(labels), dimension))
    targets = [labels[index % len(labels)] for index in range(vectors.shape[0])]
    classifier = MLPClassifier(hidden_layer_sizes=(8,), max_iter=50, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        classifier.fit(vectors, targets)
    path.write_bytes(
        encode_model(
            classifier,
            model_id="cold-start-stand-in-0",
            profile=profile,
            encoder_model_id=default_profile_model_id(profile),
            feature_version=1,
            pooling_strategy="mean_std",
            training_audio=TrainingAudioForm(16_000, 1, True),
            datasets=(LicenceRecord("stand-in-generated", "CC0-1.0", "open", "generated"),),
        )
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Time the analyser from load to its first result.")
    parser.add_argument("--once", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--profile", choices=PROFILES, default="fast")
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--cpus", default="0-3")
    parser.add_argument("--cache", choices=("warm", "empty"), default="warm")
    parser.add_argument("--model", type=Path, help="a data-only model (default: generated)")
    parser.add_argument(
        "--language", choices=("en", "es", "pt"), help="language to use for a policy-bearing model"
    )
    parser.add_argument("--json", type=Path, help="also write every run here")
    args = parser.parse_args()
    profile = cast(ColdStartProfile, args.profile)
    if args.once is not None:
        _once(args.once, args.language, profile)
        return
    with tempfile.TemporaryDirectory(prefix="ser-cold-start-") as scratch:
        root = Path(scratch)
        model = args.model
        if model is None:
            model = _write_generated_model(root / "model.ser", profile)
        from ser._internal.models.artifact_safe import verify_artifact  # noqa: TID251

        verified = verify_artifact(model.read_bytes()) if model.exists() else None
        language = args.language
        if language is None and verified is not None and verified.reading_policy.proven_languages:
            language = verified.reading_policy.proven_languages[0]
        warm = root / "warm-cache"
        warm.mkdir(mode=0o700)
        if args.cache == "warm":
            _invoke_run(model, args.cpus, warm, language, profile)
        runs = []
        for index in range(args.runs):
            home = warm
            if args.cache == "empty":
                home = root / f"cache-{index}"
                home.mkdir(mode=0o700)
            runs.append(_invoke_run(model, args.cpus, home, language, profile))
            print(json.dumps({k: round(v, 3) for k, v in runs[-1].items()}), file=sys.stderr)
    summary = {part: _summary([run[part] for run in runs]) for part in _PARTS}
    for part, values in summary.items():
        print(
            f"{part:22} median {values['median']:7.3f}  min {values['min']:7.3f}"
            f"  max {values['max']:7.3f}"
        )
    if args.json is not None:
        args.json.write_text(
            json.dumps(
                {
                    "profile": profile,
                    "runs": runs,
                    "summary": summary,
                    "language": language,
                    "feature_version": verified.feature_version if verified is not None else None,
                    "calibration_temperature": (
                        verified.calibration.temperature
                        if verified is not None and verified.calibration is not None
                        else None
                    ),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
