"""Perturbation invariance gate: inaudible input changes must not move the model's readings.

    ORT_DISABLE_TELEMETRY=1 uv run --frozen --extra dev python -B -m perf.invariance \\
        --manifest dev-clips.jsonl --model medium.ser --json-out invariance.json \\
        [--markdown-out invariance.md] [--onnx-path medium-xlsr-int8.onnx]

Every clip is read natively, classified as ``noise_floor`` or ``digital_silence``, brought
to float32 16 kHz mono, and analysed unperturbed and under each perturbation in
``PERTURBATION_LIMITS``. Per clip and perturbation the gate records ``max_dp`` (largest
absolute label-probability change) and whether the top label flipped. Only
``noise_floor`` clips can fail the gate: exact digital silence moves even an FP32 encoder
under sub-audible noise, so those clips are reported but never judged. Manifest rows with
``split == "test"`` are refused unless ``--allow-non-dev`` is passed.

Exit codes: 0 gate passed, 1 gate failed, 2 invalid arguments or a refused test split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ser.api import UtteranceRecord

type SilenceClass = Literal["noise_floor", "digital_silence"]
type FloatAudio = NDArray[np.float32]

INVARIANCE_SCHEMA = "ser.perf.invariance/v1"
DEFAULT_SEED = 20261209
DEFAULT_MARGIN_THRESHOLD = 0.1
DEFAULT_MIN_NOISE_FLOOR_CLIPS = 200
CANONICAL_RATE_HZ = 16_000
HIGH_RATE_HZ = 44_100
SILENCE_CLASSES: tuple[SilenceClass, ...] = ("noise_floor", "digital_silence")
_MINUS_90_DBFS = 10 ** (-90 / 20)


@dataclass(frozen=True, slots=True)
class PerturbationLimit:
    """Ceilings one perturbation must stay under on ``noise_floor`` clips."""

    max_dp_p95: float
    flip_rate_margin: float


PERTURBATION_LIMITS: Mapping[str, PerturbationLimit] = MappingProxyType(
    {
        "gain_0.999": PerturbationLimit(max_dp_p95=0.02, flip_rate_margin=0.02),
        "pcm16_rounding": PerturbationLimit(max_dp_p95=0.02, flip_rate_margin=0.02),
        "dither_minus90dbfs": PerturbationLimit(max_dp_p95=0.08, flip_rate_margin=0.02),
        "one_sample_late": PerturbationLimit(max_dp_p95=0.13, flip_rate_margin=0.02),
    }
)


@dataclass(frozen=True, slots=True)
class PerturbationReading:
    """How far one perturbation moved one clip's reading."""

    max_dp: float
    flipped: bool


@dataclass(frozen=True, slots=True)
class ClipInvarianceRow:
    """One clip's unperturbed margin and its reading under every perturbation."""

    sample_id: str
    silence_class: SilenceClass
    native_sample_rate: int
    unperturbed_margin: float
    readings: Mapping[str, PerturbationReading]


class GateUsageError(ValueError):
    """Invalid arguments or a manifest the gate refuses to run on."""


def classify_silence(raw: np.ndarray, sample_rate: int) -> SilenceClass:
    """Classifies native audio by whether it holds exact digital silence."""
    x = raw.mean(axis=1) if raw.ndim > 1 else raw
    frame = int(0.02 * sample_rate)
    n = x.size // frame if frame > 0 else 0
    quiet = False
    if n > 0:
        frames = np.asarray(x[: n * frame], dtype=np.float64).reshape(n, frame)
        rms = np.sqrt(np.mean(frames**2, axis=1))
        quiet = float(rms.min()) < _MINUS_90_DBFS
    if float(np.mean(x == 0)) >= 0.01 or quiet:
        return "digital_silence"
    return "noise_floor"


def perturb_audio(samples: np.ndarray, name: str, *, seed: int = DEFAULT_SEED) -> FloatAudio:
    """Applies one named inaudible perturbation to float32 16 kHz mono samples."""
    if name == "gain_0.999":
        out = samples * np.float32(0.999)
    elif name == "one_sample_late":
        out = np.concatenate((np.zeros(min(1, samples.size), dtype=np.float32), samples[:-1]))
    elif name == "pcm16_rounding":
        out = np.round(np.clip(samples, -1.0, 1.0) * 32767.0) / 32767.0
    elif name == "dither_minus90dbfs":
        noise = np.random.default_rng(seed).normal(0.0, _MINUS_90_DBFS, samples.size)
        out = samples + noise
    else:
        raise ValueError(f"Unknown perturbation: {name!r}.")
    return np.asarray(out, dtype=np.float32)


def _percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else None


def _group_metrics(
    rows: Sequence[ClipInvarianceRow], margin_threshold: float
) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    for name in PERTURBATION_LIMITS:
        scored = [(row, row.readings[name]) for row in rows if name in row.readings]
        dps = [reading.max_dp for _, reading in scored]
        flips = sum(reading.flipped for _, reading in scored)
        in_margin = [
            reading for row, reading in scored if row.unperturbed_margin > margin_threshold
        ]
        n_margin = len(in_margin)
        metrics[name] = {
            "n_clips": len(scored),
            "max_dp_p50": _percentile(dps, 50),
            "max_dp_p95": _percentile(dps, 95),
            "flip_rate": flips / len(scored) if scored else None,
            "n_margin": n_margin,
            "flip_rate_margin": (
                None if n_margin == 0 else sum(r.flipped for r in in_margin) / n_margin
            ),
        }
    return metrics


def evaluate_invariance_rows(
    rows: Sequence[ClipInvarianceRow],
    *,
    min_noise_floor_clips: int = DEFAULT_MIN_NOISE_FLOOR_CLIPS,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> dict[str, Any]:
    """Aggregates per-clip readings by silence class and judges the ``noise_floor`` group."""
    groups = {cls: [row for row in rows if row.silence_class == cls] for cls in SILENCE_CLASSES}
    noise_floor = groups["noise_floor"]
    metrics = {cls: _group_metrics(groups[cls], margin_threshold) for cls in SILENCE_CLASSES}
    failures: list[str] = []
    warnings: list[str] = []
    if len(noise_floor) < min_noise_floor_clips:
        failures.append(
            f"insufficient noise_floor clips: {len(noise_floor)} < {min_noise_floor_clips}"
        )
    for name, limit in PERTURBATION_LIMITS.items():
        group = metrics["noise_floor"][name]
        p95 = group["max_dp_p95"]
        if p95 is not None and p95 > limit.max_dp_p95:
            failures.append(f"{name}: max_dp_p95 {p95:.4f} > {limit.max_dp_p95}")
        rate = group["flip_rate_margin"]
        if group["n_margin"] > 0 and rate is not None and rate > limit.flip_rate_margin:
            failures.append(f"{name}: flip_rate_margin {rate:.4f} > {limit.flip_rate_margin}")
    high_rate = sum(row.native_sample_rate >= HIGH_RATE_HZ for row in noise_floor)
    if high_rate == 0:
        warnings.append(
            "no noise_floor clip has a native rate >= 44100 Hz; 16 kHz PCM16 clips do not "
            "exercise PCM16 quantization of resampled audio"
        )
    return {
        "passed": not failures,
        "failures": failures,
        "warnings": warnings,
        "min_noise_floor_clips": min_noise_floor_clips,
        "margin_threshold": margin_threshold,
        "n_noise_floor": len(noise_floor),
        "n_digital_silence": len(groups["digital_silence"]),
        "native_high_rate_noise_floor_clips": high_rate,
        "limits": {
            name: {"max_dp_p95": lim.max_dp_p95, "flip_rate_margin": lim.flip_rate_margin}
            for name, lim in PERTURBATION_LIMITS.items()
        },
        "noise_floor": metrics["noise_floor"],
        "digital_silence": metrics["digital_silence"],
    }


@dataclass(frozen=True, slots=True)
class ManifestClip:
    """One manifest row resolved to an audio file."""

    sample_id: str
    audio_path: Path
    split: str | None


class Analyzer(Protocol):
    """The part of ``ser.api.UtteranceAnalyzer`` the gate uses."""

    def analyze(
        self, audio: FloatAudio, *, sample_rate_hz: int, language: None = None
    ) -> UtteranceRecord: ...

    def __enter__(self) -> Analyzer: ...

    def __exit__(self, *args: object) -> None: ...


type AnalyzerFactory = Callable[[str, Path], Analyzer]


def read_manifest(path: Path, *, allow_non_dev: bool = False) -> list[ManifestClip]:
    """Reads a JSONL manifest; relative ``audio_path`` values resolve against its folder."""
    clips: list[ManifestClip] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise GateUsageError(f"cannot read manifest {path}: {error}") from None
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise GateUsageError(f"manifest line {number}: invalid JSON ({error.msg})") from None
        if not isinstance(row, dict) or not isinstance(row.get("audio_path"), str):
            raise GateUsageError(f"manifest line {number}: audio_path must be a string")
        fields = cast(dict[str, Any], row)
        split = fields.get("split")
        if split is not None and not isinstance(split, str):
            raise GateUsageError(f"manifest line {number}: split must be a string")
        if split == "test" and not allow_non_dev:
            raise GateUsageError(
                f"manifest line {number}: split 'test' refused; pass --allow-non-dev to override"
            )
        audio_path = Path(cast(str, fields["audio_path"])).expanduser()
        if not audio_path.is_absolute():
            audio_path = path.parent / audio_path
        sample_id = fields.get("sample_id")
        clips.append(
            ManifestClip(
                sample_id=str(sample_id) if sample_id is not None else str(audio_path),
                audio_path=audio_path,
                split=split,
            )
        )
    if not clips:
        raise GateUsageError(f"manifest {path} has no clips")
    return clips


def to_canonical(raw: np.ndarray, sample_rate: int) -> FloatAudio:
    """Mono float32 16 kHz, resampled the way the analyzer canonicalizes file input."""
    mono = np.asarray(raw.mean(axis=1) if raw.ndim > 1 else raw, dtype=np.float32)
    mono = np.clip(mono, -1.0, 1.0)
    if sample_rate == CANONICAL_RATE_HZ:
        return mono
    import soxr  # core ser dependency; imported lazily as only non-16 kHz clips need it

    length = (mono.size * CANONICAL_RATE_HZ + sample_rate - 1) // sample_rate
    resampled = np.asarray(
        soxr.resample(mono, sample_rate, CANONICAL_RATE_HZ, quality="HQ"), dtype=np.float32
    )
    if resampled.size < length:
        resampled = np.pad(resampled, (0, length - resampled.size))
    return np.clip(resampled[:length], -1.0, 1.0).astype(np.float32)


def _scores(record: UtteranceRecord) -> dict[str, float] | None:
    """Label probabilities, including validated scores withheld by a policy rejection."""
    if record["labels"] is not None:
        return record["labels"]
    unaccepted = record.get("unaccepted_model_output")
    return unaccepted["scores"] if unaccepted is not None else None


def _top(scores: Mapping[str, float]) -> str:
    return min(scores, key=lambda label: (-scores[label], label))


def _margin(scores: Mapping[str, float]) -> float:
    ordered = sorted(scores.values(), reverse=True)
    return ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0]


def score_clip(
    analyzer: Analyzer,
    sample_id: str,
    raw: np.ndarray,
    sample_rate: int,
    *,
    seed: int = DEFAULT_SEED,
) -> ClipInvarianceRow | dict[str, Any]:
    """Scores one clip; returns a skip record when any reading carries no scores."""
    silence_class = classify_silence(raw, sample_rate)
    audio = to_canonical(raw, sample_rate)
    base_record = analyzer.analyze(audio, sample_rate_hz=CANONICAL_RATE_HZ)
    base = _scores(base_record)
    if base is None:
        return {"sample_id": sample_id, "reason": f"unperturbed status {base_record['status']}"}
    readings: dict[str, PerturbationReading] = {}
    for name in PERTURBATION_LIMITS:
        record = analyzer.analyze(
            perturb_audio(audio, name, seed=seed), sample_rate_hz=CANONICAL_RATE_HZ
        )
        moved = _scores(record)
        if moved is None:
            return {"sample_id": sample_id, "reason": f"{name} status {record['status']}"}
        labels = set(base) | set(moved)
        readings[name] = PerturbationReading(
            max_dp=max(abs(moved.get(label, 0.0) - base.get(label, 0.0)) for label in labels),
            flipped=_top(moved) != _top(base),
        )
    return ClipInvarianceRow(
        sample_id=sample_id,
        silence_class=silence_class,
        native_sample_rate=sample_rate,
        unperturbed_margin=_margin(base),
        readings=MappingProxyType(readings),
    )


def clip_list_sha256(pairs: Sequence[tuple[str, str]]) -> str:
    """Digest of the sorted ``(sample_id, audio_sha256)`` pairs, one ``id\\tsha`` per line."""
    body = "".join(f"{sample_id}\t{digest}\n" for sample_id, digest in sorted(pairs))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Concise summary table: one row per silence class and perturbation."""
    gate = cast(Mapping[str, Any], report["gate"])
    lines = [
        f"# Perturbation invariance ({report['profile']})",
        "",
        f"- Verdict: **{'PASS' if gate['passed'] else 'FAIL'}**",
        f"- Clips: {gate['n_noise_floor']} noise_floor, {gate['n_digital_silence']} "
        f"digital_silence, {len(report['skipped'])} skipped",
        f"- Native >= 44.1 kHz noise_floor clips: {gate['native_high_rate_noise_floor_clips']}",
        f"- clip_list_sha256: `{report['clip_list_sha256']}`",
        "",
        "| class | perturbation | n | max_dp p50 | max_dp p95 | p95 limit | flip rate "
        "| n margin | flip rate (margin) | margin limit |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cls in SILENCE_CLASSES:
        for name, limit in PERTURBATION_LIMITS.items():
            m = cast(Mapping[str, Any], gate[cls][name])
            judged = cls == "noise_floor"
            lines.append(
                f"| {cls} | {name} | {m['n_clips']} | {_fmt(m['max_dp_p50'])} "
                f"| {_fmt(m['max_dp_p95'])} | {limit.max_dp_p95 if judged else 'report only'} "
                f"| {_fmt(m['flip_rate'], 3)} | {m['n_margin']} "
                f"| {_fmt(m['flip_rate_margin'], 3)} "
                f"| {limit.flip_rate_margin if judged else 'report only'} |"
            )
    for heading, items in (("Failures", gate["failures"]), ("Warnings", gate["warnings"])):
        if items:
            lines += ["", f"## {heading}", "", *(f"- {item}" for item in items)]
    return "\n".join(lines) + "\n"


def _load_analyzer(profile: str, model: Path) -> Analyzer:
    from ser.api import UtteranceAnalyzer

    return cast(Analyzer, UtteranceAnalyzer.load(profile=cast(Any, profile), model_path=model))


def run_invariance_gate(
    *,
    manifest: Path,
    model: Path,
    profile: str = "medium",
    onnx_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    min_noise_floor_clips: int = DEFAULT_MIN_NOISE_FLOOR_CLIPS,
    allow_non_dev: bool = False,
    analyzer_factory: AnalyzerFactory | None = None,
) -> dict[str, Any]:
    """Scores every manifest clip and returns the ``ser.perf.invariance/v1`` report."""
    clips = read_manifest(manifest, allow_non_dev=allow_non_dev)
    if onnx_path is not None:
        os.environ["SER_MEDIUM_ONNX_PATH"] = str(onnx_path)
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    factory = analyzer_factory or _load_analyzer
    rows: list[ClipInvarianceRow] = []
    skipped: list[dict[str, Any]] = []
    pairs: list[tuple[str, str]] = []
    with factory(profile, model) as analyzer:
        for clip in clips:
            try:
                data = clip.audio_path.read_bytes()
                raw, rate = sf.read(clip.audio_path, dtype="float32", always_2d=False)
            except (OSError, RuntimeError) as error:
                skipped.append({"sample_id": clip.sample_id, "reason": f"unreadable: {error}"})
                continue
            pairs.append((clip.sample_id, hashlib.sha256(data).hexdigest()))
            scored = score_clip(analyzer, clip.sample_id, np.asarray(raw), int(rate), seed=seed)
            if isinstance(scored, ClipInvarianceRow):
                rows.append(scored)
            else:
                skipped.append(scored)
    gate = evaluate_invariance_rows(rows, min_noise_floor_clips=min_noise_floor_clips)
    return {
        "schema": INVARIANCE_SCHEMA,
        "profile": profile,
        "model": str(model),
        "onnx_path": str(onnx_path) if onnx_path is not None else None,
        "seed": seed,
        "manifest": str(manifest),
        "n_manifest_clips": len(clips),
        "clip_list_sha256": clip_list_sha256(pairs),
        "skipped": skipped,
        "gate": gate,
        "clips": [
            {
                "sample_id": row.sample_id,
                "silence_class": row.silence_class,
                "native_sample_rate": row.native_sample_rate,
                "unperturbed_margin": row.unperturbed_margin,
                "readings": {
                    name: {"max_dp": r.max_dp, "flipped": r.flipped}
                    for name, r in row.readings.items()
                },
            }
            for row in rows
        ],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m perf.invariance", description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--profile", default="medium", choices=("fast", "medium", "accurate"))
    parser.add_argument("--onnx-path", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-noise-floor-clips", type=int, default=DEFAULT_MIN_NOISE_FLOOR_CLIPS)
    parser.add_argument("--allow-non-dev", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None, *, analyzer_factory: AnalyzerFactory | None = None
) -> int:
    """CLI entry point; returns the process exit code."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_:
        return 0 if exit_.code == 0 else 2
    if args.min_noise_floor_clips < 0:
        print("error: --min-noise-floor-clips must be >= 0", file=sys.stderr)
        return 2
    try:
        report = run_invariance_gate(
            manifest=args.manifest,
            model=args.model,
            profile=args.profile,
            onnx_path=args.onnx_path,
            seed=args.seed,
            min_noise_floor_clips=args.min_noise_floor_clips,
            allow_non_dev=args.allow_non_dev,
            analyzer_factory=analyzer_factory,
        )
    except GateUsageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown = render_markdown(report)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
