#!/usr/bin/env python3
"""Evaluate a SER model locally against the owner's own labelled recordings.

Outputs only aggregate counts, rates, confusion tables, and known label names.
Never prints file names, paths, recording ids, row numbers, or raw cell text.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final, Literal
from uuid import uuid4

from ser.api import (
    AnalysisConfig,
    AnalysisError,
    AnalysisIsolation,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    AnalysisModelUnavailableError,
    AnalysisUsageError,
    LanguageHint,
    ProfileName,
    UtteranceAnalyzer,
)

SER_LABELS: Final[tuple[str, ...]] = (
    "angry",
    "calm",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
)
SUPPORTED_LANGUAGES: Final[tuple[LanguageHint, ...]] = ("en", "es", "pt")
SUPPORTED_PROFILES: Final[tuple[ProfileName, ...]] = (
    "fast",
    "medium",
    "accurate",
)
REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset({"recording", "label"})
ENERGY_VALUES: Final[frozenset[str]] = frozenset({"high", "low"})
PLEASANTNESS_VALUES: Final[frozenset[str]] = frozenset({"pleasant", "unpleasant"})
MIN_SCORED_FOR_CONCLUSION: Final[int] = 30
DEFAULT_SEED: Final[int] = 0
DEFAULT_BOOTSTRAP_SAMPLES: Final[int] = 2000
_MAX_WORKER_START_TIMEOUT_S: Final = 86_400.0
STATUS_SCHEMA: Final[str] = "ser.bench.own-recordings/v1"

# Visible mapping from SER's 8 labels to the two coarse axes.
# Labels not mapped to a pole (None) are excluded from that axis's agreement check.
ENERGY_AXIS_MAP: Final[Mapping[str, Literal["high", "low"] | None]] = {
    "angry": "high",
    "calm": "low",
    "disgust": "high",
    "fearful": "high",
    "happy": "high",
    "neutral": "low",
    "sad": "low",
    "surprised": "high",
}

PLEASANTNESS_AXIS_MAP: Final[Mapping[str, Literal["pleasant", "unpleasant"] | None]] = {
    "angry": "unpleasant",
    "calm": "pleasant",
    "disgust": "unpleasant",
    "fearful": "unpleasant",
    "happy": "pleasant",
    "neutral": None,
    "sad": "unpleasant",
    "surprised": None,
}

TEMPLATE_HELP: Final[str] = """\
How to fill scripts/own_recordings_template.csv:
  1. Copy scripts/own_recordings_template.csv to a private local path.
  2. Put one recording per row: a filename relative to --audio-dir or a full path.
  3. Set language to en, es, or pt, or pass --language for rows without a language.
  4. Set label to one of: angry, calm, disgust, fearful, happy, neutral, sad, surprised.
  5. Use label=unsure when you cannot tell; unsure rows are counted and excluded from scoring.
  6. Optionally fill energy with high or low (leave blank to skip).
  7. Optionally fill pleasantness with pleasant or unpleasant (leave blank to skip).
  8. Aim for at least 30 scored rows per language (100 recommended for tighter intervals).
  9. Run this script locally; output contains only aggregate counts, rates, and label names.
 10. Keep the CSV and audio on this machine; never commit them.

Coarse axis mapping from SER's 8 labels:
  energy:
    high: angry, disgust, fearful, happy, surprised
    low:  calm, neutral, sad
  pleasantness:
    pleasant:   calm, happy
    unpleasant: angry, disgust, fearful, sad
    unmapped (excluded from pleasantness agreement): neutral, surprised

Benchmark status export (--status-output):
  Records the profile and lists en, es, and pt. Turns count only recordings that were read and scored.
  A language with no scored turns is not_recorded: 0 if it had rows, null otherwise.
  Invalid sheet rows and unreadable recordings are counted apart; neither enters a statistic.
  A previous export is removed before evaluation; a failed run leaves no new export.
  Use --model and --expected-sha256 to match the benchmark candidate artifact.
"""


@dataclass(frozen=True)
class CsvRow:
    """One validated CSV row ready for local evaluation."""

    recording: str
    language: LanguageHint
    label: str
    energy: str | None
    pleasantness: str | None


@dataclass(frozen=True)
class ScoredPair:
    """One scored owner/model pair without any recording identifier."""

    true_label: str
    pred_label: str
    true_energy: str | None
    true_pleasantness: str | None


@dataclass
class LanguageAccumulator:
    """Aggregate evaluation state for one language."""

    total_rows: int = 0
    unsure_rows: int = 0
    no_reading_rows: int = 0
    no_reading_statuses: Counter[str] | None = None
    scored: list[ScoredPair] | None = None

    def __post_init__(self) -> None:
        if self.no_reading_statuses is None:
            self.no_reading_statuses = Counter()
        if self.scored is None:
            self.scored = []


def _parse_language(raw: str) -> LanguageHint | None:
    cleaned = raw.strip().lower()
    if cleaned == "en":
        return "en"
    if cleaned == "es":
        return "es"
    if cleaned == "pt":
        return "pt"
    return None


def _parse_optional_axis(raw: str | None, allowed: frozenset[str]) -> tuple[bool, str | None]:
    if raw is None:
        return True, None
    cleaned = raw.strip().lower()
    if not cleaned:
        return True, None
    if cleaned in allowed:
        return True, cleaned
    return False, None


def _load_csv(
    csv_path: Path, *, default_language: LanguageHint | None = None
) -> tuple[list[CsvRow], int, set[LanguageHint]]:
    """Reads and validates CSV rows, counting invalid rows without echoing them."""
    valid_labels = frozenset(SER_LABELS) | {"unsure"}
    rows: list[CsvRow] = []
    invalid_rows = 0
    languages_in_sheet: set[LanguageHint] = set()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("missing header")
        normalized_fields = {name.strip().lower() for name in reader.fieldnames if name is not None}
        if not REQUIRED_COLUMNS.issubset(normalized_fields) or (
            default_language is None and "language" not in normalized_fields
        ):
            raise ValueError("missing required columns")

        for raw_row in reader:
            normalized = {
                key.strip().lower(): (value if value is not None else "")
                for key, value in raw_row.items()
                if key is not None
            }
            recording = normalized.get("recording", "").strip()
            raw_language = normalized.get("language", "").strip()
            language = _parse_language(raw_language) if raw_language else default_language
            if language is not None:
                languages_in_sheet.add(language)
            label = normalized.get("label", "").strip().lower()
            energy_ok, energy = _parse_optional_axis(normalized.get("energy"), ENERGY_VALUES)
            pleasant_ok, pleasantness = _parse_optional_axis(
                normalized.get("pleasantness"), PLEASANTNESS_VALUES
            )
            if (
                None in raw_row
                or not recording
                or "\x00" in recording
                or language is None
                or label not in valid_labels
                or not energy_ok
                or not pleasant_ok
            ):
                invalid_rows += 1
                continue
            rows.append(
                CsvRow(
                    recording=recording,
                    language=language,
                    label=label,
                    energy=energy,
                    pleasantness=pleasantness,
                )
            )
    return rows, invalid_rows, languages_in_sheet


def _bootstrap_rate_ci(
    matches: Sequence[bool],
    *,
    seed: int,
    num_samples: int,
) -> tuple[float, float, float]:
    """Computes agreement rate and deterministic percentile 95% bootstrap interval."""
    n = len(matches)
    if n == 0:
        return math.nan, math.nan, math.nan
    hits = [1 if item else 0 for item in matches]
    rate = sum(hits) / n
    rng = random.Random(seed)
    boot_rates: list[float] = []
    for _ in range(num_samples):
        total = 0
        for _ in range(n):
            total += hits[rng.randrange(n)]
        boot_rates.append(total / n)
    boot_rates.sort()
    low_idx = int(0.025 * (num_samples - 1))
    high_idx = int(0.975 * (num_samples - 1))
    return rate, boot_rates[low_idx], boot_rates[high_idx]


def _compute_uar(pairs: Sequence[ScoredPair]) -> float:
    """Computes unweighted average recall over the owner labels present."""
    if not pairs:
        return math.nan
    present_true = sorted({pair.true_label for pair in pairs})
    recalls: list[float] = []
    for label in present_true:
        total = sum(1 for pair in pairs if pair.true_label == label)
        correct = sum(1 for pair in pairs if pair.true_label == label and pair.pred_label == label)
        recalls.append(correct / total)
    return sum(recalls) / len(recalls)


def _format_rate(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    return f"{value * 100:.1f}%"


def _format_confusion_table(pairs: Sequence[ScoredPair]) -> list[str]:
    """Formats a deterministic confusion table over labels present in scored rows."""
    if not pairs:
        return ["  Confusion table: none (0 scored rows)"]
    labels = sorted({pair.true_label for pair in pairs} | {pair.pred_label for pair in pairs})
    counts: Counter[tuple[str, str]] = Counter((pair.true_label, pair.pred_label) for pair in pairs)
    col_width = max(len("true\\pred"), *(len(label) for label in labels)) + 2
    header = (
        "  " + "true\\pred".ljust(col_width) + "".join(label.rjust(col_width) for label in labels)
    )
    lines = ["  Confusion table (rows=owner, cols=model):", header]
    for true_label in labels:
        row_cells = "".join(
            str(counts[(true_label, pred_label)]).rjust(col_width) for pred_label in labels
        )
        lines.append("  " + true_label.ljust(col_width) + row_cells)
    return lines


def _format_coarse_axis(
    pairs: Sequence[ScoredPair],
    *,
    axis_name: str,
    axis_map: Mapping[str, str | None],
    true_getter: Literal["energy", "pleasantness"],
) -> str:
    """Computes agreement on one coarse axis where both owner and model map to a pole."""
    compared = 0
    matched = 0
    unmapped_model = 0
    for pair in pairs:
        true_val = pair.true_energy if true_getter == "energy" else pair.true_pleasantness
        if true_val is None:
            continue
        pred_val = axis_map.get(pair.pred_label)
        if pred_val is None:
            unmapped_model += 1
            continue
        compared += 1
        if pred_val == true_val:
            matched += 1
    if compared == 0:
        return f"  Coarse {axis_name} agreement: n/a (0 comparable rows, {unmapped_model} unmapped model predictions)"
    rate = matched / compared
    return (
        f"  Coarse {axis_name} agreement: {_format_rate(rate)} "
        f"({matched}/{compared}, {unmapped_model} unmapped model predictions)"
    )


def _format_report(
    *,
    profile: ProfileName,
    model_id: str,
    invalid_sheet_rows: int,
    unreadable_recordings: int,
    accumulators: Mapping[LanguageHint, LanguageAccumulator],
    seed: int,
    bootstrap_samples: int,
) -> str:
    """Formats the privacy-safe evaluation report."""
    lines = [
        "Own-Recordings Evaluation Report",
        f"Profile: {profile}",
        f"Model ID: {model_id}",
        f"Invalid sheet rows: {invalid_sheet_rows}",
        f"Unreadable recordings: {unreadable_recordings}",
    ]
    languages_present: list[LanguageHint] = [
        lang for lang in SUPPORTED_LANGUAGES if lang in accumulators
    ]
    for lang_index, language in enumerate(languages_present):
        acc = accumulators[language]
        scored = acc.scored if acc.scored is not None else []
        no_reading_statuses = (
            acc.no_reading_statuses if acc.no_reading_statuses is not None else Counter()
        )
        evaluated = len(scored) + acc.no_reading_rows
        no_reading_share = (acc.no_reading_rows / evaluated) if evaluated > 0 else math.nan

        matches = [pair.true_label == pair.pred_label for pair in scored]
        agreement, ci_low, ci_high = _bootstrap_rate_ci(
            matches,
            seed=seed + lang_index,
            num_samples=bootstrap_samples,
        )
        uar = _compute_uar(scored)

        lines.append("")
        lines.append(f"Language: {language}")
        lines.append(
            f"  Counts: total={acc.total_rows}, scored: {len(scored)}, "
            f"unsure: {acc.unsure_rows}, no_reading: {acc.no_reading_rows}"
        )
        if len(scored) < MIN_SCORED_FOR_CONCLUSION:
            lines.append("  Notice: too few to conclude")
        if scored:
            lines.append(
                f"  Agreement: {_format_rate(agreement)} "
                f"(95% bootstrap CI: {_format_rate(ci_low)} - {_format_rate(ci_high)})"
            )
            lines.append(f"  UAR (over labels present): {_format_rate(uar)}")
        else:
            lines.append("  Agreement: n/a")
            lines.append("  UAR (over labels present): n/a")
        lines.append(
            f"  No-reading share: {_format_rate(no_reading_share)} "
            f"({acc.no_reading_rows}/{evaluated})"
        )
        if no_reading_statuses:
            status_parts = ", ".join(
                f"{status}={no_reading_statuses[status]}" for status in sorted(no_reading_statuses)
            )
            lines.append(f"  No-reading statuses: {status_parts}")
        lines.append(
            _format_coarse_axis(
                scored,
                axis_name="energy",
                axis_map=ENERGY_AXIS_MAP,
                true_getter="energy",
            )
        )
        lines.append(
            _format_coarse_axis(
                scored,
                axis_name="pleasantness",
                axis_map=PLEASANTNESS_AXIS_MAP,
                true_getter="pleasantness",
            )
        )
        lines.extend(_format_confusion_table(scored))

    return "\n".join(lines) + "\n"


def _format_status(
    accumulators: Mapping[LanguageHint, LanguageAccumulator],
    languages_in_sheet: set[LanguageHint],
    *,
    profile: ProfileName,
) -> str:
    languages = []
    for language in SUPPORTED_LANGUAGES:
        acc = accumulators.get(language)
        turns = len(acc.scored or ()) if acc is not None else 0
        languages.append(
            {
                "language": language,
                "status": "recorded" if turns else "not_recorded",
                "turns": turns if language in languages_in_sheet else None,
            }
        )
    return json.dumps({"schema": STATUS_SCHEMA, "profile": profile, "languages": languages}) + "\n"


def _status_temp_prefix(path: Path) -> str:
    destination = sha256(os.fsencode(path.name)).hexdigest()
    return f".own-recordings-status.{destination}."


def _clear_status(path: Path | None) -> bool:
    if path is None:
        return True
    try:
        path.lstat()
    except FileNotFoundError:
        pass
    except OSError:
        return False
    else:
        try:
            if not path.is_file():
                return False
            with path.open("rb") as handle:
                # A kit export has at most three short entries. Do not read or delete an input file.
                previous = json.loads(handle.read(4096))
            if not isinstance(previous, dict) or previous.get("schema") != STATUS_SCHEMA:
                return False
            path.unlink()
        except (OSError, ValueError):
            return False
    try:
        for staged in path.parent.glob(f"{_status_temp_prefix(path)}{'[0-9a-f]' * 32}.tmp"):
            staged.unlink(missing_ok=True)
    except OSError:
        return False
    return True


def _write_status(path: Path, status: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f"{_status_temp_prefix(path)}{uuid4().hex}.tmp")
    descriptor = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(status)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _build_status_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--status-output",
        type=Path,
        help="Optional JSON path for the benchmark's --own-recordings input.",
    )
    return parser


def _worker_start_timeout(value: str) -> float:
    try:
        seconds = float(value)
        if 0 < seconds <= _MAX_WORKER_START_TIMEOUT_S:
            return seconds
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(
        "--worker-start-timeout takes seconds above 0 and at most"
        f" {_MAX_WORKER_START_TIMEOUT_S:g}"
    )


def _build_parser(status_parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="own_recordings_eval.py",
        description="Evaluate a SER model locally against private owner-labelled recordings.",
        epilog=TEMPLATE_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        parents=[status_parser],
    )
    parser.add_argument("--csv", required=True, type=Path, help="Path to the local labels CSV.")
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Required base directory for relative recording paths in the CSV.",
    )
    parser.add_argument(
        "--profile",
        choices=SUPPORTED_PROFILES,
        default="fast",
        help="SER profile to load (default: fast).",
    )
    parser.add_argument(
        "--language",
        choices=SUPPORTED_LANGUAGES,
        metavar="CODE",
        help="Default language hint for rows without one (en, es, or pt).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional explicit path to the model artifact.",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 digest for the model artifact.",
    )
    parser.add_argument(
        "--allow-legacy-baseline",
        action="store_true",
        help="Allow loading a legacy baseline model artifact.",
    )
    parser.add_argument(
        "--isolation",
        choices=("worker", "inline"),
        default="worker",
        help="Analysis isolation mode (default: worker).",
    )
    parser.add_argument(
        "--worker-start-timeout",
        type=_worker_start_timeout,
        default=AnalysisConfig().worker_start_timeout_s,
        metavar="SECONDS",
        help=(
            "Time the analysis worker may take to start; a first start compiles the feature"
            " code and can take longer on a busy machine (default: %(default)s;"
            f" at most {_MAX_WORKER_START_TIMEOUT_S:g})"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for deterministic bootstrap intervals (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help=f"Number of bootstrap resamples per language (default: {DEFAULT_BOOTSTRAP_SAMPLES}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the aggregate report (also printed to stdout).",
    )
    return parser


def _error_exit(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    status_parser = _build_status_parser()
    parser = _build_parser(status_parser)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code != 0:
            status_args, _ = status_parser.parse_known_args(argv)
            if not _clear_status(status_args.status_output):
                _error_exit("could not clear the benchmark status file.")
        raise

    if not _clear_status(args.status_output):
        return _error_exit("could not clear the benchmark status file.")
    if args.audio_dir is None:
        return _error_exit("--audio-dir is required.")
    if args.status_output is not None and args.output is not None:
        try:
            same_destination = args.status_output.resolve() == args.output.resolve()
        except (OSError, RuntimeError):
            return _error_exit("could not resolve the output destinations.")
        if same_destination:
            return _error_exit("--output and --status-output must be different.")
    if args.bootstrap_samples < 1:
        return _error_exit("bootstrap-samples must be at least 1.")

    try:
        rows, invalid_sheet_rows, languages_in_sheet = _load_csv(
            args.csv, default_language=args.language
        )
    except OSError:
        return _error_exit("could not read the input CSV.")
    except (ValueError, csv.Error):
        columns = "recording, language, label" if args.language is None else "recording, label"
        return _error_exit(f"input CSV is unreadable or missing required columns ({columns}).")
    if not any(row.label != "unsure" for row in rows):
        return _error_exit("no labelled turns to evaluate.")

    profile: ProfileName = args.profile
    isolation: AnalysisIsolation = args.isolation
    config = AnalysisConfig(isolation=isolation, worker_start_timeout_s=args.worker_start_timeout)

    try:
        analyzer = UtteranceAnalyzer.load(
            profile=profile,
            model_path=args.model,
            expected_sha256=args.expected_sha256,
            allow_legacy_baseline=args.allow_legacy_baseline,
            config=config,
        )
    except AnalysisModelUnavailableError:
        return _error_exit("model file is unavailable for the requested profile.")
    except AnalysisModelNotConformingError:
        return _error_exit(
            "model is a legacy baseline; pass --allow-legacy-baseline to evaluate it."
        )
    except AnalysisModelLoadError:
        return _error_exit("model could not be loaded or verified.")
    except AnalysisUsageError:
        return _error_exit("invalid analysis configuration or profile.")
    except AnalysisError:
        return _error_exit("analysis subsystem failed during model load.")

    accumulators: dict[LanguageHint, LanguageAccumulator] = {}
    read_any = False
    unreadable_recordings = 0
    with analyzer:
        model_id = analyzer.model_manifest.identity.model_id
        for row in rows:
            if row.label == "unsure":
                acc = accumulators.setdefault(row.language, LanguageAccumulator())
                acc.total_rows += 1
                acc.unsure_rows += 1
                continue
            audio_path = args.audio_dir / row.recording
            record = analyzer.analyze(audio_path, language=row.language)
            status = record["status"]
            if status == "unreadable":
                unreadable_recordings += 1
                continue
            acc = accumulators.setdefault(row.language, LanguageAccumulator())
            acc.total_rows += 1
            if (
                status not in ("timeout", "model_error")
                or record["audio"]["duration_s"] is not None
            ):
                read_any = True
            top_label = record["top_label"]
            if status != "ok" or top_label is None:
                acc.no_reading_rows += 1
                assert acc.no_reading_statuses is not None
                acc.no_reading_statuses[status] += 1
                continue
            assert acc.scored is not None
            acc.scored.append(
                ScoredPair(
                    true_label=row.label,
                    pred_label=top_label,
                    true_energy=row.energy,
                    true_pleasantness=row.pleasantness,
                )
            )

    if not read_any:
        return _error_exit(
            f"no recordings could be read (unreadable recordings: {unreadable_recordings})."
        )

    report = _format_report(
        profile=profile,
        model_id=model_id,
        invalid_sheet_rows=invalid_sheet_rows,
        unreadable_recordings=unreadable_recordings,
        accumulators=accumulators,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
    )

    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report, encoding="utf-8")
        except OSError:
            return _error_exit("could not write the output report.")

    try:
        print(report, end="", flush=True)
    except OSError:
        if sys.stdout is sys.__stdout__:
            # Prevent Python from retrying the failed flush at shutdown and exiting 120.
            sys.stdout = None
        return _error_exit("could not write the report to stdout.")

    if args.status_output is not None:
        try:
            _write_status(
                args.status_output,
                _format_status(accumulators, languages_in_sheet, profile=profile),
            )
        except OSError:
            return _error_exit("could not write the benchmark status file.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
