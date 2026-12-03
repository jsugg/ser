"""Batch CLI over the public utterance analyzer.

The analyzer comes from one internal load entry, which prints the legacy model notice
as one command line instead of raising it as a warning.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import secrets
import shutil
import stat
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal, Never, cast, get_args

from ser._internal.analysis.analyzer import load as load_reporting_legacy_notice
from ser._internal.analysis.artifact import _ModelRefused
from ser._internal.analysis.errors import AnalysisFeatureVersionError, backend_extra_message
from ser._internal.analysis.worker import START_TIMEOUT_MESSAGE
from ser.api import (
    UTTERANCE_SCHEMA_VERSION,
    AnalysisConfig,
    AnalysisError,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    AnalysisModelUnavailableError,
    UtteranceRecord,
    UtteranceStatus,
)
from ser.config import AppConfig
from ser.runtime.contracts import MAX_WORKER_START_TIMEOUT_S, LanguageHint
from ser.runtime.schema import _NO_READING_STATUSES

_CHUNK_ROWS = 32
_STAGING_MARKER = ".ser-batch-"
_STAGING_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789_"
_STAGING_LENGTH = 8
_STAGING_NAME = re.compile(
    rf"\.(.+){re.escape(_STAGING_MARKER)}[{_STAGING_ALPHABET}]{{{_STAGING_LENGTH}}}", re.DOTALL
)
_LANGUAGES = get_args(LanguageHint.__value__)
_STATUSES = get_args(UtteranceStatus.__value__)
_LANGUAGE_MISMATCH = "The existing output was written with another language hint."
_PROFILE_MISMATCH = "The existing output was written with another profile."
_TIMEOUT_REFUSAL = (
    f"--worker-start-timeout takes seconds above 0 and at most {MAX_WORKER_START_TIMEOUT_S:g}"
)


class _InvalidBatch(ValueError):
    """A batch contract violation with a content-free diagnostic."""


class _BatchParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse can embed unrecognized arguments and invalid values in message.
        if message == f"argument --worker-start-timeout: {_TIMEOUT_REFUSAL}":
            super().error(f"{_TIMEOUT_REFUSAL} (see ser analyze --help)")
        super().error("invalid arguments (see ser analyze --help)")


class _BatchArgs(argparse.Namespace):
    manifest: Path | None
    directory: Path | None
    out: Path
    model: Path | None
    profile: Literal["fast", "medium", "accurate"]
    language: LanguageHint | None
    allow_legacy_baseline: bool
    threads: int
    worker_start_timeout: float
    progress: bool
    summary: bool
    summary_out: Path | None


@dataclass(frozen=True)
class _InputRow:
    id: str
    path: Path
    language: LanguageHint | None


@dataclass(frozen=True)
class _Checkpoint:
    statuses: Counter[str]
    model_sha256: str | None
    ok_indices: list[int]


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _positive_seconds(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(_TIMEOUT_REFUSAL) from None
    if not 0 < number <= MAX_WORKER_START_TIMEOUT_S:
        raise argparse.ArgumentTypeError(_TIMEOUT_REFUSAL)
    return number


def _parser() -> _BatchParser:
    parser = _BatchParser(
        prog="ser analyze",
        description="Analyze stored recordings and resume from a JSONL checkpoint.",
        allow_abbrev=False,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--manifest", type=Path, help="UTF-8 JSONL manifest with id and path fields"
    )
    source.add_argument("--dir", dest="directory", type=Path, help="Directory of WAV recordings")
    parser.add_argument(
        "--out", type=Path, required=True, help="Output JSONL path in a separate directory"
    )
    parser.add_argument(
        "--language",
        choices=_LANGUAGES,
        help="Language hint for every recording without its own (en, es or pt)",
    )
    parser.add_argument(
        "--profile",
        choices=("fast", "medium", "accurate"),
        default="fast",
        help="Analysis profile (default: %(default)s)",
    )
    parser.add_argument("--model", type=Path, help="Override the profile's configured model")
    parser.add_argument(
        "--allow-legacy-baseline", action="store_true", help="Allow a trusted legacy model"
    )
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=AnalysisConfig().max_threads,
        help="Maximum native threads in the analysis worker (default: %(default)s)",
    )
    parser.add_argument(
        "--worker-start-timeout",
        type=_positive_seconds,
        default=AnalysisConfig().worker_start_timeout_s,
        metavar="SECONDS",
        help=(
            "Time the analysis worker may take to start; a first start compiles the feature"
            " code and can take longer on a busy machine (default: %(default)s;"
            f" at most {MAX_WORKER_START_TIMEOUT_S:g})"
        ),
    )
    parser.add_argument(
        "--progress", action="store_true", help="Report count-only progress to stderr"
    )
    parser.add_argument("--summary", action="store_true", help="Report final JSON counts to stderr")
    parser.add_argument("--summary-out", type=Path, help="Write a machine-readable batch summary")
    return parser


def _object(value: object) -> dict[str, object] | None:
    return cast(dict[str, object], value) if isinstance(value, dict) else None


def _reject_json_constant(_: str) -> Never:
    raise ValueError("Non-JSON numeric literal.")


def _json_object(line: bytes) -> dict[str, object] | None:
    try:
        return _object(json.loads(line.decode("utf-8"), parse_constant=_reject_json_constant))
    except (ValueError, RecursionError):
        return None


def _manifest_rows(manifest: Path, default_language: LanguageHint | None) -> list[_InputRow]:
    if not manifest.is_file():
        raise _InvalidBatch("The manifest must be a regular file.")
    rows: list[_InputRow] = []
    seen: set[str] = set()
    with manifest.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            entry = _json_object(line)
            if entry is None:
                raise _InvalidBatch(f"Invalid manifest row {number}.")
            row_id, path = entry.get("id"), entry.get("path")
            if not isinstance(row_id, str) or not isinstance(path, str) or not path or "\0" in path:
                raise _InvalidBatch(f"Invalid manifest row {number}.")
            try:
                os.fsencode(path)
            except UnicodeError:
                raise _InvalidBatch(f"Invalid path in manifest row {number}.") from None
            if row_id in seen:
                raise _InvalidBatch(f"Duplicate ID in manifest row {number}.")
            language = entry.get("language")
            if language is not None and language not in _LANGUAGES:
                raise _InvalidBatch(f"Invalid manifest row {number}.")
            seen.add(row_id)
            hint = default_language if language is None else cast(LanguageHint, language)
            rows.append(_InputRow(row_id, manifest.parent / path, hint))
    return rows


def _inputs(args: _BatchArgs) -> tuple[list[_InputRow], Path]:
    if args.manifest is not None:
        rows = _manifest_rows(args.manifest, args.language)
    else:
        assert args.directory is not None
        if not args.directory.is_dir():
            raise _InvalidBatch("--dir must name an existing directory.")
        rows = [
            _InputRow(path.name, path, args.language)
            for path in sorted(args.directory.iterdir())
            if path.suffix.lower() == ".wav" and path.is_file()
        ]

    if not args.out.parent.is_dir():
        raise _InvalidBatch("The output directory must exist and be a directory.")
    parent = Path(os.path.realpath(args.out.parent, strict=True))
    out = parent / args.out.name
    folded_name = out.name.lower()
    if _STAGING_NAME.fullmatch(folded_name) or re.fullmatch(r"\..+\.lock", folded_name, re.DOTALL):
        raise _InvalidBatch("The output name is reserved.")
    if out.is_symlink() or any(
        path is not None and Path(os.path.realpath(path)) == out
        for path in (args.manifest, args.model)
    ):
        raise _InvalidBatch("The output must not alias an input or be a symbolic link.")
    if out.exists() and not out.is_file():
        raise _InvalidBatch("The existing output must be a regular file.")
    if (
        args.directory is not None
        and Path(os.path.realpath(args.directory)) == parent
        or any(
            parent
            in (Path(os.path.realpath(row.path.parent)), Path(os.path.realpath(row.path)).parent)
            for row in rows
        )
    ):
        raise _InvalidBatch("The output must not be in an input audio directory.")
    return rows, out


def _read_checkpoint(out: Path, rows: list[_InputRow], profile: str) -> _Checkpoint | None:
    try:
        stream = out.open("rb")
    except FileNotFoundError:
        return None

    digest: str | None = None
    counts: Counter[str] = Counter()
    ok_indices: list[int] = []
    language_mismatch = profile_mismatch = False
    with stream:
        for index, line in enumerate(stream):
            entry = _json_object(line) if line.endswith(b"\n") else None
            if (
                entry is None
                or entry.keys() - {"profile"} != {"id", "record"}
                or ("profile" in entry and entry["profile"] not in ("medium", "accurate"))
                or index >= len(rows)
                or entry["id"] != rows[index].id
            ):
                raise _InvalidBatch("The existing output is not an ordered input prefix.")
            if entry.get("profile", "fast") != profile:
                profile_mismatch = True
            record = _object(entry["record"])
            if (
                record is None
                or record.keys() - UtteranceRecord.__optional_keys__
                != UtteranceRecord.__required_keys__
                or record["schema_version"] != UTTERANCE_SCHEMA_VERSION
            ):
                raise _InvalidBatch("The existing output contains an invalid utterance record.")
            status, sha256 = record["status"], record["model_sha256"]
            if (
                not isinstance(status, str)
                or status not in _STATUSES
                or ("unaccepted_model_output" in record) != (status in _NO_READING_STATUSES)
                or not isinstance(sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", sha256) is None
                or (digest is not None and digest != sha256)
            ):
                raise _InvalidBatch(
                    "The existing output contains an invalid status or model digest."
                )
            hint = rows[index].language
            if status in _NO_READING_STATUSES:
                withheld = _object(record["unaccepted_model_output"])
                if withheld is None or "language" not in withheld or withheld["language"] != hint:
                    language_mismatch = True
            elif status == "ok":
                ok_indices.append(index)
                if record["proven_language_set_id"] is not None and hint is None:
                    language_mismatch = True
            digest = sha256
            counts[status] += 1
    if profile_mismatch:
        raise _InvalidBatch(_PROFILE_MISMATCH)
    if language_mismatch:
        raise _InvalidBatch(_LANGUAGE_MISMATCH)
    return _Checkpoint(counts, digest, ok_indices)


@contextmanager
def _output_lock(out: Path) -> Iterator[bool]:
    try:
        import fcntl
    except ImportError:
        yield False
        return

    lock = out.with_name(f".{out.name}.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise _InvalidBatch("The output lock is a symbolic link.") from None
        raise
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise _InvalidBatch("Another batch owns the output lock.") from None
        yield True
    finally:
        os.close(fd)


def _remove_stale_staging(out: Path) -> None:
    with os.scandir(out.parent) as entries:
        for entry in entries:
            match = _STAGING_NAME.fullmatch(entry.name)
            if (
                match
                and match[1] == out.name
                and stat.S_ISREG(entry.stat(follow_symlinks=False).st_mode)
            ):
                os.unlink(entry.path)


@contextmanager
def _staging_file(out: Path) -> Iterator[tuple[Path, BinaryIO]]:
    while True:
        suffix = "".join(secrets.choice(_STAGING_ALPHABET) for _ in range(_STAGING_LENGTH))
        path = out.with_name(f".{out.name}{_STAGING_MARKER}{suffix}")
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        break
    try:
        with os.fdopen(fd, "wb") as stream:
            yield path, stream
    finally:
        path.unlink(missing_ok=True)


def _publish(out: Path, lines: list[bytes], *, has_checkpoint: bool) -> None:
    with _staging_file(out) as (staging, stream):
        mode = 0o600
        if has_checkpoint:
            with out.open("rb") as previous:
                mode = stat.S_IMODE(os.fstat(previous.fileno()).st_mode)
                shutil.copyfileobj(previous, stream)
        stream.writelines(lines)
        stream.flush()
        if hasattr(os, "fchmod"):
            os.fchmod(stream.fileno(), mode)
        elif has_checkpoint:
            os.chmod(staging, mode)
        os.fsync(stream.fileno())
        stream.close()
        os.replace(staging, out)


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _write_summary(path: Path, out: Path) -> None:
    statuses: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    confidences: list[float] = []
    timings: list[float] = []
    provenance: dict[str, object] | None = None
    total_rows = 0
    with out.open("rb") as stream:
        for line in stream:
            entry = _json_object(line)
            if entry is None:
                raise OSError("invalid completed output")
            record = _object(entry.get("record"))
            if record is None:
                raise OSError("invalid completed output")
            total_rows += 1
            status = cast(str, record["status"])
            statuses[status] += 1
            if provenance is None:
                provenance = {
                    key: record.get(key)
                    for key in ("ser_version", "model_id", "model_sha256", "label_set_id")
                }
            if status == "ok":
                label = record.get("top_label")
                confidence = record.get("confidence")
                if isinstance(label, str):
                    labels[label] += 1
                if isinstance(confidence, (int, float)):
                    confidences.append(float(confidence))
            timing = _object(record.get("timing_ms"))
            if timing is not None and all(
                isinstance(timing.get(key), (int, float)) for key in ("features", "predict")
            ):
                timings.append(
                    float(cast(int | float, timing["features"]))
                    + float(cast(int | float, timing["predict"]))
                )
    confidence_summary = (
        None
        if not confidences
        else {
            "min": min(confidences),
            "p50": _percentile(confidences, 0.5),
            "p95": _percentile(confidences, 0.95),
            "max": max(confidences),
        }
    )
    timing_summary = (
        None
        if not timings
        else {
            "total_p50": _percentile(timings, 0.5),
            "total_p95": _percentile(timings, 0.95),
            "total_max": max(timings),
        }
    )
    summary = {
        "schema_version": "ser.batch.summary/v1",
        **(
            provenance
            or {"ser_version": None, "model_id": None, "model_sha256": None, "label_set_id": None}
        ),
        "total_rows": total_rows,
        "status_counts": dict(sorted(statuses.items())),
        "label_counts": dict(sorted(labels.items())),
        "confidence": confidence_summary,
        "timing_ms": timing_summary,
    }
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(summary, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _run(args: _BatchArgs, settings: AppConfig) -> None:
    rows, out = _inputs(args)
    summary_path: Path | None = None
    if args.summary_out is not None:
        summary_path = args.summary_out
        if not summary_path.parent.is_dir() or summary_path.is_symlink():
            raise _InvalidBatch(
                "The summary output must be a regular path in an existing directory."
            )
        summary_path = Path(os.path.realpath(summary_path.parent, strict=True)) / summary_path.name
        if summary_path == out or summary_path.exists() and not summary_path.is_file():
            raise _InvalidBatch("The summary output must be separate from the JSONL output.")
    with _output_lock(out) as locked:
        if locked:
            _remove_stale_staging(out)
        _run_batch(args, settings, rows, out)
        if summary_path is not None:
            _write_summary(summary_path, out)


def _print_notice(notice: str) -> None:
    print(f"ser analyze: {notice}", file=sys.stderr, flush=True)


def _run_batch(args: _BatchArgs, settings: AppConfig, rows: list[_InputRow], out: Path) -> None:
    checkpoint = _read_checkpoint(out, rows, args.profile)
    with _staging_file(out):
        pass
    counts = checkpoint.statuses if checkpoint is not None else Counter()
    skipped = counts.total()
    has_checkpoint = checkpoint is not None
    if skipped < len(rows):
        loaded = load_reporting_legacy_notice(
            legacy_notice=_print_notice,
            profile=args.profile,
            model_path=args.model,
            expected_sha256=checkpoint.model_sha256 if checkpoint is not None else None,
            allow_legacy_baseline=args.allow_legacy_baseline,
            config=AnalysisConfig(
                max_threads=args.threads, worker_start_timeout_s=args.worker_start_timeout
            ),
            settings=settings,
        )
        with loaded as analyzer:
            proven_languages = analyzer.model_manifest.proven_languages
            if (
                checkpoint is not None
                and proven_languages is not None
                and any(
                    rows[index].language not in proven_languages for index in checkpoint.ok_indices
                )
            ):
                raise _InvalidBatch(_LANGUAGE_MISMATCH)
            chunk: list[bytes] = []
            for index in range(skipped, len(rows)):
                row = rows[index]
                record = analyzer.analyze(row.path, language=row.language)
                counts[record["status"]] += 1
                tag = {} if args.profile == "fast" else {"profile": args.profile}
                line = json.dumps({"id": row.id, **tag, "record": record}, allow_nan=False)
                chunk.append(line.encode("ascii") + b"\n")
                if len(chunk) == _CHUNK_ROWS or index + 1 == len(rows):
                    _publish(out, chunk, has_checkpoint=has_checkpoint)
                    has_checkpoint = True
                    chunk.clear()
                if args.progress:
                    print(f"Analyzed {index + 1}/{len(rows)}", file=sys.stderr, flush=True)
    elif not has_checkpoint:
        _publish(out, [], has_checkpoint=False)

    if args.summary:
        summary = {
            "read": len(rows),
            "analyzed": len(rows) - skipped,
            "skipped": skipped,
            "statuses": counts,
        }
        print(json.dumps(summary, sort_keys=True), file=sys.stderr)


def run_analyze_command(argv: Sequence[str], *, settings: AppConfig) -> int:
    """Runs batch analysis with diagnostics that never echo caller content."""
    args = _parser().parse_args(argv, namespace=_BatchArgs())
    try:
        _run(args, settings)
    except _InvalidBatch as error:
        print(f"ser analyze: {error}", file=sys.stderr)
        return 2
    except (
        AnalysisFeatureVersionError,
        AnalysisModelNotConformingError,
        AnalysisModelUnavailableError,
        _ModelRefused,
    ) as error:
        print(f"ser: error: {error}", file=sys.stderr)
        return 2
    except AnalysisError as error:
        if args.profile != "fast" and str(error) == backend_extra_message(args.profile):
            print(f"ser: error: {error}", file=sys.stderr)
            return 2
        if isinstance(error, AnalysisModelLoadError) and str(error) == START_TIMEOUT_MESSAGE:
            print(
                "ser analyze: the analysis worker did not start within"
                f" {repr(args.worker_start_timeout).removesuffix('.0')} s;"
                " raise --worker-start-timeout.",
                file=sys.stderr,
            )
        else:
            print(
                "ser analyze: analysis could not complete; check the model and settings.",
                file=sys.stderr,
            )
        return 1
    except (OSError, UnicodeError):
        print("ser analyze: batch input or output I/O failed.", file=sys.stderr)
        return 1
    return 0
