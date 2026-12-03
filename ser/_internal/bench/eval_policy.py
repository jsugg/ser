"""Evaluate the public readings of one safe model on a benchmark split."""

from __future__ import annotations

import io
import os
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from typing import TypedDict, cast

from ser._internal.analysis.artifact import read_model_file
from ser._internal.bench.audit import run_audit
from ser._internal.bench.bundle import LoadedBundle, audio_bytes, load_bundle, row_for
from ser._internal.bench.canonical_json import dumps_document, format_decimal, sha256_hex
from ser._internal.bench.contracts import TARGET_SAMPLE_RATE_HZ, SplitLedgerEntry
from ser._internal.bench.errors import (
    AudioIdentityError,
    AuditFailedError,
    BenchError,
    OutputExistsError,
)
from ser._internal.bench.files import staged_output, write_files
from ser._internal.bench.preprocess import (
    check_environment,
    decode_mono,
    pcm16k_sha256,
    resample_16k,
)
from ser._internal.bench.run import call_samples
from ser._internal.bench.scoring import RowScore, compute_metrics, tally
from ser._internal.models.artifact_safe import verify_artifact
from ser.api import AnalysisConfig, AnalysisError, LanguageHint, UtteranceAnalyzer
from ser.runtime.schema import UtteranceRecord


class PolicyMetrics(TypedDict):
    total: int
    kept: int
    coverage: str | None
    withheld_by_status: dict[str, int]
    selective_accuracy: str | None
    selective_uar: str | None
    selective_macro_f1: str | None
    ece: str | None


def summarize(kept: Sequence[RowScore], withheld: Mapping[str, int]) -> PolicyMetrics:
    labels = sorted(
        {row.true_label for row in kept}
        | {row.prediction for row in kept if row.prediction is not None}
    )
    metrics = compute_metrics(tally(kept, labels), labels)
    total = len(kept) + sum(withheld.values())
    return {
        "total": total,
        "kept": len(kept),
        "coverage": format_decimal(Fraction(len(kept), total)) if total else None,
        "withheld_by_status": dict(sorted(withheld.items())),
        "selective_accuracy": format_decimal(metrics.accuracy) if metrics else None,
        "selective_uar": format_decimal(metrics.uar) if metrics else None,
        "selective_macro_f1": format_decimal(metrics.macro_f1) if metrics else None,
        "ece": format_decimal(metrics.ece) if metrics and metrics.ece is not None else None,
    }


def _load(model: Path, config: AnalysisConfig) -> UtteranceAnalyzer:
    try:
        data = read_model_file(model)
        profile = verify_artifact(data).profile
        return UtteranceAnalyzer.load(
            profile=profile, model_path=model, expected_sha256=sha256_hex(data), config=config
        )
    except (AnalysisError, ValueError):
        raise BenchError("model_load_failed") from None


def _observe(
    analyzer: UtteranceAnalyzer, bundle: LoadedBundle, entry: SplitLedgerEntry
) -> UtteranceRecord:
    preprocessing = bundle.manifest["preprocessing"]
    row = row_for(bundle, entry["dataset"], entry["sample_id"])
    data = audio_bytes(bundle, row)
    try:
        native = decode_mono(io.BytesIO(data), row["segment"], preprocessing["decoder"])
        samples = resample_16k(native, preprocessing["resampler"])
    except ValueError:
        raise AudioIdentityError() from None
    if (
        native.sample_rate_hz != row["native_sample_rate_hz"]
        or pcm16k_sha256(samples) != entry["audio_sha256"]
    ):
        raise AudioIdentityError()
    try:
        return analyzer.analyze(
            call_samples(samples),
            sample_rate_hz=TARGET_SAMPLE_RATE_HZ,
            language=cast(LanguageHint, entry["language"]),
        )
    except AnalysisError:
        raise BenchError("analysis_failed") from None


def _markdown(
    bundle_id: str,
    split: str,
    digest: str,
    datasets: Mapping[str, PolicyMetrics],
    pooled: PolicyMetrics,
) -> bytes:
    lines = [
        "# Reading policy evaluation",
        "",
        f"Bundle `{bundle_id}` · split `{split}` · model SHA-256 `{digest}`",
        "",
        "| Dataset | Total | Kept | Coverage | Selective UAR | Selective accuracy | Selective macro-F1 | ECE | Withheld by status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, metrics in [*datasets.items(), ("Pooled", pooled)]:
        withheld = ", ".join(
            f"{status} ({n})" for status, n in metrics["withheld_by_status"].items()
        )
        cells = (
            name,
            metrics["total"],
            metrics["kept"],
            metrics["coverage"],
            metrics["selective_uar"],
            metrics["selective_accuracy"],
            metrics["selective_macro_f1"],
            metrics["ece"],
            withheld or "None",
        )
        lines.append(
            "| " + " | ".join("n/a" if value is None else str(value) for value in cells) + " |"
        )
    return ("\n".join(lines) + "\n").encode()


def _check_output(out: Path, force: bool) -> None:
    if out.name in ("", ".", ".."):
        raise BenchError("output_unwritable")
    try:
        if os.path.lexists(out.with_name(out.name + ".incomplete")):
            raise OutputExistsError()
        if os.path.lexists(out):
            if out.is_symlink() or not out.is_dir():
                raise BenchError("output_unwritable")
            if not force and any(out.iterdir()):
                raise OutputExistsError()
    except OSError:
        raise BenchError("output_unwritable") from None


def write_reports(out: Path, files: Mapping[str, bytes], *, force: bool) -> None:
    _check_output(out, force)
    if not out.exists():
        with staged_output(out) as staging:
            write_files(staging, files)
        return
    staging = out.with_name(out.name + ".incomplete")
    try:
        staging.mkdir()
    except FileExistsError:
        raise OutputExistsError() from None
    except OSError:
        raise BenchError("output_unwritable") from None
    published_directory = False
    try:
        write_files(staging, files)
        empty = not any(out.iterdir())
        if empty and os.name != "nt":
            staging.replace(out)
            published_directory = True
            return
        if not empty and not force:
            raise OutputExistsError()
        with ExitStack() as rollback:
            for name in files:
                target = out / name
                if os.path.lexists(target):
                    if not target.is_file() or target.is_symlink():
                        raise BenchError("output_unwritable")
                    backup = staging / (name + ".previous")
                    shutil.copy2(target, backup)
                    (staging / name).replace(target)
                    rollback.callback(backup.replace, target)
                else:
                    (staging / name).replace(target)
                    rollback.callback(target.unlink)
            rollback.pop_all()
    except OSError:
        raise BenchError("output_unwritable") from None
    finally:
        if not published_directory:
            shutil.rmtree(staging)


def eval_policy(bundle_path: Path, model: Path, out: Path, *, split: str, force: bool) -> str:
    _check_output(out, force)
    bundle = load_bundle(bundle_path)
    audit = run_audit(bundle, None)
    if not audit.passed:
        raise AuditFailedError(audit)
    preprocessing = bundle.manifest["preprocessing"]
    check_environment(preprocessing)
    kept: dict[str, list[RowScore]] = {dataset: [] for dataset in bundle.cards}
    withheld: dict[str, Counter[str]] = {dataset: Counter() for dataset in bundle.cards}
    with _load(model, AnalysisConfig(**preprocessing["call"]["analysis_config"])) as analyzer:
        manifest = analyzer.model_manifest
        for entry in bundle.split_ledger:
            label = entry["label"]
            if entry["split"] != split or label is None:
                continue
            dataset = entry["dataset"]
            record = _observe(analyzer, bundle, entry)
            if record["status"] == "ok":
                confidence = record["confidence"]
                assert record["top_label"] is not None and confidence is not None
                kept[dataset].append(
                    RowScore(label, record["top_label"], Fraction(str(confidence)), Fraction(0))
                )
            else:
                withheld[dataset][record["status"]] += 1

    datasets = {
        dataset: summarize(rows, withheld[dataset]) for dataset, rows in sorted(kept.items())
    }
    pooled_withheld: Counter[str] = Counter()
    for counts in withheld.values():
        pooled_withheld.update(counts)
    pooled = summarize([row for rows in kept.values() for row in rows], pooled_withheld)
    bundle_id = bundle.manifest["bundle_id"]
    digest = manifest.identity.model_sha256
    report = dumps_document(
        {
            "bundle": {"id": bundle_id, "manifest_sha256": bundle.manifest_sha256},
            "model": {
                "id": manifest.identity.model_id,
                "profile": manifest.identity.profile,
                "sha256": digest,
                "confidence_floor": manifest.confidence_floor,
                "proven_language_set_id": manifest.proven_language_set_id,
                "proven_languages": manifest.proven_languages,
            },
            "split": split,
            "datasets": datasets,
            "pooled": pooled,
        }
    )
    write_reports(
        out,
        {
            "policy-eval.json": report,
            "policy-eval.md": _markdown(bundle_id, split, digest, datasets, pooled),
        },
        force=force,
    )
    return sha256_hex(report)
