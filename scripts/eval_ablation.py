#!/usr/bin/env python3
"""Partition dev clips and compare calibrated ablation predictions."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import cast

from ser._internal.bench.ablation import (
    OUTER_SEEDS,
    AblationReport,
    Breakdown,
    DevClip,
    DiagnosticRole,
    Prediction,
    ScoringPlan,
    compare_arms,
    metric_label,
    partition_dev,
)
from ser._internal.bench.ablation_runner import ARMS, SourceClip, run_arms, run_final
from ser._internal.bench.canonical_json import (
    JsonValue,
    dumps_document,
    dumps_lines,
    loads_strict,
)
from ser._internal.data import Utterance
from ser._internal.data.label_ontology import resolve_label_ontology
from ser.config import get_settings


def _rows(path: Path) -> Iterator[dict[str, JsonValue]]:
    with path.open("rb") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = loads_strict(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                yield row
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error


def _text(row: dict[str, JsonValue], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _plan(path: Path) -> ScoringPlan:
    value = loads_strict(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("the scoring plan must be a JSON object")
    primary = value.get("primary_corpora")
    if not isinstance(primary, list) or not all(isinstance(corpus, str) for corpus in primary):
        raise ValueError("primary_corpora must be a list of corpus IDs")
    diagnostics = value.get("diagnostics", [])
    if not isinstance(diagnostics, list):
        raise ValueError("diagnostics must be a list of role objects")
    roles = []
    for role in diagnostics:
        if not isinstance(role, dict):
            raise ValueError("diagnostics must be a list of role objects")
        negative_recall = role.get("negative_recall", False)
        regression_alarm = role.get("regression_alarm", False)
        if not isinstance(negative_recall, bool) or not isinstance(regression_alarm, bool):
            raise ValueError("negative_recall and regression_alarm must be booleans")
        roles.append(
            DiagnosticRole(
                _text(role, "name"), _text(role, "corpus"), negative_recall, regression_alarm
            )
        )
    return ScoringPlan(tuple(cast(list[str], primary)), tuple(roles))


def _clip(row: dict[str, JsonValue]) -> DevClip:
    return DevClip(_text(row, "corpus"), _text(row, "clip_id"), _text(row, "group_id"))


def _predictions(path: Path) -> Iterator[Prediction]:
    if path.is_dir():
        for outer_seed in OUTER_SEEDS:
            yield from _predictions(path / str(outer_seed) / "predictions.jsonl")
        return
    for row in _rows(path):
        seed, values = row.get("seed"), row.get("probabilities")
        if not isinstance(seed, int) or isinstance(seed, bool) or not isinstance(values, dict):
            raise ValueError(f"{path}: seed must be an integer and probabilities a JSON object")
        probabilities = {}
        for label, value in values.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{path}: probabilities must be JSON numbers")
            probabilities[label] = float(value)
        yield Prediction(_clip(row), seed, _text(row, "label"), probabilities, _text(row, "split"))


def _partition(path: Path, out_dir: Path) -> None:
    source = list(_rows(path))
    if any(row.get("split") != "dev" for row in source):
        raise ValueError(f"{path} must have only original dev rows")
    clips = [_clip(row) for row in source]
    result = partition_dev(clips)
    records = {clip.key: row for clip, row in zip(clips, source, strict=True)}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("dev-fit", result.dev_fit), ("dev-select", result.dev_select)):
        (out_dir / f"{name}.jsonl").write_bytes(
            dumps_lines(records[clip.key] | {"split": name} for clip in rows)
        )
    print(
        dumps_document({corpus: asdict(counts) for corpus, counts in result.counts.items()}).decode(
            "utf-8"
        ),
        end="",
    )


def _cell(name: str) -> str:
    return name.replace("|", r"\|").replace("\n", " ").replace("\r", " ")


def _breakdown(name: str, scores: Breakdown) -> list[str]:
    lines = [
        f"### {_cell(name)}",
        "",
        "| Corpus | Clips | Groups | UAR | ECE | Class recall | Top confusions (mean clips) |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for corpus, score in scores.corpora.items():
        recalls = ", ".join(f"{label} {value:.6f}" for label, value in score.recall.items())
        pairs = ", ".join(
            f"{pair.label} → {pair.predicted} ({pair.mean_clips:.2f})"
            for pair in score.top_confusions
        )
        lines.append(
            f"| {_cell(corpus)} | {score.clips} | {score.groups} | {score.uar:.6f} | {score.ece:.6f} | "
            f"{recalls} | {pairs or 'None'} |"
        )
    recalls = ", ".join(f"{label} {value:.6f}" for label, value in scores.primary_recall.items())
    lines.extend(("", f"Pooled primary class recall. {recalls}.", ""))
    return lines


def _markdown(report: AblationReport) -> str:
    winner = "Baseline stands." if report.winner is None else f"Promote {_cell(report.winner)}."
    lines = [
        "# Ablation comparison on dev-select",
        "",
        winner,
        "",
        "| Arm | Metric | Baseline | Candidate | Δ | Paired 95% CI for Δ |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for name, arm in report.arms.items():
        for key, metric in arm.metrics.items():
            low, high = metric.ci95
            lines.append(
                f"| {_cell(name)} | {_cell(metric_label(key))} | {metric.baseline:.6f} | "
                f"{metric.candidate:.6f} | {metric.delta:+.6f} | [{low:+.6f}, {high:+.6f}] |"
            )
    lines.extend(("", "## Promotion", ""))
    for name, arm in report.arms.items():
        lines.append(f"- **{_cell(name)}**. {'. '.join(arm.promotion_failures) or 'Eligible'}.")
    lines.extend(
        (
            "",
            "A recall regression is flagged when its paired interval is wholly below zero.",
            "",
        )
    )
    lines.extend(_breakdown("Baseline", report.baseline))
    for name, arm in report.arms.items():
        lines.extend(_breakdown(name, arm.breakdown))
    return "\n".join(lines)


def _compare(args: argparse.Namespace) -> None:
    candidates = {name: _predictions(Path(path)) for name, path in args.candidate}
    if len(candidates) != len(args.candidate):
        raise ValueError("candidate arm names must be unique")
    report = compare_arms(_predictions(args.baseline), candidates, plan=_plan(args.plan))
    markdown = _markdown(report)
    json_report = dumps_document(asdict(report))
    if args.markdown_out is None:
        print(markdown, end="")
    else:
        args.markdown_out.write_text(markdown, encoding="utf-8")
    if args.json_out is None:
        print(json_report.decode("utf-8"), end="")
    else:
        args.json_out.write_bytes(json_report)


def _sources(path: Path, split: str) -> list[SourceClip]:
    ontology = resolve_label_ontology(get_settings())
    sources = []
    for row in _rows(path):
        if row.get("split") != split:
            raise ValueError(f"{path} must have only {split} rows")
        key = "clip_id" if "clip_id" in row else "sample_id"
        clip = DevClip(_text(row, "corpus"), _text(row, key), _text(row, "group_id"))
        sample = Utterance.from_record(
            row | {"sample_id": clip.clip_id}, base_dir=path.parent, ontology=ontology
        )
        sample.require_label()
        sources.append(SourceClip(clip, sample))
    return sources


def _run(args: argparse.Namespace) -> None:
    if args.test is not None and not args.final_frozen:
        raise ValueError("--test requires --final-frozen")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cache_args = {
        "cache_root": args.cache,
        "graph": args.onnx_model,
        "out": args.out_dir,
        "cache_layout": args.cache_layout,
    }
    if args.final_frozen:
        if (
            args.test is None
            or args.arm is None
            or any(value is not None for value in (args.train, args.dev, args.seed))
        ):
            raise ValueError("--final-frozen requires --test and a single --arm")
        run_final(args.test, lambda: _sources(args.test, "test"), arm=args.arm, **cache_args)
    else:
        if args.train is None or args.dev is None:
            raise ValueError("run requires separate --train and --dev manifests")
        run_arms(
            _sources(args.train, "train"),
            _sources(args.dev, "dev"),
            arms=(args.arm,) if args.arm else ARMS,
            seeds=(args.seed,) if args.seed is not None else OUTER_SEEDS,
            **cache_args,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="assign original dev clips and print exact counts")
    split.add_argument("dev", type=Path, help="JSONL with corpus, clip_id, group_id and split=dev")
    split.add_argument("--out-dir", type=Path, required=True)
    compare = commands.add_parser("compare", help="score post-calibration dev-select predictions")
    compare.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="JSON with primary_corpora and optional diagnostics (name, corpus, "
        "negative_recall, regression_alarm)",
    )
    compare.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="runner arm directory or JSONL with corpus, clip_id, group_id, "
        "split=dev-select, seed, label, probabilities",
    )
    compare.add_argument(
        "--candidate",
        nargs=2,
        action="append",
        required=True,
        metavar=("ARM", "JSONL"),
        help="repeat for each candidate arm",
    )
    compare.add_argument("--markdown-out", type=Path)
    compare.add_argument("--json-out", type=Path)
    run = commands.add_parser(
        "run", help="fit and score pre-registered arms from read-only pooled features"
    )
    run.add_argument("--cache", type=Path, required=True, help="graph-bound cache directory")
    run.add_argument(
        "--cache-layout",
        choices=("current", "legacy-frame-key"),
        default="current",
        help="use legacy-frame-key for an older read-only pooled cache",
    )
    run.add_argument(
        "--onnx-model", type=Path, required=True, help="pinned graph with export record"
    )
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--arm", choices=ARMS, help="fit only this arm")
    run.add_argument("--seed", type=int, choices=OUTER_SEEDS, help="fit only this outer seed")
    run.add_argument("--train", type=Path, help="train-only manifest JSONL with group_id")
    run.add_argument("--dev", type=Path, help="dev-only manifest JSONL with group_id")
    run.add_argument("--test", type=Path, help="held-out test-only manifest JSONL with group_id")
    run.add_argument(
        "--final-frozen", action="store_true", help="score a saved arm on held-out test"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "split":
            _partition(args.dev, args.out_dir)
        elif args.command == "compare":
            _compare(args)
        else:
            _run(args)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
