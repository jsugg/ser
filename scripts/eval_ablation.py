#!/usr/bin/env python3
"""Partition dev clips and compare calibrated ablation predictions."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from ser._internal.bench.ablation import (
    OUTER_SEEDS,
    AblationReport,
    Breakdown,
    ScoringPlan,
    compare_arms,
    format_confusion_diagnostics_markdown,
    format_precision_f1_markdown,
    format_risk_coverage_markdown,
    metric_label,
    parse_clip,
    parse_scoring_plan,
    partition_dev,
    read_jsonl_rows,
    read_predictions,
)
from ser._internal.bench.ablation_runner import (
    ARMS,
    SourceClip,
    completion_hashes,
    run_arms,
    run_final,
)
from ser._internal.bench.canonical_json import dumps_document, dumps_lines, loads_strict
from ser._internal.data import Utterance
from ser._internal.data.label_ontology import resolve_label_ontology
from ser.config import get_settings


def _plan(path: Path) -> ScoringPlan:
    return parse_scoring_plan(loads_strict(path.read_bytes()))


def _partition(path: Path, out_dir: Path) -> None:
    source = list(read_jsonl_rows(path))
    if any(row.get("split") != "dev" for row in source):
        raise ValueError(f"{path} must have only original dev rows")
    clips = [parse_clip(row) for row in source]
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
        ece = "NA" if score.ece is None else f"{score.ece:.6f}"
        lines.append(
            f"| {_cell(corpus)} | {score.clips} | {score.groups} | {score.uar:.6f} | {ece} | "
            f"{recalls} | {pairs or 'None'} |"
        )
    recalls = ", ".join(f"{label} {value:.6f}" for label, value in scores.primary_recall.items())
    lines.extend(("", f"Pooled primary class recall. {recalls}."))
    if scores.primary_precision:
        precisions = ", ".join(
            f"{label} {value:.6f}" for label, value in scores.primary_precision.items()
        )
        lines.append(f"Pooled primary class precision. {precisions}.")
    if scores.primary_f1:
        f1s = ", ".join(f"{label} {value:.6f}" for label, value in scores.primary_f1.items())
        lines.append(f"Pooled primary class F1. {f1s}.")
    lines.append("")
    return lines


def _markdown(
    report: AblationReport,
    diagnostics: Sequence[str],
    *,
    corpus_aliases: dict[str, str] | None = None,
) -> str:
    winner = "Baseline stands." if report.winner is None else f"Promote {_cell(report.winner)}."
    lines = [
        "# Ablation comparison on dev-select",
        "",
        winner,
        "",
        *(line for notice in diagnostics for line in (notice, "")),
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
    lines.append(format_confusion_diagnostics_markdown(report, corpus_aliases=corpus_aliases))
    lines.append("")
    lines.append(format_precision_f1_markdown(report, corpus_aliases=corpus_aliases))
    lines.append("")
    lines.append(format_risk_coverage_markdown(report, corpus_aliases=corpus_aliases))
    lines.append("")
    return "\n".join(lines)


def _compare(args: argparse.Namespace) -> None:
    paths = {name: Path(path) for name, path in args.candidate}
    if len(paths) != len(args.candidate):
        raise ValueError("candidate arm names must be unique")
    plan = _plan(args.plan)
    out = None
    done_sha256 = {}
    if any(path.is_dir() for path in (args.baseline, *paths.values())):
        baseline = args.baseline.resolve()
        out = baseline.parent
        if baseline != out / ARMS[0] or {name: path.resolve() for name, path in paths.items()} != {
            arm: out / arm for arm in ARMS[1:]
        }:
            raise ValueError("compare requires all six runner arm directories from one --out-dir")
        done_sha256 = completion_hashes(out)
    report = compare_arms(
        read_predictions(args.baseline),
        {name: read_predictions(path) for name, path in paths.items()},
        plan=plan,
    )
    if out is not None and completion_hashes(out) != done_sha256:
        raise ValueError("arm completion records changed during compare; rerun compare")
    diagnostics = []
    for role in plan.diagnostics:
        if role.optional and role.corpus not in report.baseline.corpora:
            notice = f"Optional diagnostic {_cell(role.name)} ({_cell(role.corpus)}) is absent."
            logging.getLogger(__name__).warning("%s", notice)
            diagnostics.append(notice)
    corpus_aliases = {role.corpus: role.name for role in plan.diagnostics}
    markdown = _markdown(report, diagnostics, corpus_aliases=corpus_aliases)
    json_report = dumps_document(
        asdict(report) | {"done_sha256": done_sha256, "plan": asdict(plan)}
    )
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
    for row in read_jsonl_rows(path):
        if row.get("split") != split:
            raise ValueError(f"{path} must have only {split} rows")
        key = "clip_id" if "clip_id" in row else "sample_id"
        clip = parse_clip(row | {"clip_id": row.get(key)})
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
    }
    if args.final_frozen:
        if (
            args.test is None
            or args.report is None
            or any(value is not None for value in (args.train, args.dev, args.seed))
        ):
            raise ValueError(
                "--final-frozen requires --test and --report, without --train, --dev or --seed"
            )
        run_final(
            args.test,
            lambda: _sources(args.test, "test"),
            settings=get_settings(),
            arm=args.arm,
            report_path=args.report,
            **cache_args,
        )
    else:
        if args.report is not None:
            raise ValueError("--report requires --final-frozen")
        if args.seed is None:
            raise ValueError("run requires --seed")
        if args.train is None or args.dev is None:
            raise ValueError("run requires separate --train and --dev manifests")
        run_arms(
            _sources(args.train, "train"),
            _sources(args.dev, "dev"),
            settings=get_settings(),
            arms=(args.arm,),
            seeds=(args.seed,),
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
        help="JSON with primary_corpora, corpus_labels and optional diagnostics",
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
        "--onnx-model", type=Path, required=True, help="pinned graph with export record"
    )
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--arm", choices=ARMS, required=True, help="arm to fit or evaluate")
    run.add_argument("--seed", type=int, choices=OUTER_SEEDS, help="fit only this outer seed")
    run.add_argument("--train", type=Path, help="train-only manifest JSONL with group_id")
    run.add_argument("--dev", type=Path, help="dev-only manifest JSONL with group_id")
    run.add_argument("--report", type=Path, help="compare JSON naming the promoted arm")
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
