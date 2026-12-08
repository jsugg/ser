"""Frozen dev partition and paired ablation metrics."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shutil import copytree
from typing import Literal, cast

import numpy as np
import pytest

from ser._internal.bench.ablation import (
    OUTER_SEEDS,
    ConfusionPair,
    DevClip,
    DiagnosticRole,
    MetricComparison,
    Prediction,
    RiskCoveragePoint,
    ScoringPlan,
    compare_arms,
    format_confusion_diagnostics_markdown,
    format_precision_f1_markdown,
    format_risk_coverage_markdown,
    parse_clip,
    parse_scoring_plan,
    partition_dev,
    promotion_failures,
)
from ser._internal.bench.bootstrap import draw_indices

_cli = import_module("scripts.eval_ablation")
main = cast(Callable[[list[str]], int], _cli.main)
_PRIMARY = ("corpus-a", "corpus-b", "corpus-c", "corpus-d", "corpus-e")
_LABELS = ("angry", "happy")
_PLAN = ScoringPlan(_PRIMARY, corpus_labels=dict.fromkeys(_PRIMARY, _LABELS))
_DIAGNOSTIC_PLAN = replace(
    _PLAN,
    corpus_labels=_PLAN.corpus_labels
    | dict.fromkeys(("corpus-f", "diag-corpus"), ("angry", "disgust", "fearful", "happy", "sad")),
    diagnostics=(
        DiagnosticRole("secondary", "corpus-f", optional=True),
        DiagnosticRole("diagnostic", "diag-corpus", negative_recall=True, regression_alarm=True),
    ),
)


def test_dev_partition_uses_hash_order_per_corpus() -> None:
    rows = [
        DevClip(corpus, f"{group}/{i}", group)
        for corpus in ("corpus-a", "corpus-b")
        for group in ("a", "b", "c", "d", "e")
        for i in range(2 if group == "b" else 1)
    ]
    result = partition_dev(rows)
    assert result == partition_dev(list(reversed(rows)))
    expected = {
        "corpus-a": ({"a", "c", "e"}, {"b", "d"}),
        "corpus-b": ({"a", "c", "d"}, {"b", "e"}),
    }
    for corpus, (fit, select) in expected.items():
        actual_fit = {row.group_id for row in result.dev_fit if row.corpus == corpus}
        actual_select = {row.group_id for row in result.dev_select if row.corpus == corpus}
        assert (actual_fit, actual_select) == (fit, select)
        assert actual_fit.isdisjoint(actual_select)
        assert asdict(result.counts[corpus]) == {
            "dev_fit_groups": 3,
            "dev_fit_clips": 3 + ("b" in fit),
            "dev_select_groups": 2,
            "dev_select_clips": 2 + ("b" in select),
        }


def test_dev_partition_rejects_duplicate_clips() -> None:
    clip = DevClip("ravdess", "clip", "speaker")
    with pytest.raises(ValueError, match="duplicate clip"):
        partition_dev([clip, replace(clip, group_id="other")])


def _predictions() -> tuple[list[Prediction], list[Prediction]]:
    baseline, candidate = [], []
    for corpus in _PLAN.primary_corpora:
        for group, clips, truth in (("a", 3, "angry"), ("b", 1, "angry"), ("b", 2, "happy")):
            for i in range(clips):
                clip = DevClip(corpus, f"{group}/{truth}/{i}", group)
                correct = (
                    {"angry": 0.8, "happy": 0.2}
                    if truth == "angry"
                    else {"angry": 0.2, "happy": 0.8}
                )
                wrong = dict(zip(correct, reversed(tuple(correct.values())), strict=True))
                for seed in OUTER_SEEDS:
                    baseline.append(
                        Prediction(clip, seed, truth, wrong if group == "a" else correct)
                    )
                    candidate.append(Prediction(clip, seed, truth, correct))
    return baseline, candidate


def test_bootstrap_is_paired_by_group_and_stratified_by_corpus() -> None:
    baseline, candidate = _predictions()
    report = compare_arms(baseline, {"A": candidate, "same": baseline[::-1]}, plan=_PLAN)
    arm = report.arms["A"]
    uar = arm.metrics["primary.uar"]
    assert (uar.baseline, uar.candidate, uar.delta) == pytest.approx((0.625, 1, 0.375))
    assert arm.metrics["primary.worst_class_recall"].delta == pytest.approx(0.75)
    assert arm.metrics["primary.ece"].delta == pytest.approx(-0.1)
    assert report.baseline.corpora["corpus-a"].recall == {"angry": 0.25, "happy": 1}
    assert report.baseline.corpora["corpus-a"].top_confusions[0].mean_clips == 3
    assert all(metric.ci95 == (0, 0) for metric in report.arms["same"].metrics.values())

    # There are only three possible group draws per corpus.
    # aa: only angry is present. ab: both classes are present. bb: both are perfect.
    n_a = np.array([(draw_indices(corpus, 2) == 0).sum(axis=1) for corpus in _PLAN.primary_corpora])
    expected = {
        "primary.uar": np.array([0, 0.375, 1])[n_a].mean(axis=0),
        "primary.ece": np.array([0, -0.1, -0.6])[n_a].mean(axis=0),
    }
    for metric, values in expected.items():
        assert arm.metrics[metric].ci95 == pytest.approx(np.quantile(values, [0.025, 0.975]))
    assert report.winner == "A"


def test_averages_scored_seeds_without_ensembling_probabilities() -> None:
    baseline, candidate = _predictions()
    mixed = [
        original if original.seed == 42 else improved
        for original, improved in zip(baseline, candidate, strict=True)
    ]
    metrics = compare_arms(baseline, {"A": mixed}, plan=_PLAN).arms["A"].metrics
    assert metrics["primary.uar"].candidate == pytest.approx(0.875)
    assert metrics["primary.worst_class_recall"].candidate == pytest.approx(0.75)


@pytest.mark.parametrize("interval", [(-0.1, 0.0), (0.0, 0.2), (-0.1, 0.2)])
def test_a_uar_interval_touching_zero_never_promotes(interval: tuple[float, float]) -> None:
    metrics = {
        "primary.uar": MetricComparison(0.5, 0.55, 0.05, interval),
        "primary.ece": MetricComparison(0.1, 0.11, 0.01, (-0.01, 0.03)),
        "primary.worst_class_recall": MetricComparison(0.3, 0.31, 0.01, (-0.01, 0.03)),
        "diagnostic.uar": MetricComparison(0.4, 0.9, 0.5, (0.4, 0.6)),
    }
    assert promotion_failures(metrics) == ("Primary UAR improvement is inconclusive",)
    metrics["primary.uar"] = replace(metrics["primary.uar"], ci95=(0.01, 0.2))
    assert promotion_failures(metrics) == ()


@pytest.mark.parametrize(
    "metric",
    ["primary.ece", "primary.worst_class_recall", "diagnostic.uar", "diagnostic.negative_recall"],
)
def test_promotion_flags_established_regressions(metric: str) -> None:
    metrics = {
        "primary.uar": MetricComparison(0.5, 0.6, 0.1, (0.01, 0.2)),
        "primary.ece": MetricComparison(0.1, 0.12, 0.02, (0.0, 0.04)),
        "primary.worst_class_recall": MetricComparison(0.3, 0.28, -0.02, (-0.04, 0.0)),
    }
    assert not promotion_failures(metrics)
    metrics[metric] = (
        MetricComparison(0.1, 0.12, 0.02, (0.01, 0.04))
        if metric == "primary.ece"
        else MetricComparison(0.3, 0.28, -0.02, (-0.04, -0.01))
    )
    assert len(promotion_failures(metrics, _DIAGNOSTIC_PLAN.diagnostics)) == 1


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "label", "group", "fit", "seed", "probabilities"]
)
def test_rejects_unpaired_or_invalid_predictions(change: str) -> None:
    baseline, candidate = _predictions()
    row = candidate[0]
    match change:
        case "missing":
            candidate.pop(0)
        case "duplicate":
            candidate.append(row)
        case "label":
            candidate[0] = replace(row, label="happy")
        case "group":
            candidate[0] = replace(row, clip=replace(row.clip, group_id="other"))
        case "fit":
            candidate[0] = replace(row, split="dev-fit")
        case "seed":
            candidate[0] = replace(row, seed=1)
        case "probabilities":
            candidate[0] = replace(row, probabilities={"angry": 1.2})
    with pytest.raises(ValueError):
        compare_arms(baseline, {"A": candidate}, plan=_PLAN)


def test_cli_partitions_dev_and_writes_both_report_formats(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    dev = tmp_path / "dev.jsonl"
    dev.write_text(
        "".join(
            json.dumps(
                {
                    "corpus": "crema-d",
                    "group_id": group,
                    "clip_id": group,
                    "split": "dev",
                    "extra": 42,
                }
            )
            + "\n"
            for group in ("a", "b")
        ),
        encoding="utf-8",
    )
    split_dir = tmp_path / "split"
    assert main(["split", str(dev), "--out-dir", str(split_dir)]) == 0
    split_files = [split_dir / name for name in ("dev-fit.jsonl", "dev-select.jsonl")]
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in split_files]
    assert [row["split"] for row in rows] == ["dev-fit", "dev-select"]
    assert rows[0]["group_id"] != rows[1]["group_id"]
    assert all(row["extra"] == 42 for row in rows)

    baseline, candidate = _predictions()
    diagnostic = [
        replace(row, clip=replace(row.clip, corpus="diag-corpus"))
        for row in baseline
        if row.clip.corpus == "corpus-a"
    ]
    files = [tmp_path / name for name in ("baseline.jsonl", "candidate.jsonl")]
    for path, predictions in zip(files, (baseline, candidate), strict=True):
        path.write_text(
            "".join(
                json.dumps(
                    asdict(row.clip)
                    | {key: value for key, value in asdict(row).items() if key != "clip"}
                )
                + "\n"
                for row in predictions + diagnostic
            ),
            encoding="utf-8",
        )
    md, js = tmp_path / "report.md", tmp_path / "report.json"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(asdict(_DIAGNOSTIC_PLAN)), encoding="utf-8")
    assert (
        main(
            [
                "compare",
                "--plan",
                str(plan),
                "--baseline",
                str(files[0]),
                "--candidate",
                "A",
                str(files[1]),
                "--markdown-out",
                str(md),
                "--json-out",
                str(js),
            ]
        )
        == 0
    )
    assert "Primary UAR" in md.read_text(encoding="utf-8")
    assert "angry → happy" in md.read_text(encoding="utf-8")
    report = json.loads(js.read_text(encoding="utf-8"))
    assert report["winner"] == "A"
    assert "diagnostic.negative_recall" in report["arms"]["A"]["metrics"]
    assert "secondary.uar" not in report["arms"]["A"]["metrics"]
    absent = "Optional diagnostic secondary (corpus-f) is absent."
    assert md.read_text(encoding="utf-8").splitlines().count(absent) == 1
    assert caplog.messages.count(absent) == 1


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"diagnostic": []}, "unknown scoring plan keys"),
        ({"test_corpora": []}, "unknown scoring plan keys"),
        (
            {"diagnostics": [{"name": "alarm", "corpus": "diag", "regresion_alarm": True}]},
            "unknown diagnostic keys",
        ),
        ({"diagnostics": [{"name": "alarm", "corpus": "corpus-a"}]}, "more than one role"),
        (
            {
                "diagnostics": [
                    {"name": "alarm", "corpus": "diag"},
                    {"name": "other", "corpus": "diag"},
                ]
            },
            "more than one role",
        ),
        ({"diagnostics": [{"name": "alarm", "corpus": "diag", "optional": "true"}]}, "boolean"),
        ({"corpus_labels": {"corpus-a": ["angry"]}}, "missing label set"),
        ({"corpus_labels": dict.fromkeys(_PRIMARY, ["angry", "unknown"])}, "invalid label set"),
    ],
)
def test_plan_rejects_invalid_fields(
    tmp_path: Path, changes: dict[str, object], error: str
) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(asdict(_PLAN) | changes), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        _cli._plan(plan)


def test_missing_required_diagnostic_is_rejected() -> None:
    baseline, candidate = _predictions()
    with pytest.raises(ValueError, match="missing required diagnostic corpora.*diag-corpus"):
        compare_arms(baseline, {"A": candidate}, plan=_DIAGNOSTIC_PLAN)


def test_corpus_scoring_uses_benchmark_projection_and_tally() -> None:
    from ser._internal.bench.scoring import compute_metrics, score_row, tally

    corpus = "corpus-a"
    vectors = {
        "angry": {"angry": 0.24, "happy": 0.16, "surprised": 0.6},
        "happy": {"angry": 0.1, "happy": 0.3, "surprised": 0.6},
        "surprised": {"angry": 0.0, "happy": 0.0, "surprised": 1.0},
    }
    rows = [
        Prediction(DevClip(corpus, label, label), seed, label, probabilities)
        for seed in OUTER_SEEDS
        for label, probabilities in vectors.items()
    ]
    benchmark = compute_metrics(
        tally(
            [
                score_row(
                    label,
                    {
                        "dataset": corpus,
                        "sample_id": label,
                        "outcome": "returned",
                        "status": "ok",
                        "error": None,
                        "probabilities": {k: repr(v) for k, v in vectors[label].items()},
                    },
                    tuple(vectors[label]),
                    _LABELS,
                )
                for label in _LABELS
            ],
            _LABELS,
        ),
        _LABELS,
    )
    assert benchmark is not None and benchmark.ece is not None
    plan = ScoringPlan((corpus,), corpus_labels={corpus: _LABELS})
    report = compare_arms(rows, {"A": rows}, plan=plan)
    actual = report.baseline.corpora[corpus]
    assert (actual.clips, actual.groups) == (2, 2)
    assert (actual.uar, actual.ece) == (float(benchmark.uar), float(benchmark.ece))


def test_scoring_excludes_plan_labels_with_no_clips_from_projection() -> None:
    corpus = "corpus-a"
    rows = [
        Prediction(DevClip(corpus, label, "group"), seed, label, {label: 0.4, "surprised": 0.6})
        for seed in OUTER_SEEDS
        for label in _LABELS
    ]
    plan = ScoringPlan((corpus,), corpus_labels={corpus: (*_LABELS, "surprised")})
    report = compare_arms(rows, {"A": rows}, plan=plan)
    assert report.baseline.corpora[corpus].recall == {"angry": 1, "happy": 1}
    assert report.arms["A"].metrics["primary.uar"].candidate == 1


def test_scoring_counts_failed_rows_in_recall_denominators() -> None:
    corpus = "corpus-a"
    rows = [
        Prediction(DevClip(corpus, clip, "group"), seed, label, {predicted: 1.0})
        for seed in OUTER_SEEDS
        for clip, label, predicted in (
            ("ok", "angry", "angry"),
            ("failed", "angry", "surprised"),
            ("other", "happy", "happy"),
        )
    ]
    plan = ScoringPlan((corpus,), corpus_labels={corpus: _LABELS})
    report = compare_arms(rows, {"A": rows}, plan=plan)
    assert report.baseline.corpora[corpus].recall == {"angry": 0.5, "happy": 1}
    assert report.arms["A"].metrics["primary.uar"].candidate == 0.75
    assert report.arms["A"].metrics["primary.worst_class_recall"].candidate == 0.5


def test_diagnostic_breakdown_and_overlapping_interval_tie_break() -> None:
    baseline, candidate = _predictions()
    diagnostic = [
        Prediction(DevClip(corpus, label, "group"), seed, label, {label: 1.0})
        for corpus in ("corpus-f", "diag-corpus")
        for label in ("angry", "disgust", "fearful", "sad", "happy")
        for seed in OUTER_SEEDS
    ]
    incorrect = [
        replace(row, probabilities={"angry": 1.0}) if row.clip.corpus == "corpus-f" else row
        for row in diagnostic
    ]
    report = compare_arms(
        baseline + incorrect,
        {"A": candidate + incorrect, "B": candidate + diagnostic},
        plan=_DIAGNOSTIC_PLAN,
    )
    assert report.winner == "B"
    metrics = report.arms["B"].metrics
    assert metrics["secondary.uar"].delta == pytest.approx(0.8)
    assert metrics["secondary.uar"].ci95 == pytest.approx((0.8, 0.8))
    assert metrics["diagnostic.negative_recall"].candidate == 1


def test_runner_refuses_test_without_final_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "run",
                "--cache",
                str(tmp_path / "cache"),
                "--onnx-model",
                str(tmp_path / "model.onnx"),
                "--out-dir",
                str(tmp_path / "out"),
                "--arm",
                "A",
                "--test",
                str(tmp_path / "unopened.jsonl"),
            ]
        )
        == 2
    )
    assert "--test requires --final-frozen" in capsys.readouterr().err


def test_read_only_pooled_cache_never_mutates_entries(tmp_path: Path) -> None:
    from ser._internal.data.pooled_feature_cache import PooledFeatureCache, PooledFeatures

    root = tmp_path / "cache"
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"cached source")

    def lookup(
        cache: PooledFeatureCache, compute: Callable[[], PooledFeatures]
    ) -> tuple[PooledFeatures, bool]:
        return cache.get_or_compute_pooled(
            audio_path=str(audio),
            backend_id="hf_xlsr",
            model_id="test",
            frame_size_seconds=3.0,
            frame_stride_seconds=1.0,
            pooling="mean_std_pool/v1",
            compute=compute,
        )

    def forbidden() -> PooledFeatures:
        raise AssertionError("a read-only lookup called the encoder")

    read_only = PooledFeatureCache(root, read_only=True)
    with pytest.raises(FileNotFoundError):
        lookup(read_only, forbidden)
    assert not root.exists()
    expected = PooledFeatures(np.ones((1, 2)), np.array([0.0]), np.array([1.0]), 1.0, "hf_xlsr")
    lookup(PooledFeatureCache(root), lambda: expected)
    (entry,) = root.rglob("*.npz")
    old_bytes = entry.read_bytes()
    pooled, hit = lookup(read_only, forbidden)
    assert hit and np.array_equal(pooled.features, expected.features)
    assert entry.read_bytes() == old_bytes
    entry.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="invalid"):
        lookup(read_only, forbidden)
    assert entry.read_bytes() == b"invalid"


def test_runner_fits_resumes_and_scores_test_once(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ser._internal.bench import ablation_runner
    from ser._internal.bench.canonical_json import dumps_document, dumps_lines
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.data import Utterance
    from ser._internal.data.pooled_feature_cache import PooledFeatureCache, PooledFeatures
    from ser._internal.models.artifact_safe import Calibration, VerifiedArtifact, verify_artifact
    from ser._internal.models.feature_runtime_encoding import MEDIUM_AUDIO_FORM
    from ser._internal.models.medium_feature_dataset import medium_pooling_id
    from ser._internal.models.training_types import EncoderCalibrationExample
    from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256
    from ser._internal.repr.onnx_xlsr import PINNED_ONNX_GRAPHS
    from ser.config import get_settings

    model_id = default_profile_model_id("medium")
    repo, _, revision = model_id.rpartition("@")
    pin = PINNED_ONNX_GRAPHS[repo, revision]
    graph = tmp_path / "model.onnx"
    graph.touch()
    (tmp_path / "export-record.json").write_bytes(
        dumps_document(
            {
                "schema": "ser.medium.onnx-export-record/v1",
                "source_id": model_id,
                "kind": "onnx-int8",
                "source_sha256": PINNED_FILE_SHA256[repo, revision],
                "onnx_sha256": pin.sha256,
                "onnx_size_bytes": pin.size_bytes,
                "max_chunk_seconds": 10,
                "opset_version": pin.opset_version,
                "quantization_options": dict(pin.quantization_options),
            }
        )
    )
    namespace = f"medium_embeddings_onnx_int8_{pin.sha256}"
    cache_root = tmp_path / namespace
    cache = PooledFeatureCache(
        cache_root, encoder_identity={"namespace": namespace, "dtype": "onnx-int8"}
    )
    runtime = get_settings().medium_runtime

    def manifest(split: str, groups: int) -> Path:
        path = tmp_path / f"{split}.jsonl"
        rows = []
        for group in range(groups):
            for label, feature in (("angry", -1.0), ("happy", 1.0)):
                clip = f"{split}-{group}-{label}"
                audio = tmp_path / f"{clip}.wav"
                audio.write_text(clip, encoding="utf-8")
                pooled = PooledFeatures(
                    np.array([[feature, 1.0]]), np.array([0.0]), np.array([1.0]), 1.0, "hf_xlsr"
                )
                cache.get_or_compute_pooled(
                    audio_path=str(audio),
                    backend_id="hf_xlsr",
                    model_id=model_id,
                    frame_size_seconds=runtime.pool_window_size_seconds,
                    frame_stride_seconds=runtime.pool_window_stride_seconds,
                    audio_form=MEDIUM_AUDIO_FORM,
                    pooling=medium_pooling_id(),
                    compute=lambda: pooled,  # noqa: B023
                )
                rows.append(
                    {
                        "clip_id": clip,
                        "corpus": "crema-d",
                        "group_id": f"{split}-{group}",
                        "audio_path": str(audio),
                        "label": label,
                        "split": split,
                    }
                )
        path.write_bytes(dumps_lines(rows))
        return path

    train, dev = manifest("train", 145), manifest("dev", 3)
    out = tmp_path / "runs"
    args = [
        "run",
        "--cache",
        str(cache_root),
        "--onnx-model",
        str(graph),
        "--out-dir",
        str(out),
        "--arm",
        "Baseline",
    ]
    fit_args = args + ["--train", str(train), "--dev", str(dev)]
    caplog.set_level("INFO")
    dev_clips = [parse_clip(json.loads(line)) for line in dev.read_bytes().splitlines()]
    partitions = partition_dev(dev_clips)
    fit_ids = {clip.clip_id for clip in partitions.dev_fit}
    assert len(fit_ids) == 4 and len(partitions.dev_select) == 2
    original_fit_calibration = ablation_runner._fit_dev_calibration
    calibration_calls: list[set[str]] = []

    def record_calibration(
        model: VerifiedArtifact, examples: list[EncoderCalibrationExample[Utterance]]
    ) -> Calibration:
        calibration_calls.append({sample.sample_id for sample, _, _ in examples})
        return original_fit_calibration(model, examples)

    monkeypatch.setattr(ablation_runner, "_fit_dev_calibration", record_calibration)
    monkeypatch.setenv("SER_MODEL_CREATED_AT", "2026-12-06T00:00:00Z")
    assert main(fit_args + ["--seed", "42"]) == 0, capsys.readouterr().err
    seed42 = out / "Baseline" / "42"
    model = seed42 / "model.ser"
    timestamp = model.stat().st_mtime_ns
    verified = verify_artifact(model.read_bytes())
    assert verified.calibration is not None and verified.calibration.n_samples == 4
    assert calibration_calls == [fit_ids]
    assert (
        cast(dict[str, object], verified.manifest["provenance"])["created_at"]
        == "2026-12-06T00:00:00Z"
    )
    prediction_rows = [
        json.loads(line) for line in (seed42 / "predictions.jsonl").read_bytes().splitlines()
    ]
    assert len(prediction_rows) == 2
    assert {row["split"] for row in prediction_rows} == {"dev-select"}
    assert caplog.text.index(
        "dev-fit groups=2 clips=4 dev-select groups=1 clips=2"
    ) < caplog.text.index("Baseline seed=42 start")

    assert main(fit_args) == 2
    assert "--seed" in capsys.readouterr().err
    assert main(fit_args + ["--seed", "42"]) == 0, capsys.readouterr().err
    assert "Baseline seed=42 already completed" in caplog.text
    assert model.stat().st_mtime_ns == timestamp

    d2_args = args[:-1] + ["D2", "--train", str(train), "--dev", str(dev), "--seed", "42"]
    assert main(d2_args) == 0, capsys.readouterr().err
    distilled = verify_artifact((out / "D2" / "42" / "model.ser").read_bytes())
    assert distilled.calibration is not None and distilled.calibration.n_samples == 4
    assert calibration_calls == [fit_ids, fit_ids]
    provenance = cast(dict[str, object], distilled.manifest["provenance"])
    assert cast(dict[str, object], provenance["torch_head_training"])["ensemble_seeds"] == 5

    # Reuse the fitted artifact to exercise the completion ledger for all six arms.
    run_digest = sha256((out / "run.json").read_bytes()).hexdigest()
    artifact = model.read_bytes()
    for arm in ablation_runner.ARMS:
        for seed in OUTER_SEEDS:
            directory = out / arm / str(seed)
            directory.mkdir(parents=True, exist_ok=True)
            predictions = dumps_lines(
                row
                | {
                    "seed": seed,
                    "probabilities": {
                        label: float((label == row["label"]) == (arm == "A")) for label in _LABELS
                    },
                }
                for row in prediction_rows
            )
            (directory / "model.ser").write_bytes(artifact)
            (directory / "predictions.jsonl").write_bytes(predictions)
            (directory / "done.json").write_bytes(
                dumps_document(
                    {
                        "input_sha256": sha256(dumps_document([run_digest, arm, seed])).hexdigest(),
                        "model.ser": sha256(artifact).hexdigest(),
                        "predictions.jsonl": sha256(predictions).hexdigest(),
                    }
                )
            )

    report_path = tmp_path / "report.json"
    plan = tmp_path / "plan.json"
    plan.write_bytes(
        dumps_document(
            {
                "primary_corpora": ["crema-d"],
                "corpus_labels": {
                    "crema-d": list(_LABELS),
                },
            }
        )
    )
    compare_args = [
        "compare",
        "--plan",
        str(plan),
        "--baseline",
        str(out / "Baseline"),
        "--json-out",
        str(report_path),
        "--markdown-out",
        str(tmp_path / "report.md"),
    ]
    for arm in ablation_runner.ARMS[1:]:
        compare_args += ["--candidate", arm, str(out / arm)]
    assert main(compare_args) == 0, capsys.readouterr().err
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    assert report["winner"] == "A"
    assert report["done_sha256"] == {
        arm: {
            str(seed): sha256((out / arm / str(seed) / "done.json").read_bytes()).hexdigest()
            for seed in OUTER_SEEDS
        }
        for arm in ablation_runner.ARMS
    }

    final_args = args[:-2] + ["--final-frozen", "--test", str(tmp_path / "unopened.jsonl")]
    report_args = ["--report", str(report_path)]
    assert main(final_args + ["--arm", "A"]) == 2
    assert "--report" in capsys.readouterr().err
    assert main(final_args + report_args + ["--arm", "B"]) == 2
    assert "compare report winner" in capsys.readouterr().err
    report_path.write_bytes(dumps_document(report | {"winner": None}))
    assert main(final_args + report_args + ["--arm", "A"]) == 2
    assert "no winner" in capsys.readouterr().err

    def unexpected_test_read(*args: object) -> None:
        pytest.fail("the final runner began to read the test manifest")

    test_manifest = manifest("test", 1)
    tampered_args = [*final_args[:-1], str(test_manifest), *report_args, "--arm"]
    with monkeypatch.context() as patch:
        patch.setattr(_cli, "_sources", unexpected_test_read)
        report_path.write_bytes(dumps_document(report | {"winner": "B"}))
        assert main(tampered_args + ["B"]) == 2
        assert "does not match the recomputed comparison" in capsys.readouterr().err
        report["arms"]["B"]["promotion_failures"] = []
        report_path.write_bytes(dumps_document(report))
        assert main(tampered_args + ["A"]) == 2
        assert "does not match the recomputed comparison" in capsys.readouterr().err
    report_path.write_bytes(report_bytes)

    marker = out / "B" / "137" / "done.json"
    marker_bytes = marker.read_bytes()
    marker.unlink()
    assert main(final_args + report_args + ["--arm", "A"]) == 2
    assert "incomplete" in capsys.readouterr().err
    assert main(compare_args) == 2
    assert "incomplete" in capsys.readouterr().err
    marker.write_bytes(marker_bytes + b"\n")
    assert main(final_args + report_args + ["--arm", "A"]) == 2
    assert "completion record hashes" in capsys.readouterr().err
    marker.write_bytes(marker_bytes)

    assert main(final_args + report_args + ["--arm", "A"]) == 2
    assert "test manifest" in capsys.readouterr().err
    assert not (out / "final-frozen" / "claim.json").exists()

    final_args[-1] = str(test_manifest)
    final_args += [*report_args, "--arm", "A"]
    failed_out = tmp_path / "failed-run"
    copytree(out, failed_out)
    failed_args = final_args.copy()
    failed_args[failed_args.index("--out-dir") + 1] = str(failed_out)
    claim_path = out / "final-frozen" / "claim.json"
    test_bytes = test_manifest.read_bytes()
    test_manifest.write_bytes(test_bytes.replace(b'"crema-d"', b'"test-corpus"'))

    def unexpected_cache_read(*args: object) -> None:
        pytest.fail("the final runner read test features before validating corpus label sets")

    with monkeypatch.context() as patch:
        patch.setattr(ablation_runner._Cache, "read", unexpected_cache_read)
        assert main(final_args) == 2
        error = capsys.readouterr().err
        assert "missing label set" in error and "test-corpus" in error
        assert not claim_path.exists()

    test_manifest.write_bytes(b"{")
    assert main(final_args) == 2
    assert not claim_path.exists()
    test_manifest.write_bytes(test_bytes)

    def pooled_entry(clip_id: str) -> Path:
        return cache._pooled_entry_path(
            source_path=tmp_path / f"{clip_id}.wav",
            backend_id="hf_xlsr",
            model_id=model_id,
            frame_size_seconds=runtime.pool_window_size_seconds,
            frame_stride_seconds=runtime.pool_window_stride_seconds,
            start_seconds=None,
            duration_seconds=None,
            audio_form=MEDIUM_AUDIO_FORM,
            pooling=medium_pooling_id(),
        )

    test_entry = pooled_entry("test-0-happy")
    entry_bytes = test_entry.read_bytes()
    test_entry.unlink()
    assert main(final_args) == 2
    assert "test-0-happy" in capsys.readouterr().err
    assert not claim_path.exists()

    test_entry.write_bytes(b"invalid")
    assert main(failed_args) == 2
    error = capsys.readouterr().err
    assert "spent" in error and "Pooled feature cache entry is invalid" in error
    failed_claim = failed_out / "final-frozen" / "claim.json"
    claim = json.loads(failed_claim.read_bytes())
    assert claim["arm"] == "A"
    assert claim["report_sha256"] == sha256(report_bytes).hexdigest()
    assert datetime.fromisoformat(claim["claimed_at"]).utcoffset() == timedelta(0)
    test_entry.write_bytes(entry_bytes)
    with monkeypatch.context() as patch:
        patch.setattr(_cli, "_sources", unexpected_test_read)
        assert main(failed_args) == 2
        assert "spent" in capsys.readouterr().err

    assert main(final_args) == 0, capsys.readouterr().err
    metrics = json.loads((out / "final-frozen" / "metrics.json").read_bytes())
    assert metrics["arm"] == "A"
    assert metrics["report_sha256"] == sha256(report_bytes).hexdigest()
    assert metrics["corpora"]["crema-d"]["clips"] == 2
    assert main(final_args) == 2
    assert "final evaluation already published" in capsys.readouterr().err
    (out / "final-frozen" / "predictions.jsonl").unlink()
    assert main(final_args) == 2
    assert "spent" in capsys.readouterr().err

    # Removing a dev-select entry must fail before a fresh arm enters fitting.
    missing_id = partitions.dev_select[0].clip_id
    entry = pooled_entry(missing_id)

    def unexpected_fit(*args: object, **kwargs: object) -> None:
        pytest.fail("fitting began before checking every dev-select cache entry")

    monkeypatch.setattr(ablation_runner, "_fit", unexpected_fit)
    entry.unlink()
    fresh = fit_args + ["--seed", "42"]
    fresh[fresh.index("--out-dir") + 1] = str(tmp_path / "fresh")
    assert main(fresh) == 2
    assert missing_id in capsys.readouterr().err


@pytest.mark.parametrize(
    ("arm", "mixup", "tau", "teachers"),
    [("B", 0.2, 0.0, None), ("C", 0.0, 0.0, None), ("D1", 0.0, 1.0, 5), ("D2", 0.0, 0.5, 5)],
)
def test_frozen_torch_arm_settings(
    arm: str, mixup: float, tau: float, teachers: int | None
) -> None:
    from ser._internal.bench.ablation_runner import _torch_config

    config = _torch_config(arm, 137)
    assert (config.mixup_alpha, config.logit_adjust_tau, config.ensemble_seeds) == (
        mixup,
        tau,
        teachers,
    )
    assert (config.seed, config.max_epochs, config.patience) == (137, 80, 12)
    assert (config.distill_temperature, config.distill_alpha) == (2.0, 0.5)


def test_confusion_diagnostics_exact_recall_counts_rates_and_ordering() -> None:
    corpus = "corpus-a"
    labels = ("angry", "disgust", "fearful", "happy", "sad")
    # Per (true_label, clip_index): predicted label for each seed in OUTER_SEEDS (42, 137, 2026).
    schedule: dict[tuple[str, int], tuple[str, str, str]] = {
        ("angry", 0): ("happy", "happy", "happy"),
        ("angry", 1): ("angry", "angry", "sad"),
        ("disgust", 0): ("angry", "angry", "angry"),
        ("disgust", 1): ("happy", "happy", "sad"),
        ("fearful", 0): ("sad", "sad", "sad"),
        ("fearful", 1): ("sad", "fearful", "fearful"),
        ("happy", 0): ("happy", "happy", "happy"),
        ("happy", 1): ("angry", "angry", "happy"),
        ("sad", 0): ("angry", "sad", "sad"),
        ("sad", 1): ("sad", "sad", "sad"),
    }
    baseline = [
        Prediction(
            DevClip(corpus, f"{truth}/{idx}", f"g{idx}"),
            seed,
            truth,
            {predicted: 1.0},
        )
        for (truth, idx), preds in schedule.items()
        for seed, predicted in zip(OUTER_SEEDS, preds, strict=True)
    ]
    candidate = [Prediction(row.clip, row.seed, row.label, {row.label: 1.0}) for row in baseline]
    plan = ScoringPlan((corpus,), corpus_labels={corpus: labels})
    report = compare_arms(baseline, {"A": candidate}, plan=plan)

    breakdown = report.baseline.corpora[corpus]
    assert breakdown.recall == pytest.approx(
        {
            "angry": 1 / 3,
            "disgust": 0.0,
            "fearful": 1 / 3,
            "happy": 2 / 3,
            "sad": 5 / 6,
        }
    )
    expected_top5 = (
        ConfusionPair("fearful", "sad", 4 / 3, count=4, rate=4 / 6),
        ConfusionPair("angry", "happy", 1.0, count=3, rate=3 / 6),
        ConfusionPair("disgust", "angry", 1.0, count=3, rate=3 / 6),
        ConfusionPair("disgust", "happy", 2 / 3, count=2, rate=2 / 6),
        ConfusionPair("happy", "angry", 2 / 3, count=2, rate=2 / 6),
    )
    assert len(breakdown.top_confusions) == 5
    for actual, expected in zip(breakdown.top_confusions, expected_top5, strict=True):
        assert (actual.label, actual.predicted, actual.count) == (
            expected.label,
            expected.predicted,
            expected.count,
        )
        assert actual.mean_clips == pytest.approx(expected.mean_clips)
        assert actual.rate == pytest.approx(expected.rate)

    markdown = format_confusion_diagnostics_markdown(report)
    assert "### Per-Class Recall & Top Confusions" in markdown
    assert "fearful -> sad: 4 (66.7%)" in markdown
    assert "angry -> happy: 3 (50.0%)" in markdown
    assert "disgust -> angry: 3 (50.0%)" in markdown
    assert "disgust -> happy: 2 (33.3%)" in markdown
    assert "happy -> angry: 2 (33.3%)" in markdown
    assert "sad -> angry" not in markdown


def test_confusion_diagnostics_zero_confusion_case() -> None:
    corpus = "corpus-a"
    labels = ("angry", "disgust", "fearful", "happy", "sad")
    rows = [
        Prediction(DevClip(corpus, f"{label}/{idx}", f"g{idx}"), seed, label, {label: 1.0})
        for label in labels
        for idx in range(2)
        for seed in OUTER_SEEDS
    ]
    plan = ScoringPlan((corpus,), corpus_labels={corpus: labels})
    report = compare_arms(rows, {"A": rows}, plan=plan)

    for breakdown in (report.baseline.corpora[corpus], report.arms["A"].breakdown.corpora[corpus]):
        assert breakdown.recall == dict.fromkeys(labels, 1.0)
        assert breakdown.top_confusions == ()

    markdown = format_confusion_diagnostics_markdown(report)
    assert "### Per-Class Recall & Top Confusions" in markdown
    assert "| Baseline | corpus-a | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | None |" in markdown


def test_confusion_diagnostics_all_collapsed_case_and_cli_output(tmp_path: Path) -> None:
    corpus = "corpus-a"
    labels = ("angry", "disgust", "fearful", "happy", "neutral", "sad")
    counts_by_label = {
        "sad": 5,
        "angry": 4,
        "fearful": 3,
        "disgust": 3,
        "happy": 2,
        "neutral": 2,
    }
    collapsed: list[Prediction] = []
    perfect: list[Prediction] = []
    for label, n_clips in counts_by_label.items():
        for idx in range(n_clips):
            clip = DevClip(corpus, f"{label}/{idx}", f"g{idx % 2}")
            for seed in OUTER_SEEDS:
                collapsed.append(Prediction(clip, seed, label, {"neutral": 1.0}))
                perfect.append(Prediction(clip, seed, label, {label: 1.0}))

    plan = ScoringPlan((corpus,), corpus_labels={corpus: labels})
    report = compare_arms(collapsed, {"A": perfect}, plan=plan)

    base = report.baseline.corpora[corpus]
    assert base.recall == {
        "angry": 0.0,
        "disgust": 0.0,
        "fearful": 0.0,
        "happy": 0.0,
        "neutral": 1.0,
        "sad": 0.0,
    }
    assert base.top_confusions == (
        ConfusionPair("sad", "neutral", 5.0, count=15, rate=1.0),
        ConfusionPair("angry", "neutral", 4.0, count=12, rate=1.0),
        ConfusionPair("disgust", "neutral", 3.0, count=9, rate=1.0),
        ConfusionPair("fearful", "neutral", 3.0, count=9, rate=1.0),
        ConfusionPair("happy", "neutral", 2.0, count=6, rate=1.0),
    )
    assert report.arms["A"].breakdown.corpora[corpus].recall == dict.fromkeys(labels, 1.0)
    assert report.arms["A"].breakdown.corpora[corpus].top_confusions == ()

    def write_jsonl(path: Path, rows: list[Prediction]) -> None:
        path.write_text(
            "".join(
                json.dumps(
                    asdict(row.clip)
                    | {key: value for key, value in asdict(row).items() if key != "clip"}
                )
                + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(asdict(plan)), encoding="utf-8")
    base_path, cand_path = tmp_path / "baseline.jsonl", tmp_path / "cand.jsonl"
    write_jsonl(base_path, collapsed)
    write_jsonl(cand_path, perfect)
    md_path, json_path = tmp_path / "report.md", tmp_path / "report.json"

    assert (
        main(
            [
                "compare",
                "--plan",
                str(plan_path),
                "--baseline",
                str(base_path),
                "--candidate",
                "A",
                str(cand_path),
                "--markdown-out",
                str(md_path),
                "--json-out",
                str(json_path),
            ]
        )
        == 0
    )

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["winner"] == "A"
    json_top = payload["baseline"]["corpora"][corpus]["top_confusions"]
    assert json_top == [
        {"label": "sad", "predicted": "neutral", "mean_clips": 5.0, "count": 15, "rate": 1.0},
        {"label": "angry", "predicted": "neutral", "mean_clips": 4.0, "count": 12, "rate": 1.0},
        {"label": "disgust", "predicted": "neutral", "mean_clips": 3.0, "count": 9, "rate": 1.0},
        {"label": "fearful", "predicted": "neutral", "mean_clips": 3.0, "count": 9, "rate": 1.0},
        {"label": "happy", "predicted": "neutral", "mean_clips": 2.0, "count": 6, "rate": 1.0},
    ]
    md = md_path.read_text(encoding="utf-8")
    assert "### Baseline" in md
    assert "### A" in md
    assert "### Per-Class Recall & Top Confusions" in md
    assert "sad -> neutral: 15 (100.0%)" in md
    assert "| A | corpus-a | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | None |" in md


def test_confusion_rate_uses_single_pooled_division() -> None:
    corpus = "corpus-a"
    labels = ("angry", "happy")
    # 5 angry clips * 3 seeds = 15 pooled angry clips; 5 misclassified as happy => 5/15 == 1/3.
    rows: list[Prediction] = []
    for idx in range(5):
        clip = DevClip(corpus, f"angry/{idx}", f"g{idx % 2}")
        for seed in OUTER_SEEDS:
            wrong = idx == 0 or (idx == 1 and seed in (42, 137))
            rows.append(Prediction(clip, seed, "angry", {"happy" if wrong else "angry": 1.0}))
    for idx in range(2):
        clip = DevClip(corpus, f"happy/{idx}", f"g{idx % 2}")
        for seed in OUTER_SEEDS:
            rows.append(Prediction(clip, seed, "happy", {"happy": 1.0}))

    plan = ScoringPlan((corpus,), corpus_labels={corpus: labels})
    report = compare_arms(rows, {"A": rows}, plan=plan)
    (pair,) = report.baseline.corpora[corpus].top_confusions
    assert pair.count == 5
    assert pair.rate == 5 / 15


def test_confusion_markdown_uses_corpus_aliases_and_final_payload_omits_compare_fields() -> None:
    from ser._internal.bench.ablation_runner import _final_corpus_payload

    baseline, candidate = _predictions()
    diagnostic = [
        replace(row, clip=replace(row.clip, corpus="diag-corpus"))
        for row in baseline
        if row.clip.corpus == "corpus-a"
    ]
    report = compare_arms(
        baseline + diagnostic,
        {"A": candidate + diagnostic},
        plan=_DIAGNOSTIC_PLAN,
    )
    aliases = {role.corpus: role.name for role in _DIAGNOSTIC_PLAN.diagnostics}
    markdown = format_confusion_diagnostics_markdown(report, corpus_aliases=aliases)
    assert "| Baseline | diagnostic |" in markdown
    assert "diag-corpus" not in markdown

    final_payload = _final_corpus_payload(report.baseline.corpora["corpus-a"])
    top_confusions = cast(list[dict[str, object]], final_payload["top_confusions"])
    assert top_confusions == [{"label": "angry", "predicted": "happy", "mean_clips": 3.0}]
    assert set(final_payload) == {"clips", "groups", "uar", "ece", "recall", "top_confusions"}


def test_per_class_precision_and_f1_exact_math_including_zero_predicted() -> None:
    labels = ("angry", "happy", "sad")
    # corpus-a:
    #   angry (2 clips): 1 -> angry, 1 -> happy  => TP=1, support=2, pred=2 (1 from angry + 1 from sad)
    #   happy (2 clips): 2 -> happy              => TP=2, support=2, pred=4 (1 from angry + 2 from happy + 1 from sad)
    #   sad   (2 clips): 1 -> angry, 1 -> happy  => TP=0, support=2, pred=0 (zero-predicted safe 0.0)
    # corpus-b:
    #   angry (2 clips): 2 -> angry              => TP=2, support=2, pred=2
    #   happy (2 clips): 2 -> happy              => TP=2, support=2, pred=2
    #   sad   (2 clips): 2 -> sad                => TP=2, support=2, pred=2
    schedule: list[tuple[str, str, str, str]] = [
        ("corpus-a", "a0", "angry", "angry"),
        ("corpus-a", "a1", "angry", "happy"),
        ("corpus-a", "h0", "happy", "happy"),
        ("corpus-a", "h1", "happy", "happy"),
        ("corpus-a", "s0", "sad", "angry"),
        ("corpus-a", "s1", "sad", "happy"),
        ("corpus-b", "a0", "angry", "angry"),
        ("corpus-b", "a1", "angry", "angry"),
        ("corpus-b", "h0", "happy", "happy"),
        ("corpus-b", "h1", "happy", "happy"),
        ("corpus-b", "s0", "sad", "sad"),
        ("corpus-b", "s1", "sad", "sad"),
    ]
    baseline = [
        Prediction(DevClip(corpus, clip_id, clip_id[0]), seed, truth, {pred: 1.0})
        for corpus, clip_id, truth, pred in schedule
        for seed in OUTER_SEEDS
    ]
    perfect = [Prediction(row.clip, row.seed, row.label, {row.label: 1.0}) for row in baseline]
    plan = ScoringPlan(
        ("corpus-a", "corpus-b"),
        corpus_labels={"corpus-a": labels, "corpus-b": labels},
    )
    report = compare_arms(baseline, {"A": perfect}, plan=plan)

    corpus_a = report.baseline.corpora["corpus-a"]
    assert corpus_a.recall == pytest.approx({"angry": 0.5, "happy": 1.0, "sad": 0.0})
    assert corpus_a.precision == pytest.approx({"angry": 0.5, "happy": 0.5, "sad": 0.0})
    assert corpus_a.f1 == pytest.approx({"angry": 0.5, "happy": 2 / 3, "sad": 0.0})

    # Pooled primary across corpus-a + corpus-b:
    #   angry: TP=3, support=4, pred=4 => recall=3/4, precision=3/4, f1=6/8=3/4
    #   happy: TP=4, support=4, pred=6 => recall=1.0, precision=4/6=2/3, f1=8/10=0.8
    #   sad:   TP=2, support=4, pred=2 => recall=0.5, precision=1.0, f1=4/6=2/3
    assert report.baseline.primary_recall == pytest.approx(
        {"angry": 0.75, "happy": 1.0, "sad": 0.5}
    )
    assert report.baseline.primary_precision == pytest.approx(
        {"angry": 0.75, "happy": 2 / 3, "sad": 1.0}
    )
    assert report.baseline.primary_f1 == pytest.approx({"angry": 0.75, "happy": 0.8, "sad": 2 / 3})

    md = format_precision_f1_markdown(report)
    assert "### Per-Class Precision & F1" in md
    assert (
        "| Baseline | Primary (pooled) | 0.7500 / 0.7500 | 0.6667 / 0.8000 | 1.0000 / 0.6667 |"
        in md
    )
    assert "| Baseline | corpus-a | 0.5000 / 0.5000 | 0.5000 / 0.6667 | 0.0000 / 0.0000 |" in md


def test_risk_coverage_monotonicity_and_deterministic_tie_breaking() -> None:
    corpus = "corpus-a"
    labels = ("angry", "happy")
    # 10 clips (5 angry, 5 happy), calibrated confidences:
    #   6 high-confidence correct (0.95..0.85)
    #   2 medium-confidence correct (0.78, 0.74)
    #   2 low-confidence errors (0.58, 0.52) -> abstained at 80% and 60% coverage.
    clips_spec = [
        ("c0", "angry", "angry", 0.95),
        ("c1", "happy", "happy", 0.93),
        ("c2", "angry", "angry", 0.91),
        ("c3", "happy", "happy", 0.89),
        ("c4", "angry", "angry", 0.87),
        ("c5", "happy", "happy", 0.85),
        ("c6", "angry", "angry", 0.78),
        ("c7", "happy", "happy", 0.74),
        ("c8", "angry", "happy", 0.58),
        ("c9", "happy", "angry", 0.52),
    ]
    rows: list[Prediction] = []
    for clip_id, truth, pred, conf in clips_spec:
        other = "happy" if pred == "angry" else "angry"
        probs = {pred: conf, other: round(1.0 - conf, 6)}
        for seed in OUTER_SEEDS:
            rows.append(Prediction(DevClip(corpus, clip_id, f"g{clip_id[1]}"), seed, truth, probs))

    plan = ScoringPlan((corpus,), corpus_labels={corpus: labels})
    report = compare_arms(rows, {"A": list(reversed(rows))}, plan=plan)

    rc_corpus = report.baseline.corpora[corpus].risk_coverage
    rc_primary = report.baseline.primary_risk_coverage
    assert rc_corpus == rc_primary
    assert rc_corpus == report.arms["A"].breakdown.corpora[corpus].risk_coverage
    assert [pt.kept_clips for pt in rc_corpus] == [10, 8, 6]
    assert [pt.coverage for pt in rc_corpus] == pytest.approx([1.0, 0.8, 0.6])
    assert [pt.threshold for pt in rc_corpus] == pytest.approx([0.52, 0.74, 0.85])
    assert [pt.accuracy for pt in rc_corpus] == pytest.approx([0.8, 1.0, 1.0])
    assert [pt.uar for pt in rc_corpus] == pytest.approx([0.8, 1.0, 1.0])
    # Monotonic rise in accuracy, UAR, and threshold as low-confidence errors are abstained.
    assert rc_corpus[0].accuracy < rc_corpus[1].accuracy <= rc_corpus[2].accuracy
    assert rc_corpus[0].uar < rc_corpus[1].uar <= rc_corpus[2].uar
    assert rc_corpus[0].threshold < rc_corpus[1].threshold < rc_corpus[2].threshold
    assert isinstance(rc_corpus[0], RiskCoveragePoint)

    # Deterministic tie-breaking by clip key when confidences are identical.
    tied_spec = [
        ("b_clip", "angry", "happy", 0.6),
        ("a_clip", "angry", "angry", 0.6),
        ("c_clip", "happy", "happy", 0.6),
        ("d_clip", "happy", "angry", 0.6),
        ("e_clip", "angry", "angry", 0.6),
    ]
    tied_rows = [
        Prediction(
            DevClip(corpus, clip_id, clip_id),
            seed,
            truth,
            {pred: conf, ("happy" if pred == "angry" else "angry"): 1.0 - conf},
        )
        for clip_id, truth, pred, conf in tied_spec
        for seed in OUTER_SEEDS
    ]
    tied_report = compare_arms(tied_rows, {"A": list(reversed(tied_rows))}, plan=plan)
    assert (
        tied_report.baseline.corpora[corpus].risk_coverage
        == tied_report.arms["A"].breakdown.corpora[corpus].risk_coverage
    )
    # At 60% coverage (3 of 5 clips), tie-break selects a_clip (ok), b_clip (wrong), c_clip (ok).
    assert tied_report.baseline.corpora[corpus].risk_coverage[2].kept_clips == 3
    assert tied_report.baseline.corpora[corpus].risk_coverage[2].accuracy == pytest.approx(2 / 3)

    md = format_risk_coverage_markdown(report)
    assert "### Risk–Coverage (Abstention)" in md
    assert "| Baseline | Primary (pooled) | 80.0% | 8 | 0.7400 | 1.0000 | 1.0000 |" in md
    assert "pools clips across primary corpora" in md


def test_natural_corpora_optional_backward_compat_and_natural_uar_metric(tmp_path: Path) -> None:
    from ser._internal.bench.canonical_json import JsonValue

    # 1. Backward compatibility: omitting natural_corpora from plan JSON works unchanged.
    raw_plan: dict[str, JsonValue] = {
        "primary_corpora": list(_PRIMARY),
        "corpus_labels": {corpus: list(_LABELS) for corpus in _PRIMARY},
    }
    parsed_without = parse_scoring_plan(raw_plan)
    assert parsed_without.natural_corpora == ()

    baseline, candidate = _predictions()
    report_without = compare_arms(baseline, {"A": candidate}, plan=parsed_without)
    assert "natural_uar" not in report_without.arms["A"].metrics

    # 2. When natural_corpora is present, natural_uar is computed and rendered in markdown.
    natural_payload: dict[str, JsonValue] = {
        **raw_plan,
        "natural_corpora": ["corpus-a", "corpus-c"],
    }
    natural_plan = parse_scoring_plan(natural_payload)
    assert natural_plan.natural_corpora == ("corpus-a", "corpus-c")
    # Make corpus-a and corpus-c match candidate (UAR 1.0) while others stay baseline (0.625).
    mixed_candidate = [
        cand if cand.clip.corpus in {"corpus-a", "corpus-c"} else base
        for base, cand in zip(baseline, candidate, strict=True)
    ]
    report_with = compare_arms(baseline, {"A": mixed_candidate}, plan=natural_plan)
    natural_metric = report_with.arms["A"].metrics["natural_uar"]
    assert natural_metric.baseline == pytest.approx(0.625)
    assert natural_metric.candidate == pytest.approx(1.0)
    assert natural_metric.delta == pytest.approx(0.375)

    # CLI compare renders "Natural UAR", Precision & F1, and Risk-Coverage sections.
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(asdict(natural_plan)), encoding="utf-8")
    base_path, cand_path = tmp_path / "base.jsonl", tmp_path / "cand.jsonl"
    for path, rows in ((base_path, baseline), (cand_path, mixed_candidate)):
        path.write_text(
            "".join(
                json.dumps(
                    asdict(row.clip)
                    | {key: value for key, value in asdict(row).items() if key != "clip"}
                )
                + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )
    md_path, json_path = tmp_path / "report.md", tmp_path / "report.json"
    assert (
        main(
            [
                "compare",
                "--plan",
                str(plan_path),
                "--baseline",
                str(base_path),
                "--candidate",
                "A",
                str(cand_path),
                "--markdown-out",
                str(md_path),
                "--json-out",
                str(json_path),
            ]
        )
        == 0
    )
    md = md_path.read_text(encoding="utf-8")
    assert "| A | Natural UAR | 0.625000 | 1.000000 | +0.375000 |" in md
    assert "### Per-Class Precision & F1" in md
    assert "### Risk–Coverage (Abstention)" in md
    assert "Pooled primary class precision." in md
    assert "Pooled primary class F1." in md

    # 3. Validation rejects unknown or duplicate natural_corpora.
    unknown_payload: dict[str, JsonValue] = {**raw_plan, "natural_corpora": ["unknown-corpus"]}
    with pytest.raises(ValueError, match="natural_corpora references unknown corpora"):
        parse_scoring_plan(unknown_payload)
    dup_payload: dict[str, JsonValue] = {
        **raw_plan,
        "natural_corpora": ["corpus-a", "corpus-a"],
    }
    with pytest.raises(ValueError, match="natural_corpora must contain unique nonempty"):
        parse_scoring_plan(dup_payload)


def test_natural_uar_does_not_alter_tie_break_winner() -> None:
    baseline, candidate = _predictions()
    diagnostic = [
        Prediction(DevClip(corpus, label, "group"), seed, label, {label: 1.0})
        for corpus in ("corpus-f", "diag-corpus")
        for label in ("angry", "disgust", "fearful", "sad", "happy")
        for seed in OUTER_SEEDS
    ]
    diag_incorrect = [
        replace(row, probabilities={"angry": 1.0}) if row.clip.corpus == "corpus-f" else row
        for row in diagnostic
    ]
    # Arm A wins on corpus-a (the natural corpus) and loses on corpus-b; Arm B does the opposite,
    # so both arms have identical primary.uar (overlapping CIs) and differ on natural_uar (A > B)
    # and secondary.uar (B > A). Winner must be B regardless of whether natural_corpora is set.
    arm_a_primary = [
        base if cand.clip.corpus == "corpus-b" else cand
        for base, cand in zip(baseline, candidate, strict=True)
    ]
    arm_b_primary = [
        base if cand.clip.corpus == "corpus-a" else cand
        for base, cand in zip(baseline, candidate, strict=True)
    ]
    arm_a = arm_a_primary + diag_incorrect
    arm_b = arm_b_primary + diagnostic

    report_without = compare_arms(
        baseline + diag_incorrect,
        {"A": arm_a, "B": arm_b},
        plan=_DIAGNOSTIC_PLAN,
    )
    report_with = compare_arms(
        baseline + diag_incorrect,
        {"A": arm_a, "B": arm_b},
        plan=replace(_DIAGNOSTIC_PLAN, natural_corpora=("corpus-a",)),
    )
    assert report_without.winner == "B"
    assert (
        report_with.arms["A"].metrics["natural_uar"].candidate
        > report_with.arms["B"].metrics["natural_uar"].candidate
    )
    assert report_with.winner == report_without.winner == "B"


def test_ablation_fit_thread_limit_defaults_and_parses_positive_int(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ser._internal.bench.ablation_runner import _ablation_fit_thread_limit
    from ser._internal.models.fast_training import FIT_THREAD_LIMIT

    monkeypatch.delenv("SER_ABLATION_FIT_THREADS", raising=False)
    assert _ablation_fit_thread_limit() == FIT_THREAD_LIMIT == 1

    for blank in ("", "   "):
        monkeypatch.setenv("SER_ABLATION_FIT_THREADS", blank)
        assert _ablation_fit_thread_limit() == FIT_THREAD_LIMIT

    monkeypatch.setenv("SER_ABLATION_FIT_THREADS", "8")
    assert _ablation_fit_thread_limit() == 8

    monkeypatch.setenv("SER_ABLATION_FIT_THREADS", " 4 ")
    assert _ablation_fit_thread_limit() == 4


@pytest.mark.parametrize("raw", ["0", "-2", "abc", "true", "1.5"])
def test_ablation_fit_thread_limit_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    from ser._internal.bench.ablation_runner import _ablation_fit_thread_limit

    monkeypatch.setenv("SER_ABLATION_FIT_THREADS", raw)
    with pytest.raises(ValueError, match="SER_ABLATION_FIT_THREADS must be a positive integer"):
        _ablation_fit_thread_limit()


def test_run_arms_passes_resolved_fit_thread_limit_and_preserves_run_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ser._internal.bench import ablation_runner
    from ser._internal.bench.canonical_json import dumps_document
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.data import Utterance
    from ser._internal.data.pooled_feature_cache import PooledFeatureCache, PooledFeatures
    from ser._internal.heads.torch_trainer import _scoped_torch_determinism
    from ser._internal.models.feature_runtime_encoding import MEDIUM_AUDIO_FORM
    from ser._internal.models.medium_feature_dataset import medium_pooling_id
    from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256
    from ser._internal.repr.onnx_xlsr import PINNED_ONNX_GRAPHS
    from ser.config import get_settings

    model_id = default_profile_model_id("medium")
    repo, _, revision = model_id.rpartition("@")
    pin = PINNED_ONNX_GRAPHS[repo, revision]
    graph = tmp_path / "model.onnx"
    graph.touch()
    (tmp_path / "export-record.json").write_bytes(
        dumps_document(
            {
                "schema": "ser.medium.onnx-export-record/v1",
                "source_id": model_id,
                "kind": "onnx-int8",
                "source_sha256": PINNED_FILE_SHA256[repo, revision],
                "onnx_sha256": pin.sha256,
                "onnx_size_bytes": pin.size_bytes,
                "max_chunk_seconds": 10,
                "opset_version": pin.opset_version,
                "quantization_options": dict(pin.quantization_options),
            }
        )
    )
    namespace = f"medium_embeddings_onnx_int8_{pin.sha256}"
    cache_root = tmp_path / namespace
    cache = PooledFeatureCache(
        cache_root, encoder_identity={"namespace": namespace, "dtype": "onnx-int8"}
    )
    settings = get_settings()
    runtime = settings.medium_runtime

    def sources(split: Literal["train", "dev"], groups: int) -> list[ablation_runner.SourceClip]:
        items: list[ablation_runner.SourceClip] = []
        for group in range(groups):
            for label, feature in (("angry", -1.0), ("happy", 1.0)):
                clip_id = f"{split}-{group}-{label}"
                audio = tmp_path / f"{clip_id}.wav"
                audio.write_text(clip_id, encoding="utf-8")
                pooled = PooledFeatures(
                    np.array([[feature, 1.0]]), np.array([0.0]), np.array([1.0]), 1.0, "hf_xlsr"
                )
                cache.get_or_compute_pooled(
                    audio_path=str(audio),
                    backend_id="hf_xlsr",
                    model_id=model_id,
                    frame_size_seconds=runtime.pool_window_size_seconds,
                    frame_stride_seconds=runtime.pool_window_stride_seconds,
                    audio_form=MEDIUM_AUDIO_FORM,
                    pooling=medium_pooling_id(),
                    compute=lambda: pooled,  # noqa: B023
                )
                items.append(
                    ablation_runner.SourceClip(
                        DevClip("crema-d", clip_id, f"{split}-{group}"),
                        Utterance(
                            schema_version=1,
                            corpus="crema-d",
                            sample_id=clip_id,
                            audio_path=audio,
                            label=label,
                            split=split,
                        ),
                    )
                )
        return items

    train_clips, dev_clips = sources("train", 3), sources("dev", 3)
    observed_limits: list[object] = []
    observed_torch_threads: list[int] = []
    original_train_torch = ablation_runner.train_torch_mlp_head

    def spy_threadpool_limits(*, limits: object = None) -> object:
        observed_limits.append(limits)
        return nullcontext()

    def spy_train_torch_mlp_head(*args: object, **kwargs: object) -> object:
        observed_torch_threads.append(cast(int, kwargs["num_threads"]))
        return original_train_torch(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ablation_runner, "threadpool_limits", spy_threadpool_limits)
    monkeypatch.setattr(ablation_runner, "train_torch_mlp_head", spy_train_torch_mlp_head)

    out_default = tmp_path / "runs-default"
    monkeypatch.delenv("SER_ABLATION_FIT_THREADS", raising=False)
    ablation_runner.run_arms(
        train_clips,
        dev_clips,
        settings=settings,
        cache_root=cache_root,
        graph=graph,
        out=out_default,
        arms=("C",),
        seeds=(42,),
    )

    out_multi = tmp_path / "runs-multi"
    monkeypatch.setenv("SER_ABLATION_FIT_THREADS", "4")
    ablation_runner.run_arms(
        train_clips,
        dev_clips,
        settings=settings,
        cache_root=cache_root,
        graph=graph,
        out=out_multi,
        arms=("C",),
        seeds=(42,),
    )

    assert observed_limits == [1, 4]
    assert observed_torch_threads == [1, 4]
    assert (out_default / "run.json").read_bytes() == (out_multi / "run.json").read_bytes()
    assert "fit_threads" not in json.loads((out_multi / "run.json").read_bytes())

    # Verify _scoped_torch_determinism sets the requested thread count and restores the prior one.
    thread_history: list[int] = []

    class _FakeTorch:
        class random:
            @staticmethod
            def get_rng_state() -> object:
                return "rng"

            @staticmethod
            def set_rng_state(_state: object) -> None:
                return None

        default_generator = SimpleNamespace(manual_seed=lambda _seed: None)

        @staticmethod
        def get_num_threads() -> int:
            return 2

        @staticmethod
        def set_num_threads(n: int) -> None:
            thread_history.append(n)

    with _scoped_torch_determinism(_FakeTorch, seed=42, num_threads=6):
        pass
    assert thread_history == [6, 2]
