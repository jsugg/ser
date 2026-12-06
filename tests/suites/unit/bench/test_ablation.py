"""Frozen dev partition and paired ablation metrics."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from ser._internal.bench.ablation import (
    OUTER_SEEDS,
    DevClip,
    DiagnosticRole,
    MetricComparison,
    Prediction,
    ScoringPlan,
    compare_arms,
    partition_dev,
    promotion_failures,
)
from ser._internal.bench.bootstrap import draw_indices

main = cast(Callable[[list[str]], int], import_module("scripts.eval_ablation").main)
_PLAN = ScoringPlan(("corpus-a", "corpus-b", "corpus-c", "corpus-d", "corpus-e"))
_DIAGNOSTIC_PLAN = replace(
    _PLAN,
    diagnostics=(
        DiagnosticRole("secondary", "corpus-f"),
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


def test_cli_partitions_dev_and_writes_both_report_formats(tmp_path: Path) -> None:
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
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    from ser._internal.bench.canonical_json import dumps_document, dumps_lines
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.data.pooled_feature_cache import PooledFeatureCache, PooledFeatures
    from ser._internal.models.artifact_safe import verify_artifact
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

    train, dev = manifest("train", 145), manifest("dev", 2)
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
    assert main(fit_args + ["--seed", "42"]) == 0, capsys.readouterr().err
    seed42 = out / "Baseline" / "42"
    model = seed42 / "model.ser"
    timestamp = model.stat().st_mtime_ns
    verified = verify_artifact(model.read_bytes())
    assert verified.calibration is not None and verified.calibration.n_samples == 2
    prediction_rows = [
        json.loads(line) for line in (seed42 / "predictions.jsonl").read_bytes().splitlines()
    ]
    assert len(prediction_rows) == 2
    assert {row["split"] for row in prediction_rows} == {"dev-select"}
    assert caplog.text.index(
        "dev-fit groups=1 clips=2 dev-select groups=1 clips=2"
    ) < caplog.text.index("Baseline seed=42 start")

    assert main(fit_args) == 0, capsys.readouterr().err
    assert "Baseline seed=42 already completed" in caplog.text
    assert model.stat().st_mtime_ns == timestamp

    d2_args = args[:-1] + ["D2", "--train", str(train), "--dev", str(dev), "--seed", "42"]
    assert main(d2_args) == 0, capsys.readouterr().err
    distilled = verify_artifact((out / "D2" / "42" / "model.ser").read_bytes())
    assert distilled.calibration is not None and distilled.calibration.n_samples == 2

    test = manifest("test", 1)
    final_args = args + ["--test", str(test), "--final-frozen"]
    assert main(final_args + ["--cache-layout", "legacy-frame-key"]) == 2
    assert "same pooled cache format" in capsys.readouterr().err
    assert main(final_args) == 0, capsys.readouterr().err
    metrics = json.loads((out / "final-frozen" / "metrics.json").read_bytes())
    assert metrics["arm"] == "Baseline"
    assert metrics["corpora"]["crema-d"]["clips"] == 2
    assert main(args + ["--test", str(tmp_path / "missing.jsonl"), "--final-frozen"]) == 2
    assert "final evaluation already published" in capsys.readouterr().err


def test_reads_legacy_frame_key(tmp_path: Path) -> None:
    from hashlib import sha256

    from ser._internal.data.pooled_feature_cache import PooledFeatureCache, PooledFeatures

    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"cached source")
    frame_binding = {
        "audio_sha256": sha256(audio.read_bytes()).hexdigest(),
        "backend_id": "hf_xlsr",
        "model_id": "test",
        "frame_size_seconds": 3.0,
        "frame_stride_seconds": 1.0,
        "segment_start_seconds": 0.123457,
        "segment_duration_seconds": 1.0,
    }
    frame_key = sha256(
        json.dumps(frame_binding, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    key = sha256(
        json.dumps({"frame_key": frame_key, "pooling": "mean_std_pool/v1"}, sort_keys=True).encode()
    ).hexdigest()
    entry = tmp_path / "pooled" / "hf_xlsr" / "test" / f"{key}.npz"
    entry.parent.mkdir(parents=True)
    np.savez(
        entry,
        features=np.ones((1, 2)),
        window_start_seconds=np.array([0.0]),
        window_end_seconds=np.array([1.0]),
        sequence_end_seconds=np.array(1.0),
        backend_id="hf_xlsr",
    )

    def forbidden() -> PooledFeatures:
        raise AssertionError("a read-only lookup called the encoder")

    cache = PooledFeatureCache(tmp_path, read_only=True, legacy_frame_key=True)
    pooled, hit = cache.get_or_compute_pooled(
        audio_path=str(audio),
        backend_id="hf_xlsr",
        model_id="test",
        frame_size_seconds=3.0,
        frame_stride_seconds=1.0,
        start_seconds=0.1234567,
        duration_seconds=1.0,
        pooling="new-pooling-identity",
        compute=forbidden,
    )
    assert hit and pooled.features.tolist() == [[1.0, 1.0]]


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
