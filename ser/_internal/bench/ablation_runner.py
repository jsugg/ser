"""Fit and evaluate the frozen ablation arms from graph-bound pooled features."""

from __future__ import annotations

import fcntl
import logging
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from tempfile import TemporaryFile
from threading import Event, Thread
from typing import Final

import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from ser import __version__
from ser._internal.analysis.backend import BackendFrame, BackendScores, coverage_weighted_mean
from ser._internal.analysis.medium import _clamp_window_spans
from ser._internal.analysis.pipeline import validated_scores
from ser._internal.bench.ablation import (
    OUTER_SEEDS,
    CorpusBreakdown,
    DevClip,
    Prediction,
    compare_arms,
    parse_scoring_plan,
    partition_dev,
    read_predictions,
    summarize_final,
)
from ser._internal.bench.canonical_json import dumps_document, dumps_lines, loads_strict, sha256_hex
from ser._internal.config.schema import MediumOnnxEncoder, NeuralNetConfig, default_profile_model_id
from ser._internal.data import Utterance
from ser._internal.data.pooled_feature_cache import PooledFeatureCache, PooledFeatures
from ser._internal.heads.torch_trainer import TorchHeadTrainConfig, train_torch_mlp_head
from ser._internal.models.artifact_persistence import atomic_write_bytes
from ser._internal.models.artifact_safe import (
    VerifiedArtifact,
    declare_calibration,
    encode_model,
    model_created_at,
    scaled_probabilities,
    training_inventory_bytes,
    verify_artifact,
)
from ser._internal.models.fast_training import FIT_THREAD_LIMIT, _training_licences
from ser._internal.models.feature_runtime_encoding import MEDIUM_AUDIO_FORM
from ser._internal.models.medium_feature_dataset import medium_pooling_id
from ser._internal.models.medium_noise_controls import apply_medium_noise_controls
from ser._internal.models.medium_onnx_training import encoder_runtime_for, read_export_record
from ser._internal.models.medium_training_preparation import _fit_dev_calibration
from ser._internal.models.training_execution import _torch_wave2_fields
from ser._internal.models.training_preparation import can_early_stop
from ser._internal.models.training_readiness import medium_embedding_cache_name
from ser._internal.models.training_support import create_classifier
from ser._internal.models.training_types import EncoderCalibrationExample
from ser._internal.models.utterance_sampling import window_sample_weights
from ser._internal.repr.layer_selection import resolve_layer_selection_policy
from ser.config import AppConfig
from ser.runtime.contracts import TrainingAudioForm

ARMS: Final = ("Baseline", "A", "B", "C", "D1", "D2")
HEARTBEAT_SECONDS: Final = 300
_LOG = logging.getLogger(__name__)
_MODEL_ID: Final = default_profile_model_id("medium")


def _ablation_fit_thread_limit() -> int:
    raw = os.environ.get("SER_ABLATION_FIT_THREADS")
    if raw is None or not raw.strip():
        return FIT_THREAD_LIMIT
    try:
        value = int(raw.strip())
    except ValueError as error:
        raise ValueError("SER_ABLATION_FIT_THREADS must be a positive integer") from error
    if value <= 0:
        raise ValueError("SER_ABLATION_FIT_THREADS must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class SourceClip:
    clip: DevClip
    sample: Utterance


@dataclass(frozen=True, slots=True)
class _Cache:
    features: PooledFeatureCache
    settings: AppConfig
    encoder: MediumOnnxEncoder

    def require_entry(self, sample: Utterance) -> None:
        if not sample.audio_path.is_file():
            raise ValueError(f"test audio file is missing: {sample.audio_path}")
        runtime = self.settings.medium_runtime
        entry = self.features._pooled_entry_path(
            source_path=sample.audio_path,
            backend_id="hf_xlsr",
            model_id=_MODEL_ID,
            frame_size_seconds=runtime.pool_window_size_seconds,
            frame_stride_seconds=runtime.pool_window_stride_seconds,
            start_seconds=sample.start_seconds,
            duration_seconds=sample.duration_seconds,
            audio_form=MEDIUM_AUDIO_FORM,
            pooling=medium_pooling_id(),
        )
        if not entry.is_file():
            raise ValueError(f"{sample.corpus}/{sample.sample_id}: missing pooled cache entry")

    def read(self, sample: Utterance) -> PooledFeatures:
        runtime = self.settings.medium_runtime

        def cache_miss() -> PooledFeatures:
            raise RuntimeError("ablation requires precomputed pooled features")

        try:
            pooled, _ = self.features.get_or_compute_pooled(
                audio_path=str(sample.audio_path),
                backend_id="hf_xlsr",
                model_id=_MODEL_ID,
                frame_size_seconds=runtime.pool_window_size_seconds,
                frame_stride_seconds=runtime.pool_window_stride_seconds,
                start_seconds=sample.start_seconds,
                duration_seconds=sample.duration_seconds,
                audio_form=MEDIUM_AUDIO_FORM,
                pooling=medium_pooling_id(),
                compute=cache_miss,
            )
        except (OSError, ValueError) as error:
            raise ValueError(f"{sample.corpus}/{sample.sample_id}: {error}") from error
        return pooled


def _open_cache(root: Path, graph: Path, out: Path, settings: AppConfig) -> _Cache:
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("the output directory must be outside the pooled cache")
    if resolve_layer_selection_policy().needs_hidden_states:
        raise ValueError("ablation requires last-layer ONNX Int8 pooled features")
    encoder = read_export_record(graph, model_id=_MODEL_ID)
    settings = replace(
        settings, medium_training=replace(settings.medium_training, onnx_encoder=encoder)
    )
    namespace = medium_embedding_cache_name(settings)
    if root.name != namespace or not (root / "pooled").is_dir():
        raise ValueError(f"expected the existing graph-bound cache directory {namespace}/pooled")
    features = PooledFeatureCache(
        root,
        encoder_identity={"namespace": namespace, "dtype": "onnx-int8"},
        read_only=True,
    )
    return _Cache(features, settings, encoder)


@contextmanager
def _heartbeat(step: str) -> Iterator[None]:
    started = Event()

    def report() -> None:
        while not started.wait(HEARTBEAT_SECONDS):
            _LOG.info("%s heartbeat", step)

    _LOG.info("%s start", step)
    thread = Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        started.set()
        thread.join()


@contextmanager
def _job_lock(directory: Path, cache_root: Path) -> Iterator[None]:
    if (directory / ".lock").resolve().is_relative_to(cache_root.resolve()):
        raise ValueError("the output directory must be outside the pooled cache")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _examples(
    cache: _Cache, clips: Sequence[SourceClip]
) -> list[EncoderCalibrationExample[Utterance]]:
    examples = []
    for source in clips:
        pooled = cache.read(source.sample)
        spans = _clamp_window_spans(
            list(
                zip(
                    pooled.window_start_seconds.tolist(),
                    pooled.window_end_seconds.tolist(),
                    strict=True,
                )
            ),
            pooled.sequence_end_seconds,
        )
        if not spans:
            raise ValueError(f"no pooled windows for {source.clip.key!r}")
        examples.append((source.sample, spans, pooled.features[: len(spans)]))
    return examples


@dataclass(frozen=True, slots=True)
class _Windows:
    x: NDArray[np.float32]
    labels: list[str]
    ids: list[str]
    corpora: list[str]


def _windows(
    examples: Iterable[tuple[Utterance, NDArray[np.float64]]],
    *,
    noise_settings: AppConfig | None = None,
) -> _Windows:
    matrices, labels, ids, corpora = [], [], [], []
    for sample, matrix in examples:
        if noise_settings is not None:
            training = noise_settings.medium_training
            matrix, _ = apply_medium_noise_controls(
                matrix,
                min_window_std=training.min_window_std,
                max_windows_per_clip=training.max_windows_per_clip,
            )
        matrices.append(matrix.astype(np.float32))
        labels.extend([sample.require_label()] * len(matrix))
        ids.extend([sample.sample_id] * len(matrix))
        corpora.extend([sample.corpus] * len(matrix))
    return _Windows(np.concatenate(matrices), labels, ids, corpora)


def _torch_config(arm: str, seed: int) -> TorchHeadTrainConfig:
    adjustment = {"D1": 1.0, "D2": 0.5}.get(arm, 0.0)
    return TorchHeadTrainConfig(
        seed=seed,
        dropout=0.25,
        label_smoothing=0.05,
        noise_std=0.02,
        mixup_alpha=0.2 if arm == "B" else 0.0,
        max_epochs=80,
        patience=12,
        logit_adjust_tau=adjustment,
        ensemble_seeds=5 if adjustment else None,
        distill_temperature=2.0,
        distill_alpha=0.5,
    )


def _fit(
    settings: AppConfig,
    arm: str,
    seed: int,
    train: _Windows,
    dev_fit: _Windows,
    *,
    fit_threads: int = FIT_THREAD_LIMIT,
) -> Pipeline:
    weights = (
        np.asarray(
            window_sample_weights(sample_ids=train.ids, corpora=train.corpora, labels=train.labels),
            dtype=np.float64,
        )
        if arm in ("A", "B", "C", "D2")
        else None
    )
    if arm in ("Baseline", "A"):
        settings = replace(settings, nn=NeuralNetConfig(random_state=seed))
        pipeline = create_classifier(
            settings, early_stopping=can_early_stop(train.labels, validation_fraction=0.1)
        )
        if not isinstance(pipeline, Pipeline):
            raise ValueError("expected a scaler and sklearn MLP pipeline")
        fit_params = {"classifier__sample_weight": weights} if weights is not None else {}
        pipeline.fit(train.x, train.labels, **fit_params)
        return pipeline
    return train_torch_mlp_head(
        x_train=train.x,
        y_train=train.labels,
        config=_torch_config(arm, seed),
        sample_weight=weights,
        x_dev=dev_fit.x,
        y_dev=dev_fit.labels,
        dev_sample_ids=dev_fit.ids,
        num_threads=fit_threads,
    ).pipeline


def _export(
    model: Pipeline,
    cache: _Cache,
    train: Sequence[SourceClip],
    fitted: _Windows,
    dev_fit: Sequence[EncoderCalibrationExample[Utterance]],
    split_digest: str,
    *,
    arm: str,
    seed: int,
) -> bytes:
    runtime = cache.settings.medium_runtime
    samples = [source.sample for source in train] + [sample for sample, _, _ in dev_fit]
    artifact = encode_model(
        model,
        model_id=_MODEL_ID,
        encoder_model_id=_MODEL_ID,
        profile="medium",
        feature_version=1,
        frame_size_seconds=runtime.pool_window_size_seconds,
        frame_stride_seconds=runtime.pool_window_stride_seconds,
        pooling_strategy="mean_std",
        training_audio=TrainingAudioForm(16000, 1, True),
        datasets=_training_licences(samples),
        split_ledger_digest=split_digest,
        ser_version=__version__,
        training_rows_sha256=sha256_hex(training_inventory_bytes(fitted.ids)),
        encoder_runtime=encoder_runtime_for(cache.encoder),
        created_at=model_created_at(),
        torch_head_training=(
            _torch_wave2_fields(_torch_config(arm, seed)) if arm in {"D1", "D2"} else None
        ),
    )
    verified = verify_artifact(artifact)
    calibration = _fit_dev_calibration(verified, dev_fit)
    return declare_calibration(verified, calibration)


def _predict(
    model: VerifiedArtifact,
    examples: Sequence[EncoderCalibrationExample[Utterance]],
    clips: Sequence[SourceClip],
    seed: int,
    split: str,
) -> Iterator[Prediction]:
    calibration = model.calibration
    if calibration is None:
        raise ValueError("ablation model is missing its dev-fit temperature")
    classifier = model.classifier
    for (sample, spans, windows), source in zip(examples, clips, strict=True):
        probabilities = scaled_probabilities(classifier.logits(windows), calibration.temperature)
        frames = tuple(
            BackendFrame(start, end, dict(zip(model.labels, map(float, vector), strict=True)))
            for (start, end), vector in zip(spans, probabilities, strict=True)
        )
        duration = spans[-1][1]
        scores = validated_scores(
            BackendScores(coverage_weighted_mean(frames, duration), frames), model.labels, duration
        )
        if scores is None:
            raise ValueError(f"invalid pooled scores for {source.clip.key!r}")
        yield Prediction(source.clip, seed, sample.require_label(), scores.labels, split)


def _prediction_lines(predictions: Iterable[Prediction]) -> bytes:
    return dumps_lines(
        asdict(row.clip)
        | {
            "seed": row.seed,
            "split": row.split,
            "label": row.label,
            "probabilities": dict(row.probabilities),
        }
        for row in predictions
    )


def _input_digest(*partitions: Sequence[SourceClip]) -> str:
    return sha256_hex(
        dumps_document(
            [
                [source.sample.to_record() | {"group_id": source.clip.group_id} for source in rows]
                for rows in partitions
            ]
        )
    )


def _completion_identity(run_digest: str, arm: str, seed: int) -> str:
    return sha256_hex(dumps_document([run_digest, arm, seed]))


def _completion_digest(directory: Path, identity: str) -> str | None:
    marker = directory / "done.json"
    if not marker.exists():
        return None
    raw = marker.read_bytes()
    record = loads_strict(raw)
    if not isinstance(record, dict) or record.get("input_sha256") != identity:
        raise ValueError(f"{directory} was completed with different inputs; use a new --out-dir")
    if any(
        not (directory / output).is_file()
        or sha256_hex((directory / output).read_bytes()) != record.get(output)
        for output in ("model.ser", "predictions.jsonl")
    ):
        return None
    return sha256_hex(raw)


def completion_hashes(out: Path) -> dict[str, dict[str, str]]:
    """Bind a selection to all completed arms, including their model and prediction files."""
    run_digest = sha256_hex((out / "run.json").read_bytes())
    hashes: dict[str, dict[str, str]] = {}
    for arm, seed in product(ARMS, OUTER_SEEDS):
        directory = out / arm / str(seed)
        digest = _completion_digest(directory, _completion_identity(run_digest, arm, seed))
        if digest is None:
            raise ValueError(f"ablation run is incomplete for {arm} seed={seed}")
        hashes.setdefault(arm, {})[str(seed)] = digest
    return hashes


def run_arms(
    train: Sequence[SourceClip],
    dev: Sequence[SourceClip],
    *,
    settings: AppConfig,
    cache_root: Path,
    graph: Path,
    out: Path,
    arms: Sequence[str],
    seeds: Sequence[int],
) -> None:
    fit_threads = _ablation_fit_thread_limit()
    partition = partition_dev(source.clip for source in dev)
    lookup = {source.clip.key: source for source in dev}
    fit = [lookup[clip.key] for clip in partition.dev_fit]
    select = [lookup[clip.key] for clip in partition.dev_select]
    train = sorted(train, key=lambda source: source.clip.key)
    train_keys = {source.clip.key for source in train}
    sample_ids = {source.sample.sample_id for source in (*train, *dev)}
    train_groups = {(source.clip.corpus, source.clip.group_id) for source in train}
    dev_groups = {(source.clip.corpus, source.clip.group_id) for source in dev}
    if (
        len(sample_ids) != len(train) + len(dev)
        or train_keys & lookup.keys()
        or train_groups & dev_groups
    ):
        raise ValueError("train and dev must contain unique clips and disjoint corpus groups")
    if not (train and fit and select):
        raise ValueError("train, dev-fit and dev-select must all have clips")
    for corpus, counts in partition.counts.items():
        _LOG.info(
            "%s dev-fit groups=%d clips=%d dev-select groups=%d clips=%d",
            corpus,
            counts.dev_fit_groups,
            counts.dev_fit_clips,
            counts.dev_select_groups,
            counts.dev_select_clips,
        )

    cache = _open_cache(cache_root, graph, out, settings)
    split_digest = _input_digest(train, fit, select)
    runtime = cache.settings.medium_runtime
    fit_policy = (
        runtime.pool_window_size_seconds,
        runtime.pool_window_stride_seconds,
        settings.medium_training.min_window_std,
        settings.medium_training.max_windows_per_clip,
    )
    run_path = out / "run.json"
    run_record = dumps_document(
        {
            "protocol": "ablation-v1",
            "split_sha256": split_digest,
            "onnx_sha256": cache.encoder.onnx_sha256,
            "fit_policy": fit_policy,
            "dev_counts": {corpus: asdict(counts) for corpus, counts in partition.counts.items()},
            "seen_groups": sorted(train_groups | dev_groups),
        }
    )
    with _job_lock(out, cache_root):
        if run_path.exists():
            if run_path.read_bytes() != run_record:
                raise ValueError("this run used different inputs or settings; use a new --out-dir")
        else:
            atomic_write_bytes(run_path, run_record)
    run_digest = sha256_hex(run_record)
    train_windows = fit_windows = None
    fit_examples = select_examples = None
    for arm, seed in product(arms, seeds):
        directory = out / arm / str(seed)
        identity = _completion_identity(run_digest, arm, seed)
        with _heartbeat(f"{arm} seed={seed}"), _job_lock(directory, cache_root):
            if _completion_digest(directory, identity) is not None:
                _LOG.info("%s seed=%d already completed", arm, seed)
                continue
            with threadpool_limits(limits=fit_threads):
                if train_windows is None:
                    train_windows = _windows(
                        ((source.sample, cache.read(source.sample).features) for source in train),
                        noise_settings=settings,
                    )
                    fit_examples = _examples(cache, fit)
                    fit_windows = _windows((sample, matrix) for sample, _, matrix in fit_examples)
                    select_examples = _examples(cache, select)
                assert fit_examples is not None and fit_windows is not None
                assert select_examples is not None
                model = _fit(
                    settings, arm, seed, train_windows, fit_windows, fit_threads=fit_threads
                )
                artifact = _export(
                    model,
                    cache,
                    train,
                    train_windows,
                    fit_examples,
                    split_digest,
                    arm=arm,
                    seed=seed,
                )
                predictions = _prediction_lines(
                    _predict(verify_artifact(artifact), select_examples, select, seed, "dev-select")
                )
            atomic_write_bytes(directory / "model.ser", artifact)
            atomic_write_bytes(directory / "predictions.jsonl", predictions)
            atomic_write_bytes(
                directory / "done.json",
                dumps_document(
                    {
                        "input_sha256": identity,
                        "model.ser": sha256_hex(artifact),
                        "predictions.jsonl": sha256_hex(predictions),
                    }
                ),
            )
            _LOG.info("%s seed=%d completed", arm, seed)


def _final_corpus_payload(scores: CorpusBreakdown) -> dict[str, object]:
    return {
        "clips": scores.clips,
        "groups": scores.groups,
        "uar": scores.uar,
        "ece": scores.ece,
        "recall": dict(scores.recall),
        "top_confusions": [
            {"label": pair.label, "predicted": pair.predicted, "mean_clips": pair.mean_clips}
            for pair in scores.top_confusions
        ],
    }


def run_final(
    test_manifest: Path,
    load_test: Callable[[], Sequence[SourceClip]],
    *,
    settings: AppConfig,
    cache_root: Path,
    graph: Path,
    out: Path,
    arm: str,
    report_path: Path,
) -> None:
    """Score the promoted arm once, claiming the run after validating prerequisites.

    Manually deleting the claim marker is outside what this tool defends against.
    """
    fit_threads = _ablation_fit_thread_limit()
    final_dir = out / "final-frozen"
    with _heartbeat(f"final-frozen {arm}"), _job_lock(final_dir, cache_root):
        output = final_dir / "predictions.jsonl"
        claim = final_dir / "claim.json"
        if output.exists():
            raise ValueError(f"final evaluation already published at {output}")
        if claim.exists():
            raise ValueError(
                f"final evaluation is spent because test access was claimed at {claim}"
            )
        report_bytes = report_path.read_bytes()
        report = loads_strict(report_bytes)
        if not isinstance(report, dict) or "winner" not in report:
            raise ValueError("invalid ablation compare report")
        if report["winner"] is None:
            raise ValueError("the compare report has no winner")
        if report["winner"] != arm or arm not in ARMS[1:]:
            raise ValueError("the final arm must match the compare report winner")
        done_sha256 = report.pop("done_sha256", None)
        if completion_hashes(out) != done_sha256:
            raise ValueError("compare report completion record hashes do not match this run")
        plan = parse_scoring_plan(report.pop("plan", None))
        recomputed = compare_arms(
            read_predictions(out / ARMS[0]),
            {name: read_predictions(out / name) for name in ARMS[1:]},
            plan=plan,
        )
        if dumps_document(asdict(recomputed)) != dumps_document(report):
            raise ValueError("compare report does not match the recomputed comparison")
        cache = _open_cache(cache_root, graph, out, settings)
        run_bytes = (out / "run.json").read_bytes()
        run_record = loads_strict(run_bytes)
        if not isinstance(run_record, dict) or not isinstance(
            seen := run_record.get("seen_groups"), list
        ):
            raise ValueError("invalid ablation run record")
        seen_groups = set()
        for group in seen:
            if (
                not isinstance(group, list)
                or len(group) != 2
                or not isinstance(group[0], str)
                or not isinstance(group[1], str)
            ):
                raise ValueError("invalid held-out group ledger in the ablation run record")
            seen_groups.add((group[0], group[1]))
        run_digest = sha256_hex(run_bytes)
        models = []
        for seed in OUTER_SEEDS:
            directory = out / arm / str(seed)
            artifact = (directory / "model.ser").read_bytes()
            marker = loads_strict((directory / "done.json").read_bytes())
            identity = _completion_identity(run_digest, arm, seed)
            if (
                not isinstance(marker, dict)
                or marker.get("input_sha256") != identity
                or marker.get("model.ser") != sha256_hex(artifact)
            ):
                raise ValueError(f"model for {arm} seed={seed} has no matching completion record")
            model = verify_artifact(artifact)
            if model.encoder_runtime != encoder_runtime_for(cache.encoder):
                raise ValueError(f"model for {arm} seed={seed} used a different cache graph")
            if model.calibration is None:
                raise ValueError(f"model for {arm} seed={seed} is missing its dev-fit temperature")
            models.append(model)
        if completion_hashes(out) != done_sha256:
            raise ValueError(
                "arm completion records changed during final validation; rerun compare"
            )
        if not test_manifest.is_file():
            raise ValueError(f"test manifest is missing or not a file: {test_manifest}")
        test = sorted(load_test(), key=lambda source: source.clip.key)
        if not test or len({source.clip.key for source in test}) != len(test):
            raise ValueError(f"{test_manifest} must contain unique held-out test clips")
        if any((row.clip.corpus, row.clip.group_id) in seen_groups for row in test):
            raise ValueError("test contains a corpus group used in train or dev")
        corpora = {row.clip.corpus for row in test}
        if missing := corpora - plan.corpus_labels.keys():
            raise ValueError(f"missing label set for test corpora {sorted(missing)}")
        for row in test:
            cache.require_entry(row.sample)
        with TemporaryFile(dir=final_dir):
            pass

        report_sha256 = sha256_hex(report_bytes)
        atomic_write_bytes(
            claim,
            dumps_document(
                {
                    "arm": arm,
                    "report_sha256": report_sha256,
                    "claimed_at": datetime.now(UTC).isoformat(),
                }
            ),
        )
        try:
            scorable = {
                row.clip.corpus
                for row in test
                if row.sample.require_label() in plan.corpus_labels[row.clip.corpus]
            }
            if unscorable := corpora - scorable:
                raise ValueError(
                    f"test corpora have no clips in their scoring label sets: {sorted(unscorable)}"
                )
            with threadpool_limits(limits=fit_threads):
                examples = _examples(cache, test)
                predictions = [
                    row
                    for model, seed in zip(models, OUTER_SEEDS, strict=True)
                    for row in _predict(model, examples, test, seed, "test")
                ]
            results = summarize_final(predictions, plan.corpus_labels)
            atomic_write_bytes(
                final_dir / "metrics.json",
                dumps_document(
                    {
                        "arm": arm,
                        "report_sha256": report_sha256,
                        "seeds": OUTER_SEEDS,
                        "corpora": {
                            corpus: _final_corpus_payload(scores)
                            for corpus, scores in results.items()
                        },
                    }
                ),
            )
            atomic_write_bytes(output, _prediction_lines(predictions))
        except Exception as error:
            raise ValueError(
                f"final evaluation is spent because test access was claimed at {claim}. {error}"
            ) from error
        _LOG.info("final-frozen %s completed at %s", arm, output)
