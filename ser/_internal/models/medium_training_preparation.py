"""Medium-profile training preparation helpers for emotion-model entrypoints."""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal, Protocol, TypeVar, cast

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from ser import __version__
from ser._internal.analysis.backend import BackendFrame, BackendScores, coverage_weighted_mean
from ser._internal.analysis.medium import _clamp_window_spans
from ser._internal.analysis.pipeline import validated_scores
from ser._internal.config.schema import encoder_analysis_file
from ser._internal.data import EmbeddingCache, Utterance
from ser._internal.data.pooled_feature_cache import PooledFeatureCache, pooled_cache_enabled
from ser._internal.models.artifact_safe import (
    Calibration,
    EncoderRuntime,
    VerifiedArtifact,
    declare_calibration,
    encode_model,
    model_created_at,
    scaled_probabilities,
    verify_artifact,
)
from ser._internal.models.auxiliary_only_preparation import prepare_auxiliary_only_features
from ser._internal.models.bias_calibration import (
    class_bias_calibration_enabled,
    fit_class_bias_offsets,
    fold_bias_into_pipeline,
    pipeline_logits,
)
from ser._internal.models.dataset_splitting import (
    MediumSplitMetadata,
    medium_split_metadata_from_mapping,
)
from ser._internal.models.fast_training import (
    FIT_THREAD_LIMIT,
    _publish,
    _training_licences,
    check_fitted_rows,
    fit_temperature,
    prepared_window_ids,
    training_inventory_destination,
)
from ser._internal.models.feature_runtime_encoding import read_canonical_audio
from ser._internal.models.medium_feature_dataset import (
    encode_medium_sequence,
    pool_medium_sequence,
)
from ser._internal.models.medium_noise_controls import (
    MediumNoiseControlStats,
    merge_medium_noise_stats,
)
from ser._internal.models.medium_onnx_training import (
    encoder_runtime_for,
    encoder_runtime_report,
    selected_onnx_encoder,
)
from ser._internal.models.training_execution import (
    retain_torch_vad_head_enabled,
    retained_vad_head,
    run_medium_profile_training,
)
from ser._internal.models.training_inventory import staged_inventory_bytes
from ser._internal.models.training_orchestration import (
    PreparedFeaturePayload,
    canonical_train_partition,
    current_split_digest,
    current_training_state,
    prepare_until_quarantine_stable,
    publish_prepared_features,
    read_prepared_feature_payload,
    record_dropped_windows,
    reuse_checked_backend,
    training_meta_sample_ids,
    validate_operation_plan,
)
from ser._internal.models.training_preparation import (
    prepare_medium_training_features,
    prepare_medium_training_payload,
)
from ser._internal.models.training_readiness import TrainingMode
from ser._internal.models.training_support import WindowMeta
from ser._internal.models.training_types import (
    EncoderCalibrationExample,
    MediumTrainingPreparation,
    PersistedArtifactsLike,
    TrainingEvaluation,
)
from ser._internal.pool import (
    POOLING_STRATEGIES,
    pool_encoded_sequence,
    resolve_pooling_strategy,
    resolve_silence_gate_dbfs,
    speech_active_frame_mask,
    temporal_pooling_windows,
)
from ser._internal.repr import EncodedSequence, XLSRBackend
from ser.config import AppConfig, ProfileRuntimeConfig
from ser.runtime.contracts import TrainingAudioForm

_MetaT = TypeVar("_MetaT")
_NoiseStatsT = TypeVar("_NoiseStatsT")
_ModelT = TypeVar("_ModelT")


class ResolveRuntimeSelectorsForBackend(Protocol):
    """Callable contract for backend-aware runtime selector resolution."""

    def __call__(self, *, settings: AppConfig, backend_id: str) -> tuple[str, str]: ...


type TrainMediumProfileModelCallable = Callable[..., None]
type _CalibrationExample = EncoderCalibrationExample[Utterance]


def encoder_calibration_enabled(profile: Literal["medium", "accurate"]) -> bool:
    value = os.getenv(f"SER_{profile.upper()}_CALIBRATE", "")
    return value.strip().lower() not in {"0", "false", "no", "off"}


def eligible_calibration_dev(
    samples: Sequence[Utterance],
    train_labels: Sequence[str],
    logger: logging.Logger,
    *,
    profile: Literal["medium", "accurate"],
) -> bool:
    labels = {sample.require_label() for sample in samples}
    if len(samples) < 10 or len(labels) < 2:
        logger.warning(
            "Skipping %s calibration. Need at least 10 dev utterances and two classes.", profile
        )
        return False
    if not labels.issubset(train_labels):
        logger.warning(
            "Skipping %s calibration. Dev contains labels absent from training.", profile
        )
        return False
    return True


def medium_embedding_cache(path: Path, *, dtype: str) -> EmbeddingCache:
    """The frame cache, or the pooled cache when ``SER_MEDIUM_POOLED_CACHE`` opts in.

    Pooled entries are bound to the namespace (which carries the graph digest), dtype,
    and active encoder layer policy.
    """
    if not pooled_cache_enabled():
        return EmbeddingCache(path)
    from ser._internal.repr.layer_selection import resolve_layer_selection_policy

    identity = {"namespace": path.name, "dtype": dtype}
    layer_policy = resolve_layer_selection_policy()
    if layer_policy.needs_hidden_states:
        identity["encoder_layer_policy"] = layer_policy.policy_id
    return PooledFeatureCache(path, encoder_identity=identity)


def _pool_dev_example(
    sample: Utterance,
    backend: XLSRBackend,
    cache: EmbeddingCache,
    model_id: str,
    settings: AppConfig,
    logger: logging.Logger,
    *,
    pooling_strategy: str = "mean_std",
) -> _CalibrationExample:
    if isinstance(cache, PooledFeatureCache):
        pooled = pool_medium_sequence(
            audio_path=str(sample.audio_path),
            start_seconds=sample.start_seconds,
            duration_seconds=sample.duration_seconds,
            backend=backend,
            cache=cache,
            model_id=model_id,
            settings=settings,
            pool_features=POOLING_STRATEGIES[pooling_strategy][0],
        )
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
        return sample, spans, pooled.features[: len(spans)]
    encoded = encode_medium_sequence(
        audio_path=str(sample.audio_path),
        start_seconds=sample.start_seconds,
        duration_seconds=sample.duration_seconds,
        backend=backend,
        cache=cache,
        model_id=model_id,
        settings=settings,
        backend_id=backend.backend_id,
        logger=logger,
    )
    return pool_calibration_example(
        sample,
        encoded,
        settings.medium_runtime,
        pooling_strategy=pooling_strategy,
        silence_gate_dbfs=resolve_silence_gate_dbfs(),
    )


def pool_calibration_example(
    sample: Utterance,
    encoded: EncodedSequence,
    runtime: ProfileRuntimeConfig,
    *,
    pooling_strategy: str = "mean_std",
    silence_gate_dbfs: float | None = None,
) -> _CalibrationExample:
    windows = temporal_pooling_windows(
        encoded,
        window_size_seconds=runtime.pool_window_size_seconds,
        window_stride_seconds=runtime.pool_window_stride_seconds,
    )
    spans = _clamp_window_spans(
        [(window.start_seconds, window.end_seconds) for window in windows],
        float(encoded.frame_end_seconds[-1]),
    )
    if silence_gate_dbfs is None:
        vectors = pool_encoded_sequence(encoded, windows, strategy=pooling_strategy)
    else:
        samples, sample_rate = read_canonical_audio(
            str(sample.audio_path),
            start_seconds=sample.start_seconds,
            duration_seconds=sample.duration_seconds,
        )
        frame_mask = speech_active_frame_mask(
            samples, sample_rate, encoded, threshold_dbfs=silence_gate_dbfs
        )
        vectors = pool_encoded_sequence(
            encoded, windows, strategy=pooling_strategy, frame_active_mask=frame_mask
        )
    return sample, spans, vectors[: len(spans)]


def prepared_dev_examples(
    payload: PreparedFeaturePayload,
    samples: Sequence[Utterance],
    row_ids: Sequence[str],
    logger: logging.Logger,
    *,
    profile: Literal["medium", "accurate"],
) -> list[_CalibrationExample]:
    metadata = cast(list[dict[str, object]], payload.metadata["dev_meta"])
    if all("calibration_span" not in row for row in metadata):
        logger.warning(
            "Skipping %s calibration. Prepare the plan again to capture dev windows.", profile
        )
        return []
    indices: dict[str, list[int]] = {sample.sample_id: [] for sample in samples}
    spans: list[tuple[float, float]] = []
    for index, (sample_id, row) in enumerate(zip(row_ids, metadata, strict=True)):
        span = row.get("calibration_span")
        if (
            sample_id not in indices
            or row.get("sample_id") != sample_id
            or not isinstance(span, list)
            or len(span) != 2
            or any(type(value) not in (int, float) for value in span)
        ):
            raise ValueError(f"Invalid {profile} calibration window metadata.")
        spans.append((float(span[0]), float(span[1])))
        indices[sample_id].append(index)
    if not all(indices.values()):
        raise ValueError(f"{profile.capitalize()} calibration is missing dev windows.")
    examples = []
    for sample in samples:
        rows = indices[sample.sample_id]
        examples.append((sample, tuple(spans[index] for index in rows), payload.x_dev[rows]))
    return examples


def _fit_dev_calibration(
    verified: VerifiedArtifact, examples: Sequence[_CalibrationExample]
) -> Calibration:
    classifier = verified.classifier
    labels = verified.labels
    targets = np.asarray(
        [labels.index(sample.require_label()) for sample, _, _ in examples], dtype=np.intp
    )
    frame_logits = classifier.logits(np.concatenate([vectors for _, _, vectors in examples]))
    boundaries = np.cumsum([len(spans) for _, spans, _ in examples[:-1]])

    def probabilities_at(temperature: float) -> NDArray[np.float64]:
        scores = np.split(scaled_probabilities(frame_logits, temperature), boundaries)
        probabilities = []
        for (_, spans, _), values in zip(examples, scores, strict=True):
            frames = tuple(
                BackendFrame(start, end, dict(zip(labels, map(float, row), strict=True)))
                for (start, end), row in zip(spans, values, strict=True)
            )
            duration = spans[-1][1]
            pooled = BackendScores(coverage_weighted_mean(frames, duration), frames)
            normalized = validated_scores(pooled, labels, duration)
            if normalized is None:
                raise ValueError(f"Invalid {verified.profile} dev scores for calibration.")
            probabilities.append([normalized.labels[label] for label in labels])
        return np.asarray(probabilities, dtype=np.float64)

    return fit_temperature(probabilities_at, targets)


def _calibrate_dev_class_bias(model: object, examples: Sequence[_CalibrationExample]) -> object:
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline

    if not examples or not isinstance(model, Pipeline) or type(model) is not Pipeline:
        return model
    classifier = model.steps[1][1]
    if not isinstance(classifier, MLPClassifier):
        return model
    labels = tuple(str(label) for label in classifier.classes_)
    targets = np.asarray(
        [labels.index(sample.require_label()) for sample, _, _ in examples], dtype=np.intp
    )
    frame_logits = pipeline_logits(model, np.concatenate([vectors for _, _, vectors in examples]))
    boundaries = np.cumsum([len(spans) for _, spans, _ in examples[:-1]])
    grouped_logits = np.split(frame_logits, boundaries)
    utterance_logits: list[NDArray[np.float64]] = []
    for (_, spans, _), values in zip(examples, grouped_logits, strict=True):
        durations = np.asarray(
            [max(float(end) - float(start), 0.0) for start, end in spans],
            dtype=np.float64,
        )
        total_duration = float(np.sum(durations))
        if total_duration > 0.0:
            weights = durations / total_duration
            utterance_logits.append(weights @ values)
        else:
            utterance_logits.append(np.mean(values, axis=0))
    pooled_logits = np.asarray(utterance_logits, dtype=np.float64)
    offsets = fit_class_bias_offsets(pooled_logits, targets, n_classes=len(labels))
    return fold_bias_into_pipeline(model, offsets)


def _partition_noise_stats(sample_ids: set[str]) -> MediumNoiseControlStats:
    """Aggregates exact per-sample medium noise stats for one canonical partition."""
    aggregate = MediumNoiseControlStats()
    by_sample = current_training_state().medium_noise_stats_by_sample
    missing = sample_ids.difference(by_sample)
    if missing:
        raise RuntimeError(
            f"Medium noise provenance is missing {len(missing)} canonical sample(s)."
        )
    for sample_id in sorted(sample_ids):
        stats = by_sample[sample_id]
        if not isinstance(stats, MediumNoiseControlStats):
            raise TypeError("Medium noise provenance contains an invalid statistics payload.")
        aggregate = merge_medium_noise_stats(aggregate, stats)
    return aggregate


def prepare_medium_xlsr_training(
    *,
    settings: AppConfig,
    logger: logging.Logger,
    load_utterances_for_training: Callable[[], list[Utterance] | None],
    ensure_dataset_consents_for_training: Callable[[list[Utterance]], None],
    split_utterances: Callable[
        [list[Utterance]],
        tuple[list[Utterance], list[Utterance], MediumSplitMetadata],
    ],
    resolve_model_id: Callable[[], str],
    resolve_runtime_selectors: Callable[[], tuple[str, str]],
    build_backend: Callable[[str, str, str], XLSRBackend],
    build_feature_dataset: Callable[
        [list[Utterance], XLSRBackend, EmbeddingCache, str],
        tuple[np.ndarray, list[str], list[_MetaT], _NoiseStatsT],
    ],
    embedding_cache_path: Path,
) -> tuple[
    list[Utterance],
    MediumTrainingPreparation[
        Utterance,
        MediumSplitMetadata,
        _MetaT,
        _NoiseStatsT,
    ],
]:
    """Loads + prepares medium training payload using XLS-R backend wiring."""
    return prepare_medium_training_payload(
        logger=logger,
        load_utterances_for_training=load_utterances_for_training,
        ensure_dataset_consents_for_training=ensure_dataset_consents_for_training,
        prepare_training_features=lambda training_utterances: prepare_medium_training_features(
            utterances=training_utterances,
            split_utterances=split_utterances,
            resolve_model_id=resolve_model_id,
            resolve_runtime_selectors=resolve_runtime_selectors,
            build_backend=build_backend,
            build_cache=lambda: medium_embedding_cache(
                embedding_cache_path, dtype=resolve_runtime_selectors()[1]
            ),
            build_feature_dataset=build_feature_dataset,
        ),
    )


def persist_encoder_model(
    model: object,
    *,
    settings: AppConfig,
    encoder_model_id: str,
    train_windows: list[str],
    fitted_count: int,
    train_utterances: list[Utterance],
    split_digest: str,
    profile: Literal["medium", "accurate"],
    calibration_examples: Sequence[_CalibrationExample] = (),
    encoder_runtime: EncoderRuntime | None = None,
    torch_head_training: dict[str, object] | None = None,
    pooling_strategy: str | None = None,
    silence_gate_dbfs: float | None = None,
    vad_head: tuple[NDArray[np.floating], NDArray[np.floating]] | None = None,
) -> tuple[Path, Calibration | None]:
    created_at = model_created_at()
    path = encoder_analysis_file(settings.models, profile)
    runtime = settings.medium_runtime if profile == "medium" else settings.accurate_runtime
    inventory_path = training_inventory_destination(path, settings=settings)
    fitted_ids = set(train_windows)
    fitted = [sample for sample in train_utterances if sample.sample_id in fitted_ids]
    check_fitted_rows(train_windows, fitted_count, fitted)
    inventory = (
        staged_inventory_bytes(
            model, train_windows, fitted, [sample for sample, _, _ in calibration_examples]
        )
        if inventory_path
        else None
    )
    from ser._internal.models.training_orchestration import prepared_plan_for_operation
    from ser._internal.repr.layer_selection import resolve_layer_selection_policy

    active_plan = prepared_plan_for_operation(settings)
    if silence_gate_dbfs is None and profile == "medium":
        silence_gate_dbfs = (
            cast(float | None, active_plan.windowing_policy.get("silence_gate_dbfs"))
            if active_plan is not None
            else resolve_silence_gate_dbfs()
        )
    if active_plan is not None:
        raw_plan_policy = active_plan.windowing_policy.get("encoder_layer_policy")
        export_layer_policy = (
            str(raw_plan_policy)
            if isinstance(raw_plan_policy, str) and raw_plan_policy != "last"
            else None
        )
        raw_plan_pooling = active_plan.windowing_policy.get("pooling_strategy")
        resolved_pooling_strategy = (
            str(raw_plan_pooling)
            if isinstance(raw_plan_pooling, str)
            else (pooling_strategy or resolve_pooling_strategy())
        )
    else:
        layer_policy = resolve_layer_selection_policy()
        export_layer_policy = layer_policy.policy_id if layer_policy.needs_hidden_states else None
        resolved_pooling_strategy = pooling_strategy or resolve_pooling_strategy()
    model_to_encode = model
    if calibration_examples and class_bias_calibration_enabled():
        with threadpool_limits(limits=FIT_THREAD_LIMIT):
            model_to_encode = _calibrate_dev_class_bias(model, calibration_examples)
    data = encode_model(
        model_to_encode,
        model_id=encoder_model_id,
        encoder_model_id=encoder_model_id,
        profile=profile,
        feature_version=1,
        pooling_strategy=resolved_pooling_strategy,
        silence_gate_dbfs=silence_gate_dbfs,
        frame_size_seconds=runtime.pool_window_size_seconds,
        frame_stride_seconds=runtime.pool_window_stride_seconds,
        training_audio=TrainingAudioForm(16000, 1, True),
        datasets=_training_licences([*fitted, *(sample for sample, _, _ in calibration_examples)]),
        split_ledger_digest=split_digest,
        ser_version=__version__,
        created_at=created_at,
        training_rows_sha256=(
            hashlib.sha256(inventory).hexdigest() if inventory is not None else None
        ),
        encoder_runtime=encoder_runtime,
        encoder_layer_policy=export_layer_policy,
        torch_head_training=torch_head_training,
        vad_head=vad_head,
    )
    calibration = None
    if calibration_examples:
        verified = verify_artifact(data)
        with threadpool_limits(limits=FIT_THREAD_LIMIT):
            calibration = _fit_dev_calibration(verified, calibration_examples)
        data = declare_calibration(verified, calibration)
    _publish(path, data, inventory_path, inventory)
    return path, calibration


def run_medium_profile_training_from_prepared(
    *,
    prepared: MediumTrainingPreparation[
        Utterance,
        MediumSplitMetadata,
        _MetaT,
        _NoiseStatsT,
    ],
    utterances: list[Utterance],
    settings: AppConfig,
    logger: logging.Logger,
    profile_label: str,
    backend_id: str,
    profile_id: str,
    pooling_strategy: str,
    create_classifier: Callable[[], _ModelT],
    min_support: int,
    evaluate_predictions: Callable[..., TrainingEvaluation],
    attach_grouped_metrics: Callable[..., dict[str, object]],
    build_model_artifact: Callable[..., dict[str, object]],
    extract_artifact_metadata: Callable[[dict[str, object]], dict[str, object]],
    persist_model_artifacts: (
        Callable[
            [_ModelT, dict[str, object]],
            PersistedArtifactsLike,
        ]
        | None
    ),
    build_provenance_metadata: Callable[..., dict[str, object]],
    build_dataset_controls: Callable[[list[Utterance]], dict[str, object]],
    build_medium_noise_controls: Callable[..., dict[str, object]],
    build_grouped_evaluation_controls: Callable[
        [MediumSplitMetadata],
        dict[str, object],
    ],
    build_training_report: Callable[..., dict[str, object]],
    persist_training_report: Callable[[dict[str, object], Path], None],
    calibration_examples: Sequence[_CalibrationExample] = (),
) -> dict[str, object]:
    """Runs medium-profile training from a prepared payload."""
    encoder = getattr(current_training_state().checked_backend, "encoder_provenance", None)
    onnx_encoder = selected_onnx_encoder(settings)
    calibration: Calibration | None = None

    def persist_safe(model: _ModelT, _artifact: dict[str, object]) -> Path:
        nonlocal calibration
        examples: Sequence[_CalibrationExample] = ()
        if (
            calibration_examples
            and encoder_calibration_enabled("medium")
            and eligible_calibration_dev(
                [sample for sample, _, _ in calibration_examples],
                prepared.y_train,
                logger,
                profile="medium",
            )
        ):
            fitted_or_test = set(
                training_meta_sample_ids([*prepared.train_meta, *prepared.test_meta])
            )
            if any(sample.sample_id in fitted_or_test for sample, _, _ in calibration_examples):
                raise ValueError("Medium calibration dev utterances overlap fitted or test rows.")
            examples = calibration_examples
        raw_meta = _artifact.get("metadata") if isinstance(_artifact, dict) else None
        raw_prov = raw_meta.get("provenance") if isinstance(raw_meta, dict) else None
        raw_tht = raw_prov.get("torch_head_training") if isinstance(raw_prov, dict) else None
        tht_block = dict(raw_tht) if isinstance(raw_tht, dict) else None
        path, calibration = persist_encoder_model(
            model,
            profile="medium",
            settings=settings,
            encoder_model_id=prepared.model_id,
            train_windows=training_meta_sample_ids(prepared.train_meta),
            fitted_count=len(prepared.x_train),
            train_utterances=prepared.train_utterances,
            split_digest=current_split_digest(settings),
            calibration_examples=examples,
            encoder_runtime=encoder_runtime_for(onnx_encoder) if onnx_encoder else None,
            torch_head_training=tht_block,
            pooling_strategy=pooling_strategy,
            vad_head=retained_vad_head(model) if retain_torch_vad_head_enabled() else None,
        )
        return path

    def report_with_calibration(**kwargs: object) -> dict[str, object]:
        report = build_training_report(**kwargs)
        if onnx_encoder is not None:
            report["encoder_runtime"] = encoder_runtime_report(onnx_encoder)
        if calibration is not None:
            report["calibration"] = asdict(calibration)
        return report

    return run_medium_profile_training(
        prepared=prepared,
        utterances=utterances,
        settings=settings,
        logger=logger,
        profile_label=profile_label,
        backend_id=backend_id,
        profile_id=profile_id,
        pooling_strategy=pooling_strategy,
        create_classifier=create_classifier,
        min_support=min_support,
        evaluate_predictions=evaluate_predictions,
        attach_grouped_metrics=attach_grouped_metrics,
        build_model_artifact=build_model_artifact,
        extract_artifact_metadata=extract_artifact_metadata,
        persist_model_artifacts=persist_model_artifacts or persist_safe,
        build_provenance_metadata=lambda **kwargs: (
            build_provenance_metadata(**kwargs)
            if encoder is None
            else {**build_provenance_metadata(**kwargs), "encoder": encoder}
        ),
        build_dataset_controls=build_dataset_controls,
        build_medium_noise_controls=build_medium_noise_controls,
        build_grouped_evaluation_controls=build_grouped_evaluation_controls,
        build_training_report=report_with_calibration,
        persist_training_report=persist_training_report,
        calibration_examples=calibration_examples,
    )


def train_medium_profile_model(
    *,
    settings: AppConfig,
    logger: logging.Logger,
    load_utterances_for_training: Callable[[], list[Utterance] | None],
    ensure_dataset_consents_for_training: Callable[..., None],
    split_utterances: Callable[
        [list[Utterance]],
        tuple[list[Utterance], list[Utterance], MediumSplitMetadata],
    ],
    resolve_model_id_for_settings: Callable[[AppConfig], str],
    resolve_runtime_selectors_for_settings: Callable[[AppConfig], tuple[str, str]],
    build_backend: Callable[[str, str, str, AppConfig], XLSRBackend],
    build_feature_dataset: Callable[
        ...,
        tuple[np.ndarray, list[str], list[_MetaT], _NoiseStatsT],
    ],
    create_classifier: Callable[[], _ModelT],
    min_support: int,
    evaluate_predictions: Callable[..., TrainingEvaluation],
    attach_grouped_metrics: Callable[..., dict[str, object]],
    build_model_artifact: Callable[..., dict[str, object]],
    extract_artifact_metadata: Callable[[dict[str, object]], dict[str, object]],
    persist_model_artifacts: (
        Callable[
            [_ModelT, dict[str, object]],
            PersistedArtifactsLike,
        ]
        | None
    ),
    build_provenance_metadata: Callable[..., dict[str, object]],
    build_dataset_controls: Callable[[list[Utterance]], dict[str, object]],
    build_medium_noise_controls: Callable[..., dict[str, object]],
    build_grouped_evaluation_controls: Callable[
        [MediumSplitMetadata],
        dict[str, object],
    ],
    build_training_report: Callable[..., dict[str, object]],
    persist_training_report: Callable[[dict[str, object], Path], None],
    profile_label: str,
    backend_id: str,
    profile_id: str,
    pooling_strategy: str,
    embedding_cache_name: str = "medium_embeddings",
) -> None:
    """Runs medium-profile training from settings using delegated hooks."""
    if persist_model_artifacts is None:
        model_created_at()
    resolved_model_id = resolve_model_id_for_settings(settings)
    resolved_device, resolved_dtype = resolve_runtime_selectors_for_settings(settings)
    prepare_only = current_training_state().operation.mode is TrainingMode.PREPARE_ONLY

    def get_backend(model_id: str, device: str, dtype: str) -> XLSRBackend:
        return cast(
            XLSRBackend,
            reuse_checked_backend(
                backend_id=backend_id,
                model_id=model_id,
                device=device,
                dtype=dtype,
                build=lambda: build_backend(model_id, device, dtype, settings),
            ),
        )

    plan = validate_operation_plan(
        settings=settings,
        backend_id=backend_id,
        model_id=resolved_model_id,
        device=resolved_device,
        dtype=resolved_dtype,
    )
    calibration_examples: list[_CalibrationExample] = []
    if plan is not None:
        payload = read_prepared_feature_payload(plan)
        metadata = payload.metadata
        by_id = {item.sample_id: item for item in current_training_state().utterances}
        train_ids = cast(list[str], metadata.get("train_sample_ids", []))
        test_ids = cast(list[str], metadata.get("test_sample_ids", []))
        split_raw = cast(dict[str, object], metadata.get("split_metadata", {}))
        train_stats_raw = cast(dict[str, int], metadata.get("train_noise_stats", {}))
        test_stats_raw = cast(dict[str, int], metadata.get("test_noise_stats", {}))
        test_meta_raw = cast(list[dict[str, str]], metadata.get("test_meta", []))
        train_meta_raw = cast(list[dict[str, str]], metadata.get("train_meta", []))
        utterances = list(current_training_state().utterances)
        prepared = cast(
            MediumTrainingPreparation[Utterance, MediumSplitMetadata, _MetaT, _NoiseStatsT],
            MediumTrainingPreparation(
                train_utterances=[by_id[item] for item in train_ids],
                test_utterances=[by_id[item] for item in test_ids],
                split_metadata=medium_split_metadata_from_mapping(split_raw),
                model_id=resolved_model_id,
                runtime_device=resolved_device,
                runtime_dtype=resolved_dtype,
                x_train=payload.x_train,
                y_train=payload.y_train,
                train_meta=[WindowMeta(**item) for item in train_meta_raw],
                x_test=payload.x_test,
                y_test=payload.y_test,
                test_meta=[WindowMeta(**item) for item in test_meta_raw],
                train_noise_stats=MediumNoiseControlStats(**train_stats_raw),
                test_noise_stats=MediumNoiseControlStats(**test_stats_raw),
            ),
        )
        dev = [
            by_id[str(row["sample_id"])]
            for row in plan.sample_ledger
            if row.get("partition") == "dev" and row.get("disposition") == "included"
        ]
        if encoder_calibration_enabled("medium") and eligible_calibration_dev(
            dev, prepared.y_train, logger, profile="medium"
        ):
            calibration_examples = prepared_dev_examples(
                payload,
                dev,
                prepared_window_ids(plan.window_ledger, "dev"),
                logger,
                profile="medium",
            )
    else:

        utterances, prepared = prepare_until_quarantine_stable(
            settings=settings,
            prepare=lambda: prepare_medium_xlsr_training(
                settings=settings,
                logger=logger,
                load_utterances_for_training=lambda: list(current_training_state().utterances),
                ensure_dataset_consents_for_training=lambda training_utterances: (
                    ensure_dataset_consents_for_training(utterances=training_utterances)
                ),
                split_utterances=split_utterances,
                resolve_model_id=lambda: resolved_model_id,
                resolve_runtime_selectors=lambda: (resolved_device, resolved_dtype),
                build_backend=get_backend,
                build_feature_dataset=lambda partition, backend, cache, model_id: (
                    build_feature_dataset(
                        utterances=partition,
                        backend=backend,
                        cache=cache,
                        model_id=model_id,
                    )
                ),
                embedding_cache_path=settings.tmp_folder / embedding_cache_name,
            ),
        )
    canonical_prepared = prepared
    dev_noise_stats: MediumNoiseControlStats | None = None
    if (
        plan is None
        and current_training_state().readiness is not None
        and current_training_state().utterances
    ):
        filtered_x, filtered_y, filtered_meta, train_utterances = canonical_train_partition(
            settings=settings,
            x_train=np.asarray(prepared.x_train, dtype=np.float64),
            y_train=prepared.y_train,
            train_metadata=prepared.train_meta,
            sample_id=lambda item: training_meta_sample_ids([item])[0],
        )
        canonical_train_ids = {item.sample_id for item in train_utterances}
        dev = [
            item for item in prepared.train_utterances if item.sample_id not in canonical_train_ids
        ]
        canonical_prepared = replace(
            prepared,
            train_utterances=train_utterances,
            x_train=filtered_x,
            y_train=filtered_y,
            train_meta=filtered_meta,
            train_noise_stats=cast(
                _NoiseStatsT,
                _partition_noise_stats(canonical_train_ids),
            ),
        )
        dev_noise_stats = _partition_noise_stats({item.sample_id for item in dev})
        if (
            persist_model_artifacts is None
            and (prepare_only or encoder_calibration_enabled("medium"))
            and eligible_calibration_dev(dev, filtered_y, logger, profile="medium")
        ):
            cache = medium_embedding_cache(
                settings.tmp_folder / embedding_cache_name, dtype=resolved_dtype
            )
            backend = get_backend(resolved_model_id, resolved_device, resolved_dtype)
            calibration_examples = [
                _pool_dev_example(
                    sample,
                    backend,
                    cache,
                    resolved_model_id,
                    settings,
                    logger,
                    pooling_strategy=pooling_strategy,
                )
                for sample in dev
            ]
            rows = sum(len(spans) for _, spans, _ in calibration_examples)
            dev_noise_stats = MediumNoiseControlStats(total_windows=rows, kept_windows=rows)
    dropped_windows = 0
    run_noise_stats: tuple[object, ...] = (
        getattr(canonical_prepared, "train_noise_stats", None),
        getattr(prepared, "test_noise_stats", None),
    )
    if prepare_only:
        run_noise_stats = (*run_noise_stats, dev_noise_stats)
    for noise_stats in run_noise_stats:
        if isinstance(noise_stats, MediumNoiseControlStats):
            dropped_windows += noise_stats.dropped_low_std_windows
            dropped_windows += noise_stats.dropped_cap_windows
    record_dropped_windows(dropped_windows)
    if prepare_only:
        x_train = np.asarray(prepared.x_train, dtype=np.float64)
        y_train = prepared.y_train
        train_meta: Sequence[object] = prepared.train_meta
        if calibration_examples:
            x_train = np.concatenate(
                [canonical_prepared.x_train, *(vectors for _, _, vectors in calibration_examples)]
            )
            y_train = [
                *canonical_prepared.y_train,
                *(
                    sample.require_label()
                    for sample, spans, _ in calibration_examples
                    for _ in spans
                ),
            ]
            train_meta = [
                *canonical_prepared.train_meta,
                *(
                    {"sample_id": sample.sample_id, "calibration_span": span}
                    for sample, spans, _ in calibration_examples
                    for span in spans
                ),
            ]
        windowing_policy: dict[str, object] = {
            "pool_window_size_seconds": settings.medium_runtime.pool_window_size_seconds,
            "pool_window_stride_seconds": settings.medium_runtime.pool_window_stride_seconds,
            "pooling_strategy": pooling_strategy,
        }
        if (gate_dbfs := resolve_silence_gate_dbfs()) is not None:
            windowing_policy["silence_gate_dbfs"] = gate_dbfs
        publish_prepared_features(
            settings=settings,
            backend_id=backend_id,
            model_id=prepared.model_id,
            device=prepared.runtime_device,
            dtype=prepared.runtime_dtype,
            utterances=utterances,
            x_train=x_train,
            x_test=np.asarray(prepared.x_test, dtype=np.float64),
            y_train=y_train,
            y_test=prepared.y_test,
            metadata={
                "train_sample_ids": [item.sample_id for item in prepared.train_utterances],
                "test_sample_ids": [item.sample_id for item in prepared.test_utterances],
                "split_metadata": prepared.split_metadata,
                "test_meta": prepared.test_meta,
                "train_meta": train_meta,
                "train_noise_stats": canonical_prepared.train_noise_stats,
                "dev_noise_stats": dev_noise_stats,
                "test_noise_stats": prepared.test_noise_stats,
            },
            cache_namespace=embedding_cache_name,
            windowing_policy=windowing_policy,
            noise_statistics={
                "train": canonical_prepared.train_noise_stats,
                "dev": dev_noise_stats,
                "test": prepared.test_noise_stats,
            },
        )
        return
    aux_cache: list[EmbeddingCache] = []

    def _auxiliary_features(rows: list[Utterance]) -> tuple[np.ndarray, Sequence[object]]:
        if not aux_cache:
            aux_cache.append(
                medium_embedding_cache(
                    settings.tmp_folder / embedding_cache_name, dtype=resolved_dtype
                )
            )
        features, _labels, window_meta, _stats = build_feature_dataset(
            utterances=rows,
            backend=get_backend(resolved_model_id, resolved_device, resolved_dtype),
            cache=aux_cache[0],
            model_id=resolved_model_id,
        )
        return features, window_meta

    auxiliary_only = prepare_auxiliary_only_features(
        plan_active=plan is not None,
        ensure_consents=lambda rows: ensure_dataset_consents_for_training(utterances=rows),
        build_features=_auxiliary_features,
        logger=logger,
    )
    if auxiliary_only is not None:
        canonical_prepared = replace(canonical_prepared, auxiliary_only=auxiliary_only)
    _ = run_medium_profile_training_from_prepared(
        prepared=canonical_prepared,
        utterances=utterances,
        settings=settings,
        logger=logger,
        profile_label=profile_label,
        backend_id=backend_id,
        profile_id=profile_id,
        pooling_strategy=pooling_strategy,
        create_classifier=create_classifier,
        min_support=min_support,
        evaluate_predictions=evaluate_predictions,
        attach_grouped_metrics=attach_grouped_metrics,
        build_model_artifact=build_model_artifact,
        extract_artifact_metadata=extract_artifact_metadata,
        persist_model_artifacts=persist_model_artifacts,
        build_provenance_metadata=build_provenance_metadata,
        build_dataset_controls=build_dataset_controls,
        build_medium_noise_controls=build_medium_noise_controls,
        build_grouped_evaluation_controls=build_grouped_evaluation_controls,
        build_training_report=build_training_report,
        persist_training_report=persist_training_report,
        calibration_examples=calibration_examples,
    )


def train_medium_profile_entrypoint(
    *,
    settings: AppConfig,
    logger: logging.Logger,
    train_profile_model: TrainMediumProfileModelCallable,
    load_utterances_for_training: Callable[[], list[Utterance] | None],
    ensure_dataset_consents_for_training: Callable[..., None],
    split_utterances: Callable[
        [list[Utterance]],
        tuple[list[Utterance], list[Utterance], MediumSplitMetadata],
    ],
    resolve_model_id_for_settings: Callable[[AppConfig], str],
    resolve_runtime_selectors_for_backend: ResolveRuntimeSelectorsForBackend,
    build_backend_for_settings: Callable[[str, str, str, AppConfig], XLSRBackend],
    build_feature_dataset: Callable[
        ...,
        tuple[np.ndarray, list[str], list[_MetaT], _NoiseStatsT],
    ],
    create_classifier: Callable[[], _ModelT],
    min_support: int,
    evaluate_predictions: Callable[..., TrainingEvaluation],
    attach_grouped_metrics: Callable[..., dict[str, object]],
    build_model_artifact: Callable[..., dict[str, object]],
    extract_artifact_metadata: Callable[[dict[str, object]], dict[str, object]],
    persist_model_artifacts: (
        Callable[
            [_ModelT, dict[str, object]],
            PersistedArtifactsLike,
        ]
        | None
    ),
    build_provenance_metadata: Callable[..., dict[str, object]],
    build_dataset_controls: Callable[[list[Utterance]], dict[str, object]],
    build_medium_noise_controls: Callable[..., dict[str, object]],
    build_grouped_evaluation_controls: Callable[
        [MediumSplitMetadata],
        dict[str, object],
    ],
    build_training_report: Callable[..., dict[str, object]],
    persist_training_report: Callable[[dict[str, object], Path], None],
    profile_label: str,
    backend_id: str,
    profile_id: str,
    pooling_strategy: str,
    embedding_cache_name: str = "medium_embeddings",
) -> None:
    """Runs medium training entrypoint wiring while preserving helper contract keys."""
    train_profile_model(
        settings=settings,
        logger=logger,
        load_utterances_for_training=load_utterances_for_training,
        ensure_dataset_consents_for_training=ensure_dataset_consents_for_training,
        split_utterances=split_utterances,
        resolve_model_id_for_settings=resolve_model_id_for_settings,
        resolve_runtime_selectors_for_settings=lambda active_settings: (
            resolve_runtime_selectors_for_backend(
                settings=active_settings,
                backend_id=backend_id,
            )
        ),
        build_backend=lambda model_id, runtime_device, runtime_dtype, active_settings: (
            build_backend_for_settings(
                model_id,
                runtime_device,
                runtime_dtype,
                active_settings,
            )
        ),
        build_feature_dataset=build_feature_dataset,
        create_classifier=create_classifier,
        min_support=min_support,
        evaluate_predictions=evaluate_predictions,
        attach_grouped_metrics=attach_grouped_metrics,
        build_model_artifact=build_model_artifact,
        extract_artifact_metadata=extract_artifact_metadata,
        persist_model_artifacts=persist_model_artifacts,
        build_provenance_metadata=build_provenance_metadata,
        build_dataset_controls=build_dataset_controls,
        build_medium_noise_controls=build_medium_noise_controls,
        build_grouped_evaluation_controls=build_grouped_evaluation_controls,
        build_training_report=build_training_report,
        persist_training_report=persist_training_report,
        profile_label=profile_label,
        backend_id=backend_id,
        profile_id=profile_id,
        pooling_strategy=pooling_strategy,
        embedding_cache_name=embedding_cache_name,
    )


__all__ = [
    "prepare_medium_xlsr_training",
    "run_medium_profile_training_from_prepared",
    "train_medium_profile_entrypoint",
    "train_medium_profile_model",
]
