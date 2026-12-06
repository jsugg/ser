"""Public training entrypoints bound to their canonical owner modules."""

from __future__ import annotations

import glob
from dataclasses import replace
from functools import partial

import ser._internal.data.data_loader as _data_loader
import ser._internal.license_check as _license_check
import ser._internal.models.accurate_feature_dataset as _accurate_feature_dataset
import ser._internal.models.accurate_training_execution as _accurate_training_execution
import ser._internal.models.accurate_training_preparation as _accurate_training_preparation
import ser._internal.models.artifact_envelope as _artifact_envelope
import ser._internal.models.artifact_persistence as _artifact_persistence
import ser._internal.models.artifact_safe as _artifact_safe
import ser._internal.models.fast_training as _fast_training
import ser._internal.models.fast_training_entrypoints as _fast_training_entrypoints
import ser._internal.models.medium_feature_dataset as _medium_feature_dataset
import ser._internal.models.medium_noise_controls as _medium_noise_controls
import ser._internal.models.medium_training_preparation as _medium_training_preparation
import ser._internal.models.profile_runtime as _profile_runtime
import ser._internal.models.training_execution as _training_execution
import ser._internal.models.training_orchestration as _training_orchestration
import ser._internal.models.training_readiness as _training_readiness
import ser._internal.models.training_reporting as _training_reporting
import ser._internal.models.training_support as _training_support
from ser._internal.features.feature_extractor import fast_feature_contract
from ser._internal.pool import POOLING_STRATEGIES, resolve_pooling_strategy
from ser._internal.runtime.environment_plan import build_runtime_environment_plan
from ser._internal.runtime.process_env import temporary_process_env
from ser._internal.utils.feature_version import PORTABLE_FEATURE_VERSION
from ser._internal.utils.logger import get_logger
from ser.config import AppConfig

logger = get_logger(__name__)


def _auxiliary_only_loader_kwargs() -> dict[str, bool]:
    """Requests auxiliary-only rows only when opted in; default loader calls stay as before."""
    return (
        {"include_auxiliary_only": True} if _training_execution.torch_aux_training_active() else {}
    )


def train_model(*, settings: AppConfig) -> None:
    """Runs fast-profile training with one explicit settings snapshot."""

    if not _training_orchestration.training_operation_active():
        with _training_orchestration.training_operation_scope(
            _training_readiness.TrainingOperation()
        ):
            train_model(settings=settings)
        return

    operation = _training_orchestration.current_training_state().operation
    version = operation.fast_feature_version
    if (
        version == PORTABLE_FEATURE_VERSION
        and isinstance(settings, AppConfig)
        and settings.feature_flags.mfcc
        and settings.feature_flags.mfcc_stats is None
    ):
        with_stats = replace(settings.feature_flags, mfcc_stats=True)
        plan = _training_orchestration.prepared_plan_for_operation(settings)
        if plan is not None and plan.windowing_policy.get(
            "feature_contract"
        ) == fast_feature_contract(with_stats, feature_version=version):
            settings = replace(settings, feature_flags=with_stats)

    _fast_training.training_inventory_destination(settings=settings)
    _artifact_safe.model_created_at()
    _training_orchestration.ensure_entrypoint_readiness(
        settings=settings,
        load_utterances=partial(
            _data_loader.load_utterances,
            settings=settings,
            allow_prepare=False,
        ),
    )
    if operation.mode is _training_readiness.TrainingMode.DRY_RUN:
        return

    def _build_hooks(active_settings: AppConfig) -> _fast_training.FastTrainingHooks:
        return _fast_training.FastTrainingHooks(
            logger=logger,
            settings=active_settings,
            load_utterances=lambda: list(
                _training_orchestration.current_training_state().utterances
            ),
            ensure_dataset_consents_for_training=partial(
                _training_support.ensure_dataset_consents_for_training,
                settings=active_settings,
                logger=logger,
            ),
            load_checked_data=lambda utterances: _data_loader.load_checked_fast_data(
                utterances=utterances,
                settings=active_settings,
                feature_version=operation.fast_feature_version,
                handle_sample_failure=lambda sample, error: (
                    _training_orchestration.handle_sample_encoding_failure(
                        settings=active_settings,
                        sample=sample,
                        error=error,
                    )
                ),
            ),
            create_classifier=lambda: _training_support.create_classifier(active_settings),
            evaluate_training_predictions=_training_support.evaluate_training_predictions,
            build_provenance_metadata=_license_check.build_provenance_metadata,
            persist_fast_model=_fast_training.persist_fast_model,
            build_training_report=partial(
                _training_support.build_training_report,
                settings=active_settings,
                globber=glob.glob,
            ),
            persist_training_report=_artifact_persistence.persist_training_report,
            default_backend_id=_artifact_envelope.DEFAULT_BACKEND_ID,
            default_profile_id=_artifact_envelope.DEFAULT_PROFILE_ID,
        )

    _fast_training_entrypoints.train_model(
        settings=settings,
        settings_resolver=lambda: settings,
        build_hooks=_build_hooks,
        build_runtime_environment_plan_fn=build_runtime_environment_plan,
        temporary_process_env_fn=temporary_process_env,
    )


def train_medium_model(*, settings: AppConfig) -> None:
    """Runs medium-profile training with one explicit settings snapshot."""

    if not _training_orchestration.training_operation_active():
        with _training_orchestration.training_operation_scope(
            _training_readiness.TrainingOperation()
        ):
            train_medium_model(settings=settings)
        return

    _artifact_safe.model_created_at()
    _training_orchestration.ensure_entrypoint_readiness(
        settings=settings,
        load_utterances=partial(
            _data_loader.load_utterances,
            settings=settings,
            allow_prepare=False,
            **_auxiliary_only_loader_kwargs(),
        ),
    )
    if (
        _training_orchestration.current_training_state().operation.mode
        is _training_readiness.TrainingMode.DRY_RUN
    ):
        return

    pooling_strategy = resolve_pooling_strategy()
    pool_features = POOLING_STRATEGIES[pooling_strategy][0]

    _medium_training_preparation.train_medium_profile_entrypoint(
        settings=settings,
        logger=logger,
        train_profile_model=_medium_training_preparation.train_medium_profile_model,
        load_utterances_for_training=lambda: list(
            _training_orchestration.current_training_state().utterances
        ),
        ensure_dataset_consents_for_training=partial(
            _training_support.ensure_dataset_consents_for_training,
            settings=settings,
            logger=logger,
        ),
        split_utterances=partial(
            _training_support.split_utterances,
            settings=settings,
            logger=logger,
        ),
        resolve_model_id_for_settings=_profile_runtime.resolve_medium_model_id,
        resolve_runtime_selectors_for_backend=partial(
            _profile_runtime.resolve_runtime_selectors_for_backend_id,
            logger=logger,
        ),
        build_backend_for_settings=partial(
            _profile_runtime.build_medium_backend_for_settings,
            backend_factory=_profile_runtime.XLSRBackend,
        ),
        build_feature_dataset=partial(
            _medium_feature_dataset.build_medium_feature_dataset,
            settings=settings,
            encode_sequence=partial(
                _medium_feature_dataset.encode_medium_sequence,
                settings=settings,
                backend_id=_profile_runtime.MEDIUM_BACKEND_ID,
                logger=logger,
            ),
            apply_noise_controls=partial(
                _medium_noise_controls.apply_medium_noise_controls,
                min_window_std=settings.medium_training.min_window_std,
                max_windows_per_clip=settings.medium_training.max_windows_per_clip,
                pooling_strategy=pooling_strategy,
            ),
            merge_noise_stats=_medium_noise_controls.merge_medium_noise_stats,
            window_meta_factory=_training_support.WindowMeta,
            pool_features=pool_features,
        ),
        create_classifier=partial(
            _training_support.create_classifier, settings, early_stopping=True
        ),
        min_support=_training_support.group_metrics_min_support(),
        evaluate_predictions=_training_support.evaluate_training_predictions,
        attach_grouped_metrics=_training_support.attach_grouped_training_metrics,
        build_model_artifact=_artifact_envelope.build_model_artifact,
        extract_artifact_metadata=_training_support.extract_artifact_metadata,
        persist_model_artifacts=None,
        build_provenance_metadata=_license_check.build_provenance_metadata,
        build_dataset_controls=partial(_training_support.build_dataset_controls, settings=settings),
        build_medium_noise_controls=_training_reporting.build_medium_noise_controls,
        build_grouped_evaluation_controls=_training_reporting.build_grouped_evaluation_controls,
        build_training_report=partial(
            _training_support.build_training_report,
            settings=settings,
            globber=glob.glob,
        ),
        persist_training_report=_artifact_persistence.persist_training_report,
        embedding_cache_name=_training_readiness.medium_embedding_cache_name(settings),
        profile_label="Medium",
        backend_id=_profile_runtime.MEDIUM_BACKEND_ID,
        profile_id=_profile_runtime.MEDIUM_PROFILE_ID,
        pooling_strategy=pooling_strategy,
    )


def train_accurate_model(*, settings: AppConfig) -> None:
    """Runs accurate-profile training with one explicit settings snapshot."""

    if not _training_orchestration.training_operation_active():
        with _training_orchestration.training_operation_scope(
            _training_readiness.TrainingOperation()
        ):
            train_accurate_model(settings=settings)
        return

    _artifact_safe.model_created_at()
    _training_orchestration.ensure_entrypoint_readiness(
        settings=settings,
        load_utterances=partial(
            _data_loader.load_utterances,
            settings=settings,
            allow_prepare=False,
            **_auxiliary_only_loader_kwargs(),
        ),
    )
    if (
        _training_orchestration.current_training_state().operation.mode
        is _training_readiness.TrainingMode.DRY_RUN
    ):
        return

    pooling_strategy = resolve_pooling_strategy()
    pool_features = POOLING_STRATEGIES[pooling_strategy][0]

    _accurate_training_preparation.train_accurate_whisper_profile_entrypoint(
        settings=settings,
        logger=logger,
        train_profile_model=_accurate_training_preparation.train_accurate_whisper_profile_model,
        load_utterances_for_training=lambda: list(
            _training_orchestration.current_training_state().utterances
        ),
        ensure_dataset_consents_for_training=partial(
            _training_support.ensure_dataset_consents_for_training,
            settings=settings,
            logger=logger,
        ),
        split_utterances=partial(
            _training_support.split_utterances,
            settings=settings,
            logger=logger,
        ),
        resolve_model_id_for_settings=_profile_runtime.resolve_accurate_model_id,
        resolve_runtime_selectors_for_backend=partial(
            _profile_runtime.resolve_runtime_selectors_for_backend_id,
            logger=logger,
        ),
        build_backend_for_settings=partial(
            _profile_runtime.build_accurate_backend_for_settings,
            backend_factory=_profile_runtime.WhisperBackend,
        ),
        build_feature_dataset_for_backend=partial(
            _accurate_feature_dataset.build_accurate_feature_dataset,
            settings=settings,
            accurate_backend_id=_profile_runtime.ACCURATE_BACKEND_ID,
            accurate_research_backend_id=_profile_runtime.ACCURATE_RESEARCH_BACKEND_ID,
            logger=logger,
            window_meta_factory=_training_support.WindowMeta,
            pool_features=pool_features,
        ),
        run_prepared_accurate_profile_training=(
            _accurate_training_execution.build_prepared_accurate_profile_training_runner(
                settings,
                logger=logger,
            )
        ),
        backend_id=_profile_runtime.ACCURATE_BACKEND_ID,
        profile_id=_profile_runtime.ACCURATE_PROFILE_ID,
        profile_label="Accurate",
        frame_size_seconds=settings.accurate_runtime.pool_window_size_seconds,
        frame_stride_seconds=settings.accurate_runtime.pool_window_stride_seconds,
    )


def train_accurate_research_model(*, settings: AppConfig) -> None:
    """Runs accurate-research training with one explicit settings snapshot."""

    if not _training_orchestration.training_operation_active():
        with _training_orchestration.training_operation_scope(
            _training_readiness.TrainingOperation()
        ):
            train_accurate_research_model(settings=settings)
        return

    allowed_restricted_backends = _license_check.parse_allowed_restricted_backends_env()
    persisted_consents = _license_check.load_persisted_backend_consents(settings=settings)
    _license_check.ensure_backend_access(
        backend_id=_profile_runtime.ACCURATE_RESEARCH_BACKEND_ID,
        restricted_backends_enabled=settings.runtime_flags.restricted_backends,
        allowed_restricted_backends=allowed_restricted_backends,
        persisted_consents=persisted_consents,
    )
    _training_orchestration.ensure_entrypoint_readiness(
        settings=settings,
        load_utterances=partial(
            _data_loader.load_utterances,
            settings=settings,
            allow_prepare=False,
            **_auxiliary_only_loader_kwargs(),
        ),
    )
    if (
        _training_orchestration.current_training_state().operation.mode
        is _training_readiness.TrainingMode.DRY_RUN
    ):
        return

    _accurate_training_preparation.train_accurate_research_profile_entrypoint(
        settings=settings,
        logger=logger,
        train_profile_model=(_accurate_training_preparation.train_accurate_research_profile_model),
        parse_allowed_restricted_backends_env=(
            _license_check.parse_allowed_restricted_backends_env
        ),
        load_persisted_backend_consents=_license_check.load_persisted_backend_consents,
        ensure_backend_access=_license_check.ensure_backend_access,
        restricted_backend_id=_profile_runtime.ACCURATE_RESEARCH_BACKEND_ID,
        load_utterances_for_training=lambda: list(
            _training_orchestration.current_training_state().utterances
        ),
        ensure_dataset_consents_for_training=partial(
            _training_support.ensure_dataset_consents_for_training,
            settings=settings,
            logger=logger,
        ),
        split_utterances=partial(
            _training_support.split_utterances,
            settings=settings,
            logger=logger,
        ),
        resolve_model_id_for_settings=_profile_runtime.resolve_accurate_research_model_id,
        resolve_runtime_selectors_for_backend=partial(
            _profile_runtime.resolve_runtime_selectors_for_backend_id,
            logger=logger,
        ),
        build_backend_for_settings=partial(
            _profile_runtime.build_accurate_research_backend_for_settings,
            backend_factory=_profile_runtime.Emotion2VecBackend,
        ),
        build_feature_dataset_for_backend=partial(
            _accurate_feature_dataset.build_accurate_feature_dataset,
            settings=settings,
            accurate_backend_id=_profile_runtime.ACCURATE_BACKEND_ID,
            accurate_research_backend_id=_profile_runtime.ACCURATE_RESEARCH_BACKEND_ID,
            logger=logger,
            window_meta_factory=_training_support.WindowMeta,
        ),
        run_prepared_accurate_profile_training=(
            _accurate_training_execution.build_prepared_accurate_profile_training_runner(
                settings,
                logger=logger,
            )
        ),
        backend_id=_profile_runtime.ACCURATE_RESEARCH_BACKEND_ID,
        profile_id=_profile_runtime.ACCURATE_RESEARCH_PROFILE_ID,
        profile_label="Accurate-research",
        frame_size_seconds=settings.accurate_research_runtime.pool_window_size_seconds,
        frame_stride_seconds=settings.accurate_research_runtime.pool_window_stride_seconds,
    )
