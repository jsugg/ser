"""Train-mode CLI and mandatory-check orchestration regressions."""

from __future__ import annotations

import errno
import logging
import threading
import time
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

import ser._internal.data.data_loader as data_loader  # noqa: TID251
import ser._internal.diagnostics.service as diagnostics_service  # noqa: TID251
import ser._internal.models.dataset_splitting as dataset_splitting  # noqa: TID251
import ser._internal.models.fast_training as fast_training  # noqa: TID251
import ser._internal.models.profile_training_preparation as profile_preparation  # noqa: TID251
import ser._internal.models.training_entrypoints as training_entrypoints  # noqa: TID251
import ser._internal.models.training_orchestration as orchestration  # noqa: TID251
from ser.__main__ import (
    _build_main_parser,
    _training_operation_from_args,
    _validate_training_mode_args,
)
from ser._internal.config.schema import (  # noqa: TID251
    DataLoaderConfig,
    DatasetConfig,
    ModelsConfig,
    TrainingConfig,
)
from ser._internal.data.dataset_prepare import SUPPORTED_DATASETS  # noqa: TID251
from ser._internal.data.dataset_registry import DatasetRegistryEntry  # noqa: TID251
from ser._internal.data.manifest import SplitName, Utterance  # noqa: TID251
from ser._internal.features.feature_extractor import fast_feature_contract  # noqa: TID251
from ser._internal.models.artifact_safe import verify_artifact  # noqa: TID251
from ser._internal.models.medium_noise_controls import (  # noqa: TID251
    MediumNoiseControlStats,
    merge_medium_noise_stats,
)
from ser._internal.models.training_orchestration import (  # noqa: TID251
    training_operation_scope,
)
from ser._internal.models.training_readiness import (  # noqa: TID251
    FailureReasonCode,
    FailureScope,
    PreparedPlanError,
    QuarantineBudgetExceeded,
    QuarantineRecord,
    ReadinessReport,
    TrainingMode,
    TrainingOperation,
    TrainingReadinessError,
)
from ser._internal.models.training_support import WindowMeta  # noqa: TID251
from ser._internal.repr import FeatureBackend  # noqa: TID251
from ser._internal.repr import EncodedSequence, PoolingWindow  # noqa: TID251
from ser._internal.runtime.commands import classify_training_exception  # noqa: TID251
from ser._internal.utils.audio_utils import AudioDecodeError  # noqa: TID251
from ser.config import AppConfig
from ser.diagnostics.domain import DiagnosticFinding


def _settings() -> AppConfig:
    return AppConfig(emotions={"01": "calm", "02": "happy"})


def test_cli_parses_each_training_mode_and_prepared_plan(tmp_path: Path) -> None:
    parser = _build_main_parser(_settings())
    dry_args = parser.parse_args(["--train", "--dry-run"])
    prepare_args = parser.parse_args(["--train", "--prepare-only", "--repair"])
    plan_args = parser.parse_args(["--train", "--prepared-plan", str(tmp_path / "plan.json")])
    _validate_training_mode_args(parser, dry_args)
    _validate_training_mode_args(parser, prepare_args)
    _validate_training_mode_args(parser, plan_args)
    assert _training_operation_from_args(dry_args).mode is TrainingMode.DRY_RUN
    assert _training_operation_from_args(prepare_args) == TrainingOperation(
        mode=TrainingMode.PREPARE_ONLY,
        repair=True,
    )
    assert _training_operation_from_args(plan_args).prepared_plan == tmp_path / "plan.json"


@pytest.mark.parametrize(
    "argv",
    [
        ["--dry-run"],
        ["--train", "--repair"],
        ["--train", "--dry-run", "--prepared-plan", "plan.json"],
    ],
)
def test_cli_rejects_train_mode_conflicts_before_execution(argv: list[str]) -> None:
    parser = _build_main_parser(_settings())
    args = parser.parse_args(argv)
    with pytest.raises(SystemExit) as raised:
        _validate_training_mode_args(parser, args)
    assert raised.value.code == 2


def test_argparse_rejects_dry_run_and_prepare_only_together() -> None:
    parser = _build_main_parser(_settings())
    with pytest.raises(SystemExit) as raised:
        parser.parse_args(["--train", "--dry-run", "--prepare-only"])
    assert raised.value.code == 2


def test_dry_run_returns_after_shared_checker_before_profile_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        training_entrypoints._training_orchestration,
        "ensure_entrypoint_readiness",
        lambda **_kwargs: calls.append("checked"),
    )
    monkeypatch.setattr(
        training_entrypoints._fast_training_entrypoints,
        "train_model",
        lambda **_kwargs: calls.append("trained"),
    )
    with training_operation_scope(TrainingOperation(mode=TrainingMode.DRY_RUN)):
        training_entrypoints.train_model(settings=_settings())
    assert calls == ["checked"]


def test_real_training_invokes_shared_checker_before_profile_entrypoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        training_entrypoints._training_orchestration,
        "ensure_entrypoint_readiness",
        lambda **_kwargs: calls.append("checked"),
    )
    monkeypatch.setattr(
        training_entrypoints._fast_training_entrypoints,
        "train_model",
        lambda **_kwargs: calls.append("trained"),
    )
    with training_operation_scope(TrainingOperation()):
        training_entrypoints.train_model(settings=_settings())
    assert calls == ["checked", "trained"]


@pytest.mark.parametrize("use_stats", [False, True], ids=["original", "mfcc-stats"])
def test_fast_training_uses_v3_layout_from_prepared_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_stats: bool
) -> None:
    settings = _settings()
    plan_flags = replace(settings.feature_flags, mfcc_stats=use_stats)
    contract = fast_feature_contract(plan_flags, feature_version=3)
    plan = SimpleNamespace(windowing_policy={"feature_contract": contract})
    monkeypatch.setattr(orchestration, "prepared_plan_for_operation", lambda _settings: plan)
    checked: list[AppConfig] = []
    monkeypatch.setattr(
        orchestration,
        "ensure_entrypoint_readiness",
        lambda *, settings, **_kwargs: checked.append(settings),
    )
    monkeypatch.setattr(
        training_entrypoints._fast_training_entrypoints, "train_model", lambda **_kwargs: None
    )

    with training_operation_scope(TrainingOperation(prepared_plan=tmp_path / "plan.json")):
        training_entrypoints.train_model(settings=settings)

    [resolved] = checked
    assert bool(resolved.feature_flags.mfcc_stats) is use_stats
    assert fast_feature_contract(resolved.feature_flags, feature_version=3) == contract


def test_readiness_loader_never_rebuilds_missing_manifest_without_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    entry = DatasetRegistryEntry(
        dataset_id="fixture",
        dataset_root=tmp_path / "dataset",
        manifest_path=tmp_path / "missing.jsonl",
        options={},
    )
    monkeypatch.setattr(data_loader, "load_dataset_registry", lambda **_kwargs: {"fixture": entry})
    monkeypatch.setattr(data_loader, "validate_registered_dataset_integrity", lambda _entry: None)
    prepare_called = False

    def _prepare(**_kwargs: object) -> tuple[Path, ...]:
        nonlocal prepare_called
        prepare_called = True
        return ()

    monkeypatch.setattr(data_loader, "prepare_from_registry_entry", _prepare)
    with pytest.raises(RuntimeError, match="missing its manifest"):
        data_loader.load_utterances(settings=settings, allow_prepare=False)
    assert prepare_called is False


def test_backend_smoke_has_a_hard_wall_clock_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SER_TRAINING_SMOKE_TIMEOUT_SECONDS", "0.01")

    def _slow_smoke(**_kwargs: object) -> object:
        time.sleep(1.0)
        raise AssertionError("deadline failed")

    monkeypatch.setattr(orchestration, "_run_selected_backend_smoke_unbounded", _slow_smoke)
    started = time.perf_counter()
    with pytest.raises(TimeoutError, match="hard wall-clock timeout"):
        orchestration.run_selected_backend_smoke(
            settings=_settings(),
            samples=(),
            probe_cache_dir=tmp_path,
        )
    assert time.perf_counter() - started < 0.5


def test_backend_smoke_rejects_worker_without_hard_deadline(tmp_path: Path) -> None:
    failures: list[BaseException] = []

    def _run() -> None:
        try:
            orchestration.run_selected_backend_smoke(
                settings=_settings(),
                samples=(),
                probe_cache_dir=tmp_path,
            )
        except BaseException as error:
            failures.append(error)

    worker = threading.Thread(target=_run)
    worker.start()
    worker.join(timeout=1.0)
    assert not worker.is_alive()
    assert len(failures) == 1
    assert isinstance(failures[0], RuntimeError)
    assert "hard-deadline" in str(failures[0])


def test_model_revision_must_come_from_checked_backend() -> None:
    class _ResolvedBackend:
        backend_id = "hf_xlsr"
        feature_dim = 3
        model_revision = "commit-a"

    with training_operation_scope(TrainingOperation()) as state:
        state.checked_backend = cast(FeatureBackend, _ResolvedBackend())
        state.checked_backend_id = "hf_xlsr"
        state.checked_model_id = "repo/model"
        assert (
            orchestration._resolved_model_revision(backend_id="hf_xlsr", model_id="repo/model")
            == "commit-a"
        )
        _ResolvedBackend.model_revision = "repo/model"
        with pytest.raises(PreparedPlanError, match="unpinned"):
            orchestration._resolved_model_revision(backend_id="hf_xlsr", model_id="repo/model")


def test_transient_local_io_retry_is_bounded_and_accounted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    monkeypatch.setattr(orchestration.time, "sleep", lambda _seconds: None)

    def _operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise InterruptedError("transient read")
        return "ok"

    with training_operation_scope(TrainingOperation()) as state:
        assert orchestration.bounded_retry_local_io(_operation, identity="sample") == "ok"
        assert state.bounded_retries == 2
    attempts = 0
    with training_operation_scope(TrainingOperation()):
        with pytest.raises(InterruptedError):
            orchestration.bounded_retry_local_io(
                _operation,
                identity="sample",
                max_retries=1,
            )


def test_transient_errno_is_retried_but_resource_exhaustion_aborts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(orchestration.time, "sleep", lambda _seconds: None)
    attempts = 0

    def _transient() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError(errno.EAGAIN, "temporarily unavailable")
        return "ok"

    with training_operation_scope(TrainingOperation()) as state:
        assert orchestration.bounded_retry_local_io(_transient, identity="sample") == "ok"
        assert state.bounded_retries == 1
        assert state.containment_counts == {"sample:media_decode_failed:bounded_retry": 1}
        with pytest.raises(OSError) as error:
            orchestration.bounded_retry_local_io(
                lambda: (_ for _ in ()).throw(OSError(errno.ENOSPC, "disk full")),
                identity="sample",
            )
    assert error.value.errno == errno.ENOSPC


def test_encoding_quarantine_rechecks_canonical_dev_support(tmp_path: Path) -> None:
    settings = AppConfig(
        emotions={"01": "calm", "02": "happy"},
        tmp_folder=tmp_path / "tmp",
        dataset=DatasetConfig(folder=tmp_path),
        training=TrainingConfig(test_size=0.25, dev_size=0.25),
        data_loader=DataLoaderConfig(
            max_failed_files=12,
            max_failed_file_ratio=1.0,
            max_failed_file_ratio_per_corpus=1.0,
            max_failed_file_ratio_per_class=1.0,
            max_failures_per_reason=12,
            min_remaining_per_class_split=1,
        ),
    )
    samples = tuple(
        Utterance(
            1,
            f"sample-{index}",
            "fixture",
            tmp_path / f"{index}.wav",
            "calm" if index % 2 == 0 else "happy",
            speaker_id=f"actor-{index // 2}",
        )
        for index in range(12)
    )
    train, _, _, _ = dataset_splitting.split_utterances_three_way(
        samples=list(samples),
        settings=settings,
        logger=orchestration.logger,
    )
    train_support = {
        label: [item for item in train if item.label == label] for label in ("calm", "happy")
    }
    safe_candidate = next(items[0] for items in train_support.values() if len(items) > 1)

    def _encode(item: Utterance) -> EncodedSequence:
        if item.sample_id == safe_candidate.sample_id:
            raise AudioDecodeError("isolated decoder failure")
        return cast(EncodedSequence, object())

    def _windows(
        _encoded: EncodedSequence,
        _window_size: float,
        _window_stride: float,
    ) -> list[PoolingWindow]:
        return []

    def _pool(
        _encoded: EncodedSequence,
        _windows: Sequence[PoolingWindow],
    ) -> np.ndarray:
        return np.asarray([[0.1, 0.2]], dtype=np.float64)

    def _apply(features: np.ndarray) -> tuple[np.ndarray, MediumNoiseControlStats]:
        return features, MediumNoiseControlStats(total_windows=1, kept_windows=1)

    def _prepare() -> tuple[np.ndarray, list[str], list[WindowMeta], MediumNoiseControlStats]:
        return profile_preparation.build_medium_feature_dataset(
            utterances=orchestration.current_training_state().utterances,
            encode_sequence=_encode,
            window_size_seconds=1.0,
            window_stride_seconds=1.0,
            build_pooling_windows=_windows,
            pool_features=_pool,
            apply_noise_controls=_apply,
            merge_noise_stats=merge_medium_noise_stats,
            initial_noise_stats=MediumNoiseControlStats(),
            window_meta_factory=WindowMeta,
            handle_sample_failure=lambda item, error: orchestration.handle_sample_encoding_failure(
                settings=settings,
                sample=item,
                error=error,
            ),
        )

    with training_operation_scope(TrainingOperation()) as state:
        state.utterances = samples
        matrix, labels, metadata, stats = orchestration.prepare_until_quarantine_stable(
            settings=settings,
            prepare=_prepare,
        )
        assert safe_candidate.sample_id not in {item.sample_id for item in state.utterances}
        assert matrix.shape[0] == len(samples) - 1
        assert len(labels) == len(metadata) == len(samples) - 1
        assert stats.kept_windows == len(samples) - 1
        fit_calls = 0

        class _FitProbe:
            def fit(self, rows: np.ndarray, targets: list[str]) -> None:
                nonlocal fit_calls
                assert rows.shape[0] == len(targets) == len(samples) - 1
                fit_calls += 1

        _FitProbe().fit(matrix, labels)
        assert fit_calls == 1

    with training_operation_scope(TrainingOperation()) as state:
        minimal_samples = samples[:6]
        state.utterances = minimal_samples
        failing_sample = minimal_samples[0]
        blocked_fit_calls = 0

        def _fail_minimal(item: Utterance) -> EncodedSequence:
            if item.sample_id == failing_sample.sample_id:
                raise AudioDecodeError("isolated decoder failure")
            return cast(EncodedSequence, object())

        with pytest.raises(QuarantineBudgetExceeded, match="Projected (dev split|canonical split)"):
            profile_preparation.build_medium_feature_dataset(
                utterances=state.utterances,
                encode_sequence=_fail_minimal,
                window_size_seconds=1.0,
                window_stride_seconds=1.0,
                build_pooling_windows=_windows,
                pool_features=_pool,
                apply_noise_controls=_apply,
                merge_noise_stats=merge_medium_noise_stats,
                initial_noise_stats=MediumNoiseControlStats(),
                window_meta_factory=WindowMeta,
                handle_sample_failure=lambda item, error: (
                    orchestration.handle_sample_encoding_failure(
                        settings=settings,
                        sample=item,
                        error=error,
                    )
                ),
            )
        assert blocked_fit_calls == 0

    with training_operation_scope(TrainingOperation()) as state:
        state.utterances = samples

        def _systematic_failure(_item: Utterance) -> EncodedSequence:
            raise RuntimeError("backend contract failure")

        with pytest.raises(RuntimeError, match="backend contract failure"):
            profile_preparation.build_medium_feature_dataset(
                utterances=state.utterances,
                encode_sequence=_systematic_failure,
                window_size_seconds=1.0,
                window_stride_seconds=1.0,
                build_pooling_windows=_windows,
                pool_features=_pool,
                apply_noise_controls=_apply,
                merge_noise_stats=merge_medium_noise_stats,
                initial_noise_stats=MediumNoiseControlStats(),
                window_meta_factory=WindowMeta,
                handle_sample_failure=lambda item, error: (
                    orchestration.handle_sample_encoding_failure(
                        settings=settings,
                        sample=item,
                        error=error,
                    )
                ),
            )
        assert blocked_fit_calls == 0


def test_checked_backend_is_reused_once_and_closed_at_scope_exit() -> None:
    closed = 0
    builds = 0

    class _Backend:
        backend_id = "fixture"
        feature_dim = 3

        def close(self) -> None:
            nonlocal closed
            closed += 1

    backend = cast(FeatureBackend, _Backend())

    def _build() -> FeatureBackend:
        nonlocal builds
        builds += 1
        return backend

    with training_operation_scope(TrainingOperation()):
        first = orchestration.reuse_checked_backend(
            backend_id="fixture",
            model_id="model@revision",
            device="cpu",
            dtype="float32",
            build=_build,
        )
        second = orchestration.reuse_checked_backend(
            backend_id="fixture",
            model_id="model@revision",
            device="cpu",
            dtype="float32",
            build=_build,
        )
        assert first is second
    assert builds == 1
    assert closed == 1


def test_fast_preparation_consumes_exactly_the_checked_utterance_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings()
    checked = [
        Utterance(1, "calm-1", "fixture", tmp_path / "one.wav", "calm", speaker_id="a"),
        Utterance(1, "calm-2", "fixture", tmp_path / "two.wav", "calm", speaker_id="b"),
        Utterance(1, "happy-1", "fixture", tmp_path / "three.wav", "happy", speaker_id="a"),
        Utterance(1, "happy-2", "fixture", tmp_path / "four.wav", "happy", speaker_id="b"),
    ]
    reads: list[str] = []

    def _vectors(sample: Utterance, **_kwargs: object) -> np.ndarray:
        reads.append(str(sample.audio_path))
        return np.ones((1, 3), dtype=np.float64)

    monkeypatch.setattr(data_loader, "fast_training_vectors", _vectors)
    split = data_loader.load_checked_fast_data(utterances=checked, settings=settings)
    assert split is not None
    x_train, x_test, y_train, y_test = split.matrices
    assert x_train.shape[0] + x_test.shape[0] == len(checked)
    assert sorted(reads) == sorted(str(item.audio_path) for item in checked)
    assert sorted([*y_train, *y_test]) == ["calm", "calm", "happy", "happy"]


def test_operation_level_plan_validation_recomputes_trusted_expectations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = AppConfig(
        emotions={"01": "calm", "02": "happy"},
        tmp_folder=tmp_path / "tmp",
        dataset=DatasetConfig(folder=tmp_path),
        training=TrainingConfig(test_size=0.25, dev_size=0.25),
        models=ModelsConfig(folder=tmp_path / "models", model_cache_dir=tmp_path / "cache"),
    )
    utterances = tuple(
        Utterance(
            1,
            f"sample-{index}",
            "fixture",
            tmp_path / f"{index}.wav",
            "calm" if index % 2 == 0 else "happy",
            speaker_id=f"actor-{index // 2}",
        )
        for index in range(8)
    )
    readiness = ReadinessReport(
        1,
        "2026-01-01T00:00:00+00:00",
        "fast",
        "settings",
        "registry",
        "manifest",
        "media",
        (),
        (),
        effective_sample_ids=tuple(item.sample_id for item in utterances),
    )
    with training_operation_scope(TrainingOperation(mode=TrainingMode.PREPARE_ONLY)) as state:
        state.readiness = readiness
        state.utterances = utterances
        orchestration.publish_prepared_features(
            settings=settings,
            backend_id="handcrafted",
            model_id="builtin",
            device="cpu",
            dtype="float64",
            utterances=utterances,
            x_train=np.ones((6, 3), dtype=np.float64),
            x_test=np.ones((2, 3), dtype=np.float64),
            y_train=["calm", "happy", "calm", "happy", "calm", "happy"],
            y_test=["calm", "happy"],
            metadata={"split_metadata": {}},
            cache_namespace="fast_features",
            windowing_policy={"strategy": "utterance"},
            noise_statistics={},
        )
    plan_path = settings.tmp_folder / "prepared-training-fast.json"
    plan = orchestration.load_prepared_plan(plan_path)
    assert plan.effective_counts["partition_samples"] == {"train": 4, "test": 2, "dev": 2}
    assert plan.disposition_counts == {
        "included_samples": 8,
        "quarantined_samples": 0,
        "included_windows": 8,
        "dropped_windows": 0,
    }
    for namespace in ("../escape", str(tmp_path / "absolute")):
        forged = replace(plan, cache_namespace=namespace)
        monkeypatch.setattr(
            orchestration,
            "prepared_plan_for_operation",
            lambda _settings, candidate=forged: candidate,
        )
        with training_operation_scope(TrainingOperation()) as state:
            state.readiness = readiness
            state.utterances = utterances
            with pytest.raises(PreparedPlanError, match="namespace"):
                orchestration.validate_operation_plan(
                    settings=settings,
                    backend_id="handcrafted",
                    model_id="builtin",
                    device="cpu",
                    dtype="float64",
                )
    forged_version = replace(plan, cache_version="attacker-controlled")
    monkeypatch.setattr(
        orchestration,
        "prepared_plan_for_operation",
        lambda _settings: forged_version,
    )
    with training_operation_scope(TrainingOperation()) as state:
        state.readiness = readiness
        state.utterances = utterances
        with pytest.raises(PreparedPlanError, match="cache_version"):
            orchestration.validate_operation_plan(
                settings=settings,
                backend_id="handcrafted",
                model_id="builtin",
                device="cpu",
                dtype="float64",
            )

    monkeypatch.setattr(
        orchestration,
        "prepared_plan_for_operation",
        lambda _settings: orchestration.load_prepared_plan(plan_path),
    )
    added_cache = settings.tmp_folder / "fast_features" / "unexpected.npz"
    added_cache.parent.mkdir(parents=True)
    added_cache.write_bytes(b"new cache key")
    with training_operation_scope(TrainingOperation(prepared_plan=plan_path)) as state:
        state.readiness = readiness
        state.utterances = utterances
        with pytest.raises(PreparedPlanError, match="cache_keys"):
            orchestration.validate_operation_plan(
                settings=settings,
                backend_id="handcrafted",
                model_id="builtin",
                device="cpu",
                dtype="float64",
            )


def test_fast_prepare_only_publishes_three_way_plan_without_classifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = AppConfig(
        emotions={"01": "calm", "02": "happy"},
        tmp_folder=tmp_path / "tmp",
        dataset=DatasetConfig(folder=tmp_path),
        training=TrainingConfig(test_size=0.25, dev_size=0.25),
        models=ModelsConfig(folder=tmp_path / "models", model_cache_dir=tmp_path / "cache"),
    )
    utterances = tuple(
        Utterance(
            1,
            f"sample-{index}",
            "fixture",
            tmp_path / f"{index}.wav",
            "calm" if index % 2 == 0 else "happy",
            speaker_id=f"actor-{index // 2}",
        )
        for index in range(8)
    )
    readiness = ReadinessReport(
        1,
        "2026-01-01T00:00:00+00:00",
        "fast",
        "settings",
        "registry",
        "manifest",
        "media",
        (),
        (),
        effective_sample_ids=tuple(item.sample_id for item in utterances),
    )
    initial_train, initial_test, _ = dataset_splitting.split_utterances(
        samples=list(utterances), settings=settings, logger=orchestration.logger
    )
    split = (
        np.arange(len(initial_train) * 3, dtype=np.float64).reshape(-1, 3),
        np.arange(len(initial_test) * 3, dtype=np.float64).reshape(-1, 3),
        [item.require_label() for item in initial_train],
        [item.require_label() for item in initial_test],
    )
    classifier_calls = 0

    def _create_classifier() -> MLPClassifier:
        nonlocal classifier_calls
        classifier_calls += 1
        return MLPClassifier()

    def _unexpected_evaluation(
        *, y_true: list[str], y_pred: list[str]
    ) -> fast_training.TrainingEvaluationLike:
        raise AssertionError("prepare-only evaluated a classifier")

    def _unexpected_persistence(
        _model: fast_training.EmotionClassifier, **_kwargs: object
    ) -> dict[str, object]:
        raise AssertionError("prepare-only persisted a model")

    reports: list[dict[str, object]] = []

    def _capture_training_report(report: dict[str, object], path: Path) -> None:
        reports.append(report)

    hooks = fast_training.FastTrainingHooks(
        logger=orchestration.logger,
        settings=settings,
        load_utterances=lambda: utterances,
        ensure_dataset_consents_for_training=lambda *, utterances: None,
        load_checked_data=lambda _utterances: data_loader.CheckedFastData(
            split, [s.sample_id for s in initial_train], [s.sample_id for s in initial_test]
        ),
        create_classifier=_create_classifier,
        evaluate_training_predictions=_unexpected_evaluation,
        build_provenance_metadata=lambda **_kwargs: {},
        persist_fast_model=_unexpected_persistence,
        build_training_report=lambda **_kwargs: {},
        persist_training_report=_capture_training_report,
        default_backend_id="handcrafted",
        default_profile_id="fast",
    )
    with training_operation_scope(TrainingOperation(mode=TrainingMode.PREPARE_ONLY)) as state:
        state.readiness = readiness
        state.utterances = utterances
        fast_training.train_fast_model(hooks=hooks)

    plan = orchestration.load_prepared_plan(settings.tmp_folder / "prepared-training-fast.json")
    with training_operation_scope(
        TrainingOperation(prepared_plan=Path(plan.payload_path))
    ) as state:
        state.readiness = readiness
        state.utterances = utterances
        payload = orchestration.read_prepared_feature_payload(plan)
    assert classifier_calls == 0
    assert (payload.x_train.shape[0], payload.x_dev.shape[0], payload.x_test.shape[0]) == (
        4,
        2,
        2,
    )

    class _Evaluation:
        accuracy = 1.0
        macro_f1 = 1.0
        uar = 1.0
        ser_metrics: dict[str, object] = {}

    captures: list[tuple[np.ndarray, list[str]]] = []
    artifacts: list[dict[str, object]] = []

    def _capture_artifact(_model: object, **kwargs: object) -> dict[str, object]:
        artifacts.append(kwargs)
        return {}

    class _Classifier:
        def fit(self, x_rows: np.ndarray, labels: list[str]) -> None:
            captures.append((np.asarray(x_rows), list(labels)))

        def predict(self, x_rows: np.ndarray) -> np.ndarray:
            return np.asarray(["calm"] * len(x_rows))

    def _training_hooks() -> fast_training.FastTrainingHooks:
        return replace(
            hooks,
            create_classifier=lambda: cast(
                fast_training.EmotionClassifier,
                _Classifier(),
            ),
            evaluate_training_predictions=lambda *, y_true, y_pred: _Evaluation(),
            build_provenance_metadata=lambda **_kwargs: {},
            persist_fast_model=_capture_artifact,
            build_training_report=lambda **kwargs: kwargs,
        )

    with training_operation_scope(TrainingOperation()) as state:
        state.readiness = readiness
        state.utterances = utterances
        fast_training.train_fast_model(hooks=_training_hooks())
    plan_path = settings.tmp_folder / "prepared-training-fast.json"
    with training_operation_scope(TrainingOperation(prepared_plan=plan_path)) as state:
        state.readiness = readiness
        state.utterances = utterances
        fast_training.train_fast_model(hooks=_training_hooks())

    assert len(reports) == 2
    train, dev, test, _ = dataset_splitting.split_utterances_three_way(
        samples=list(utterances), settings=settings, logger=orchestration.logger
    )
    digest = dataset_splitting.fast_split_digest({"train": train, "dev": dev, "test": test})
    for artifact, report in zip(artifacts, reports, strict=True):
        controls = report["data_controls"]
        assert isinstance(controls, dict)
        assert artifact["model_revision"] == fast_feature_contract(
            settings.feature_flags, feature_version=3
        )
        assert controls["feature_contract"] == artifact["model_revision"]
        assert controls["feature_version"] == 3
        assert str(artifact["model_revision"]).startswith("handcrafted-v3-")
        assert artifact["split_ledger_digest"] == controls["split_digest"] == digest
        assert report["dataset_corpus_samples"] == len(utterances)
        assert report["dataset_effective_samples"] == len(utterances)
        assert report["dataset_skipped_samples"] == 0
    assert len(captures) == 2
    np.testing.assert_array_equal(captures[0][0], captures[1][0])
    assert captures[0][1] == captures[1][1]

    monkeypatch.setattr(
        fast_training, "read_prepared_feature_payload", lambda _plan: replace(payload, metadata={})
    )
    with training_operation_scope(TrainingOperation(prepared_plan=plan_path)) as state:
        state.readiness = readiness
        state.utterances = utterances
        with pytest.raises(ValueError, match="feature contract"):
            fast_training.train_fast_model(hooks=_training_hooks())
    assert len(captures) == 2


def test_prepared_plan_matches_full_fresh_partition_and_noise_provenance(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = AppConfig(
        emotions={"01": "calm", "02": "happy"},
        tmp_folder=tmp_path / "tmp",
        dataset=DatasetConfig(folder=tmp_path),
        training=TrainingConfig(test_size=0.25, dev_size=0.25),
        models=ModelsConfig(folder=tmp_path / "models", model_cache_dir=tmp_path / "cache"),
    )
    utterances = tuple(
        Utterance(
            1,
            f"sample-{index}",
            "fixture",
            tmp_path / f"{index}.wav",
            "calm" if index % 2 == 0 else "happy",
            speaker_id=f"actor-{index // 2}",
        )
        for index in range(8)
    )
    readiness = ReadinessReport(
        1,
        "2026-01-01T00:00:00+00:00",
        "fast",
        "settings",
        "registry",
        "manifest",
        "media",
        (),
        (),
        effective_sample_ids=tuple(item.sample_id for item in utterances),
    )
    initial_train, initial_test, split_metadata = dataset_splitting.split_utterances(
        samples=list(utterances), settings=settings, logger=orchestration.logger
    )
    x_train = np.arange(len(initial_train) * 3, dtype=np.float64).reshape(-1, 3)
    x_test = np.arange(len(initial_test) * 3, dtype=np.float64).reshape(-1, 3)
    y_train = [item.require_label() for item in initial_train]
    y_test = [item.require_label() for item in initial_test]
    train_meta = [
        {"sample_id": item.sample_id, "corpus": item.corpus, "language": "en"}
        for item in initial_train
    ]
    with training_operation_scope(TrainingOperation()) as state:
        state.utterances = utterances
        fresh_x, fresh_y, fresh_meta, fresh_utterances = orchestration.canonical_train_partition(
            settings=settings,
            x_train=x_train,
            y_train=y_train,
            train_metadata=train_meta,
            sample_id=lambda item: item["sample_id"],
        )
    fresh_noise = MediumNoiseControlStats(
        total_windows=len(fresh_meta) + 2,
        kept_windows=len(fresh_meta),
        dropped_low_std_windows=1,
        dropped_cap_windows=1,
    )
    test_noise = MediumNoiseControlStats(
        total_windows=len(initial_test),
        kept_windows=len(initial_test),
    )
    caplog.set_level(logging.INFO, logger=orchestration.logger.name)
    with training_operation_scope(TrainingOperation(mode=TrainingMode.PREPARE_ONLY)) as state:
        state.readiness = readiness
        state.utterances = utterances
        orchestration.publish_prepared_features(
            settings=settings,
            backend_id="handcrafted",
            model_id="builtin",
            device="cpu",
            dtype="float64",
            utterances=utterances,
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
            metadata={
                "split_metadata": split_metadata,
                "train_meta": train_meta,
                "train_noise_stats": fresh_noise,
                "test_noise_stats": test_noise,
            },
            cache_namespace="fast_features",
            windowing_policy={"strategy": "fixture"},
            noise_statistics={"train": fresh_noise, "test": test_noise},
        )
    loaded_plan = orchestration.load_prepared_plan(
        settings.tmp_folder / "prepared-training-fast.json"
    )
    with training_operation_scope(
        TrainingOperation(prepared_plan=settings.tmp_folder / "prepared-training-fast.json")
    ) as state:
        state.readiness = readiness
        state.utterances = utterances
        payload = orchestration.read_prepared_feature_payload(loaded_plan)

    np.testing.assert_array_equal(payload.x_train, fresh_x)
    assert payload.y_train == fresh_y
    assert payload.metadata["train_meta"] == fresh_meta
    assert payload.metadata["train_sample_ids"] == [item.sample_id for item in fresh_utterances]
    expected_noise = orchestration.serialize_metadata(fresh_noise)
    assert payload.metadata["train_noise_stats"] == expected_noise
    assert loaded_plan.noise_statistics["train"] == expected_noise
    messages = [record.getMessage() for record in caplog.records]
    assert any(message.startswith("PREPARED_PUBLISH_START") for message in messages)
    assert any(message.startswith("PREPARED_PUBLISH_DONE") for message in messages)


@pytest.mark.parametrize("tampering", ["shape", "partition", "partition_order", "window_id"])
def test_prepared_payload_validation_rejects_semantic_tampering(
    tmp_path: Path, tampering: str
) -> None:
    settings = AppConfig(
        emotions={"01": "calm", "02": "happy"},
        tmp_folder=tmp_path / "tmp",
        dataset=DatasetConfig(folder=tmp_path),
        training=TrainingConfig(test_size=0.25, dev_size=0.25),
        models=ModelsConfig(folder=tmp_path / "models", model_cache_dir=tmp_path / "cache"),
    )
    utterances = tuple(
        Utterance(
            1,
            f"sample-{index}",
            "fixture",
            tmp_path / f"{index}.wav",
            "calm" if index % 2 == 0 else "happy",
            speaker_id=f"actor-{index // 2}",
        )
        for index in range(8)
    )
    readiness = ReadinessReport(
        1,
        "2026-01-01T00:00:00+00:00",
        "fast",
        "settings",
        "registry",
        "manifest",
        "media",
        (),
        (),
        effective_sample_ids=tuple(item.sample_id for item in utterances),
    )
    with training_operation_scope(TrainingOperation(mode=TrainingMode.PREPARE_ONLY)) as state:
        state.readiness = readiness
        state.utterances = utterances
        plan = orchestration.publish_prepared_features(
            settings=settings,
            backend_id="handcrafted",
            model_id="builtin",
            device="cpu",
            dtype="float64",
            utterances=utterances,
            x_train=np.ones((6, 3), dtype=np.float64),
            x_test=np.ones((2, 3), dtype=np.float64),
            y_train=["calm", "happy", "calm", "happy", "calm", "happy"],
            y_test=["calm", "happy"],
            metadata={"split_metadata": {}},
            cache_namespace="fast_features",
            windowing_policy={"strategy": "utterance"},
            noise_statistics={},
        )
        payload_path = Path(plan.payload_path)
        payload = orchestration.read_prepared_feature_payload(plan)
        metadata = payload.metadata
        ledger = list(plan.window_ledger)
        x_train = payload.x_train
        match = "window ledger"
        if tampering == "shape":
            x_train = np.ones((2, 4), dtype=np.float64)
            match = "planned shape"
        elif tampering == "window_id":
            ledger[0] = {**ledger[0], "window_id": "train:99"}
        else:
            test_index = next(
                i
                for i, row in enumerate(ledger)
                if row["partition"] == "test" and row["class"] == ledger[0]["class"]
            )
            if tampering == "partition":
                ledger[0] = {**ledger[0], "partition": "test"}
                ledger[test_index] = {**ledger[test_index], "partition": "train"}
            else:
                ledger[0], ledger[test_index] = ledger[test_index], ledger[0]
        orchestration.write_prepared_feature_payload(
            settings=settings,
            x_train=x_train,
            x_dev=payload.x_dev,
            x_test=payload.x_test,
            y_train=payload.y_train,
            y_dev=payload.y_dev,
            y_test=payload.y_test,
            metadata={**metadata, "window_ledger": ledger},
            path=payload_path,
        )
        tampered = replace(
            plan, payload_digest=orchestration.hash_file(payload_path), window_ledger=tuple(ledger)
        )
        tampered = replace(
            tampered,
            overall_digest=orchestration.digest_payload(tampered.unsigned_dict()),
        )
        with pytest.raises(PreparedPlanError, match=match):
            orchestration.read_prepared_feature_payload(tampered)


def test_doctor_command_path_includes_the_complete_training_checker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        diagnostics_service,
        "_check_complete_training_readiness",
        lambda **_kwargs: (
            DiagnosticFinding(
                code="training_readiness_fixture",
                severity="info",
                message="checked",
            ),
        ),
    )
    report = diagnostics_service.run_doctor_diagnostics(
        settings=_settings(),
        include_transcription_checks=False,
        include_noise_findings=False,
        include_training_readiness=True,
    )
    assert any(item.code == "training_readiness_fixture" for item in report.findings)


def test_training_exit_codes_distinguish_validation_from_internal_failure() -> None:
    validation_report = ReadinessReport(
        1,
        "2026-01-01T00:00:00+00:00",
        "fast",
        "settings",
        "registry",
        "manifest",
        "media",
        (),
        (),
    )
    validation = classify_training_exception(TrainingReadinessError(validation_report))
    internal = classify_training_exception(RuntimeError("unexpected invariant defect"))
    assert validation.exit_code == 2
    assert validation.include_traceback is False
    assert internal.exit_code == 1
    assert internal.include_traceback is True


def test_robustness_statistics_are_exposed_for_artifact_and_report_provenance() -> None:
    readiness = ReadinessReport(
        1,
        "2026-01-01T00:00:00+00:00",
        "fast",
        "settings",
        "registry",
        "manifest",
        "media",
        (),
        (),
    )
    with training_operation_scope(TrainingOperation()) as state:
        state.readiness = readiness
        state.cache_hits = 3
        state.cache_misses = 2
        state.recomputed_cache_entries = 1
        state.dropped_windows = 4
        provenance = orchestration.build_training_robustness_provenance()
    assert provenance["readiness"] == {
        "schema_version": 1,
        "settings_digest": "settings",
        "registry_digest": "registry",
        "manifest_digest": "manifest",
        "media_digest": "media",
    }
    assert provenance["statistics"] == {
        "quarantined_samples": 0,
        "dropped_windows": 4,
        "cache_hits": 3,
        "cache_misses": 2,
        "recomputed_cache_entries": 1,
        "bounded_retries": 0,
        "containment": {},
    }


def test_fast_training_records_the_fitted_utterances_and_effective_split(
    tmp_path: Path,
) -> None:
    settings = AppConfig(
        emotions={"01": "calm", "02": "happy"},
        tmp_folder=tmp_path / "tmp",
        dataset=DatasetConfig(folder=tmp_path),
        training=TrainingConfig(test_size=0.25, dev_size=0.25),
        models=ModelsConfig(folder=tmp_path / "models", model_cache_dir=tmp_path / "cache"),
    )
    utterances = tuple(
        Utterance(
            1,
            f"sample-{index}",
            "fixture",
            tmp_path / f"{index}.wav",
            "calm" if index % 2 == 0 else "happy",
            speaker_id=f"actor-{index // 2}",
        )
        for index in range(10)
    )
    train, _, _, _ = dataset_splitting.split_utterances_three_way(
        samples=list(utterances), settings=settings, logger=orchestration.logger
    )
    quarantined = train[0]
    effective = [item for item in utterances if item.sample_id != quarantined.sample_id]
    train, dev, test, _ = dataset_splitting.split_utterances_three_way(
        samples=effective, settings=settings, logger=orchestration.logger
    )
    fitted = train[1:]
    readiness = ReadinessReport(
        1,
        "2026-01-01T00:00:00+00:00",
        "fast",
        "settings",
        "registry",
        "manifest",
        "media",
        (),
        (),
        effective_sample_ids=tuple(item.sample_id for item in utterances),
    )
    split = (
        np.zeros((len(fitted), 3)),
        np.zeros((len(test), 3)),
        [item.require_label() for item in fitted],
        [item.require_label() for item in test],
    )
    artifacts: list[dict[str, object]] = []

    class _Evaluation:
        accuracy = macro_f1 = uar = 1.0
        ser_metrics: dict[str, object] = {}

    class _Classifier:
        def fit(self, x_rows: np.ndarray, labels: list[str]) -> None:
            return None

        def predict(self, x_rows: np.ndarray) -> np.ndarray:
            return np.asarray(["calm"] * len(x_rows))

    def _capture_artifact(_model: object, **kwargs: object) -> dict[str, object]:
        artifacts.append(kwargs)
        return {}

    def _ignore_report(report: dict[str, object], path: Path) -> None:
        return None

    hooks = fast_training.FastTrainingHooks(
        logger=orchestration.logger,
        settings=settings,
        load_utterances=lambda: utterances,
        ensure_dataset_consents_for_training=lambda *, utterances: None,
        load_checked_data=lambda _utterances: data_loader.CheckedFastData(
            split, [s.sample_id for s in fitted], [s.sample_id for s in test]
        ),
        create_classifier=lambda: cast(fast_training.EmotionClassifier, _Classifier()),
        evaluate_training_predictions=lambda *, y_true, y_pred: _Evaluation(),
        build_provenance_metadata=lambda **_kwargs: {},
        persist_fast_model=_capture_artifact,
        build_training_report=lambda **kwargs: kwargs,
        persist_training_report=_ignore_report,
        default_backend_id="handcrafted",
        default_profile_id="fast",
    )
    with training_operation_scope(TrainingOperation()) as state:
        state.readiness = readiness
        state.utterances = utterances
        state.quarantine_records = [
            QuarantineRecord(
                quarantined.sample_id,
                quarantined.corpus,
                "digest",
                "calm",
                "train",
                FailureScope.SAMPLE,
                FailureReasonCode.SAMPLE_AUDIO_CORRUPT,
                "corrupt",
                "extract",
                "extract",
                0,
            )
        ]
        fast_training.train_fast_model(hooks=hooks)

    [artifact] = artifacts
    assert artifact["fit_utterances"] == fitted
    assert artifact["split_ledger_digest"] == dataset_splitting.fast_split_digest(
        {"train": train, "dev": dev, "test": test}
    )


def test_published_fast_model_keeps_the_licence_of_every_fitted_corpus(tmp_path: Path) -> None:
    settings = AppConfig(
        emotions={"01": "calm", "02": "happy"},
        tmp_folder=tmp_path / "tmp",
        dataset=DatasetConfig(folder=tmp_path),
        models=ModelsConfig(folder=tmp_path / "models", model_cache_dir=tmp_path / "cache"),
    )
    settings.models.folder.mkdir()
    mirror = "https://example.org/ravdess-mirror"
    corpora: tuple[tuple[str, SplitName, str | None, str | None, str | None], ...] = (
        ("generated", "train", "open", "CC0-1.0", "https://example.org/generated"),
        ("ravdess", "train", None, None, mirror),
        ("crema-d", "dev", None, None, None),
        ("crema-d", "test", None, None, None),
    )
    utterances = tuple(
        Utterance(
            1,
            f"{corpus}-{split}-{index}",
            corpus,
            tmp_path / f"{corpus}-{split}-{index}.wav",
            "calm" if index % 2 == 0 else "happy",
            speaker_id=f"{corpus}:{split}:{index // 2}",
            split=split,
            dataset_policy_id=policy,
            dataset_license_id=licence,
            source_url=source,
        )
        for corpus, split, policy, licence, source in corpora
        for index in range(4)
    )
    fitted = [item for item in utterances if item.split == "train"]
    test = [item for item in utterances if item.split == "test"]
    rng = np.random.default_rng(0)
    split = (
        rng.normal(size=(len(fitted), 193)),
        rng.normal(size=(len(test), 193)),
        [item.require_label() for item in fitted],
        [item.require_label() for item in test],
    )

    class _Evaluation:
        accuracy = macro_f1 = uar = 1.0
        ser_metrics: dict[str, object] = {}

    def _ignore_report(report: dict[str, object], path: Path) -> None:
        return None

    hooks = fast_training.FastTrainingHooks(
        logger=orchestration.logger,
        settings=settings,
        load_utterances=lambda: utterances,
        ensure_dataset_consents_for_training=lambda *, utterances: None,
        load_checked_data=lambda _utterances: data_loader.CheckedFastData(
            split, [s.sample_id for s in fitted], [s.sample_id for s in test]
        ),
        create_classifier=lambda: MLPClassifier(hidden_layer_sizes=(3,), max_iter=5),
        evaluate_training_predictions=lambda *, y_true, y_pred: _Evaluation(),
        build_provenance_metadata=lambda **_kwargs: {},
        persist_fast_model=fast_training.persist_fast_model,
        build_training_report=lambda **kwargs: kwargs,
        persist_training_report=_ignore_report,
        default_backend_id="handcrafted",
        default_profile_id="fast",
    )
    readiness = ReadinessReport(
        1,
        "2026-01-01T00:00:00+00:00",
        "fast",
        "settings",
        "registry",
        "manifest",
        "media",
        (),
        (),
        effective_sample_ids=tuple(item.sample_id for item in utterances),
    )
    with training_operation_scope(TrainingOperation()) as state, warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        state.readiness = readiness
        state.utterances = utterances
        fast_training.train_fast_model(hooks=hooks)

    manifest = verify_artifact(settings.models.model_file.read_bytes()).manifest
    provenance = manifest["provenance"]
    assert isinstance(provenance, dict)
    ravdess = SUPPORTED_DATASETS["ravdess"]
    assert ravdess.source_url != mirror
    assert provenance["datasets"] == [
        {
            "name": "generated",
            "licence": "CC0-1.0",
            "licence_class": "open",
            "source": "https://example.org/generated",
        },
        {
            "name": "ravdess",
            "licence": ravdess.license_id,
            "licence_class": "non-commercial",
            "source": mirror,
        },
    ]


def test_readiness_failure_prints_each_blocking_finding(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from ser._internal.models.training_readiness import FailureSeverity, ReadinessFinding

    pin = (
        "review/encoder@: the encoder is not pinned to a commit; "
        "set it as review/encoder@<40-character commit hash>."
    )
    findings = (
        ReadinessFinding(
            "backend_smoke",
            FailureReasonCode.BACKEND_OUTPUT_INVALID,
            FailureSeverity.ERROR,
            pin,
            True,
        ),
        ReadinessFinding(
            "dataset_media",
            FailureReasonCode.BACKEND_OUTPUT_INVALID,
            FailureSeverity.WARNING,
            "a warning",
            False,
        ),
    )
    report = ReadinessReport(
        1, "2026-01-01T00:00:00+00:00", "medium", "s", "r", "m", "media", (), findings
    )
    monkeypatch.setattr(orchestration, "run_training_readiness", lambda **_kwargs: (report, ()))

    with training_operation_scope(TrainingOperation()):
        with caplog.at_level(logging.INFO), pytest.raises(TrainingReadinessError):
            orchestration.ensure_entrypoint_readiness(
                settings=_settings(), load_utterances=lambda: []
            )

    errors = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    assert errors == [pin]


@pytest.mark.parametrize(
    ("args", "version", "mode", "error"),
    [
        (["--train"], 3, TrainingMode.TRAIN, None),
        (["--train", "--dry-run"], 3, TrainingMode.DRY_RUN, None),
        (["--train", "--fast-feature-version", "2"], 2, TrainingMode.TRAIN, None),
        (["--train", "--fast-feature-version", "3", "--dry-run"], 3, TrainingMode.DRY_RUN, None),
        (
            ["--train", "--fast-feature-version", "3", "--prepare-only"],
            3,
            TrainingMode.PREPARE_ONLY,
            None,
        ),
        (
            ["--train", "--fast-feature-version", "3", "--prepared-plan", "plan.json"],
            3,
            TrainingMode.TRAIN,
            None,
        ),
        (["--train", "--fast-feature-version", "1"], None, None, "invalid choice"),
        (["--train", "--fast-feature-version", "4"], None, None, "invalid choice"),
        (["--fast-feature-version", "3", "--file", "clip.wav"], None, None, "requires --train"),
        (
            ["--train", "--profile", "medium", "--fast-feature-version", "3"],
            None,
            None,
            "fast profile",
        ),
    ],
)
def test_fast_feature_version_is_explicit_and_training_only(
    args: list[str],
    version: int | None,
    mode: TrainingMode | None,
    error: str | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    import ser.__main__ as cli

    operations: list[TrainingOperation] = []
    calls: list[str] = []
    monkeypatch.setattr(sys, "argv", ["ser", *args])
    monkeypatch.setattr(cli, "_run_preflight_gate", lambda *a, **kw: calls.append("preflight"))
    monkeypatch.setattr(cli, "_run_restricted_backend_gate", lambda *a, **kw: None)

    def train(*args: object, **kwargs: object) -> None:
        operations.append(orchestration.current_training_state().operation)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "_run_training_or_exit", train)
    with pytest.raises(SystemExit) as result:
        cli.main()
    if error is None:
        assert result.value.code == 0
        assert calls == ["preflight"]
        [operation] = operations
        assert operation.fast_feature_version == version
        assert operation.mode is mode
        if "--prepared-plan" in args:
            assert operation.prepared_plan == Path("plan.json")
    else:
        assert result.value.code == 2
        stderr = capsys.readouterr().err
        assert error in stderr
        if error == "invalid choice":
            assert args[-1] in stderr.split("invalid choice", 1)[1]
        assert operations == [] and calls == []


def test_fast_training_operation_defaults_to_feature_version_3() -> None:
    assert TrainingOperation().fast_feature_version == 3


@pytest.mark.parametrize("version", [1, 4, 2.0, True])
def test_fast_training_operation_refuses_invalid_feature_version(version: object) -> None:
    with pytest.raises(ValueError, match="feature version"):
        TrainingOperation(fast_feature_version=cast(int, version)).validate()


def test_v3_readiness_smoke_uses_checked_window_vectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import soundfile as sf
    from tests.suites.unit.analysis._stand_ins import tone

    from ser._internal.utils.audio_utils import to_canonical_audio
    from ser._internal.utils.dsp import extract_feature_from_signal

    audio = tmp_path / "clip.wav"
    pcm = (tone(4, sample_rate_hz=8000) * 32768).astype(np.int16)
    sf.write(audio, pcm, 8000)
    sample = Utterance(
        1,
        "clip",
        "generated",
        audio,
        "calm",
        speaker_id="actor",
        start_seconds=0.25,
        duration_seconds=3.125,
    )
    settings = _settings()
    calls: list[str] = []

    def legacy(path: str, **kwargs: object) -> np.ndarray:
        calls.append(path)
        return np.zeros(193)

    monkeypatch.setattr(orchestration, "_extract_feature_for_settings", legacy)
    legacy_probe = tmp_path / "legacy"
    legacy_probe.mkdir()
    with training_operation_scope(TrainingOperation(fast_feature_version=2)):
        orchestration._run_selected_backend_smoke_unbounded(
            settings=settings, samples=(sample,), probe_cache_dir=legacy_probe
        )
    assert calls == [str(audio)]

    v3_probe = tmp_path / "portable"
    v3_probe.mkdir()
    with training_operation_scope(TrainingOperation(fast_feature_version=3)):
        result = orchestration._run_selected_backend_smoke_unbounded(
            settings=settings, samples=(sample,), probe_cache_dir=v3_probe
        )
    assert calls == [str(audio)]
    assert result.cache_round_trip and result.feature_dim == 193
    canonical = to_canonical_audio(pcm[2000:27000], 8000, feature_version=3).samples
    expected = np.stack(
        [
            extract_feature_from_signal(window, 16000, feature_version=3)
            for window in (canonical[:48000], canonical[16000:])
        ]
    )
    with np.load(v3_probe / "handcrafted-smoke.npz", allow_pickle=False) as probe:
        np.testing.assert_array_equal(probe["features"], expected)
    assert list(tmp_path.rglob("*.npy")) == []


@pytest.mark.parametrize("version", [2, 3])
def test_fast_prepared_plans_cannot_cross_feature_versions(
    tmp_path: Path,
    version: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = replace(
        _settings(),
        tmp_folder=tmp_path / "tmp",
        dataset=DatasetConfig(folder=tmp_path),
        training=TrainingConfig(test_size=0.25, dev_size=0.25),
        models=ModelsConfig(folder=tmp_path / "models", model_cache_dir=tmp_path / "cache"),
    )
    utterances = tuple(
        Utterance(
            1,
            f"sample-{index}",
            "generated",
            tmp_path / f"{index}.wav",
            "calm" if index % 2 == 0 else "happy",
            speaker_id=f"actor-{index // 2}",
        )
        for index in range(8)
    )
    readiness = ReadinessReport(
        1,
        "2026-01-01T00:00:00+00:00",
        "fast",
        "settings",
        "registry",
        "manifest",
        "media",
        (),
        (),
        effective_sample_ids=tuple(item.sample_id for item in utterances),
    )
    train, test, _ = dataset_splitting.split_utterances(
        samples=list(utterances), settings=settings, logger=orchestration.logger
    )
    x_train = np.arange(len(train) * 3, dtype=np.float64).reshape(-1, 3)
    x_test = np.arange(len(test) * 3, dtype=np.float64).reshape(-1, 3)
    revision = fast_feature_contract(settings.feature_flags, feature_version=version)
    with training_operation_scope(
        TrainingOperation(mode=TrainingMode.PREPARE_ONLY, fast_feature_version=version)
    ) as state:
        state.readiness = readiness
        state.utterances = utterances
        orchestration.publish_prepared_features(
            settings=settings,
            backend_id="handcrafted",
            model_id="builtin",
            dtype="float64",
            device="cpu",
            utterances=utterances,
            x_train=x_train,
            x_test=x_test,
            y_train=[sample.require_label() for sample in train],
            y_test=[sample.require_label() for sample in test],
            metadata={
                "model_revision": revision,
                "train_meta": [{"sample_id": sample.sample_id} for sample in train],
                "test_meta": [{"sample_id": sample.sample_id} for sample in test],
            },
            cache_namespace="fast_features",
            windowing_policy={"strategy": "analysis_windows", "feature_contract": revision},
            noise_statistics={},
        )
    plan_path = settings.tmp_folder / "prepared-training-fast.json"

    def validate(version: int) -> orchestration.PreparedPlan:
        with training_operation_scope(
            TrainingOperation(prepared_plan=plan_path, fast_feature_version=version)
        ) as state:
            state.readiness = readiness
            state.utterances = utterances
            plan = orchestration.validate_operation_plan(
                settings=settings,
                backend_id="handcrafted",
                model_id="builtin",
                dtype="float64",
                device="cpu",
            )
            assert plan is not None
            return plan

    with monkeypatch.context() as patch:
        patch.setattr(
            orchestration, "read_prepared_feature_payload", lambda *args: pytest.fail("read arrays")
        )
        with pytest.raises(PreparedPlanError, match="model_revision"):
            validate(5 - version)

    plan = validate(version)
    assert plan.windowing_policy["feature_contract"] == revision
    with training_operation_scope(
        TrainingOperation(prepared_plan=plan_path, fast_feature_version=version)
    ) as state:
        state.readiness = readiness
        state.utterances = utterances
        payload = orchestration.read_prepared_feature_payload(plan)
    assert payload.metadata["model_revision"] == revision
