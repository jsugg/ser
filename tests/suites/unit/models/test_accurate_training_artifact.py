"""Tests for accurate-profile training artifact persistence and metadata guards."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import ser._internal.models.accurate_feature_dataset as accurate_feature_dataset
import ser._internal.models.accurate_training_execution as accurate_training_execution
import ser._internal.models.profile_runtime as profile_runtime
import ser._internal.models.training_entrypoints as training_entrypoints
import ser._internal.models.training_support as training_support
from ser._internal.config.schema import (
    AccurateResearchRuntimeConfig,
    AccurateRuntimeConfig,
    DatasetConfig,
    MediumRuntimeConfig,
    ModelsConfig,
    RuntimeFlags,
)
from ser._internal.data import EmbeddingCache
from ser._internal.data.manifest import MANIFEST_SCHEMA_VERSION, Utterance
from ser._internal.models import emotion_model as em
from ser._internal.models.artifact_safe import scaled_probabilities, verify_artifact
from ser._internal.models.dataset_splitting import MediumSplitMetadata
from ser._internal.models.fast_training import expected_calibration_error
from ser._internal.models.profile_runtime import resolve_accurate_research_model_id
from ser._internal.models.training_orchestration import training_operation_scope
from ser._internal.models.training_readiness import (
    ReadinessReport,
    TrainingMode,
    TrainingOperation,
    default_prepared_plan_path,
)
from ser._internal.pool import mean_std_pool
from ser._internal.repr import EncodedSequence, FeatureBackend, PoolingWindow
from ser._internal.repr.runtime_policy import resolve_feature_runtime_policy
from ser.api import UtteranceAnalyzer
from ser.config import AppConfig


def _settings_stub(tmp_path: Path) -> AppConfig:
    """Builds a complete settings value required by accurate training."""
    return AppConfig(
        emotions={"03": "happy", "04": "sad"},
        dataset=DatasetConfig(folder=tmp_path, subfolder_prefix=""),
        tmp_folder=tmp_path / "tmp",
        models=ModelsConfig(
            folder=tmp_path / "models",
            model_cache_dir=tmp_path / "model-cache",
            training_report_file_name="training_report_accurate.json",
            accurate_research_model_id="iic/emotion2vec_plus_large",
        ),
        runtime_flags=RuntimeFlags(restricted_backends=True),
        medium_runtime=MediumRuntimeConfig(
            pool_window_size_seconds=1.0,
            pool_window_stride_seconds=1.0,
        ),
        accurate_runtime=AccurateRuntimeConfig(
            pool_window_size_seconds=2.0,
            pool_window_stride_seconds=0.5,
        ),
        accurate_research_runtime=AccurateResearchRuntimeConfig(
            pool_window_size_seconds=2.5,
            pool_window_stride_seconds=0.75,
        ),
    )


def _stub_training_readiness(monkeypatch: pytest.MonkeyPatch) -> list[AppConfig]:
    """Keeps artifact tests focused while preserving the checked-loader contract."""
    checked_settings: list[AppConfig] = []

    def _ensure_entrypoint_readiness(
        *,
        settings: AppConfig,
        load_utterances: Callable[[], list[Utterance] | None],
    ) -> None:
        checked_settings.append(settings)
        utterances = load_utterances()
        if utterances is None:
            raise RuntimeError("Dataset not loaded")
        state = training_entrypoints._training_orchestration.current_training_state()
        state.utterances = tuple(utterances)

    monkeypatch.setattr(
        training_entrypoints._training_orchestration,
        "ensure_entrypoint_readiness",
        _ensure_entrypoint_readiness,
    )
    return checked_settings


def _utterances_from_samples(samples: list[tuple[str, str]]) -> list[Utterance]:
    utterances: list[Utterance] = []
    for index, (audio_path, label) in enumerate(samples):
        utterances.append(
            Utterance(
                schema_version=MANIFEST_SCHEMA_VERSION,
                sample_id=f"ravdess:{index}:{audio_path}",
                corpus="ravdess",
                audio_path=Path(audio_path),
                label=label,
                speaker_id=f"ravdess:{index // 2}",
                language="en",
            )
        )
    return utterances


def _dummy_classifier() -> Pipeline:
    """Creates deterministic classifier for artifact-persistence tests."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]
    )


def test_train_accurate_model_requires_labeled_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Accurate training should fail fast when dataset loading returns no samples."""
    settings = _settings_stub(tmp_path)
    checked_settings = _stub_training_readiness(monkeypatch)
    monkeypatch.setattr(em, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        training_entrypoints._data_loader,
        "load_utterances",
        lambda *, settings=None, allow_prepare=False: None,
    )

    with pytest.raises(RuntimeError, match="Dataset not loaded"):
        em.train_accurate_model()
    assert checked_settings == [settings]


def test_train_accurate_model_persists_whisper_profile_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Accurate training should persist explicit hf_whisper/accurate metadata guards."""
    settings = _settings_stub(tmp_path)
    train_samples = [("train_0.wav", "happy"), ("train_1.wav", "sad")]
    test_samples = [("test_0.wav", "happy"), ("test_1.wav", "sad")]
    split_metadata = MediumSplitMetadata(
        split_strategy="group_shuffle_split",
        speaker_grouped=True,
        speaker_id_coverage=1.0,
        train_unique_speakers=2,
        test_unique_speakers=2,
        speaker_overlap_count=0,
    )
    x_train = np.asarray(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.2, 0.3, 0.4, 0.5],
            [0.3, 0.4, 0.5, 0.6],
            [0.4, 0.5, 0.6, 0.7],
        ],
        dtype=np.float64,
    )
    y_train = ["happy", "sad", "happy", "sad"]
    x_test = np.asarray(
        [
            [0.5, 0.6, 0.7, 0.8],
            [0.6, 0.7, 0.8, 0.9],
        ],
        dtype=np.float64,
    )
    y_test = ["happy", "sad"]
    captured: dict[str, object] = {}
    all_utterances = _utterances_from_samples([*train_samples, *test_samples])
    train_utterances = all_utterances[: len(train_samples)]
    test_utterances = all_utterances[len(train_samples) :]

    _stub_training_readiness(monkeypatch)
    monkeypatch.setattr(em, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        training_entrypoints._data_loader,
        "load_utterances",
        lambda *, settings=None, allow_prepare=False: all_utterances,
    )
    monkeypatch.setattr(
        training_support,
        "split_utterances",
        lambda _samples, *, settings, logger: (
            train_utterances,
            test_utterances,
            split_metadata,
        ),
    )

    def _build_dataset(
        *,
        utterances: list[Utterance],
        backend: object,
        cache: EmbeddingCache,
        model_id: str | None = None,
        backend_id: str = em.ACCURATE_BACKEND_ID,
        **_kwargs: object,
    ) -> tuple[np.ndarray, list[str], list[training_support.WindowMeta]]:
        del backend, cache, model_id
        assert backend_id == em.ACCURATE_BACKEND_ID
        if utterances == train_utterances:
            train_meta = [
                training_support.WindowMeta(
                    sample_id=item.sample_id, corpus=item.corpus, language="en"
                )
                for item in train_utterances * 2
            ]
            return x_train, y_train, train_meta
        if utterances == test_utterances:
            test_meta = [
                training_support.WindowMeta(
                    sample_id=item.sample_id, corpus=item.corpus, language="en"
                )
                for item in test_utterances
            ]
            return x_test, y_test, test_meta
        raise AssertionError(f"Unexpected sample partition: {utterances!r}")

    monkeypatch.setattr(
        accurate_feature_dataset,
        "build_accurate_feature_dataset",
        _build_dataset,
    )
    monkeypatch.setattr(
        training_support,
        "create_classifier",
        lambda _settings=None: MLPClassifier(
            solver="lbfgs", activation="tanh", hidden_layer_sizes=(3,), random_state=0
        ),
    )
    monkeypatch.setattr(
        accurate_training_execution.glob,
        "glob",
        lambda _pattern: [f"corpus_{index}.wav" for index in range(6)],
    )

    def _persist_report(report: dict[str, object], path: Path) -> None:
        captured["report"] = report
        captured["report_path"] = path

    monkeypatch.setattr(accurate_training_execution, "current_split_digest", lambda _: "b" * 64)
    monkeypatch.setattr(
        accurate_training_execution,
        "persist_training_report",
        _persist_report,
    )

    em.train_accurate_model()

    (head,) = settings.models.folder.glob("ser_model*.ser")
    artifact = verify_artifact(head.read_bytes())
    assert artifact.profile == "accurate"
    assert artifact.encoder_spec is not None
    assert artifact.encoder_spec.model_id == settings.models.accurate_model_id
    assert artifact.encoder_spec.expected_feature_dim == 4
    assert (
        artifact.encoder_spec.frame_size_seconds
        == settings.accurate_runtime.pool_window_size_seconds
    )
    assert (
        artifact.encoder_spec.frame_stride_seconds
        == settings.accurate_runtime.pool_window_stride_seconds
    )
    provenance = artifact.manifest["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["split_ledger_digest"] == "b" * 64
    assert artifact.encoder != "none" and artifact.encoder.licence == "MIT"

    report = captured.get("report")
    assert isinstance(report, dict)
    metrics = report.get("metrics")
    assert isinstance(metrics, dict)
    assert "group_metrics" in metrics
    artifact_metadata = report.get("artifact_metadata")
    assert isinstance(artifact_metadata, dict)
    assert artifact_metadata["backend_id"] == "hf_whisper"
    assert artifact_metadata["profile"] == "accurate"
    assert artifact_metadata["backend_model_id"] == settings.models.accurate_model_id
    assert artifact_metadata["pooling_strategy"] == "mean_std"
    assert artifact_metadata["torch_device"] == settings.torch_runtime.device
    assert artifact_metadata["torch_dtype"] == settings.torch_runtime.dtype
    assert artifact_metadata["frame_size_seconds"] == pytest.approx(
        settings.accurate_runtime.pool_window_size_seconds
    )
    assert artifact_metadata["frame_stride_seconds"] == pytest.approx(
        settings.accurate_runtime.pool_window_stride_seconds
    )
    data_controls = report.get("data_controls")
    assert isinstance(data_controls, dict)
    grouped = data_controls.get("accurate_grouped_evaluation")
    assert isinstance(grouped, dict)
    assert grouped["split_strategy"] == "group_shuffle_split"
    assert grouped["speaker_overlap_count"] == 0

    report_path = captured.get("report_path")
    assert report_path == settings.models.training_report_file


@pytest.mark.parametrize("replay", [False, True], ids=["fresh", "replay"])
@pytest.mark.parametrize("calibrate", [True, False], ids=["default", "disabled"])
def test_accurate_dev_calibration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, replay: bool, calibrate: bool
) -> None:
    settings = _settings_stub(tmp_path)
    settings = replace(settings, runtime_flags=RuntimeFlags(accurate_profile=True))
    monkeypatch.delenv("SER_ACCURATE_CALIBRATE", raising=False)
    inventory = tmp_path / "training-inventory.jsonl"
    monkeypatch.setenv("SER_TRAINING_INVENTORY_FILE", str(inventory))

    samples = _utterances_from_samples(
        [(f"{i}.wav", "happy" if i % 2 else "sad") for i in range(18)]
    )
    train = [replace(item, split="train") for item in samples[:4]]
    dev = [replace(item, split="dev") for item in samples[4:14]]
    test = [replace(item, split="test") for item in samples[14:]]
    utterances = [*train, *dev, *test]
    ids = tuple(item.sample_id for item in utterances)
    readiness = ReadinessReport(
        1,
        "2026-12-02T00:00:00Z",
        "accurate",
        "settings",
        "registry",
        "manifest",
        "media",
        ids,
        (),
        effective_sample_ids=ids,
    )
    _stub_training_readiness(monkeypatch)
    monkeypatch.setattr(
        training_entrypoints._data_loader, "load_utterances", lambda **_: utterances
    )
    backend = SimpleNamespace(model_revision=settings.models.accurate_model_id.split("@")[-1])
    monkeypatch.setattr(profile_runtime, "WhisperBackend", lambda **_: backend)
    monkeypatch.setattr(
        training_support,
        "create_classifier",
        lambda _: MLPClassifier(
            solver="lbfgs", activation="tanh", hidden_layer_sizes=(3,), random_state=0
        ),
    )
    rng = np.random.default_rng(42)
    times = np.arange(6, dtype=np.float64) * 0.5
    sequences = {
        str(item.audio_path): EncodedSequence(
            rng.normal(size=(6, 2)).astype(np.float32), times, times + 0.5, em.ACCURATE_BACKEND_ID
        )
        for item in utterances
    }
    encodes: Counter[str] = Counter()

    def encode(*, audio_path: str, **_: object) -> EncodedSequence:
        encodes[audio_path] += 1
        return sequences[audio_path]

    monkeypatch.setattr(accurate_feature_dataset, "encode_sequence_with_cache", encode)

    plan = None
    if replay:
        with training_operation_scope(TrainingOperation(mode=TrainingMode.PREPARE_ONLY)) as state:
            state.readiness = readiness
            em.train_accurate_model(settings)
        plan = default_prepared_plan_path(settings)
        encodes.clear()
    if not calibrate:
        monkeypatch.setenv("SER_ACCURATE_CALIBRATE", "false")
    with training_operation_scope(TrainingOperation(prepared_plan=plan)) as state:
        state.readiness = readiness
        if replay:
            state.checked_backend = cast(FeatureBackend, backend)
            state.checked_backend_id = em.ACCURATE_BACKEND_ID
            state.checked_model_id = settings.models.accurate_model_id
        em.train_accurate_model(settings)

    (path,) = settings.models.folder.glob("ser_model*.ser")
    artifact = verify_artifact(path.read_bytes())
    manifest = UtteranceAnalyzer.inspect_model(profile="accurate", model_path=path)
    report = json.loads(settings.models.training_report_file.read_text())
    assert report["train_samples"] == 3 * len(train)
    rows = {
        tuple(json.loads(line)[key] for key in ("stage", "sample_id"))
        for line in inventory.read_bytes().splitlines()
    }
    assert rows == (
        {("fit", item.sample_id) for item in train}
        | ({("calibrate", item.sample_id) for item in dev} if calibrate else set())
    )
    if replay:
        assert not encodes
    if calibrate:
        assert artifact.calibration is not None
        assert manifest.calibration is not None
        assert manifest.calibration.fitted_on == "dev"
        assert manifest.calibration.n_samples == len(dev)
        assert manifest.calibration.temperature != pytest.approx(1.0)
        assert report["calibration"] == artifact.manifest["calibration"]
        windows = [PoolingWindow(0.0, 2.0), PoolingWindow(0.5, 2.5), PoolingWindow(1.0, 3.0)]
        coverage_weights = np.asarray([13.0, 10.0, 13.0]) / 36.0
        dev_logits = [
            artifact.classifier.logits(mean_std_pool(sequences[str(item.audio_path)], windows))
            for item in dev
        ]
        targets = np.asarray([artifact.labels.index(item.require_label()) for item in dev])
        for temperature, ece in (
            (1.0, manifest.calibration.pre_ece),
            (manifest.calibration.temperature, manifest.calibration.post_ece),
        ):
            probabilities = np.stack(
                [
                    coverage_weights @ scaled_probabilities(logits, temperature)
                    for logits in dev_logits
                ]
            )
            assert ece == pytest.approx(expected_calibration_error(probabilities, targets))
    else:
        assert artifact.calibration is None
        assert manifest.calibration is None
        assert "calibration" not in report
        if not replay:
            assert encodes == Counter(str(item.audio_path) for item in utterances)


def test_train_accurate_model_uses_configured_model_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Accurate training should initialize backend/dataset with configured model id."""
    settings = _settings_stub(tmp_path)
    settings = replace(
        settings,
        models=replace(settings.models, accurate_model_id="unit-test/whisper-tiny"),
    )
    train_samples = [("train_0.wav", "happy"), ("train_1.wav", "sad")]
    test_samples = [("test_0.wav", "happy"), ("test_1.wav", "sad")]
    split_metadata = MediumSplitMetadata(
        split_strategy="group_shuffle_split",
        speaker_grouped=True,
        speaker_id_coverage=1.0,
        train_unique_speakers=2,
        test_unique_speakers=2,
        speaker_overlap_count=0,
    )
    x_train = np.asarray([[0.1, 0.2], [0.2, 0.3]], dtype=np.float64)
    y_train = ["happy", "sad"]
    x_test = np.asarray([[0.3, 0.4], [0.4, 0.5]], dtype=np.float64)
    y_test = ["happy", "sad"]
    captured: dict[str, object] = {"dataset_model_ids": []}
    all_utterances = _utterances_from_samples([*train_samples, *test_samples])
    train_utterances = all_utterances[: len(train_samples)]
    test_utterances = all_utterances[len(train_samples) :]

    class _BackendStub:
        def __init__(
            self,
            *,
            model_id: str,
            cache_dir: Path,
            device: str = "auto",
            dtype: str = "auto",
        ) -> None:
            captured["backend_model_id"] = model_id
            captured["backend_cache_dir"] = cache_dir
            captured["backend_device"] = device
            captured["backend_dtype"] = dtype

    _stub_training_readiness(monkeypatch)
    monkeypatch.setattr(profile_runtime, "WhisperBackend", _BackendStub)
    monkeypatch.setattr(em, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        training_entrypoints._data_loader,
        "load_utterances",
        lambda *, settings=None, allow_prepare=False: all_utterances,
    )
    monkeypatch.setattr(
        training_support,
        "split_utterances",
        lambda _samples, *, settings, logger: (
            train_utterances,
            test_utterances,
            split_metadata,
        ),
    )

    def _build_dataset(
        *,
        utterances: list[Utterance],
        backend: _BackendStub,
        cache: EmbeddingCache,
        model_id: str | None = None,
        backend_id: str = em.ACCURATE_BACKEND_ID,
        **_kwargs: object,
    ) -> tuple[np.ndarray, list[str], list[training_support.WindowMeta]]:
        del backend, cache
        assert model_id is not None
        assert backend_id == em.ACCURATE_BACKEND_ID
        dataset_model_ids = captured["dataset_model_ids"]
        assert isinstance(dataset_model_ids, list)
        dataset_model_ids.append(model_id)
        if utterances == train_utterances:
            train_meta = [
                training_support.WindowMeta(
                    sample_id=item.sample_id, corpus=item.corpus, language="en"
                )
                for item in train_utterances
            ]
            return x_train, y_train, train_meta
        if utterances == test_utterances:
            test_meta = [
                training_support.WindowMeta(
                    sample_id=item.sample_id, corpus=item.corpus, language="en"
                )
                for item in test_utterances
            ]
            return x_test, y_test, test_meta
        raise AssertionError(f"Unexpected sample partition: {utterances!r}")

    monkeypatch.setattr(
        accurate_feature_dataset,
        "build_accurate_feature_dataset",
        _build_dataset,
    )
    monkeypatch.setattr(
        training_support,
        "create_classifier",
        lambda _settings=None: _dummy_classifier(),
    )
    monkeypatch.setattr(
        accurate_training_execution.glob,
        "glob",
        lambda _pattern: [f"corpus_{index}.wav" for index in range(4)],
    )
    monkeypatch.setattr(accurate_training_execution, "current_split_digest", lambda _: "b" * 64)
    monkeypatch.setattr(
        accurate_training_execution,
        "persist_encoder_model",
        lambda *args, **kwargs: (tmp_path / "head.ser", None),
    )
    monkeypatch.setattr(
        accurate_training_execution,
        "persist_training_report",
        lambda *_args, **_kwargs: None,
    )

    em.train_accurate_model()

    assert captured["backend_model_id"] == "unit-test/whisper-tiny"
    assert captured["backend_cache_dir"] == settings.models.huggingface_cache_root
    assert captured["backend_device"] == settings.torch_runtime.device
    assert captured["backend_dtype"] == settings.torch_runtime.dtype
    dataset_model_ids = captured["dataset_model_ids"]
    assert isinstance(dataset_model_ids, list)
    assert dataset_model_ids == ["unit-test/whisper-tiny", "unit-test/whisper-tiny"]


def test_resolve_accurate_research_model_id_uses_configured_value(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Accurate-research model id resolver should honor configured settings value."""
    del monkeypatch
    settings = _settings_stub(tmp_path)
    settings = replace(
        settings,
        models=replace(
            settings.models,
            accurate_research_model_id="unit-test/emotion2vec-plus",
        ),
    )
    assert resolve_accurate_research_model_id(settings) == "unit-test/emotion2vec-plus"


def test_train_accurate_research_model_persists_emotion2vec_profile_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Accurate-research training should persist emotion2vec/accurate-research metadata."""
    settings = _settings_stub(tmp_path)
    settings = replace(
        settings,
        models=replace(
            settings.models,
            accurate_research_model_id="unit-test/emotion2vec-plus",
        ),
    )
    train_samples = [("train_0.wav", "happy"), ("train_1.wav", "sad")]
    test_samples = [("test_0.wav", "happy"), ("test_1.wav", "sad")]
    split_metadata = MediumSplitMetadata(
        split_strategy="group_shuffle_split",
        speaker_grouped=True,
        speaker_id_coverage=1.0,
        train_unique_speakers=2,
        test_unique_speakers=2,
        speaker_overlap_count=0,
    )
    x_train = np.asarray([[0.1, 0.2], [0.2, 0.3]], dtype=np.float64)
    y_train = ["happy", "sad"]
    x_test = np.asarray([[0.3, 0.4], [0.4, 0.5]], dtype=np.float64)
    y_test = ["happy", "sad"]
    captured: dict[str, object] = {"dataset_model_ids": []}
    all_utterances = _utterances_from_samples([*train_samples, *test_samples])
    train_utterances = all_utterances[: len(train_samples)]
    test_utterances = all_utterances[len(train_samples) :]

    class _BackendStub:
        def __init__(
            self,
            *,
            model_id: str,
            device: str,
            modelscope_cache_root: Path,
            huggingface_cache_root: Path,
        ) -> None:
            captured["backend_model_id"] = model_id
            captured["backend_device"] = device
            captured["backend_modelscope_cache_root"] = modelscope_cache_root
            captured["backend_huggingface_cache_root"] = huggingface_cache_root

    _stub_training_readiness(monkeypatch)
    monkeypatch.setattr(profile_runtime, "Emotion2VecBackend", _BackendStub)
    monkeypatch.setattr(em, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        training_entrypoints._data_loader,
        "load_utterances",
        lambda *, settings=None, allow_prepare=False: all_utterances,
    )
    monkeypatch.setattr(
        training_support,
        "split_utterances",
        lambda _samples, *, settings, logger: (
            train_utterances,
            test_utterances,
            split_metadata,
        ),
    )

    def _build_dataset(
        *,
        utterances: list[Utterance],
        backend: _BackendStub,
        cache: EmbeddingCache,
        model_id: str | None = None,
        backend_id: str = em.ACCURATE_BACKEND_ID,
        **_kwargs: object,
    ) -> tuple[np.ndarray, list[str], list[training_support.WindowMeta]]:
        del backend, cache
        assert model_id is not None
        assert backend_id == em.ACCURATE_RESEARCH_BACKEND_ID
        dataset_model_ids = captured["dataset_model_ids"]
        assert isinstance(dataset_model_ids, list)
        dataset_model_ids.append(model_id)
        if utterances == train_utterances:
            train_meta = [
                training_support.WindowMeta(
                    sample_id=item.sample_id, corpus=item.corpus, language="en"
                )
                for item in train_utterances
            ]
            return x_train, y_train, train_meta
        if utterances == test_utterances:
            test_meta = [
                training_support.WindowMeta(
                    sample_id=item.sample_id, corpus=item.corpus, language="en"
                )
                for item in test_utterances
            ]
            return x_test, y_test, test_meta
        raise AssertionError(f"Unexpected sample partition: {utterances!r}")

    monkeypatch.setattr(
        accurate_feature_dataset,
        "build_accurate_feature_dataset",
        _build_dataset,
    )
    monkeypatch.setattr(
        training_support,
        "create_classifier",
        lambda _settings=None: _dummy_classifier(),
    )
    monkeypatch.setattr(
        accurate_training_execution.glob,
        "glob",
        lambda _pattern: [f"corpus_{index}.wav" for index in range(4)],
    )
    monkeypatch.setattr(
        training_support,
        "persist_model_artifacts",
        lambda _model, _artifact, *, settings, persist_pickle, persist_secure: (
            training_support.PersistedArtifacts(
                pickle_path=tmp_path / "ser_model_accurate_research.pkl",
                secure_path=None,
            )
        ),
    )

    def _persist_report(report: dict[str, object], path: Path) -> None:
        captured["report"] = report
        captured["report_path"] = path

    monkeypatch.setattr(
        accurate_training_execution,
        "persist_training_report",
        _persist_report,
    )

    em.train_accurate_research_model()

    assert captured["backend_model_id"] == "unit-test/emotion2vec-plus"
    assert captured["backend_modelscope_cache_root"] == settings.models.modelscope_cache_root
    assert captured["backend_huggingface_cache_root"] == settings.models.huggingface_cache_root
    dataset_model_ids = captured["dataset_model_ids"]
    assert isinstance(dataset_model_ids, list)
    assert dataset_model_ids == [
        "unit-test/emotion2vec-plus",
        "unit-test/emotion2vec-plus",
    ]
    backend_override = settings.feature_runtime_policy.for_backend(em.ACCURATE_RESEARCH_BACKEND_ID)
    expected_runtime_policy = resolve_feature_runtime_policy(
        backend_id=em.ACCURATE_RESEARCH_BACKEND_ID,
        requested_device=settings.torch_runtime.device,
        requested_dtype=settings.torch_runtime.dtype,
        backend_override_device=(backend_override.device if backend_override is not None else None),
        backend_override_dtype=(backend_override.dtype if backend_override is not None else None),
    )
    assert captured["backend_device"] == expected_runtime_policy.device

    report = captured.get("report")
    assert isinstance(report, dict)
    metrics = report.get("metrics")
    assert isinstance(metrics, dict)
    assert "group_metrics" in metrics
    artifact_metadata = report.get("artifact_metadata")
    assert isinstance(artifact_metadata, dict)
    assert artifact_metadata["backend_id"] == "emotion2vec"
    assert artifact_metadata["profile"] == "accurate-research"
    assert artifact_metadata["backend_model_id"] == settings.models.accurate_research_model_id
    assert artifact_metadata["pooling_strategy"] == "mean_std"
    assert artifact_metadata["torch_device"] == expected_runtime_policy.device
    assert artifact_metadata["torch_dtype"] == expected_runtime_policy.dtype
    assert artifact_metadata["frame_size_seconds"] == pytest.approx(
        settings.accurate_research_runtime.pool_window_size_seconds
    )
    assert artifact_metadata["frame_stride_seconds"] == pytest.approx(
        settings.accurate_research_runtime.pool_window_stride_seconds
    )

    report_path = captured.get("report_path")
    assert report_path == settings.models.training_report_file
