"""Contracts for medium-profile training preparation helper extraction."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

import ser._internal.models.medium_training_preparation as mtp
from ser._internal.data.manifest import MANIFEST_SCHEMA_VERSION, Utterance
from ser._internal.models.dataset_splitting import MediumSplitMetadata
from ser._internal.models.training_orchestration import training_operation_scope
from ser._internal.models.training_readiness import TrainingOperation
from ser._internal.repr import FeatureBackend
from ser.config import AppConfig


def _settings_stub(tmp_path: Path) -> AppConfig:
    return cast(
        AppConfig,
        SimpleNamespace(
            tmp_folder=tmp_path / "tmp",
            models=SimpleNamespace(
                huggingface_cache_root=tmp_path / "model-cache" / "huggingface",
            ),
        ),
    )


def _utterance(sample_id: str, label: str) -> Utterance:
    return Utterance(
        schema_version=MANIFEST_SCHEMA_VERSION,
        sample_id=f"ravdess:{sample_id}",
        corpus="ravdess",
        audio_path=Path(f"{sample_id}.wav"),
        label=label,
        speaker_id=f"ravdess:{sample_id}",
        language="en",
    )


def _split_metadata() -> MediumSplitMetadata:
    return MediumSplitMetadata(
        split_strategy="group_shuffle_split",
        speaker_grouped=True,
        speaker_id_coverage=1.0,
        train_unique_speakers=1,
        test_unique_speakers=1,
        speaker_overlap_count=0,
    )


def test_prepare_medium_xlsr_training_wires_backend_and_cache(tmp_path: Path) -> None:
    """Medium preparation should wire model/runtime selectors and cache directory."""
    settings = _settings_stub(tmp_path)
    utterances = [_utterance("train", "happy"), _utterance("test", "sad")]
    train_utterances = [utterances[0]]
    test_utterances = [utterances[1]]
    captured: dict[str, object] = {"cache_dirs": []}
    train_noise_stats = {"clipped": 1}
    test_noise_stats = {"clipped": 0}

    def _build_feature_dataset(
        partition: list[Utterance],
        backend: object,
        cache: mtp.EmbeddingCache,
        model_id: str,
    ) -> tuple[np.ndarray, list[str], list[dict[str, str]], dict[str, int]]:
        del backend
        assert model_id == "unit-test/xlsr-medium"
        cache_dirs = captured["cache_dirs"]
        assert isinstance(cache_dirs, list)
        cache_dirs.append(cache._cache_dir)
        if partition == train_utterances:
            return (
                np.asarray([[0.1, 0.2]], dtype=np.float64),
                ["happy"],
                [{"sample_id": "train"}],
                train_noise_stats,
            )
        if partition == test_utterances:
            return (
                np.asarray([[0.3, 0.4]], dtype=np.float64),
                ["sad"],
                [{"sample_id": "test"}],
                test_noise_stats,
            )
        raise AssertionError(f"Unexpected partition: {partition!r}")

    resolved_utterances, prepared = mtp.prepare_medium_xlsr_training(
        settings=settings,
        logger=mtp.logging.getLogger("tests.medium_training_preparation.prepare"),
        load_utterances_for_training=lambda: utterances,
        ensure_dataset_consents_for_training=lambda loaded: captured.update(
            {"consented": list(loaded)}
        ),
        split_utterances=lambda _loaded: (
            train_utterances,
            test_utterances,
            _split_metadata(),
        ),
        resolve_model_id=lambda: "unit-test/xlsr-medium",
        resolve_runtime_selectors=lambda: ("cpu", "float32"),
        build_backend=lambda model_id, runtime_device, runtime_dtype: (
            captured.update(
                {
                    "backend_model_id": model_id,
                    "backend_cache_dir": settings.models.huggingface_cache_root,
                    "backend_device": runtime_device,
                    "backend_dtype": runtime_dtype,
                }
            ),
            cast(mtp.XLSRBackend, object()),
        )[1],
        build_feature_dataset=_build_feature_dataset,
        embedding_cache_path=settings.tmp_folder / "medium_embeddings",
    )

    assert resolved_utterances == utterances
    assert prepared.model_id == "unit-test/xlsr-medium"
    assert prepared.runtime_device == "cpu"
    assert prepared.runtime_dtype == "float32"
    assert prepared.y_train == ["happy"]
    assert prepared.y_test == ["sad"]
    assert prepared.train_noise_stats == train_noise_stats
    assert prepared.test_noise_stats == test_noise_stats
    assert captured["consented"] == utterances
    assert captured["backend_model_id"] == "unit-test/xlsr-medium"
    assert captured["backend_cache_dir"] == settings.models.huggingface_cache_root
    assert captured["backend_device"] == "cpu"
    assert captured["backend_dtype"] == "float32"
    assert captured["cache_dirs"] == [
        settings.tmp_folder / "medium_embeddings",
        settings.tmp_folder / "medium_embeddings",
    ]


def test_run_medium_profile_training_from_prepared_delegates_to_orchestration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prepared medium payload should delegate to orchestration helper unchanged."""
    utterances = [_utterance("train", "happy"), _utterance("test", "sad")]
    prepared = mtp.MediumTrainingPreparation[
        Utterance, MediumSplitMetadata, dict[str, str], dict[str, int]
    ](
        train_utterances=[utterances[0]],
        test_utterances=[utterances[1]],
        split_metadata=_split_metadata(),
        model_id="unit-test/xlsr-medium",
        runtime_device="cpu",
        runtime_dtype="float32",
        x_train=np.asarray([[0.1, 0.2]], dtype=np.float64),
        y_train=["happy"],
        train_meta=[{"sample_id": utterances[0].sample_id}],
        x_test=np.asarray([[0.3, 0.4]], dtype=np.float64),
        y_test=["sad"],
        test_meta=[{"sample_id": utterances[1].sample_id}],
        train_noise_stats={"clipped": 1},
        test_noise_stats={"clipped": 0},
    )
    captured: dict[str, object] = {}

    def _fake_run_medium_profile_training(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(
        mtp,
        "run_medium_profile_training",
        _fake_run_medium_profile_training,
    )

    result = mtp.run_medium_profile_training_from_prepared(
        prepared=prepared,
        utterances=utterances,
        settings=_settings_stub(tmp_path),
        logger=mtp.logging.getLogger("tests.medium_training_preparation.run"),
        profile_label="Medium",
        backend_id="hf_xlsr",
        profile_id="medium",
        pooling_strategy="mean_std",
        create_classifier=lambda: object(),
        min_support=3,
        evaluate_predictions=lambda **_kwargs: mtp.TrainingEvaluation(
            accuracy=1.0,
            macro_f1=1.0,
            uar=1.0,
            ser_metrics={"uar": 1.0},
        ),
        attach_grouped_metrics=lambda **_kwargs: {"group_metrics": {}},
        build_model_artifact=lambda **_kwargs: {"metadata": {}},
        extract_artifact_metadata=lambda _artifact: {"profile": "medium"},
        persist_model_artifacts=lambda _model, _artifact: cast(
            mtp.PersistedArtifactsLike,
            SimpleNamespace(
                pickle_path=tmp_path / "model.pkl",
                secure_path=None,
            ),
        ),
        build_provenance_metadata=lambda **_kwargs: {"source": "unit-test"},
        build_dataset_controls=lambda _utterances: {"dataset": "ok"},
        build_medium_noise_controls=lambda **_kwargs: {"noise": "ok"},
        build_grouped_evaluation_controls=lambda _split: {"split_strategy": _split.split_strategy},
        build_training_report=lambda **_kwargs: {"report": "ok"},
        persist_training_report=lambda _report, _path: None,
    )

    assert result == {"status": "ok"}
    assert captured["prepared"] is prepared
    assert captured["utterances"] == utterances
    assert captured["profile_label"] == "Medium"
    assert captured["backend_id"] == "hf_xlsr"
    assert captured["profile_id"] == "medium"
    assert captured["pooling_strategy"] == "mean_std"


def test_medium_training_provenance_records_the_checked_encoder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    encoder = {"model_id": "unit/xlsr", "revision": "c" * 40, "files": {"model.safetensors": "d"}}
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        mtp, "run_medium_profile_training", lambda **kwargs: captured.update(kwargs) or {}
    )
    unused = cast(object, None)

    with training_operation_scope(TrainingOperation()) as state:
        state.checked_backend = cast(FeatureBackend, SimpleNamespace(encoder_provenance=encoder))
        mtp.run_medium_profile_training_from_prepared(
            prepared=cast(
                mtp.MediumTrainingPreparation[Utterance, MediumSplitMetadata, object, object],
                unused,
            ),
            utterances=[],
            settings=_settings_stub(tmp_path),
            logger=mtp.logging.getLogger("tests.medium_training_preparation.encoder"),
            profile_label="Medium",
            backend_id="hf_xlsr",
            profile_id="medium",
            pooling_strategy="mean_std",
            create_classifier=lambda: object(),
            min_support=3,
            evaluate_predictions=lambda **_kwargs: cast(mtp.TrainingEvaluation, unused),
            attach_grouped_metrics=lambda **_kwargs: {},
            build_model_artifact=lambda **_kwargs: {},
            extract_artifact_metadata=lambda _artifact: {},
            persist_model_artifacts=lambda _model, _artifact: cast(
                mtp.PersistedArtifactsLike, unused
            ),
            build_provenance_metadata=lambda **_kwargs: {"source": "unit-test"},
            build_dataset_controls=lambda _utterances: {},
            build_medium_noise_controls=lambda **_kwargs: {},
            build_grouped_evaluation_controls=lambda _split: {},
            build_training_report=lambda **_kwargs: {},
            persist_training_report=lambda _report, _path: None,
        )

    build_provenance = cast(Callable[..., dict[str, object]], captured["build_provenance_metadata"])
    assert build_provenance(settings=None, backend_id="hf_xlsr", profile="medium") == {
        "source": "unit-test",
        "encoder": encoder,
    }


def test_train_medium_profile_model_delegates_to_prepare_and_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Medium model entry helper should compose prepare + run seams."""
    settings = _settings_stub(tmp_path)
    utterances = [_utterance("train", "happy")]
    fake_prepared = object()
    captured: dict[str, object] = {}

    def _fake_prepare_medium_xlsr_training(
        **kwargs: object,
    ) -> tuple[list[Utterance], object]:  # noqa: E501
        captured["prepare_kwargs"] = kwargs
        return utterances, fake_prepared

    def _fake_run_medium_profile_training_from_prepared(
        **kwargs: object,
    ) -> dict[str, object]:
        captured["run_kwargs"] = kwargs
        return {"status": "ok"}

    monkeypatch.setattr(
        mtp,
        "prepare_medium_xlsr_training",
        _fake_prepare_medium_xlsr_training,
    )
    monkeypatch.setattr(
        mtp,
        "run_medium_profile_training_from_prepared",
        _fake_run_medium_profile_training_from_prepared,
    )

    def _ensure_dataset_consents_for_training(*, utterances: list[Utterance]) -> None:
        captured["consents_utterances"] = utterances

    def _resolve_model_id_for_settings(active_settings: AppConfig) -> str:
        assert active_settings is settings
        return "unit-test/xlsr-medium"

    def _resolve_runtime_selectors_for_settings(
        active_settings: AppConfig,
    ) -> tuple[str, str]:
        assert active_settings is settings
        return "cpu", "float32"

    def _build_backend(
        model_id: str,
        runtime_device: str,
        runtime_dtype: str,
        active_settings: AppConfig,
    ) -> mtp.XLSRBackend:
        del model_id, runtime_device, runtime_dtype
        assert active_settings is settings
        return cast(mtp.XLSRBackend, object())

    def _build_feature_dataset(
        *,
        utterances: list[Utterance],
        backend: mtp.XLSRBackend,
        cache: mtp.EmbeddingCache,
        model_id: str,
    ) -> tuple[np.ndarray, list[str], list[dict[str, str]], dict[str, int]]:
        del utterances, backend, cache, model_id
        return (
            np.asarray([[0.1, 0.2]], dtype=np.float64),
            ["happy"],
            [{"sample_id": "train"}],
            {"clipped": 0},
        )

    mtp.train_medium_profile_model(
        settings=settings,
        logger=mtp.logging.getLogger("tests.medium_training_preparation.entry"),
        load_utterances_for_training=lambda: utterances,
        ensure_dataset_consents_for_training=_ensure_dataset_consents_for_training,
        split_utterances=lambda loaded: (loaded, loaded, _split_metadata()),
        resolve_model_id_for_settings=_resolve_model_id_for_settings,
        resolve_runtime_selectors_for_settings=_resolve_runtime_selectors_for_settings,
        build_backend=_build_backend,
        build_feature_dataset=_build_feature_dataset,
        create_classifier=lambda: object(),
        min_support=2,
        evaluate_predictions=lambda **_kwargs: mtp.TrainingEvaluation(
            accuracy=1.0,
            macro_f1=1.0,
            uar=1.0,
            ser_metrics={"uar": 1.0},
        ),
        attach_grouped_metrics=lambda **_kwargs: {"group_metrics": {}},
        build_model_artifact=lambda **_kwargs: {"metadata": {}},
        extract_artifact_metadata=lambda _artifact: {"profile": "medium"},
        persist_model_artifacts=lambda _model, _artifact: cast(
            mtp.PersistedArtifactsLike,
            SimpleNamespace(
                pickle_path=tmp_path / "model.pkl",
                secure_path=None,
            ),
        ),
        build_provenance_metadata=lambda **_kwargs: {"source": "unit-test"},
        build_dataset_controls=lambda _utterances: {"dataset": "ok"},
        build_medium_noise_controls=lambda **_kwargs: {"noise": "ok"},
        build_grouped_evaluation_controls=lambda _split: {"split_strategy": _split.split_strategy},
        build_training_report=lambda **_kwargs: {"report": "ok"},
        persist_training_report=lambda _report, _path: None,
        profile_label="Medium",
        backend_id="hf_xlsr",
        profile_id="medium",
        pooling_strategy="mean_std",
        embedding_cache_name="medium_embeddings",
    )

    prepare_kwargs = captured["prepare_kwargs"]
    assert isinstance(prepare_kwargs, dict)
    assert prepare_kwargs["settings"] is settings
    assert (
        prepare_kwargs["embedding_cache_path"] == settings.tmp_folder / "medium_embeddings"
    )  # noqa: E501
    assert callable(prepare_kwargs["ensure_dataset_consents_for_training"])
    assert callable(prepare_kwargs["resolve_model_id"])
    assert callable(prepare_kwargs["resolve_runtime_selectors"])
    assert callable(prepare_kwargs["build_backend"])
    assert callable(prepare_kwargs["build_feature_dataset"])

    run_kwargs = captured["run_kwargs"]
    assert isinstance(run_kwargs, dict)
    assert run_kwargs["prepared"] is fake_prepared
    assert run_kwargs["utterances"] == utterances
    assert run_kwargs["settings"] is settings
    assert run_kwargs["backend_id"] == "hf_xlsr"
    assert run_kwargs["profile_id"] == "medium"


def test_train_medium_profile_entrypoint_preserves_training_contract(
    tmp_path: Path,
) -> None:
    """Entrypoint helper should forward the same medium training contract keys."""
    settings = _settings_stub(tmp_path)
    captured: dict[str, object] = {}

    def _fake_train_medium_profile_model(**kwargs: object) -> None:
        captured.update(kwargs)

    mtp.train_medium_profile_entrypoint(
        settings=settings,
        logger=mtp.logging.getLogger("tests.medium_training_preparation.entrypoint"),
        train_profile_model=_fake_train_medium_profile_model,
        load_utterances_for_training=lambda: [],
        ensure_dataset_consents_for_training=lambda **_kwargs: None,
        split_utterances=lambda loaded: (loaded, loaded, _split_metadata()),
        resolve_model_id_for_settings=lambda _settings: "unit-test/xlsr-medium",
        resolve_runtime_selectors_for_backend=lambda *, settings, backend_id: (
            "cpu",
            "float32",
        ),
        build_backend_for_settings=lambda _model_id, _device, _dtype, _settings: cast(
            mtp.XLSRBackend,
            object(),
        ),
        build_feature_dataset=lambda **_kwargs: (
            np.asarray([[0.1, 0.2]], dtype=np.float64),
            ["happy"],
            [{"sample_id": "train"}],
            {"clipped": 0},
        ),
        create_classifier=lambda: object(),
        min_support=2,
        evaluate_predictions=lambda **_kwargs: mtp.TrainingEvaluation(
            accuracy=1.0,
            macro_f1=1.0,
            uar=1.0,
            ser_metrics={"uar": 1.0},
        ),
        attach_grouped_metrics=lambda **_kwargs: {"group_metrics": {}},
        build_model_artifact=lambda **_kwargs: {"metadata": {}},
        extract_artifact_metadata=lambda _artifact: {"profile": "medium"},
        persist_model_artifacts=lambda _model, _artifact: cast(
            mtp.PersistedArtifactsLike,
            SimpleNamespace(
                pickle_path=tmp_path / "model.pkl",
                secure_path=None,
            ),
        ),
        build_provenance_metadata=lambda **_kwargs: {"source": "unit-test"},
        build_dataset_controls=lambda _utterances: {"dataset": "ok"},
        build_medium_noise_controls=lambda **_kwargs: {"noise": "ok"},
        build_grouped_evaluation_controls=lambda _split: {"split_strategy": _split.split_strategy},
        build_training_report=lambda **_kwargs: {"report": "ok"},
        persist_training_report=lambda _report, _path: None,
        profile_label="Medium",
        backend_id="hf_xlsr",
        profile_id="medium",
        pooling_strategy="mean_std",
        embedding_cache_name="medium_embeddings",
    )

    assert captured["settings"] is settings
    assert callable(captured["resolve_runtime_selectors_for_settings"])
    assert callable(captured["build_backend"])
    assert captured["profile_label"] == "Medium"
    assert captured["backend_id"] == "hf_xlsr"
    assert captured["profile_id"] == "medium"
    assert captured["embedding_cache_name"] == "medium_embeddings"


@pytest.mark.parametrize("mode", ["default", "false", "small", "single-class"])
def test_medium_dev_calibration_is_saved_in_model_and_report(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from dataclasses import replace

    from tests.suites.unit.models.test_safe_artifact import _fit

    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.models.artifact_safe import scaled_probabilities, verify_artifact
    from ser._internal.models.fast_training import expected_calibration_error
    from ser.config import reload_settings

    monkeypatch.delenv("SER_MEDIUM_CALIBRATE", raising=False)
    if mode == "false":
        monkeypatch.setenv("SER_MEDIUM_CALIBRATE", "false")
    settings = reload_settings()
    settings = replace(
        settings,
        models=replace(
            settings.models, folder=tmp_path, training_report_file_name="training_report.json"
        ),
    )
    train = [_utterance(f"train-{label}", label) for label in ("calm", "happy", "sad")]
    test = [_utterance("test", "happy")]
    dev = [
        _utterance(f"dev-{i}", "happy" if mode == "single-class" or i % 2 else "sad")
        for i in range(9 if mode == "small" else 10)
    ]
    spans = ((0.0, 1.0), (0.5, 1.5), (0.7, 1.7))
    rng = np.random.default_rng(42)
    examples = [(sample, spans, rng.normal(size=(3, 16))) for sample in dev]
    prepared = mtp.MediumTrainingPreparation[
        Utterance, MediumSplitMetadata, dict[str, str], dict[str, int]
    ](
        train_utterances=train,
        test_utterances=test,
        split_metadata=_split_metadata(),
        model_id=default_profile_model_id("medium"),
        runtime_device="cpu",
        runtime_dtype="float32",
        x_train=rng.normal(size=(3, 16)),
        y_train=[item.require_label() for item in train],
        train_meta=[{"sample_id": item.sample_id} for item in train],
        x_test=rng.normal(size=(1, 16)),
        y_test=["happy"],
        test_meta=[{"sample_id": test[0].sample_id}],
        train_noise_stats={},
        test_noise_stats={},
    )

    def persist_and_report(**kwargs: object) -> dict[str, object]:
        persist = cast(Callable[..., Path], kwargs["persist_model_artifacts"])
        build_report = cast(Callable[..., dict[str, object]], kwargs["build_training_report"])
        save_report = cast(Callable[..., None], kwargs["persist_training_report"])
        path = persist(_fit(16), {})
        report = build_report()
        save_report(report, settings.models.training_report_file)
        return {"model": path}

    def save_training_report(report: dict[str, object], path: Path) -> None:
        path.write_text(json.dumps(report))

    monkeypatch.setattr(mtp, "run_medium_profile_training", persist_and_report)
    monkeypatch.setattr(mtp, "current_split_digest", lambda _settings: "a" * 64)
    result = mtp.run_medium_profile_training_from_prepared(
        prepared=prepared,
        utterances=[*train, *dev, *test],
        settings=settings,
        logger=mtp.logging.getLogger(__name__),
        profile_label="Medium",
        backend_id="hf_xlsr",
        profile_id="medium",
        pooling_strategy="mean_std",
        create_classifier=lambda: _fit(16),
        min_support=1,
        evaluate_predictions=lambda **_kwargs: mtp.TrainingEvaluation(1.0, 1.0, 1.0, {}),
        attach_grouped_metrics=lambda **_kwargs: {},
        build_model_artifact=lambda **_kwargs: {},
        extract_artifact_metadata=lambda _artifact: {},
        persist_model_artifacts=None,
        build_provenance_metadata=lambda **_kwargs: {},
        build_dataset_controls=lambda _utterances: {},
        build_medium_noise_controls=lambda **_kwargs: {},
        build_grouped_evaluation_controls=lambda _split: {},
        build_training_report=lambda **_kwargs: {},
        persist_training_report=save_training_report,
        calibration_examples=examples,
    )
    artifact = verify_artifact(cast(Path, result["model"]).read_bytes())
    report = json.loads(settings.models.training_report_file.read_text())
    if mode == "default":
        assert artifact.manifest["required"] == ["calibration"]
        assert report["calibration"] == artifact.manifest["calibration"]
        assert artifact.calibration is not None
        assert artifact.calibration.n_samples == len(dev)
        assert artifact.calibration.temperature != pytest.approx(1.0)
        weights = np.array([0.70, 0.45, 0.55]) / 1.7
        targets = np.array(
            [artifact.labels.index(sample.require_label()) for sample in dev], dtype=np.intp
        )
        for temperature, ece in (
            (1.0, artifact.calibration.pre_ece),
            (artifact.calibration.temperature, artifact.calibration.post_ece),
        ):
            probabilities = np.stack(
                [
                    weights @ scaled_probabilities(artifact.classifier.logits(vectors), temperature)
                    for _, _, vectors in examples
                ]
            )
            assert ece == pytest.approx(expected_calibration_error(probabilities, targets))
    else:
        assert "calibration" not in report
        assert artifact.calibration is None
        assert artifact.manifest["required"] == []


def test_prepared_medium_calibration_requires_windows_for_each_dev_utterance() -> None:
    from ser._internal.models.training_orchestration import PreparedFeaturePayload

    first, second = _utterance("dev-1", "happy"), _utterance("dev-2", "sad")
    vectors = np.ones((2, 4), dtype=np.float64)
    payload = PreparedFeaturePayload(
        x_train=vectors,
        x_dev=vectors,
        x_test=vectors,
        y_train=["happy", "sad"],
        y_dev=["happy", "happy"],
        y_test=["happy", "sad"],
        metadata={
            "dev_meta": [
                {"sample_id": first.sample_id, "calibration_span": [0.0, 1.0]},
                {"sample_id": first.sample_id, "calibration_span": [0.5, 1.5]},
            ]
        },
    )
    logger = mtp.logging.getLogger(__name__)
    with pytest.raises(ValueError, match="missing dev windows"):
        mtp.prepared_dev_examples(
            payload, [first, second], [first.sample_id] * 2, logger, profile="medium"
        )
