"""Canonical fast features and speaker-level training evidence."""

import hashlib
import json
import logging
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

import ser
from ser._internal.analysis.audio_input import DecodedAudio, canonicalize, decode_file
from ser._internal.analysis.fast import FastBackend
from ser._internal.data import Utterance
from ser._internal.data.data_loader import load_checked_fast_data
from ser._internal.data.dataset_prepare import SUPPORTED_DATASETS
from ser._internal.data.manifest import SplitName
from ser._internal.features import feature_extractor
from ser._internal.models import (
    artifact_persistence,
    dataset_splitting,
    fast_training,
    fast_training_entrypoints,
)
from ser._internal.models.artifact_envelope import build_model_artifact
from ser._internal.models.artifact_persistence import persist_pickle_artifact
from ser._internal.models.artifact_safe import verify_artifact
from ser._internal.models.fast_model import FastArtifactLoadError
from ser._internal.repr import HandcraftedBackend
from ser.api import AnalysisConfig, UtteranceAnalyzer
from ser.config import AppConfig, FeatureFlags
from ser.runtime.contracts import LicenceClass, LicenceRecord


def test_training_rows_equal_analysis_windows(tmp_path: Path) -> None:
    settings = AppConfig(emotions={}, tmp_folder=tmp_path)
    path = tmp_path / "quiet.wav"
    t = np.arange(48_000 * 4 + 1) / 48_000
    sf.write(path, np.column_stack((0.08 * np.sin(500 * t**2), 0.02 * np.cos(900 * t))), 48_000)
    sample = Utterance(1, "clip", "fixture", path, "calm", speaker_id="actor")
    decoded = decode_file(path, max_duration_s=10)
    assert isinstance(decoded, DecodedAudio)
    backend = FastBackend(
        MLPClassifier(), (), HandcraftedBackend(feature_flags=settings.feature_flags)
    )
    expected = backend.extract(canonicalize(decoded), deadline_monotonic_s=float("inf"))
    checked = load_checked_fast_data(
        settings=settings,
        utterances=[
            replace(sample, split="test"),
            replace(sample, sample_id="a", speaker_id="a", split="train", duration_seconds=1.0),
            replace(
                sample,
                sample_id="b",
                speaker_id="b",
                split="train",
                label="sad",
                start_seconds=1.0,
                duration_seconds=1.0,
            ),
        ],
    )
    assert checked is not None
    train_rows, rows, _, _ = checked.matrices
    assert checked.test_sample_ids == [sample.sample_id] * len(expected.spans)
    np.testing.assert_array_equal(rows, expected.vectors)
    assert checked.train_sample_ids == ["a", "b"]
    first_second = canonicalize(DecodedAudio(decoded.samples[:48_000], 48_000))
    next_second = canonicalize(DecodedAudio(decoded.samples[48_000:96_000], 48_000))
    expected_train = np.vstack(
        [
            backend.extract(segment, deadline_monotonic_s=float("inf")).vectors
            for segment in (first_second, next_second)
        ]
    )
    np.testing.assert_array_equal(train_rows, expected_train)
    reduced = feature_extractor.fast_training_vectors(
        sample,
        feature_flags=replace(settings.feature_flags, mel=False),
        cache_dir=tmp_path / "fast_features",
    )
    assert reduced.shape == (len(rows), rows.shape[1] - 128)


def test_fast_split_evidence_is_order_independent_and_speaker_disjoint() -> None:
    settings = AppConfig(emotions={})
    samples = [
        Utterance(1, f"{i}-{j}", "fixture", Path("unused"), label, speaker_id=str(i))
        for i in range(24)
        for j, label in enumerate(("calm", "happy"))
    ]

    def split(rows: list[Utterance]) -> str:
        train, dev, test, _ = dataset_splitting.split_utterances_three_way(
            samples=rows, settings=settings, logger=logging.getLogger(__name__)
        )
        partitions = {"train": train, "dev": dev, "test": test}
        digest = dataset_splitting.fast_split_digest(partitions)
        pairs = sorted((u.sample_id, name) for name, group in partitions.items() for u in group)
        assert (
            digest == hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
        )
        speakers = [{u.speaker_id for u in group} for group in partitions.values()]
        assert not (
            speakers[0] & speakers[1] or speakers[0] & speakers[2] or speakers[1] & speakers[2]
        )
        assert all({u.label for u in group} == {"happy", "calm"} for group in partitions.values())
        return digest

    assert split(samples) == split(samples[::-1])
    with pytest.raises(ValueError, match="speaker identity"):
        split([replace(samples[0], speaker_id=None), *samples[1:]])
    with pytest.raises(ValueError, match="speaker.*overlap"):
        dataset_splitting.fast_split_digest({"train": samples[:1], "test": samples[1:]})


def test_feature_contract_rejects_stale_revision_and_changed_flags() -> None:
    settings = AppConfig(emotions={})
    revision = feature_extractor.fast_feature_contract(settings.feature_flags)
    fast_training.validate_fast_feature_contract(
        {"model_revision": revision}, settings.feature_flags
    )
    for artifact_metadata in ({}, {"model_revision": revision.replace("16000", "48000")}):
        with pytest.raises(ValueError, match="feature contract"):
            fast_training.validate_fast_feature_contract(artifact_metadata, settings.feature_flags)
    with pytest.raises(ValueError, match="feature contract"):
        fast_training.validate_fast_feature_contract(
            {"model_revision": revision}, replace(settings.feature_flags, mel=False)
        )


def test_evaluation_load_refuses_native_rate_model(tmp_path: Path) -> None:
    settings = AppConfig(emotions={})
    settings = replace(
        settings,
        models=replace(
            settings.models,
            folder=tmp_path,
            model_file_name="ser_model.pkl",
            allow_legacy_baseline=True,
        ),
    )
    artifact = build_model_artifact(
        model=MLPClassifier(),
        feature_vector_size=193,
        labels=["happy", "sad"],
        training_samples=2,
        model_revision="handcrafted-v0-48000hz",
    )
    persist_pickle_artifact(settings.models.model_file, artifact)
    with pytest.raises(ValueError, match="feature contract"):
        fast_training_entrypoints.load_fast_model_for_evaluation(settings)


def test_fast_readiness_split_refuses_unknown_speakers_and_leaking_native_dev() -> None:
    settings = AppConfig(emotions={})
    names: tuple[SplitName, ...] = ("train", "dev", "test")
    rows = [
        Utterance(1, str(i), "fixture", Path("unused"), "calm", speaker_id=str(i), split=part)
        for i, part in enumerate(names)
    ]
    for bad, reason in [
        (replace(rows[1], speaker_id=None), "speaker identity"),
        (replace(rows[1], speaker_id="0"), "speaker overlap"),
    ]:
        with pytest.raises(ValueError, match=reason):
            dataset_splitting.split_utterances_three_way(
                samples=[rows[0], bad, rows[2]],
                settings=settings,
                logger=logging.getLogger(__name__),
            )


def test_fast_partitions_keep_explicit_speaker_identity_across_corpora() -> None:
    samples = [
        Utterance(1, f"{corpus}-{i}", corpus, Path("unused"), "calm", speaker_id=str(i))
        for corpus in ("first", "second")
        for i in range(12)
    ]
    train, dev, test, _ = dataset_splitting.split_utterances_three_way(
        samples=samples, settings=AppConfig(emotions={}), logger=logging.getLogger(__name__)
    )
    speakers = [{s.speaker_id for s in part} for part in (train, dev, test)]
    assert sum(map(len, speakers)) == 12
    with pytest.raises(ValueError, match="speaker overlap"):
        dataset_splitting.fast_split_digest({"train": samples[:12], "test": samples[12:]})


def test_fast_cache_recovers_corrupt_entry_and_reports_activity(tmp_path: Path) -> None:
    from ser._internal.models.training_orchestration import training_operation_scope
    from ser._internal.models.training_readiness import TrainingOperation

    path = tmp_path / "tone.wav"
    sf.write(path, np.sin(np.arange(16_000) * 0.1), 16_000)
    sample = Utterance(1, "clip", "fixture", path, "calm", speaker_id="actor")
    cache = tmp_path / "features"
    flags = replace(AppConfig(emotions={}).feature_flags, tonnetz=False)
    with training_operation_scope(TrainingOperation()) as state:
        expected = feature_extractor.fast_training_vectors(
            sample, feature_flags=flags, cache_dir=cache
        )
        next(cache.glob("*.npy")).write_bytes(b"incomplete")
        for _ in range(2):
            actual = feature_extractor.fast_training_vectors(
                sample, feature_flags=flags, cache_dir=cache
            )
            np.testing.assert_array_equal(actual, expected)
        assert (state.cache_hits, state.cache_misses, state.recomputed_cache_entries) == (1, 2, 1)


@pytest.mark.parametrize("changed_input", ["contract", "ser", "librosa", "numpy", "scipy"])
def test_fast_cache_misses_when_contract_or_version_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed_input: str
) -> None:
    path = tmp_path / "tone.wav"
    sf.write(path, np.sin(np.arange(16_000) * 0.1), 16_000)
    sample = Utterance(1, "clip", "fixture", path, "calm", speaker_id="actor")
    flags = replace(AppConfig(emotions={}).feature_flags, tonnetz=False)
    cache = tmp_path / "features"
    expected = feature_extractor.fast_training_vectors(sample, feature_flags=flags, cache_dir=cache)
    old_rows = np.full_like(expected, 7.0)
    np.save(next(cache.glob("*.npy")), old_rows, allow_pickle=False)
    np.testing.assert_array_equal(
        feature_extractor.fast_training_vectors(sample, feature_flags=flags, cache_dir=cache),
        old_rows,
    )

    if changed_input == "contract":
        old_contract = feature_extractor.fast_feature_contract(flags)
        monkeypatch.setattr(
            feature_extractor, "fast_feature_contract", lambda _flags: old_contract + "-revised"
        )
    else:
        installed_version = metadata.version
        monkeypatch.setattr(
            metadata,
            "version",
            lambda name: "999.0" if name == changed_input else installed_version(name),
        )
    np.testing.assert_array_equal(
        feature_extractor.fast_training_vectors(sample, feature_flags=flags, cache_dir=cache),
        expected,
    )
    assert len(list(cache.glob("*.npy"))) == 2


def test_fast_cache_separates_blas_thread_counts(tmp_path: Path) -> None:
    from threadpoolctl import threadpool_info, threadpool_limits

    path = tmp_path / "tone.wav"
    sf.write(path, np.sin(np.arange(16_000) * 0.1), 16_000)
    sample = Utterance(1, "clip", "fixture", path, "calm", speaker_id="actor")
    flags = AppConfig(emotions={}).feature_flags
    cache = tmp_path / "features"
    for threads in (1, 2):
        with threadpool_limits(threads, user_api="blas"):
            fresh = feature_extractor.fast_training_vectors(sample, feature_flags=flags)
            if not any(
                p["user_api"] == "blas" and p["num_threads"] == threads for p in threadpool_info()
            ):
                pytest.skip("BLAS thread limits are unavailable on this build")
            cached = feature_extractor.fast_training_vectors(
                sample, feature_flags=flags, cache_dir=cache
            )
            np.testing.assert_array_equal(cached, fresh)
    assert len(list(cache.glob("*.npy"))) == 2


def test_fast_training_calls_the_analysis_window_extractor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.analysis import fast

    path = tmp_path / "tone.wav"
    sf.write(path, np.sin(np.arange(16_000) * 0.1), 16_000)
    sample = Utterance(1, "clip", "fixture", path, "calm", speaker_id="actor")
    vectors = np.full((1, 193), 3.0)

    def windows(audio: object, extractor: object, *, deadline_monotonic_s: float) -> object:
        assert audio is not None and extractor is not None
        assert deadline_monotonic_s == float("inf")
        return fast._FastFeatures(((0.0, 1.0),), vectors, 1.0)

    monkeypatch.setattr(fast, "extract_fast_windows", windows, raising=False)
    actual = feature_extractor.fast_training_vectors(
        sample, feature_flags=AppConfig(emotions={}).feature_flags
    )
    np.testing.assert_array_equal(actual, vectors)


# The licence class each dataset policy publishes as (ADR 0004 provenance).
_POLICY_CLASSES: dict[str, LicenceClass] = {
    "open": "open",
    "share_alike": "share-alike",
    "noncommercial": "non-commercial",
    "research_only": "research-only",
    "academic_only": "academic-only",
}


def _licensed(
    corpus: str,
    index: int = 0,
    *,
    dataset_policy_id: str | None = None,
    dataset_license_id: str | None = None,
    source_url: str | None = None,
) -> Utterance:
    return Utterance(
        1,
        f"{corpus}-{index}",
        corpus,
        Path(f"{corpus}-{index}.wav"),
        "calm",
        dataset_policy_id=dataset_policy_id,
        dataset_license_id=dataset_license_id,
        source_url=source_url,
    )


def test_training_licences_record_each_policy_as_its_class() -> None:
    for policy, licence_class in _POLICY_CLASSES.items():
        sample = _licensed(
            "generated",
            dataset_policy_id=policy,
            dataset_license_id="custom",
            source_url="https://example.org/generated",
        )
        assert fast_training._training_licences([sample]) == (
            LicenceRecord("generated", "custom", licence_class, "https://example.org/generated"),
        )


def test_training_licences_take_catalogue_defaults() -> None:
    for name, descriptor in SUPPORTED_DATASETS.items():
        assert fast_training._training_licences([_licensed(name)]) == (
            LicenceRecord(
                name,
                descriptor.license_id,
                _POLICY_CLASSES[descriptor.policy_id],
                descriptor.source_url,
            ),
        )


def test_training_licences_prefer_an_explicit_manifest_source_over_the_catalogue() -> None:
    for name, descriptor in SUPPORTED_DATASETS.items():
        source = f"https://example.org/{name}-mirror"
        assert source != descriptor.source_url
        assert fast_training._training_licences([_licensed(name, source_url=source)]) == (
            LicenceRecord(
                name, descriptor.license_id, _POLICY_CLASSES[descriptor.policy_id], source
            ),
        )


@pytest.mark.parametrize(
    "record",
    [{"dataset_license_id": "CC0-1.0"}, {"dataset_policy_id": "open"}],
    ids=["licence", "policy"],
)
def test_training_licences_refuse_a_catalogue_conflict(record: dict[str, str]) -> None:
    name, descriptor = next(
        (name, item)
        for name, item in SUPPORTED_DATASETS.items()
        if item.license_id != "CC0-1.0" and item.policy_id != "open"
    )
    assert (descriptor.license_id, descriptor.policy_id) != ("CC0-1.0", "open")
    with pytest.raises(ValueError, match="conflicts with the catalogue"):
        fast_training._training_licences([_licensed(name, 0, **record)])


@pytest.mark.parametrize("missing", ["dataset_license_id", "dataset_policy_id", "source_url"])
def test_training_licences_refuse_a_missing_record(missing: str) -> None:
    record: dict[str, str | None] = {
        "dataset_license_id": "CC0-1.0",
        "dataset_policy_id": "open",
        "source_url": "https://example.org/generated",
        missing: None,
    }
    with pytest.raises(ValueError, match="requires a licence, policy and source"):
        fast_training._training_licences([_licensed("generated", 0, **record)])


def test_training_licences_refuse_two_records_for_one_dataset() -> None:
    first, second = (
        _licensed(
            "generated",
            index,
            dataset_policy_id="open",
            dataset_license_id=licence,
            source_url="https://example.org/generated",
        )
        for index, licence in enumerate(("CC0-1.0", "CC-BY-4.0"))
    )
    with pytest.raises(ValueError, match="records conflict"):
        fast_training._training_licences([first, second])


def test_persisted_manifest_records_the_enabled_features_and_canonical_audio(
    tmp_path: Path,
) -> None:
    flags = FeatureFlags(tonnetz=False)
    dimension = HandcraftedBackend(feature_flags=flags).feature_dim
    model = MLPClassifier(hidden_layer_sizes=(3,), max_iter=5, random_state=0)
    with pytest.warns(ConvergenceWarning):
        model.fit(np.random.default_rng(0).normal(size=(6, dimension)), ["calm", "sad"] * 3)
    fit = [
        _licensed(
            "generated",
            dataset_policy_id="noncommercial",
            dataset_license_id="CC-BY-NC-4.0",
            source_url="https://example.org/generated",
        )
    ]
    fit.append(_licensed("crema-d"))
    path = tmp_path / "ser_model.ser"
    manifest = fast_training.persist_fast_model(
        model,
        path=path,
        model_revision="revision",
        feature_flags=flags,
        fit_utterances=fit,
        split_ledger_digest="d" * 64,
    )

    shown = verify_artifact(path.read_bytes()).manifest
    assert shown == manifest
    features = shown["features"]
    assert isinstance(features, dict)
    assert features["enabled"] == [f.name for f in fields(flags) if getattr(flags, f.name)]
    assert "tonnetz" not in features["enabled"]
    assert features["training_audio"] == {
        "sample_rate_hz": 16_000,
        "channels": 1,
        "canonical_conversion": True,
    }
    assert shown["model_id"] == "revision"
    provenance = shown["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["encoder"] == "none"
    assert provenance["ser_version"] == ser.__version__
    assert provenance["split_ledger_digest"] == "d" * 64
    assert provenance["datasets"] == [
        {
            "name": "crema-d",
            "licence": "odbl-1.0",
            "licence_class": "share-alike",
            "source": SUPPORTED_DATASETS["crema-d"].source_url,
        },
        {
            "name": "generated",
            "licence": "CC-BY-NC-4.0",
            "licence_class": "non-commercial",
            "source": "https://example.org/generated",
        },
    ]
    with UtteranceAnalyzer.load(
        profile="fast", model_path=path, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        tone = (0.2 * np.sin(np.arange(16_000) * 0.1)).astype(np.float32)
        assert analyzer.analyze(tone, sample_rate_hz=16_000)["status"] == "ok"


def test_published_creation_time_is_the_time_of_the_write(tmp_path: Path) -> None:
    model = MLPClassifier(hidden_layer_sizes=(3,), max_iter=5, random_state=0)
    with pytest.warns(ConvergenceWarning):
        model.fit(np.random.default_rng(0).normal(size=(6, 193)), ["calm", "sad"] * 3)
    path = tmp_path / "ser_model.ser"
    before = datetime.now(UTC)
    fast_training.persist_fast_model(
        model,
        path=path,
        model_revision="revision",
        feature_flags=FeatureFlags(),
        fit_utterances=[
            _licensed(
                "generated",
                dataset_policy_id="open",
                dataset_license_id="CC0-1.0",
                source_url="https://example.org/generated",
            )
        ],
        split_ledger_digest="d" * 64,
    )
    after = datetime.now(UTC)

    provenance = verify_artifact(path.read_bytes()).manifest["provenance"]
    assert isinstance(provenance, dict)
    created = datetime.fromisoformat(str(provenance["created_at"]))
    assert created.utcoffset() == timedelta(0)
    assert before <= created <= after


def test_interrupted_publication_keeps_the_previous_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = MLPClassifier(hidden_layer_sizes=(3,), max_iter=5, random_state=0)
    with pytest.warns(ConvergenceWarning):
        model.fit(np.random.default_rng(0).normal(size=(6, 193)), ["calm", "sad"] * 3)
    path = tmp_path / "ser_model.ser"
    path.write_bytes(b"previous model")

    def interrupted(_source: object, _target: object) -> None:
        raise OSError("interrupted")

    monkeypatch.setattr(artifact_persistence.os, "replace", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        fast_training.persist_fast_model(
            model,
            path=path,
            model_revision="revision",
            feature_flags=FeatureFlags(),
            fit_utterances=[
                _licensed(
                    "generated",
                    dataset_policy_id="open",
                    dataset_license_id="CC0-1.0",
                    source_url="https://example.org/generated",
                )
            ],
            split_ledger_digest="d" * 64,
        )

    assert path.read_bytes() == b"previous model"
    assert [item.name for item in tmp_path.iterdir()] == ["ser_model.ser"]


def test_fast_evaluation_loads_only_its_named_model(tmp_path: Path) -> None:
    settings = AppConfig(emotions={})
    settings = replace(
        settings,
        models=replace(
            settings.models,
            folder=tmp_path,
            model_file_name="mine.pkl",
            allow_legacy_baseline=True,
        ),
    )
    persist_pickle_artifact(
        tmp_path / "ser_model_backup.pkl",
        build_model_artifact(
            model=MLPClassifier(),
            feature_vector_size=193,
            labels=["happy", "sad"],
            training_samples=2,
            model_revision=feature_extractor.fast_feature_contract(settings.feature_flags),
        ),
    )
    (tmp_path / "mine.pkl").write_bytes(b"sentinel content")
    with pytest.raises(FastArtifactLoadError) as refused:
        fast_training_entrypoints.load_fast_model_for_evaluation(settings)
    assert str(refused.value) == "mine.pkl: The legacy pickle could not be unpickled."
    (tmp_path / "mine.pkl").unlink()
    with pytest.raises(FastArtifactLoadError) as refused:
        fast_training_entrypoints.load_fast_model_for_evaluation(settings)
    assert str(refused.value) == "mine.pkl: The model file does not exist."
