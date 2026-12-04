"""Behavior tests for resilient dataset loading."""

import pickle
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

import ser._internal.data.data_loader as dl
import ser.config as config
from ser._internal.data.manifest import MANIFEST_SCHEMA_VERSION
from ser.config import AppConfig


def _build_settings(max_failed_file_ratio: float = 0.5) -> SimpleNamespace:
    """Returns a minimal settings object for data-loader tests."""
    return SimpleNamespace(
        emotions={"03": "happy", "04": "sad"},
        feature_flags=config.FeatureFlags(),
        audio_read=config.AudioReadConfig(),
        dataset=SimpleNamespace(
            glob_pattern="unused",
            folder=Path("unused"),
            manifest_paths=(),
        ),
        models=SimpleNamespace(
            num_cores=1,
            folder=Path("unused/models"),
        ),
        data_loader=SimpleNamespace(
            max_workers=1,
            max_failed_file_ratio=max_failed_file_ratio,
        ),
        training=SimpleNamespace(
            test_size=0.5,
            random_state=42,
            stratify_split=True,
        ),
        default_language="en",
    )


def test_process_file_reports_unexpected_name_format() -> None:
    """Files without expected RAVDESS tokens should be skipped explicitly."""
    result = dl.process_file(
        "bad.wav",
        {"happy"},
        {"03": "happy"},
        settings=cast(AppConfig, _build_settings()),
    )

    assert result.sample is None
    assert result.error is not None
    assert "unexpected name format" in result.error


def test_extract_ravdess_speaker_id_from_path() -> None:
    """RAVDESS actor IDs should be parsed from full file paths."""
    path = "ser/dataset/ravdess/Actor_24/03-01-05-01-02-01-24.wav"
    assert dl.extract_ravdess_speaker_id_from_path(path) == "24"
    assert dl.extract_ravdess_speaker_id_from_path("invalid.wav") is None


def test_load_labeled_audio_paths_returns_expected_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Labeled path loader should keep only supported emotions with valid names."""
    monkeypatch.setattr(dl, "reload_settings", lambda: _build_settings(max_failed_file_ratio=1.0))
    monkeypatch.setattr(
        dl.glob,
        "glob",
        lambda _pattern: [
            "Actor_01/03-01-03-01-01-01-01.wav",
            "Actor_02/03-01-04-01-01-01-02.wav",
            "Actor_03/03-01-08-01-01-01-03.wav",
            "invalid.wav",
        ],
    )

    samples = dl.load_labeled_audio_paths()

    assert samples == [
        ("Actor_01/03-01-03-01-01-01-01.wav", "happy"),
        ("Actor_02/03-01-04-01-01-01-02.wav", "sad"),
    ]


def test_load_labeled_audio_paths_aborts_on_high_parse_failure_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Label-loader should stop early when parse failures exceed threshold."""
    monkeypatch.setattr(dl, "reload_settings", lambda: _build_settings(max_failed_file_ratio=0.3))
    monkeypatch.setattr(
        dl.glob,
        "glob",
        lambda _pattern: [
            "bad-a.wav",
            "bad-b.wav",
            "Actor_01/03-01-03-01-01-01-01.wav",
        ],
    )

    with pytest.raises(RuntimeError, match="exceeded configured limit"):
        dl.load_labeled_audio_paths()


def test_load_data_aborts_when_failure_ratio_exceeds_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A high extraction failure ratio should stop training early."""
    monkeypatch.setattr(dl, "reload_settings", lambda: _build_settings(max_failed_file_ratio=0.4))
    monkeypatch.setattr(dl.glob, "glob", lambda _pattern: ["a.wav", "b.wav", "c.wav", "d.wav"])

    def fake_process_file(
        file: str,
        observed_emotions: set[str],
        emotion_map: dict[str, str],
        *,
        feature_flags: object | None = None,
        audio_read_config: object | None = None,
        settings: object | None = None,
    ) -> dl.ProcessFileResult:
        assert observed_emotions
        assert emotion_map
        assert feature_flags is not None or settings is not None
        assert audio_read_config is not None or settings is not None
        if file == "a.wav":
            return dl.ProcessFileResult(
                sample=(np.asarray([1.0, 2.0], dtype=np.float64), "happy"),
                error=None,
            )
        return dl.ProcessFileResult(sample=None, error=f"failure for {file}")

    monkeypatch.setattr(dl, "process_file", fake_process_file)

    with pytest.raises(RuntimeError, match="exceeded configured limit"):
        dl.load_data(test_size=0.5)


def test_load_data_returns_split_for_valid_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid extracted samples should be split into train/test partitions."""
    monkeypatch.setattr(dl, "reload_settings", lambda: _build_settings(max_failed_file_ratio=1.0))
    monkeypatch.setattr(dl.glob, "glob", lambda _pattern: ["a.wav", "b.wav", "c.wav", "d.wav"])

    sample_map: dict[str, tuple[np.ndarray, str]] = {
        "a.wav": (np.asarray([1.0, 2.0], dtype=np.float64), "happy"),
        "b.wav": (np.asarray([1.1, 2.1], dtype=np.float64), "happy"),
        "c.wav": (np.asarray([3.0, 4.0], dtype=np.float64), "sad"),
        "d.wav": (np.asarray([3.1, 4.1], dtype=np.float64), "sad"),
    }

    def fake_process_file(
        file: str,
        observed_emotions: set[str],
        emotion_map: dict[str, str],
        *,
        feature_flags: object | None = None,
        audio_read_config: object | None = None,
        settings: object | None = None,
    ) -> dl.ProcessFileResult:
        assert observed_emotions
        assert emotion_map
        assert feature_flags is not None or settings is not None
        assert audio_read_config is not None or settings is not None
        return dl.ProcessFileResult(sample=sample_map[file], error=None)

    monkeypatch.setattr(dl, "process_file", fake_process_file)

    split = dl.load_data(test_size=0.5)

    assert split is not None
    x_train, x_test, y_train, y_test = split
    assert x_train.shape[1] == 2
    assert x_test.shape[1] == 2
    assert len(y_train) + len(y_test) == 4


def test_process_file_worker_partial_is_picklable_with_runtime_settings() -> None:
    """Runtime settings snapshots should produce a picklable worker partial."""
    settings = config.reload_settings()
    process_fn = partial(
        dl.process_file,
        observed_emotions=set(settings.emotions.values()),
        emotion_map=dict(settings.emotions),
        feature_flags=settings.feature_flags,
        audio_read_config=settings.audio_read,
    )

    pickle.dumps(process_fn)


def test_load_utterances_prefers_manifest_when_configured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Manifest mode should load utterances and preserve canonical labels."""
    manifest_path = tmp_path / "dataset.jsonl"
    manifest_path.write_text(
        "\n".join(
            [
                (
                    '{"schema_version": 1, "sample_id": "ravdess:a.wav", '
                    '"corpus": "ravdess", "audio_path": "a.wav", '
                    '"label": "happy", "speaker_id": "ravdess:1", "split": "train"}'
                ),
                (
                    '{"schema_version": 1, "sample_id": "ravdess:b.wav", '
                    '"corpus": "ravdess", "audio_path": "b.wav", '
                    '"label": "sad", "speaker_id": "ravdess:2", "split": "test"}'
                ),
            ]
        ),
        encoding="utf-8",
    )
    settings = _build_settings(max_failed_file_ratio=1.0)
    settings.dataset.manifest_paths = (manifest_path,)
    settings.dataset.folder = tmp_path
    monkeypatch.setattr(dl, "reload_settings", lambda: settings)

    utterances = dl.load_utterances()

    assert utterances is not None
    assert [item.sample_id for item in utterances] == ["ravdess:a.wav", "ravdess:b.wav"]
    assert all(item.schema_version == MANIFEST_SCHEMA_VERSION for item in utterances)
    assert all(item.audio_path.is_absolute() for item in utterances)


@pytest.mark.parametrize(
    ("folder", "sibling"),
    [
        ("br[ab]", "bra"),
        ("close]here", "closeXhere"),
        ("star*here", "starXhere"),
        ("que?here", "queXhere"),
    ],
)
def test_load_utterances_treats_configured_folder_as_literal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str, sibling: str
) -> None:
    root = tmp_path / folder
    expected = {
        root / "Actor_01" / "03-01-03-01-01-01-01.wav",
        root / "Actor_02" / "03-01-04-01-01-01-02.wav",
    }
    for path in expected | {
        tmp_path / sibling / "Actor_03" / "03-01-03-01-01-01-03.wav",
        tmp_path / sibling / "Actor_04" / "03-01-04-01-01-01-04.wav",
    }:
        path.parent.mkdir(parents=True)
        path.touch()
    settings = _build_settings()
    settings.dataset = config.DatasetConfig(folder=root)
    monkeypatch.setattr(dl, "load_dataset_registry", lambda **_kwargs: {})

    utterances = dl.load_utterances(settings=cast(AppConfig, settings), allow_prepare=False)

    assert utterances is not None
    assert {row.audio_path for row in utterances} == expected


def test_training_loader_excludes_mesd_even_from_an_explicit_manifest(tmp_path: Path) -> None:
    manifest_path = tmp_path / "combined.jsonl"
    manifest_path.write_text(
        '{"sample_id":"mesd:a","corpus":"mesd","audio_path":"a.wav","label":"happy"}\n'
        '{"sample_id":"ravdess:b","corpus":"ravdess","audio_path":"b.wav","label":"happy"}\n'
        '{"sample_id":"ravdess:c","corpus":"ravdess","audio_path":"c.wav","label":"sad"}\n',
        encoding="utf-8",
    )
    settings = _build_settings()
    settings.dataset.manifest_paths = (manifest_path,)

    utterances = dl.load_utterances(settings=cast(AppConfig, settings))

    assert utterances is not None
    assert [row.sample_id for row in utterances] == ["ravdess:b", "ravdess:c"]


def _mesd_and_ravdess_manifest(tmp_path: Path) -> Path:
    manifest_path = tmp_path / "combined.jsonl"
    manifest_path.write_text(
        '{"sample_id":"mesd:a","corpus":"mesd","audio_path":"a.wav","label":"happy"}\n'
        '{"sample_id":"ravdess:b","corpus":"ravdess","audio_path":"b.wav","label":"happy"}\n'
        '{"sample_id":"ravdess:c","corpus":"ravdess","audio_path":"c.wav","label":"sad"}\n',
        encoding="utf-8",
    )
    return manifest_path


@pytest.mark.parametrize("value", ["", "false", "0", "maybe"])
def test_training_loader_keeps_mesd_out_unless_the_opt_in_is_true(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str
) -> None:
    monkeypatch.setenv("SER_TRAIN_ON_TEST_ONLY_DATASETS", value)
    settings = _build_settings()
    settings.dataset.manifest_paths = (_mesd_and_ravdess_manifest(tmp_path),)

    utterances = dl.load_utterances(settings=cast(AppConfig, settings))

    assert utterances is not None
    assert [row.sample_id for row in utterances] == ["ravdess:b", "ravdess:c"]


@pytest.mark.parametrize("value", ["true", "1", "yes", "on", " TRUE "])
def test_training_loader_includes_mesd_when_explicitly_opted_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str
) -> None:
    monkeypatch.setenv("SER_TRAIN_ON_TEST_ONLY_DATASETS", value)
    settings = _build_settings()
    settings.dataset.manifest_paths = (_mesd_and_ravdess_manifest(tmp_path),)

    utterances = dl.load_utterances(settings=cast(AppConfig, settings))

    assert utterances is not None
    assert [row.sample_id for row in utterances] == ["mesd:a", "ravdess:b", "ravdess:c"]


def test_opted_in_mesd_rows_enter_the_training_licence_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ser._internal.models.fast_training import _training_licences

    monkeypatch.setenv("SER_TRAIN_ON_TEST_ONLY_DATASETS", "true")
    settings = _build_settings()
    settings.dataset.manifest_paths = (_mesd_and_ravdess_manifest(tmp_path),)
    utterances = dl.load_utterances(settings=cast(AppConfig, settings))
    assert utterances is not None

    records = {record.name: record for record in _training_licences(utterances)}

    assert set(records) == {"mesd", "ravdess"}
    assert (records["mesd"].licence, records["mesd"].licence_class) == ("cc-by-4.0", "open")


def test_strict_dataset_audit_requires_explicit_recipe() -> None:
    """The strict safety flag cannot silently become a no-op."""
    settings = _build_settings(max_failed_file_ratio=1.0)
    settings.dataset.strict_audit = True

    with pytest.raises(RuntimeError, match="requires an explicit versioned dataset recipe"):
        dl.load_utterances(settings=cast(AppConfig, settings))


def test_load_utterances_rejects_duplicate_sample_ids_across_manifests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Duplicate sample ids across manifest files should fail closed."""
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    payload = (
        '{"schema_version": 1, "sample_id": "dup:1", "corpus": "ravdess", '
        '"audio_path": "a.wav", "label": "happy", "speaker_id": "ravdess:1"}\n'
    )
    first.write_text(payload, encoding="utf-8")
    second.write_text(payload, encoding="utf-8")
    settings = _build_settings(max_failed_file_ratio=1.0)
    settings.dataset.manifest_paths = (first, second)
    settings.dataset.folder = tmp_path
    monkeypatch.setattr(dl, "reload_settings", lambda: settings)

    with pytest.raises(RuntimeError, match="Duplicate sample_id"):
        dl.load_utterances()


def test_load_utterances_registry_uses_dataset_root_as_manifest_base_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Registry manifests should resolve relative audio paths against dataset_root."""
    dataset_root = tmp_path / "datasets" / "ravdess"
    manifest_root = tmp_path / "manifests"
    dataset_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_root / "ravdess.jsonl"
    manifest_path.write_text(
        "\n".join(
            [
                (
                    '{"schema_version": 1, "sample_id": "ravdess:a.wav", '
                    '"corpus": "ravdess", "audio_path": "clips/a.wav", '
                    '"label": "happy", "speaker_id": "ravdess:1"}'
                ),
                (
                    '{"schema_version": 1, "sample_id": "ravdess:b.wav", '
                    '"corpus": "ravdess", "audio_path": "clips/b.wav", '
                    '"label": "sad", "speaker_id": "ravdess:2"}'
                ),
            ]
        ),
        encoding="utf-8",
    )
    settings = _build_settings(max_failed_file_ratio=1.0)
    settings.dataset.manifest_paths = ()
    settings.dataset.folder = dataset_root
    monkeypatch.setattr(dl, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        dl,
        "load_dataset_registry",
        lambda settings: {
            "ravdess": SimpleNamespace(
                dataset_id="ravdess",
                dataset_root=dataset_root,
                manifest_path=manifest_path,
                options={},
            )
        },
    )
    monkeypatch.setattr(
        dl,
        "prepare_from_registry_entry",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("not expected")),
    )

    utterances = dl.load_utterances()

    assert utterances is not None
    assert utterances[0].audio_path == dataset_root / "clips" / "a.wav"
    assert utterances[1].audio_path == dataset_root / "clips" / "b.wav"


def test_load_utterances_rejects_registered_crema_pointer_before_manifest_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Existing CREMA-D manifests must not bypass media validation."""
    dataset_root = tmp_path / "datasets" / "crema-d"
    audio_path = dataset_root / "AudioWAV" / "1077_WSI_ANG_XX.wav"
    audio_path.parent.mkdir(parents=True)
    audio_path.write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:be5c849653d28aaed49fbca687812f5352f295b1e1a66c269e4a3f2b7ae46489\n"
        b"size 85462\n"
    )
    manifest_path = tmp_path / "manifests" / "crema-d.jsonl"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text("{}\n", encoding="utf-8")
    settings = _build_settings(max_failed_file_ratio=1.0)
    settings.dataset.manifest_paths = ()
    monkeypatch.setattr(
        dl,
        "load_dataset_registry",
        lambda settings: {
            "crema-d": SimpleNamespace(
                dataset_id="crema-d",
                dataset_root=dataset_root,
                manifest_path=manifest_path,
                options={},
            )
        },
    )
    monkeypatch.setattr(
        dl,
        "load_manifest_jsonl",
        lambda *_args, **_kwargs: pytest.fail("invalid manifest must not be loaded"),
    )

    with pytest.raises(
        RuntimeError,
        match=r"Registered CREMA-D dataset is not ready.*ser data download --dataset crema-d",
    ):
        dl.load_utterances(settings=cast(AppConfig, settings))


def test_load_utterances_registry_rebuilds_missing_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing registry manifests should trigger prepare_from_registry_entry."""
    dataset_root = tmp_path / "datasets" / "ravdess"
    manifest_root = tmp_path / "manifests"
    dataset_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_root / "ravdess.jsonl"
    manifest_path.write_text(
        "\n".join(
            [
                (
                    '{"schema_version": 1, "sample_id": "ravdess:a.wav", '
                    '"corpus": "ravdess", "audio_path": "clips/a.wav", '
                    '"label": "happy", "speaker_id": "ravdess:1"}'
                ),
                (
                    '{"schema_version": 1, "sample_id": "ravdess:b.wav", '
                    '"corpus": "ravdess", "audio_path": "clips/b.wav", '
                    '"label": "sad", "speaker_id": "ravdess:2"}'
                ),
            ]
        ),
        encoding="utf-8",
    )
    settings = _build_settings(max_failed_file_ratio=1.0)
    settings.dataset.manifest_paths = ()
    settings.dataset.folder = dataset_root
    monkeypatch.setattr(dl, "reload_settings", lambda: settings)
    entry = SimpleNamespace(
        dataset_id="ravdess",
        dataset_root=dataset_root,
        manifest_path=tmp_path / "missing" / "ravdess.jsonl",
        options={},
    )
    monkeypatch.setattr(dl, "load_dataset_registry", lambda settings: {"ravdess": entry})
    monkeypatch.setattr(
        dl,
        "prepare_from_registry_entry",
        lambda **_kwargs: [manifest_path],
    )

    utterances = dl.load_utterances()

    assert utterances is not None
    assert [item.sample_id for item in utterances] == ["ravdess:a.wav", "ravdess:b.wav"]
