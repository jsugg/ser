"""Tests for MSP-Podcast mirror label generation helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ser._internal.data import msp_podcast_mirror
from ser._internal.data.dataset_prepare import SUPPORTED_DATASETS
from ser._internal.data.msp_podcast_mirror import (
    generate_msp_labels_csv_from_metadata_jsonl,
    prepare_msp_podcast_from_hf_mirror,
)
from ser._internal.data.strategies.default import MspPodcastDatasetStrategy


def test_generate_msp_labels_csv_from_metadata_jsonl(tmp_path: Path) -> None:
    """Label generation should emit adapter-compatible labels with deterministic policy."""
    metadata_jsonl_path = tmp_path / "metadata.jsonl"
    labels_csv_path = tmp_path / "labels.csv"
    rows = [
        {
            "audio_relpath": "session/a.wav",
            "angry": 0.6,
            "sad": 0.2,
            "major_emotion": "sad",
        },
        {
            "audio_relpath": "session/b.wav",
            "major_emotion": "fear",
        },
        {
            "audio_relpath": "session/c.wav",
            "surprise": 0.9,
            "fear": 0.1,
        },
        {
            "audio_relpath": "session/d.wav",
            "major_emotion": "",
        },
        {
            "audio_relpath": "",
            "angry": 1.0,
        },
    ]
    metadata_jsonl_path.write_text(
        "".join(f"{json.dumps(row)}\n" for row in rows),
        encoding="utf-8",
    )

    labels_written, dropped_rows = generate_msp_labels_csv_from_metadata_jsonl(
        metadata_jsonl_path=metadata_jsonl_path,
        labels_csv_path=labels_csv_path,
    )

    assert labels_written == 3
    assert dropped_rows == 2
    with labels_csv_path.open("r", encoding="utf-8", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert parsed == [
        {"FileName": "session/a.wav", "emotion": "angry"},
        {"FileName": "session/b.wav", "emotion": "fearful"},
        {"FileName": "session/c.wav", "emotion": "surprised"},
    ]


def test_generate_msp_labels_csv_deduplicates_and_sorts_by_filename(
    tmp_path: Path,
) -> None:
    """Duplicate filenames should be dropped and output should be deterministic."""
    metadata_jsonl_path = tmp_path / "metadata.jsonl"
    labels_csv_path = tmp_path / "labels.csv"
    rows = [
        {"audio_relpath": "session/z.wav", "major_emotion": "sad"},
        {"audio_relpath": "session/a.wav", "major_emotion": "happy"},
        {"audio_relpath": "session/z.wav", "major_emotion": "angry"},
    ]
    metadata_jsonl_path.write_text(
        "".join(f"{json.dumps(row)}\n" for row in rows),
        encoding="utf-8",
    )

    labels_written, dropped_rows = generate_msp_labels_csv_from_metadata_jsonl(
        metadata_jsonl_path=metadata_jsonl_path,
        labels_csv_path=labels_csv_path,
    )

    assert labels_written == 2
    assert dropped_rows == 1
    with labels_csv_path.open("r", encoding="utf-8", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert parsed == [
        {"FileName": "session/a.wav", "emotion": "happy"},
        {"FileName": "session/z.wav", "emotion": "sad"},
    ]


def test_download_snapshot_fails_fast_when_disk_space_is_insufficient(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Snapshot download should fail before transfer when free space is clearly too low."""

    class _Sibling:
        def __init__(self, rfilename: str, size: int) -> None:
            self.rfilename = rfilename
            self.size = size

    class _Info:
        siblings = [_Sibling("data/train-0001.parquet", 1000)]
        sha = "abcdef1"

    class _HfApi:
        def __init__(self, token: str | None = None) -> None:
            self._token = token

        def dataset_info(
            self,
            *,
            repo_id: str,
            revision: str,
            files_metadata: bool,
        ) -> _Info:
            del repo_id, revision, files_metadata
            return _Info()

    def _should_not_download(**kwargs: object) -> None:
        del kwargs
        raise AssertionError("snapshot_download should not run on disk preflight failure")

    monkeypatch.setattr(
        msp_podcast_mirror,
        "_load_hf_clients",
        lambda: (_HfApi, _should_not_download, object()),
    )
    monkeypatch.setattr(
        msp_podcast_mirror.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(
            total=10_000,
            used=9_900,
            free=100,
        ),
    )

    with pytest.raises(RuntimeError, match="insufficient disk space"):
        msp_podcast_mirror._download_snapshot(
            repo_id="AbstractTTS/PODCAST",
            revision="main",
            repo_dir=tmp_path / "repo",
            max_workers=2,
            token=None,
        )


class _FakeCell:
    def __init__(self, value: Any) -> None:
        self._value = value

    def as_py(self) -> Any:
        return self._value


class _FakeBatch:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        column_names = list(rows[0].keys()) if rows else []
        self.schema = SimpleNamespace(names=column_names)
        self.num_rows = len(rows)
        self._columns = [[_FakeCell(row[name]) for row in rows] for name in column_names]

    def column(self, index: int) -> list[_FakeCell]:
        return self._columns[index]


def _make_fake_parquet_module(
    shards_rows: dict[str, list[dict[str, Any]]],
) -> SimpleNamespace:
    class _FakeParquetFile:
        def __init__(self, shard_path: Path) -> None:
            self._rows = shards_rows[shard_path.name]

        def iter_batches(self, *, batch_size: int) -> list[_FakeBatch]:
            return [
                _FakeBatch(self._rows[start : start + batch_size])
                for start in range(0, len(self._rows), batch_size)
            ]

    return SimpleNamespace(ParquetFile=_FakeParquetFile)


def test_prepare_msp_podcast_offline_local_only_rebuilds_without_network(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Offline rebuild extracts deterministic WAVs and metadata with zero HF calls."""
    dataset_root = tmp_path / "msp-podcast"
    data_dir = dataset_root / "repo" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "train-0000.parquet").write_bytes(b"PAR1-synthetic-0")
    (data_dir / "train-0001.parquet").write_bytes(b"PAR1-synthetic-1")

    wav_a = b"RIFF\x24\x00\x00\x00WAVEfmt-sample-a"
    wav_b = b"RIFF\x28\x00\x00\x00WAVEfmt-sample-b-longer"
    fake_pq = _make_fake_parquet_module(
        {
            "train-0000.parquet": [
                {
                    "file": "session1/clip_a.wav",
                    "audio": {"path": "session1/clip_a.wav", "bytes": wav_a},
                    "angry": 0.8,
                    "sad": 0.1,
                    "major_emotion": "sad",
                }
            ],
            "train-0001.parquet": [
                {
                    "file": "session2/clip_b.wav",
                    "audio": {"path": "session2/clip_b.wav", "bytes": wav_b},
                    "angry": None,
                    "sad": None,
                    "major_emotion": "happy",
                }
            ],
        }
    )

    def _forbid_hf_clients() -> Any:
        raise AssertionError("HF client loader must not be called during offline rebuild")

    def _forbid_download(**kwargs: object) -> Any:
        del kwargs
        raise AssertionError("_download_snapshot must not be called during offline rebuild")

    monkeypatch.setattr(msp_podcast_mirror, "_load_hf_clients", _forbid_hf_clients)
    monkeypatch.setattr(msp_podcast_mirror, "_download_snapshot", _forbid_download)
    monkeypatch.setattr(msp_podcast_mirror, "_load_pyarrow_parquet", lambda: fake_pq)

    first = prepare_msp_podcast_from_hf_mirror(
        dataset_root=dataset_root,
        batch_size=1,
        local_only=True,
    )

    assert first.rows_seen == 2
    assert first.files_written == 2
    assert first.files_reused == 0
    assert first.labels_written == 2
    assert first.dropped_rows == 0
    assert first.commit_sha is None
    assert (dataset_root / "audio" / "session1" / "clip_a.wav").read_bytes() == wav_a
    assert (dataset_root / "audio" / "session2" / "clip_b.wav").read_bytes() == wav_b

    metadata_lines = [
        json.loads(line)
        for line in first.metadata_jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    assert metadata_lines == [
        {
            "file": "session1/clip_a.wav",
            "angry": 0.8,
            "sad": 0.1,
            "major_emotion": "sad",
            "audio_relpath": "session1/clip_a.wav",
            "audio_num_bytes": len(wav_a),
            "source_parquet_shard": "train-0000.parquet",
        },
        {
            "file": "session2/clip_b.wav",
            "angry": None,
            "sad": None,
            "major_emotion": "happy",
            "audio_relpath": "session2/clip_b.wav",
            "audio_num_bytes": len(wav_b),
            "source_parquet_shard": "train-0001.parquet",
        },
    ]

    with first.labels_csv_path.open("r", encoding="utf-8", newline="") as handle:
        labels_rows = list(csv.DictReader(handle))
    assert labels_rows == [
        {"FileName": "session1/clip_a.wav", "emotion": "angry"},
        {"FileName": "session2/clip_b.wav", "emotion": "happy"},
    ]

    manifest_payload = json.loads(first.manifest_json_path.read_text(encoding="utf-8"))
    assert manifest_payload["source"]["local_only"] is True
    assert manifest_payload["source"]["commit_sha"] is None
    assert manifest_payload["source"]["remote_file_count"] == 0
    assert manifest_payload["stats"] == {
        "rows_seen": 2,
        "files_written": 2,
        "files_reused": 0,
        "labels_written": 2,
        "dropped_rows": 0,
    }

    # Re-running offline rebuild should reuse existing WAV files deterministically.
    second = prepare_msp_podcast_from_hf_mirror(
        dataset_root=dataset_root,
        batch_size=1,
        local_only=True,
    )
    assert second.files_written == 0
    assert second.files_reused == 2
    assert (dataset_root / "audio" / "session1" / "clip_a.wav").read_bytes() == wav_a
    assert (dataset_root / "audio" / "session2" / "clip_b.wav").read_bytes() == wav_b


def test_msp_podcast_strategy_download_respects_hf_hub_offline_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """HF_HUB_OFFLINE=1 should route MspPodcastDatasetStrategy.download offline."""
    dataset_root = tmp_path / "msp-podcast"
    data_dir = dataset_root / "repo" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "train-0000.parquet").write_bytes(b"PAR1-synthetic")

    wav_bytes = b"RIFF\x14\x00\x00\x00WAVEfmt-offline"
    fake_pq = _make_fake_parquet_module(
        {
            "train-0000.parquet": [
                {
                    "file": "clip.wav",
                    "audio": {"path": "clip.wav", "bytes": wav_bytes},
                    "major_emotion": "neutral",
                }
            ]
        }
    )

    def _forbid_download(**kwargs: object) -> Any:
        del kwargs
        raise AssertionError("_download_snapshot must not run when HF_HUB_OFFLINE=1")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(msp_podcast_mirror, "_download_snapshot", _forbid_download)
    monkeypatch.setattr(msp_podcast_mirror, "_load_pyarrow_parquet", lambda: fake_pq)

    strategy = MspPodcastDatasetStrategy()
    repo_id, revision = strategy.download(
        descriptor=SUPPORTED_DATASETS["msp-podcast"],
        dataset_root=dataset_root,
        source_repo_id=None,
        source_revision=None,
    )

    assert repo_id == msp_podcast_mirror.DEFAULT_MSP_MIRROR_REPO_ID
    assert revision == msp_podcast_mirror.DEFAULT_MSP_MIRROR_REVISION
    assert (dataset_root / "audio" / "clip.wav").read_bytes() == wav_bytes
    assert (dataset_root / "labels.csv").is_file()


def test_prepare_msp_podcast_offline_fails_closed_when_repo_shards_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Offline rebuild must fail closed with clear message if repo shards are missing."""

    def _forbid_download(**kwargs: object) -> Any:
        del kwargs
        raise AssertionError("_download_snapshot must not run in offline mode")

    monkeypatch.setattr(msp_podcast_mirror, "_download_snapshot", _forbid_download)

    missing_root = tmp_path / "missing-repo"
    with pytest.raises(RuntimeError, match=r"MSP mirror data shard directory missing"):
        prepare_msp_podcast_from_hf_mirror(dataset_root=missing_root, local_only=True)

    empty_root = tmp_path / "empty-repo"
    (empty_root / "repo" / "data").mkdir(parents=True)
    with pytest.raises(RuntimeError, match=r"MSP mirror data shard glob is empty"):
        prepare_msp_podcast_from_hf_mirror(dataset_root=empty_root, local_only=True)


def test_prepare_msp_podcast_offline_fails_closed_when_pyarrow_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Offline rebuild must fail closed with install guidance if pyarrow is missing."""
    dataset_root = tmp_path / "no-pyarrow"
    data_dir = dataset_root / "repo" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "train-0000.parquet").write_bytes(b"PAR1-synthetic")

    def _forbid_download(**kwargs: object) -> Any:
        del kwargs
        raise AssertionError("_download_snapshot must not run in offline mode")

    def _missing_pyarrow(name: str, package: str | None = None) -> Any:
        del package
        if name == "pyarrow.parquet":
            raise ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")
        raise AssertionError(f"Unexpected import during offline rebuild: {name}")

    monkeypatch.setattr(msp_podcast_mirror, "_download_snapshot", _forbid_download)
    monkeypatch.setattr(msp_podcast_mirror.importlib, "import_module", _missing_pyarrow)

    with pytest.raises(RuntimeError, match=r"pyarrow.*ser\[full\]"):
        prepare_msp_podcast_from_hf_mirror(dataset_root=dataset_root, local_only=True)
