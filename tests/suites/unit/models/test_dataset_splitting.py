"""Regressions for deterministic utterance splitting, including O(n) speaker accounting."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ser._internal.config.schema import DatasetConfig, RuntimeFlags, TrainingConfig
from ser._internal.data.manifest import MANIFEST_SCHEMA_VERSION, SplitName, Utterance
from ser._internal.models.dataset_splitting import (
    _partition_speakers,
    split_utterances_three_way,
)
from ser._internal.models.training_orchestration import training_operation_scope
from ser._internal.models.training_readiness import TrainingOperation
from ser.config import AppConfig

logger = logging.getLogger(__name__)


def _settings(tmp_path: Path, *, test_size: float = 0.25, dev_size: float = 0.20) -> AppConfig:
    return AppConfig(
        emotions={"01": "calm", "02": "happy"},
        tmp_folder=tmp_path / "tmp",
        dataset=DatasetConfig(folder=tmp_path),
        training=TrainingConfig(test_size=test_size, dev_size=dev_size),
        runtime_flags=RuntimeFlags(medium_profile=True),
    )


def _utterance(index: int, label: str, *, speaker: str | None = None) -> Utterance:
    """Builds an utterance with no manifest split so the hash-stratified path runs."""
    return Utterance(
        schema_version=MANIFEST_SCHEMA_VERSION,
        sample_id=f"fixture:{index}",
        corpus="fixture",
        audio_path=Path(f"{index}.wav"),
        label=label,
        speaker_id=speaker,
        split=None,
    )


def test_hash_stratified_three_way_split_is_complete_disjoint_and_deterministic(
    tmp_path: Path,
) -> None:
    """Partial speaker coverage forces the hash path; partitions must stay well-formed."""
    settings = _settings(tmp_path)
    # Half the samples carry a speaker id -> coverage < 100% -> hash-stratified path.
    samples = [
        _utterance(
            index,
            "calm" if index % 2 == 0 else "happy",
            speaker=f"spk-{index % 5}" if index % 2 == 0 else None,
        )
        for index in range(60)
    ]

    train, dev, test, metadata = split_utterances_three_way(
        samples=list(samples), settings=settings, logger=logger
    )

    assert metadata.split_strategy == "hash_stratified_split+dev"
    # Complete and disjoint partition over the original identities.
    partition_ids = [item.sample_id for item in (*train, *dev, *test)]
    assert sorted(partition_ids) == sorted(item.sample_id for item in samples)
    assert len(partition_ids) == len(set(partition_ids))
    assert train and dev and test

    # Deterministic across repeated invocations.
    train2, dev2, test2, metadata2 = split_utterances_three_way(
        samples=list(samples), settings=settings, logger=logger
    )
    assert [u.sample_id for u in train2] == [u.sample_id for u in train]
    assert [u.sample_id for u in dev2] == [u.sample_id for u in dev]
    assert [u.sample_id for u in test2] == [u.sample_id for u in test]
    assert metadata2 == metadata


def test_partition_speakers_matches_naive_membership() -> None:
    """The set-based helper must equal the original O(n**2) list-membership result."""
    samples = [
        _utterance(0, "calm", speaker="a"),
        _utterance(1, "happy", speaker="b"),
        _utterance(2, "calm", speaker="a"),  # duplicate speaker
        _utterance(3, "happy", speaker=None),  # no speaker -> excluded
        _utterance(4, "calm", speaker="c"),
    ]
    speaker_ids = [item.speaker_id for item in samples]
    partition = [samples[0], samples[2], samples[3]]  # speakers a, a, None

    expected = {
        speaker
        for utterance, speaker in zip(samples, speaker_ids, strict=False)
        if utterance in partition and speaker is not None
    }
    result = _partition_speakers(partition, samples=samples, speaker_ids=speaker_ids)

    assert result == expected == {"a"}


def test_three_way_split_scales_linearly_on_large_inventory(tmp_path: Path) -> None:
    """Guards against reintroducing O(n**2) membership: 20k rows must finish quickly.

    The prior list-membership implementation took minutes at this size (~n**2 equality
    checks); the linear implementation completes in well under a second. The 30s bound
    is a wide margin that only a quadratic regression can exceed.
    """
    settings = _settings(tmp_path)
    samples = [_utterance(index, "calm" if index % 2 == 0 else "happy") for index in range(20_000)]

    started = time.perf_counter()
    train, dev, test, metadata = split_utterances_three_way(
        samples=list(samples), settings=settings, logger=logger
    )
    elapsed = time.perf_counter() - started

    assert metadata.split_strategy == "hash_stratified_split+dev"
    assert len(train) + len(dev) + len(test) == len(samples)
    assert elapsed < 30.0, f"three-way split took {elapsed:.1f}s; expected linear-time completion"


def _two_split_manifest_samples() -> list[Utterance]:
    """Builds a speaker-grouped two-split (train/test) manifest with 2 clips per speaker."""
    samples: list[Utterance] = []
    for speaker_idx in range(10):
        split: SplitName = "train" if speaker_idx < 8 else "test"
        for clip_idx in range(2):
            idx = speaker_idx * 2 + clip_idx
            samples.append(
                Utterance(
                    schema_version=MANIFEST_SCHEMA_VERSION,
                    sample_id=f"fixture:{idx}",
                    corpus="fixture",
                    audio_path=Path(f"{idx}.wav"),
                    label="calm" if clip_idx == 0 else "happy",
                    speaker_id=f"speaker-{speaker_idx}",
                    split=split,
                )
            )
    return samples


def _profile_flags(profile: str) -> RuntimeFlags:
    if profile == "fast":
        return RuntimeFlags(medium_profile=False, accurate_profile=False)
    if profile == "medium":
        return RuntimeFlags(medium_profile=True, accurate_profile=False)
    if profile == "accurate":
        return RuntimeFlags(medium_profile=False, accurate_profile=True)
    raise ValueError(f"Unsupported test profile: {profile!r}")


@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_manifest_split_warns_when_training_rows_are_carved_into_dev(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, profile: str
) -> None:
    """Two-split manifests disclose how many clips and groups moved from train to dev."""
    samples = _two_split_manifest_samples()
    profile_settings = replace(_settings(tmp_path), runtime_flags=_profile_flags(profile))

    with caplog.at_level(logging.WARNING):
        train, dev, test, metadata = split_utterances_three_way(
            samples=samples,
            settings=profile_settings,
            logger=logger,
        )

    assert metadata.split_strategy == "manifest_split+dev"
    assert len(train) + len(dev) == 16
    assert len(dev) > 0
    assert len(test) == 4
    dev_groups = {item.speaker_id for item in dev}
    group_word = "group" if len(dev_groups) == 1 else "groups"
    warning_records = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warning_records) == 1
    message = warning_records[0].getMessage()
    assert "manifest_split+dev" in message
    assert f"{len(dev)} of 16 declared train clips" in message
    assert f"{len(dev_groups)} speaker {group_word}" in message
    assert "dev split" in message
    assert "assign every manifest row" in message


@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_partial_assignment_manifest_warns_when_declared_train_rows_move_to_dev(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, profile: str
) -> None:
    """Partially assigned manifests warn when fallback splitting moves declared train rows."""
    samples = [
        replace(item, split=None) if index >= 18 else item
        for index, item in enumerate(_two_split_manifest_samples())
    ]
    profile_settings = replace(_settings(tmp_path), runtime_flags=_profile_flags(profile))

    with caplog.at_level(logging.WARNING):
        _, dev, _, metadata = split_utterances_three_way(
            samples=samples,
            settings=profile_settings,
            logger=logger,
        )

    moved_train = [item for item in dev if item.split == "train"]
    assert moved_train
    moved_groups = {item.speaker_id for item in moved_train}
    group_word = "group" if len(moved_groups) == 1 else "groups"
    warning_records = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warning_records) == 1
    message = warning_records[0].getMessage()
    assert metadata.split_strategy in message
    assert f"{len(moved_train)} of 16 declared train clips" in message
    assert f"{len(moved_groups)} speaker {group_word}" in message
    assert "dev split" in message
    assert "assign every manifest row" in message


def test_manifest_three_way_split_does_not_warn_when_dev_is_present(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Native three-way manifests do not carve training rows into dev."""
    samples = [
        Utterance(
            schema_version=MANIFEST_SCHEMA_VERSION,
            sample_id=f"fixture:{index}",
            corpus="fixture",
            audio_path=Path(f"{index}.wav"),
            label="calm" if index % 2 == 0 else "happy",
            speaker_id=f"speaker-{index}",
            split="train" if index < 6 else "dev" if index < 9 else "test",
        )
        for index in range(12)
    ]
    fast_settings = replace(_settings(tmp_path), runtime_flags=RuntimeFlags(medium_profile=False))

    with caplog.at_level(logging.WARNING):
        _, _, _, metadata = split_utterances_three_way(
            samples=samples,
            settings=fast_settings,
            logger=logger,
        )

    assert metadata.split_strategy == "manifest_three_way_split"
    warning_records = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert warning_records == []


def test_fast_non_manifest_split_does_not_warn_when_dev_is_carved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Default non-manifest fast splitting has no user-declared train split to warn about."""
    samples = [
        _utterance(
            index,
            "calm" if index % 2 == 0 else "happy",
            speaker=f"speaker-{index // 2}",
        )
        for index in range(20)
    ]
    fast_settings = replace(_settings(tmp_path), runtime_flags=RuntimeFlags(medium_profile=False))

    with caplog.at_level(logging.WARNING):
        _, _, _, metadata = split_utterances_three_way(
            samples=samples,
            settings=fast_settings,
            logger=logger,
        )

    assert metadata.split_strategy == "stratified_speaker_holdout+dev"
    warning_records = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert warning_records == []


def test_manifest_dev_carve_warning_emits_once_per_training_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Repeated three-way splits within one training run emit the dev-carve warning once."""
    samples = _two_split_manifest_samples()
    fast_settings = replace(_settings(tmp_path), runtime_flags=RuntimeFlags(medium_profile=False))

    with caplog.at_level(logging.WARNING):
        with training_operation_scope(TrainingOperation()):
            split_utterances_three_way(samples=samples, settings=fast_settings, logger=logger)
            split_utterances_three_way(samples=samples, settings=fast_settings, logger=logger)

    first_run_warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(first_run_warnings) == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with training_operation_scope(TrainingOperation()):
            split_utterances_three_way(samples=samples, settings=fast_settings, logger=logger)

    second_run_warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(second_run_warnings) == 1
