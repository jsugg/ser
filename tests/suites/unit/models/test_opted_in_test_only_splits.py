"""Opted-in test-only rows: forced rows train, rows marked dev stay the calibration holdout."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pytest

from ser._internal.api.runtime import apply_cli_profile_override
from ser._internal.data.manifest import SplitName, Utterance
from ser._internal.models.dataset_splitting import (
    split_utterances,
    split_utterances_three_way,
)
from ser.config import AppConfig, reload_settings

_LOGGER = logging.getLogger(__name__)
type Profile = Literal["fast", "medium", "accurate"]
PROFILES: list[Profile] = ["fast", "medium", "accurate"]


def _row(sample_id: str, label: str, speaker: str | None, split: SplitName | None) -> Utterance:
    corpus = sample_id.split(":")[0]
    return Utterance(
        1,
        sample_id,
        corpus,
        Path(f"{sample_id}.wav"),
        label,
        speaker_id=speaker,
        split=split,
        language="es" if corpus == "mesd" else "en",
    )


def _ordinary(splits: dict[int, SplitName | None]) -> list[Utterance]:
    return [
        _row(f"ravdess:{speaker}-{label}-{take}", label, f"ravdess:{speaker}", split)
        for speaker, split in splits.items()
        for label in ("happy", "sad")
        for take in range(2)
    ]


def _settings(profile: Profile) -> AppConfig:
    return apply_cli_profile_override(reload_settings(), profile)


def _ids(rows: list[Utterance]) -> set[str]:
    return {row.sample_id for row in rows}


@pytest.fixture(autouse=True)
def _opted_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SER_TRAIN_ON_TEST_ONLY_DATASETS", "true")


@pytest.mark.parametrize("profile", PROFILES)
def test_dev_marked_rows_stay_dev_when_ordinary_rows_need_assignment(profile: Profile) -> None:
    holdouts = [_row(f"mesd:{i}", ("happy", "sad")[i % 2], None, "dev") for i in range(6)]
    samples = _ordinary(dict.fromkeys(range(8))) + holdouts
    settings = _settings(profile)

    train, dev, test, _ = split_utterances_three_way(
        samples=samples, settings=settings, logger=_LOGGER
    )
    pool, held_out, _ = split_utterances(samples=samples, settings=settings, logger=_LOGGER)

    assert _ids(holdouts) <= _ids(dev)
    assert not _ids(holdouts) & (_ids(train) | _ids(test))
    assert _ids(holdouts) <= _ids(pool)
    assert not _ids(holdouts) & _ids(held_out)


@pytest.mark.parametrize("profile", PROFILES)
def test_a_complete_manifest_whose_only_train_rows_are_opted_in_keeps_its_partition(
    profile: Profile,
) -> None:
    forced = [_row(f"mesd:{i}", ("happy", "sad")[i % 2], None, "test") for i in range(6)]
    ordinary = _ordinary({0: "dev", 1: "dev", 2: "test", 3: "test"})
    samples = ordinary + forced
    settings = _settings(profile)

    train, dev, test, metadata = split_utterances_three_way(
        samples=samples, settings=settings, logger=_LOGGER
    )
    pool, held_out, _ = split_utterances(samples=samples, settings=settings, logger=_LOGGER)

    assert _ids(train) == _ids(forced)
    assert _ids(dev) == {row.sample_id for row in ordinary if row.split == "dev"}
    assert _ids(test) == {row.sample_id for row in ordinary if row.split == "test"}
    assert metadata.split_strategy == "manifest_three_way_split"
    assert _ids(pool) == _ids(train) | _ids(dev)
    assert _ids(held_out) == _ids(test)
