"""Datasets the training loader keeps out unless training on them is opted in."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Final

from ser._internal.data.catalog.public_datasets import MESD_CORPUS_ID
from ser._internal.data.manifest import Utterance

TEST_ONLY_CORPUS_IDS: Final[frozenset[str]] = frozenset({MESD_CORPUS_ID})
TRAIN_ON_TEST_ONLY_DATASETS_ENV: Final = "SER_TRAIN_ON_TEST_ONLY_DATASETS"


def train_on_test_only_datasets() -> bool:
    """Whether ``SER_TRAIN_ON_TEST_ONLY_DATASETS`` opts training into test-only datasets."""
    value = os.getenv(TRAIN_ON_TEST_ONLY_DATASETS_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def test_only_marker(corpora: Iterable[str]) -> dict[str, list[str]]:
    """Training-report entry naming the fitted test-only datasets; empty without the opt-in."""
    if not train_on_test_only_datasets():
        return {}
    return {"test_only_datasets_in_training": sorted(TEST_ONLY_CORPUS_IDS.intersection(corpora))}


def split_off_opted_in_rows(
    samples: Sequence[Utterance],
) -> tuple[list[Utterance], list[Utterance]]:
    """Separates the opted-in test-only rows that always train from the rows to split.

    A test-only dataset has no speaker identity, so with the opt-in its rows go to train
    whole instead of being spread over partitions. Rows a caller marked ``dev`` stay with
    the rows to split, as an explicit calibration holdout.
    """
    if not train_on_test_only_datasets():
        return [], list(samples)
    forced = [s for s in samples if s.corpus in TEST_ONLY_CORPUS_IDS and s.split != "dev"]
    kept = [s for s in samples if not (s.corpus in TEST_ONLY_CORPUS_IDS and s.split != "dev")]
    return forced, kept


def opted_in_group(sample: Utterance) -> str | None:
    """Split group of an opted-in test-only row without speaker identity: its dataset and voice type."""
    if sample.corpus not in TEST_ONLY_CORPUS_IDS or not train_on_test_only_datasets():
        return None
    return f"{sample.corpus}:{sample.voice_type}" if sample.voice_type else sample.corpus
