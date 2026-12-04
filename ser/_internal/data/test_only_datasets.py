"""Datasets the training loader keeps out unless training on them is opted in."""

from __future__ import annotations

import os
from typing import Final

from ser._internal.data.catalog.public_datasets import MESD_CORPUS_ID

TEST_ONLY_CORPUS_IDS: Final[frozenset[str]] = frozenset({MESD_CORPUS_ID})
TRAIN_ON_TEST_ONLY_DATASETS_ENV: Final = "SER_TRAIN_ON_TEST_ONLY_DATASETS"


def train_on_test_only_datasets() -> bool:
    """Whether ``SER_TRAIN_ON_TEST_ONLY_DATASETS`` opts training into test-only datasets."""
    value = os.getenv(TRAIN_ON_TEST_ONLY_DATASETS_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}
