"""Dataset flags, required datasets and per-language aggregation (protocol 8.4).

Everything here is decided from the bundle alone, so it is the same for every model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

from ser._internal.bench.bundle import LoadedBundle
from ser._internal.bench.contracts import DatasetFlag, LanguageFlag, ResamplingUnit
from ser._internal.bench.errors import NOT_IMPLEMENTED


def reference_labels(bundle: LoadedBundle, dataset: str) -> tuple[str, ...]:
    """``K*_d = S_d ∩ ser-8-v1``, reduced to labels with a test row."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def resampling_unit(bundle: LoadedBundle, dataset: str) -> ResamplingUnit:
    """``speaker_group`` if the dataset has speaker identity, else ``row`` (5.4, 8.3)."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def resampling_units(bundle: LoadedBundle, dataset: str) -> tuple[tuple[str, ...], ...]:
    """The fixed draw population of protocol 8.3, the same for every model.

    One unit per speaker group (or per row without speaker identity) of every
    ``split == "test"`` ledger row of ``dataset``, whatever its label: a unit whose rows
    all have a null label or a label outside a model's ``K`` stays in the population.
    Each unit is its ``sample_id`` values in code-point order; units are in code-point
    order of group id (or of ``sample_id`` for row units). Filtering by ``K`` happens
    inside each drawn unit; a resample whose drawn units hold no row of ``K`` has no
    value and makes the interval ``ci_undefined``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def dataset_flags(
    bundle: LoadedBundle, source_in_training: frozenset[str]
) -> Mapping[str, tuple[DatasetFlag, ...]]:
    """Per scored dataset, in code-point order: ``ci_utterance_unit``,
    ``degenerate_label_set`` (``|K*_d| ≤ 1``), ``identity_unresolved``,
    ``source_in_training`` (A7) and ``underpowered`` (fewer than 5 units)."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def required_datasets(
    bundle: LoadedBundle, language: str, flags: Mapping[str, tuple[DatasetFlag, ...]]
) -> tuple[str, ...]:
    """``D_ℓ``: train/dev/test or test-only datasets of ``language`` with none of the
    section-1 dataset flags (``identity_unresolved``, ``degenerate_label_set``,
    ``source_in_training``). ``ci_utterance_unit`` and ``underpowered`` do not remove a
    dataset."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def language_interval_block(bundle: LoadedBundle, datasets: Sequence[str]) -> LanguageFlag | None:
    """``ci_unavailable_shared_groups`` if a group is in two datasets' test partitions,
    else ``ci_mixed_units`` if units mix, else ``None``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def mean_or_none(values: Sequence[Fraction | None]) -> Fraction | None:
    """Mean of ``values``; ``None`` if empty or any value is ``None`` (8.5)."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "dataset_flags",
    "language_interval_block",
    "mean_or_none",
    "reference_labels",
    "required_datasets",
    "resampling_unit",
    "resampling_units",
]
