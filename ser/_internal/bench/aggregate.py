"""Dataset flags, required datasets and per-language aggregation (protocol 8.4).

Everything here is decided from the bundle alone, so it is the same for every model.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Final

from ser._internal.bench.bundle import LoadedBundle
from ser._internal.bench.contracts import (
    REFERENCE_LABELS,
    BundleDataset,
    DatasetFlag,
    LanguageFlag,
    ResamplingUnit,
    SplitLedgerEntry,
)
from ser._internal.bench.errors import BundleError
from ser._internal.bench.scoring import scored_labels

_DESCRIPTIVE_ONLY: Final = frozenset(
    {"identity_unresolved", "degenerate_label_set", "source_in_training"}
)


def _dataset(bundle: LoadedBundle, dataset: str) -> BundleDataset:
    for entry in bundle.manifest["datasets"]:
        if entry["id"] == dataset:
            return entry
    raise KeyError(dataset)


def _test_rows(bundle: LoadedBundle, datasets: set[str]) -> Iterator[SplitLedgerEntry]:
    return (
        row for row in bundle.split_ledger if row["split"] == "test" and row["dataset"] in datasets
    )


def reference_labels(bundle: LoadedBundle, dataset: str) -> tuple[str, ...]:
    """``K*_d = S_d ∩ ser-8-v1``, reduced to labels with a test row."""
    label_set_id = _dataset(bundle, dataset)["label_set_id"]
    if label_set_id is None:
        return ()
    test_labels = (
        label for row in _test_rows(bundle, {dataset}) if (label := row["label"]) is not None
    )
    return scored_labels(bundle.manifest["label_sets"][label_set_id], REFERENCE_LABELS, test_labels)


def resampling_unit(bundle: LoadedBundle, dataset: str) -> ResamplingUnit:
    """``speaker_group`` if the dataset has speaker identity, else ``row`` (5.4, 8.3)."""
    return "speaker_group" if _dataset(bundle, dataset)["speaker_identity"] else "row"


def resampling_units(bundle: LoadedBundle, dataset: str) -> tuple[tuple[str, ...], ...]:
    """The fixed draw population of protocol 8.3, the same for every model.

    One unit per speaker group (or per row without speaker identity) of every
    ``split == "test"`` ledger row of ``dataset``. A null label in the test split is
    invalid; a unit with labels outside a model's ``K`` stays in the population.
    Each unit is its ``sample_id`` values in code-point order; units are in code-point
    order of group id (or of ``sample_id`` for row units). Filtering by ``K`` happens
    inside each drawn unit; a resample whose drawn units hold no row of ``K`` has no
    value and makes the interval ``ci_undefined``.
    """
    rows = tuple(_test_rows(bundle, {dataset}))
    if any(row["label"] is None for row in rows):
        raise BundleError("bundle_invalid", "L8", "label_not_scored") from None
    if resampling_unit(bundle, dataset) == "row":
        return tuple((sample_id,) for sample_id in sorted(row["sample_id"] for row in rows))
    groups: defaultdict[str, list[str]] = defaultdict(list)
    for row in rows:
        if (group := row["speaker_group"]) is not None:
            groups[group].append(row["sample_id"])
    return tuple(tuple(sorted(groups[group])) for group in sorted(groups))


def dataset_flags(
    bundle: LoadedBundle, source_in_training: frozenset[str]
) -> Mapping[str, tuple[DatasetFlag, ...]]:
    """Per scored dataset, in code-point order: ``ci_utterance_unit``,
    ``degenerate_label_set`` (``|K*_d| ≤ 1``), ``identity_unresolved``,
    ``source_in_training`` (A7) and ``underpowered`` (fewer than 5 units)."""
    unresolved = {
        dataset
        for entry in bundle.identity_ledger
        if entry["kind"] == "pair" and entry["status"] == "unresolved"
        for dataset in entry["datasets"]
    }
    flags: dict[str, tuple[DatasetFlag, ...]] = {}
    for entry in sorted(bundle.manifest["datasets"], key=lambda item: item["id"]):
        if entry["role"] == "training_only":
            continue
        dataset = entry["id"]
        result: list[DatasetFlag] = []
        if resampling_unit(bundle, dataset) == "row":
            result.append("ci_utterance_unit")
        if len(reference_labels(bundle, dataset)) <= 1:
            result.append("degenerate_label_set")
        if dataset in unresolved:
            result.append("identity_unresolved")
        if dataset in source_in_training:
            result.append("source_in_training")
        if len(resampling_units(bundle, dataset)) < 5:
            result.append("underpowered")
        flags[dataset] = tuple(result)
    return flags


def required_datasets(
    bundle: LoadedBundle, language: str, flags: Mapping[str, tuple[DatasetFlag, ...]]
) -> tuple[str, ...]:
    """``D_ℓ``: train/dev/test or test-only datasets of ``language`` with none of the
    section-1 dataset flags (``identity_unresolved``, ``degenerate_label_set``,
    ``source_in_training``). ``ci_utterance_unit`` and ``underpowered`` do not remove a
    dataset."""
    return tuple(
        sorted(
            entry["id"]
            for entry in bundle.manifest["datasets"]
            if entry["role"] != "training_only"
            and entry["language"] == language
            and _DESCRIPTIVE_ONLY.isdisjoint(flags[entry["id"]])
        )
    )


def language_interval_block(
    bundle: LoadedBundle, datasets: Sequence[str]
) -> tuple[LanguageFlag, ...]:
    """All reasons the language intervals are null under 8.4, in code-point order."""
    flags: list[LanguageFlag] = []
    if len({resampling_unit(bundle, dataset) for dataset in datasets}) > 1:
        flags.append("ci_mixed_units")
    seen: dict[str, str] = {}
    for row in _test_rows(bundle, set(datasets)):
        group = row["speaker_group"]
        dataset = row["dataset"]
        if group is not None and seen.setdefault(group, dataset) != dataset:
            flags.append("ci_unavailable_shared_groups")
            break
    return tuple(flags)


def mean_or_none(values: Sequence[Fraction | None]) -> Fraction | None:
    """Mean of ``values``; ``None`` if empty or any value is ``None`` (8.5)."""
    if not values:
        return None
    total = Fraction(0)
    for value in values:
        if value is None:
            return None
        total += value
    return total / len(values)


__all__ = [
    "dataset_flags",
    "language_interval_block",
    "mean_or_none",
    "reference_labels",
    "required_datasets",
    "resampling_unit",
    "resampling_units",
]
