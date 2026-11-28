"""Pure functions over sample ids, the identity ledger and the split ledger.

Nothing here reads a file. The harness uses these functions to check a bundle (it never
re-derives the split assignment of protocol 5.3; the bundle builder does, with the same
functions, so both sides agree by construction).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ser._internal.bench.contracts import IdentityLedgerEntry, SplitLedgerEntry
from ser._internal.bench.errors import NOT_IMPLEMENTED

type RowKey = tuple[str, str]
"""``(dataset, sample_id)``: the sort key and identity of a row in every file."""


@dataclass(frozen=True, slots=True)
class SampleIdParts:
    """A parsed ``sample_id`` of protocol 2.1."""

    dataset: str
    path: str | None
    start: int | None
    end: int | None
    source_index: int | None


@dataclass(frozen=True, slots=True)
class SplitCounts:
    train: int
    dev: int
    test: int


def parse_sample_id(sample_id: str) -> SampleIdParts:
    """Splits ``<dataset>:<path>[#<start>-<end>]`` or ``<dataset>!<n>``.

    Raises:
        ValueError: The id matches neither form, ``<path>`` is not NFC, has a leading
            ``./`` or ``/``, or a number has a leading zero.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def speaker_groups(entries: Iterable[IdentityLedgerEntry]) -> dict[RowKey, str | None]:
    """Group id of every ``row`` entry: the smallest node of its connected component.

    Edges join each row to its nodes and each ``alias`` pair of nodes (protocol 5.2).
    Excluded rows contribute edges like any other. A row with no node maps to ``None``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def unresolved_datasets(entries: Iterable[IdentityLedgerEntry]) -> frozenset[str]:
    """Datasets that appear in a ``pair`` entry with status ``unresolved``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def unresolved_pair_count(entries: Iterable[IdentityLedgerEntry]) -> int:
    """Number of ``pair`` entries with status ``unresolved`` (audit line 6)."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def generated_split_counts(n: int) -> SplitCounts:
    """``n_dev = n_test = max(1, R(0.2·n))`` with ``R`` half to even; ``n ≥ 3``.

    ``generated_split_counts(4) == SplitCounts(2, 1, 1)``;
    ``generated_split_counts(24) == SplitCounts(14, 5, 5)``;
    ``generated_split_counts(91) == SplitCounts(55, 18, 18)``.

    Raises:
        ValueError: ``n < 3`` (those rows are ``too_few_speaker_groups``).
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def generated_split_order(dataset: str, group_ids: Iterable[str]) -> tuple[str, ...]:
    """Group ids ordered by SHA-256 of ``"17:" + dataset + ":" + group_id``, ascending."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def serialise_split_ledger(entries: Iterable[SplitLedgerEntry]) -> bytes:
    """The ledger file of protocol 5.5: canonical lines sorted by ``(dataset, sample_id)``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def serialise_identity_ledger(entries: Iterable[IdentityLedgerEntry]) -> bytes:
    """The identity ledger file: canonical lines sorted by their own bytes, ascending.

    Within an entry, ``nodes`` and ``datasets`` are in code-point order.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def groups_by_split(entries: Sequence[SplitLedgerEntry]) -> Mapping[str, frozenset[str]]:
    """Non-null speaker groups of each of ``train``, ``dev``, ``test`` (audit check A3)."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "RowKey",
    "SampleIdParts",
    "SplitCounts",
    "generated_split_counts",
    "generated_split_order",
    "groups_by_split",
    "parse_sample_id",
    "serialise_identity_ledger",
    "serialise_split_ledger",
    "speaker_groups",
    "unresolved_datasets",
    "unresolved_pair_count",
]
