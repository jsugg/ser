"""Pure functions over sample ids, the identity ledger and the split ledger.

Nothing here reads a file. The harness uses these functions to check a bundle (it never
re-derives the split assignment of protocol 5.3; the bundle builder does, with the same
functions, so both sides agree by construction).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ser._internal.bench.contracts import (
    BundleRow,
    DatasetCard,
    IdentityLedgerEntry,
    SplitLedgerEntry,
)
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
class ListingRecord:
    """One line of ``listings/<dataset>.txt``: one source row at the pinned revision."""

    path: bytes
    """The source file's path bytes relative to the dataset root."""
    bounds: bytes | None
    """The bytes of the source's bound record for a segment row; ``None`` for a
    whole-file row."""


@dataclass(frozen=True, slots=True)
class SplitCounts:
    train: int
    dev: int
    test: int


def parse_sample_id(sample_id: str) -> SampleIdParts:
    """Splits ``<dataset>:<path>[#<start>-<end>]`` or ``<dataset>!<n>``.

    A ``<path>`` is NFC, relative, ``/``-separated, and has no empty, ``.`` or ``..``
    component, no ``#``, no ``\\`` and no control character (U+0000 to U+001F, U+007F);
    a source whose path breaks any of these gets the ``!<n>`` form. ``<n>``, ``<start>``
    and ``<end>`` are decimal without leading zeros; ``start < end`` is not checked here.

    Raises:
        ValueError: The id matches neither form or breaks a rule above.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def parse_listing(data: bytes) -> tuple[ListingRecord, ...]:
    """Reads a source listing (ADR 0003, decision 1); not JSON.

    Every line is ``<path> TAB <bounds> LF``. ``<path>`` is the lowercase hexadecimal of
    the path bytes, non-empty. ``<bounds>`` is ``-`` for a whole-file row, else the
    lowercase hexadecimal of the source's bound record bytes, non-empty. There is one
    line per source row, so a file with several segment rows has several lines. Lines
    are in ascending order of their bytes; equal lines are allowed, each a distinct
    source row. The zero-based line index is ``<n>`` of ``<dataset>!<n>``. An empty
    listing has no line.

    Raises:
        ValueError: Any other byte or field count, odd-length or uppercase hex, a last
            line without LF, or lines out of order.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def listing_sample_id(dataset: str, record: ListingRecord) -> str | None:
    """``<dataset>:<path>[#<start>-<end>]`` for ``record``, or ``None`` if it cannot be written.

    ``None`` (the row is ``<dataset>!<n>``, protocol 2.1) when the path bytes are not
    strict UTF-8 or the decoded path breaks a path rule of ``parse_sample_id``, or when
    the bounds are not ASCII ``<start>-<end>`` with both decimal and without leading
    zeros. ``start < end`` is not checked: the id does not validate bounds (2.1), the
    builder's decode does (``decode_invalid``).
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def speaker_groups(entries: Iterable[IdentityLedgerEntry]) -> dict[RowKey, str | None]:
    """Group id of every ``row`` entry: the smallest node of its connected component.

    Edges join each row to its nodes and each ``alias`` pair of nodes (protocol 5.2).
    Excluded rows contribute edges like any other. A row with no node maps to ``None``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def check_identity_ledger(
    entries: Sequence[IdentityLedgerEntry],
    rows: Sequence[BundleRow],
    split_rows: Sequence[SplitLedgerEntry],
    speaker_identity: Mapping[str, bool],
    cards: Mapping[str, DatasetCard],
) -> None:
    """Load check L7 of ADR 0003, decision 1: structure, then groups.

    Structure:

    1. the ``row`` entries are exactly the manifest's ``rows``, one each, by
       ``(dataset, sample_id)`` (a split-ledger row missing or extra is A2's, not this
       check's);
    2. every node is ``<dataset>:speaker:<id>``, ``<dataset>:session:<id>`` or
       ``source:<collection>/<recording>``, where ``<id>`` and ``<recording>`` are
       non-empty and hold no whitespace or control character; a row's ``<dataset>:``
       nodes name its own dataset, and its ``source:`` nodes a collection of its
       dataset card's ``source_collections``; ``nodes`` are sorted and unique;
    3. an ``alias`` joins two distinct nodes, its ``card`` is a bundle dataset, and the
       pair is listed in that card's ``same_identity``; every ``same_identity`` pair of
       every card has exactly one ``alias`` entry citing that card;
    4. exactly one ``pair`` entry for each unordered pair of datasets whose cards list
       each other in ``may_share`` (L4 made that symmetric), with those ``shares``, and
       none for any other pair. ``status`` is the builder's: the harness cannot see
       which shared nodes exist, so it does not re-derive ``resolved``.

    Groups: every ``split_rows`` entry that has a ``row`` entry has ``speaker_group``
    equal to ``speaker_groups`` of it, excluded rows included; a dataset with ``speaker_identity`` false has no
    ``<dataset>:speaker:`` node on any row. Session and source nodes are allowed there
    and join components as usual; such a dataset still resamples rows and reports
    ``n_speakers`` null, because those follow the manifest's ``speaker_identity``, not
    the graph.

    Raises:
        BundleError: ``bundle_invalid`` with ``check`` ``"L7"``.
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
    "ListingRecord",
    "RowKey",
    "SampleIdParts",
    "SplitCounts",
    "check_identity_ledger",
    "generated_split_counts",
    "generated_split_order",
    "groups_by_split",
    "listing_sample_id",
    "parse_listing",
    "parse_sample_id",
    "serialise_identity_ledger",
    "serialise_split_ledger",
    "speaker_groups",
    "unresolved_datasets",
    "unresolved_pair_count",
]
