"""Pure functions over sample ids, the identity ledger and the split ledger.

Nothing here reads a file. The harness uses these functions to check a bundle (it never
re-derives the split assignment of protocol 5.3; the bundle builder does, with the same
functions, so both sides agree by construction).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ser._internal.bench.canonical_json import dumps_line
from ser._internal.bench.contracts import (
    SPLIT_SEED,
    BundleRow,
    DatasetCard,
    IdentityLedgerEntry,
    SplitLedgerEntry,
)
from ser._internal.bench.errors import BundleError
from ser._internal.bench.files import path_ok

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

    A ``<path>`` meets ``files.path_ok`` (the one lexical path rule) and has no ``#``;
    a source whose path breaks either gets the ``!<n>`` form. ``<n>``, ``<start>``
    and ``<end>`` are decimal without leading zeros; ``start < end`` is not checked here.

    Raises:
        ValueError: The id matches neither form or breaks a rule above.
    """
    match = _SAMPLE_ID.fullmatch(sample_id)
    if match is None:
        raise ValueError("sample_id matches neither form")
    dataset, path, start, end, index = match.groups()
    if index is not None:
        return SampleIdParts(dataset, None, None, None, int(index))
    if not _path_ok(path):
        raise ValueError("sample_id path breaks a path rule")
    return SampleIdParts(
        dataset,
        path,
        None if start is None else int(start),
        None if end is None else int(end),
        None,
    )


def parse_listing(data: bytes) -> tuple[ListingRecord, ...]:
    """Reads a source listing (ADR 0003, decision 1); not JSON.

    Every line is ``<path> TAB <bounds> LF``. ``<path>`` is the lowercase hexadecimal of
    the path bytes, non-empty. ``<bounds>`` is ``-`` for a whole-file row, else the
    lowercase hexadecimal of the source's bound record bytes, empty for an empty record
    (whose row is ``<dataset>!<n>``). There is one
    line per source row, so a file with several segment rows has several lines. Lines
    are in ascending order of their bytes; equal lines are allowed, each a distinct
    source row. The zero-based line index is ``<n>`` of ``<dataset>!<n>``. An empty
    listing has no line.

    Raises:
        ValueError: Any other byte or field count, odd-length or uppercase hex, a last
            line without LF, or lines out of order.
    """
    if data and not data.endswith(b"\n"):
        raise ValueError("listing does not end with LF")
    lines = data.split(b"\n")[:-1] if data else []
    records = []
    previous: bytes | None = None
    for line in lines:
        if previous is not None and line + b"\n" < previous + b"\n":
            raise ValueError("listing lines are out of order")
        previous = line
        fields = line.split(b"\t")
        if len(fields) != 2 or not fields[0] or not _HEX.fullmatch(fields[0]):
            raise ValueError("malformed listing line")
        if fields[1] == b"-":
            bounds = None
        elif _HEX.fullmatch(fields[1]):
            bounds = bytes.fromhex(fields[1].decode("ascii"))
        else:
            raise ValueError("malformed listing line")
        records.append(ListingRecord(bytes.fromhex(fields[0].decode("ascii")), bounds))
    return tuple(records)


def listing_sample_id(dataset: str, record: ListingRecord) -> str | None:
    """``<dataset>:<path>[#<start>-<end>]`` for ``record``, or ``None`` if it cannot be written.

    ``None`` (the row is ``<dataset>!<n>``, protocol 2.1) when the path bytes are not
    strict UTF-8 or the decoded path breaks a path rule of ``parse_sample_id``, or when
    the bounds are not ASCII ``<start>-<end>`` with both decimal and without leading
    zeros. ``start < end`` is not checked: the id does not validate bounds (2.1), the
    builder's decode does (``decode_invalid``).
    """
    try:
        path = record.path.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None
    if not _path_ok(path):
        return None
    if record.bounds is None:
        return f"{dataset}:{path}"
    match = _BOUNDS.fullmatch(record.bounds)
    if match is None:
        return None
    return f"{dataset}:{path}#{match.group(1).decode()}-{match.group(2).decode()}"


def node_groups(entries: Iterable[IdentityLedgerEntry]) -> dict[str, str]:
    """Group id of every identity node: the smallest node of its connected component.

    Edges join each row to its nodes and each ``alias`` pair of nodes (protocol 5.2).
    Excluded rows contribute edges like any other.
    """
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for entry in entries:
        if entry["kind"] == "row":
            nodes: Sequence[str] = entry["nodes"]
        elif entry["kind"] == "alias":
            nodes = entry["nodes"]
        else:
            continue
        for node in nodes:
            find(node)
        for a, b in zip(nodes, nodes[1:], strict=False):
            union(a, b)
    return {node: find(node) for node in list(parent)}


def speaker_groups(entries: Iterable[IdentityLedgerEntry]) -> dict[RowKey, str | None]:
    """Group id of every ``row`` entry: that of its nodes (``node_groups``).

    A row with no node maps to ``None``.
    """
    entries = tuple(entries)
    groups = node_groups(entries)
    return {
        (r["dataset"], r["sample_id"]): groups[r["nodes"][0]] if r["nodes"] else None
        for r in entries
        if r["kind"] == "row"
    }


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
    _check_structure(entries, rows, cards)
    groups = speaker_groups(entries)
    for split_row in split_rows:
        key = (split_row["dataset"], split_row["sample_id"])
        if key in groups and split_row["speaker_group"] != groups[key]:
            raise _invalid("a speaker_group is not the smallest node of its component")
    for entry in entries:
        if entry["kind"] == "row" and not speaker_identity.get(entry["dataset"], True):
            prefix = f"{entry['dataset']}:speaker:"
            if any(node.startswith(prefix) for node in entry["nodes"]):
                raise _invalid("a speaker node in a dataset without speaker identity")


def unresolved_datasets(entries: Iterable[IdentityLedgerEntry]) -> frozenset[str]:
    """Datasets that appear in a ``pair`` entry with status ``unresolved``."""
    return frozenset(
        dataset
        for entry in entries
        if entry["kind"] == "pair" and entry["status"] == "unresolved"
        for dataset in entry["datasets"]
    )


def unresolved_pair_count(entries: Iterable[IdentityLedgerEntry]) -> int:
    """Number of ``pair`` entries with status ``unresolved`` (audit line 6)."""
    return sum(1 for e in entries if e["kind"] == "pair" and e["status"] == "unresolved")


def generated_split_counts(n: int) -> SplitCounts:
    """``n_dev = n_test = max(1, R(0.2·n))`` with ``R`` half to even; ``n ≥ 3``.

    ``generated_split_counts(4) == SplitCounts(2, 1, 1)``;
    ``generated_split_counts(24) == SplitCounts(14, 5, 5)``;
    ``generated_split_counts(91) == SplitCounts(55, 18, 18)``.

    Raises:
        ValueError: ``n < 3`` (those rows are ``too_few_speaker_groups``).
    """
    if n < 3:
        raise ValueError("fewer than three groups cannot be split")
    held = max(1, round(Fraction(n, 5)))
    return SplitCounts(n - 2 * held, held, held)


def generated_split_order(dataset: str, group_ids: Iterable[str]) -> tuple[str, ...]:
    """Group ids ordered by SHA-256 of ``"17:" + dataset + ":" + group_id``, ascending."""

    def key(group_id: str) -> str:
        return hashlib.sha256(f"{SPLIT_SEED}:{dataset}:{group_id}".encode()).hexdigest()

    return tuple(sorted(group_ids, key=key))


def serialise_split_ledger(entries: Iterable[SplitLedgerEntry]) -> bytes:
    """The ledger file of protocol 5.5: canonical lines sorted by ``(dataset, sample_id)``."""
    ordered = sorted(entries, key=lambda e: (e["dataset"], e["sample_id"]))
    return b"".join(dumps_line(e) for e in ordered)


def serialise_identity_ledger(entries: Iterable[IdentityLedgerEntry]) -> bytes:
    """The identity ledger file: canonical lines sorted by their own bytes, ascending.

    Within an entry, ``nodes``, ``datasets`` and ``shares`` are in code-point order.
    """
    lines = []
    for entry in entries:
        copy: dict[str, object] = dict(entry)
        for field in ("nodes", "datasets", "shares"):
            if field in copy:
                copy[field] = sorted(copy[field])  # type: ignore[call-overload]
        lines.append(dumps_line(copy))
    return b"".join(sorted(lines))


def groups_by_split(entries: Sequence[SplitLedgerEntry]) -> Mapping[str, frozenset[str]]:
    """Non-null speaker groups of each of ``train``, ``dev``, ``test`` (audit check A3)."""
    groups: dict[str, set[str]] = {"train": set(), "dev": set(), "test": set()}
    for entry in entries:
        group = entry["speaker_group"]
        if entry["split"] in groups and group is not None:
            groups[entry["split"]].add(group)
    return {split: frozenset(found) for split, found in groups.items()}


_SAMPLE_ID = re.compile(
    r"([a-z0-9][a-z0-9-]*)(?::([^#]+)(?:#(0|[1-9][0-9]*)-(0|[1-9][0-9]*))?|!(0|[1-9][0-9]*))"
)
_BOUNDS = re.compile(rb"(0|[1-9][0-9]*)-(0|[1-9][0-9]*)")
_HEX = re.compile(rb"(?:[0-9a-f]{2})*")
_DATASET_NODE = re.compile(r"([a-z0-9][a-z0-9-]*):(speaker|session):(.+)")


def _is_control(char: str) -> bool:
    return char < "\x20" or char == "\x7f"


def _path_ok(path: str) -> bool:
    return path_ok(path) and "#" not in path


def _invalid(message: str) -> BundleError:
    return BundleError("bundle_invalid", "L7", message)


def _name_ok(text: str) -> bool:
    return bool(text) and not any(c.isspace() or _is_control(c) for c in text)


def _node_ok(node: str, dataset: str | None, collections: Sequence[str] | None) -> bool:
    """``dataset`` and ``collections`` bind a row's nodes to its own dataset and card."""
    match = _DATASET_NODE.fullmatch(node)
    if match is not None:
        return _name_ok(match.group(3)) and dataset in (None, match.group(1))
    if not node.startswith("source:"):
        return False
    collection, slash, recording = node[len("source:") :].partition("/")
    if not slash or not _name_ok(collection) or not _name_ok(recording):
        return False
    return collections is None or collection in collections


def _nodes_ok(nodes: Sequence[str], dataset: str | None, collections: Sequence[str] | None) -> bool:
    return list(nodes) == sorted(set(nodes)) and all(
        _node_ok(n, dataset, collections) for n in nodes
    )


def _check_structure(
    entries: Sequence[IdentityLedgerEntry],
    rows: Sequence[BundleRow],
    cards: Mapping[str, DatasetCard],
) -> None:
    expected = {(r["dataset"], r["sample_id"]) for r in rows}
    seen: set[tuple[str, str]] = set()
    aliases: dict[str, list[tuple[str, ...]]] = {}
    pairs: dict[tuple[str, ...], list[list[str]]] = {}
    for entry in entries:
        if entry["kind"] == "row":
            key = (entry["dataset"], entry["sample_id"])
            if key not in expected or key in seen:
                raise _invalid("row entries are not the manifest's rows")
            seen.add(key)
            card = cards.get(entry["dataset"])
            collections = [] if card is None else card["source_collections"]
            if not _nodes_ok(entry["nodes"], entry["dataset"], collections):
                raise _invalid("a row entry has a malformed node list")
        elif entry["kind"] == "alias":
            nodes = entry["nodes"]
            if len(nodes) != 2 or not _nodes_ok(nodes, None, None):
                raise _invalid("an alias does not join two distinct nodes")
            if entry["card"] not in cards:
                raise _invalid("an alias cites a card outside the bundle")
            aliases.setdefault(entry["card"], []).append(tuple(nodes))
        else:
            pairs.setdefault(tuple(sorted(entry["datasets"])), []).append(sorted(entry["shares"]))
    if seen != expected:
        raise _invalid("row entries are not the manifest's rows")
    for dataset, card in cards.items():
        stated = sorted(tuple(sorted(pair)) for pair in card["same_identity"])
        if sorted(aliases.get(dataset, [])) != stated:
            raise _invalid("aliases are not the cards' same_identity statements")
    wanted: dict[tuple[str, ...], list[str]] = {}
    for dataset, card in cards.items():
        for share in card["may_share"]:
            other = cards.get(share["dataset"])
            if other is not None and any(s["dataset"] == dataset for s in other["may_share"]):
                wanted[tuple(sorted((dataset, share["dataset"])))] = sorted(share["shares"])
    if set(pairs) != set(wanted):
        raise _invalid("pair entries are not the cards' may_share pairs")
    for pair_key, found in pairs.items():
        if found != [wanted[pair_key]]:
            raise _invalid("pair entries are not the cards' may_share pairs")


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
    "node_groups",
    "parse_listing",
    "parse_sample_id",
    "serialise_identity_ledger",
    "serialise_split_ledger",
    "speaker_groups",
    "unresolved_datasets",
    "unresolved_pair_count",
]
