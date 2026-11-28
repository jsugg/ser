"""Sample ids, identity graph and split helpers (protocol 2.1, 5.2, 5.3)."""

from __future__ import annotations

import pytest
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.contracts import IdentityLedgerEntry, SplitLedgerEntry
from ser._internal.bench.identity import (
    ListingRecord,
    SampleIdParts,
    generated_split_counts,
    groups_by_split,
    listing_sample_id,
    parse_listing,
    parse_sample_id,
    serialise_identity_ledger,
    speaker_groups,
    unresolved_datasets,
    unresolved_pair_count,
)


@PENDING
@pytest.mark.parametrize(
    ("sample_id", "parts"),
    [
        (
            "synth-alpha:s01/take-1.wav",
            SampleIdParts("synth-alpha", "s01/take-1.wav", None, None, None),
        ),
        (
            "synth-alpha:s01/long.wav#0-24000",
            SampleIdParts("synth-alpha", "s01/long.wav", 0, 24000, None),
        ),
        ("synth-alpha!7", SampleIdParts("synth-alpha", None, None, None, 7)),
    ],
)
def test_both_sample_id_forms_parse(sample_id: str, parts: SampleIdParts) -> None:
    assert parse_sample_id(sample_id) == parts


@PENDING
@pytest.mark.parametrize(
    "sample_id",
    [
        "synth-alpha",
        "synth-alpha:./a.wav",
        "synth-alpha:/a.wav",
        "synth-alpha:a.wav#01-2",
        "synth-alpha!07",
        "synth-alpha:a\nb.wav",
        "synth-alpha:a\\b.wav",
        "synth-alpha:a#b.wav",
        "synth-alpha:a//b.wav",
        "synth-alpha:a/./b.wav",
        "synth-alpha:a/../b.wav",
        "synth-alpha:cafe\u0301.wav",
        "synth-alpha:",
    ],
)
def test_malformed_sample_ids_are_refused(sample_id: str) -> None:
    with pytest.raises(ValueError):
        parse_sample_id(sample_id)


def _row(dataset: str, sample_id: str, *nodes: str) -> IdentityLedgerEntry:
    return {"kind": "row", "dataset": dataset, "sample_id": sample_id, "nodes": list(nodes)}


@PENDING
def test_groups_are_components_named_by_their_smallest_node() -> None:
    entries: list[IdentityLedgerEntry] = [
        _row("synth-alpha", "synth-alpha:a.wav", "synth-alpha:speaker:s01"),
        _row("synth-alpha", "synth-alpha:b.wav", "synth-alpha:speaker:s01", "source:synth-alpha/b"),
        _row("synth-beta", "synth-beta:x.wav", "synth-beta:speaker:k"),
        _row("synth-beta", "synth-beta:y.wav", "synth-beta:speaker:m"),
        {
            "kind": "alias",
            "card": "synth-beta",
            "nodes": ["synth-alpha:speaker:s01", "synth-beta:speaker:k"],
        },
        _row("synth-gamma", "synth-gamma:c/0001.wav"),
    ]
    groups = speaker_groups(entries)
    assert groups[("synth-alpha", "synth-alpha:a.wav")] == "source:synth-alpha/b"
    assert groups[("synth-beta", "synth-beta:x.wav")] == "source:synth-alpha/b"
    assert groups[("synth-beta", "synth-beta:y.wav")] == "synth-beta:speaker:m"
    assert groups[("synth-gamma", "synth-gamma:c/0001.wav")] is None


@PENDING
def test_unresolved_pairs_mark_both_datasets() -> None:
    entries: list[IdentityLedgerEntry] = [
        {
            "kind": "pair",
            "datasets": ["synth-alpha", "synth-beta"],
            "shares": ["speakers"],
            "status": "unresolved",
        },
        {
            "kind": "pair",
            "datasets": ["synth-alpha", "synth-gamma"],
            "shares": ["recordings"],
            "status": "resolved",
        },
    ]
    assert unresolved_datasets(entries) == frozenset({"synth-alpha", "synth-beta"})
    assert unresolved_pair_count(entries) == 1


@PENDING
def test_identity_ledger_lines_are_sorted_by_their_bytes() -> None:
    entries: list[IdentityLedgerEntry] = [
        _row("synth-beta", "synth-beta:x.wav", "synth-beta:speaker:k"),
        {
            "kind": "alias",
            "card": "synth-beta",
            "nodes": ["synth-beta:speaker:k", "synth-alpha:speaker:s01"],
        },
    ]
    assert serialise_identity_ledger(entries) == (
        b'{"card":"synth-beta","kind":"alias","nodes":["synth-alpha:speaker:s01","synth-beta:speaker:k"]}\n'
        b'{"dataset":"synth-beta","kind":"row","nodes":["synth-beta:speaker:k"],"sample_id":"synth-beta:x.wav"}\n'
    )


@PENDING
def test_fewer_than_three_groups_cannot_be_split() -> None:
    with pytest.raises(ValueError):
        generated_split_counts(2)


@PENDING
def test_groups_by_split_ignores_null_groups_and_excluded_rows() -> None:
    def entry(sample_id: str, group: str | None, split: str) -> SplitLedgerEntry:
        return {
            "audio_sha256": None,
            "dataset": "synth-alpha",
            "label": "angry",
            "language": "en",
            "reason": "assigned",
            "sample_id": sample_id,
            "speaker_group": group,
            "split": split,  # type: ignore[typeddict-item]
        }

    result = groups_by_split(
        [
            entry("a", "g1", "train"),
            entry("b", "g2", "test"),
            entry("c", None, "test"),
            entry("d", "g3", "excluded"),
        ]
    )
    assert result == {"train": frozenset({"g1"}), "dev": frozenset(), "test": frozenset({"g2"})}


def _line(path: bytes, bounds: bytes | None) -> bytes:
    return path.hex().encode() + b"\t" + (b"-" if bounds is None else bounds.hex().encode()) + b"\n"


@PENDING
def test_a_listing_has_one_record_per_source_row_even_when_paths_repeat() -> None:
    data = (
        _line(b"a.wav", None)
        + _line(b"b.wav", b"0-8000")
        + _line(b"b.wav", b"8000-")
        + _line(b"b.wav", b"8000-")
        + _line(b"b.wav", b"8000-16000")
    )
    assert parse_listing(data) == (
        ListingRecord(b"a.wav", None),
        ListingRecord(b"b.wav", b"0-8000"),
        ListingRecord(b"b.wav", b"8000-"),
        ListingRecord(b"b.wav", b"8000-"),
        ListingRecord(b"b.wav", b"8000-16000"),
    )
    assert parse_listing(b"") == ()


@PENDING
@pytest.mark.parametrize(
    "data",
    [
        _line(b"b.wav", None) + _line(b"a.wav", None),
        b"612E776176\t-\n",
        b"612e77617\t-\n",
        b"612e776176\t-",
        b"612e776176\n",
        b"612e776176\t\n",
        b"\t-\n",
        b'["a.wav"]\n',
    ],
    ids=[
        "unsorted",
        "uppercase",
        "odd-length",
        "no-final-lf",
        "no-bounds",
        "empty-bounds",
        "empty-path",
        "json",
    ],
)
def test_a_malformed_listing_is_refused(data: bytes) -> None:
    with pytest.raises(ValueError):
        parse_listing(data)


@PENDING
@pytest.mark.parametrize(
    ("record", "sample_id"),
    [
        (ListingRecord(b"s01/a.wav", None), "synth-alpha:s01/a.wav"),
        (ListingRecord(b"s01/a.wav", b"8000-16000"), "synth-alpha:s01/a.wav#8000-16000"),
        (ListingRecord(b"s01/a.wav", b"16000-8000"), "synth-alpha:s01/a.wav#16000-8000"),
        (ListingRecord(b"s01/a.wav", b"08000-16000"), None),
        (ListingRecord(b"s01/a.wav", b"8000-"), None),
        (ListingRecord(b"s01/a.wav", b"x-16000"), None),
        (ListingRecord(b"s01/a.wav", b"1.5-2"), None),
        (ListingRecord(b"s01/\xff.wav", None), None),
        (ListingRecord(b"s01/a#1.wav", None), None),
        (ListingRecord(b"../a.wav", None), None),
    ],
    ids=[
        "whole",
        "segment",
        "reversed-bounds",
        "leading-zero",
        "open-end",
        "not-a-number",
        "decimal",
        "not-utf8",
        "hash-in-path",
        "dot-dot",
    ],
)
def test_a_record_that_cannot_be_written_has_no_path_id(
    record: ListingRecord, sample_id: str | None
) -> None:
    assert listing_sample_id("synth-alpha", record) == sample_id
