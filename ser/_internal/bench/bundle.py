"""Reads a ``ser.bench.bundle/v1`` directory and refuses one that breaks the contract.

Load checks L1 to L9 (ADR 0003, decision 1) are structural: a bundle that passes them
is well formed, not necessarily leak-free. Audit checks A1 to A5 (``audit.py``) decide
that, and need the recomputed digests this module records rather than enforces.
"""

from __future__ import annotations

import bisect
import itertools
import re
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, cast

from ser._internal.bench.canonical_json import (
    InexactFloat,
    dumps_line,
    loads_strict,
    sha256_hex,
)
from ser._internal.bench.contracts import (
    ANALYSIS_CONFIG_INTEGER_RANGES,
    ANALYSIS_CONFIG_POSITIVE,
    ANALYSIS_CONFIG_SILENCE_MAX_DBFS,
    AUDIO_DIR,
    BENCHMARK_LANGUAGES,
    BUNDLE_MANIFEST_FILE,
    BUNDLE_ROWS_FILE,
    CARDS_DIR,
    IDENTITY_LEDGER_FILE,
    LISTINGS_DIR,
    NATIVE_PROBE_SECONDS,
    PROTOCOL_DOCUMENT_SHA256,
    PROTOCOL_ID,
    PROTOCOL_TIMEOUT_SECONDS,
    PROTOCOL_VERSION,
    RECORDS_DIR,
    REFERENCE_LABEL_SET_ID,
    REFERENCE_LABELS,
    SCHEMA_BUNDLE,
    SCHEMA_BUNDLE_ROWS,
    SCHEMA_DATASET_CARD,
    SCHEMA_IDENTITY_LEDGER,
    SCHEMA_QUALIFICATION_RECORD,
    SCHEMA_SPLIT_LEDGER,
    SOURCE_POLICY_SHA256,
    SPLIT_LEDGER_FILE,
    SYNTHETIC_DATASET_PREFIX,
    BundleDataset,
    BundleManifest,
    BundleRow,
    DatasetCard,
    DatasetRole,
    IdentityLedgerEntry,
    LedgerReason,
    QualificationRecord,
    SchemaId,
    Segment,
    Split,
    SplitLedgerEntry,
)
from ser._internal.bench.errors import (
    BenchErrorCode,
    BundleCheck,
    BundleError,
)
from ser._internal.bench.files import MAX_FILE_BYTES, read_regular_file
from ser._internal.bench.identity import (
    ListingRecord,
    SampleIdParts,
    check_identity_ledger,
    listing_sample_id,
    parse_listing,
    parse_sample_id,
    serialise_identity_ledger,
    serialise_split_ledger,
)
from ser._internal.bench.schemas import SchemaValidationError, json_equal, validate
from ser.runtime.contracts import (
    MAX_TIMEOUT_FLOOR_S,
    MAX_TIMEOUT_PER_AUDIO_SECOND,
    MAX_WORKER_START_TIMEOUT_S,
)

_EXCLUDED_ANY_ROLE: Final[frozenset[LedgerReason]] = frozenset(
    {
        "decode_invalid",
        "duplicate_conflicting_label",
        "duplicate_identity_conflict",
        "duplicate_same_label",
        "identity_quarantined",
    }
)

DISPOSITIONS: Final[Mapping[DatasetRole, Mapping[Split, frozenset[LedgerReason]]]] = {
    "train_dev_test": {
        "train": frozenset({"assigned", "native_speaker_disjoint_split"}),
        "dev": frozenset({"assigned", "native_speaker_disjoint_split"}),
        "test": frozenset({"assigned", "native_speaker_disjoint_split"}),
        "excluded": _EXCLUDED_ANY_ROLE
        | frozenset[LedgerReason](
            {"empty_partition", "label_not_scored", "no_speaker_identity", "too_few_speaker_groups"}
        ),
    },
    "test_only": {
        "test": frozenset({"assigned", "native_speaker_disjoint_split", "test_only_dataset"}),
        "excluded": _EXCLUDED_ANY_ROLE
        | frozenset[LedgerReason](
            {
                "empty_partition",
                "label_not_scored",
                "speaker_in_training_partition",
                "too_few_speaker_groups",
            }
        ),
    },
    "training_only": {
        "train": frozenset({"label_not_from_source", "training_only_dataset"}),
        "excluded": _EXCLUDED_ANY_ROLE,
    },
}
"""Load check L8: the ``(split, reason)`` pairs a ledger row of each dataset role may
carry. A split absent from a role's mapping is refused for that role (decision 1)."""


@dataclass(frozen=True, slots=True)
class DatasetRule:
    """What protocol section 3 allows a dataset id (load check L5)."""

    roles: frozenset[DatasetRole]
    """Roles the id may take in a bundle; empty for an id the protocol excludes or does
    not list."""
    qualification_required: bool
    """The id enters only through a qualification record (protocol 3, "Admission"), so
    ``qualification_record_sha256`` is non-null; otherwise it is null."""
    category_map: Mapping[str, str] | None
    """Protocol 4.1's raw category map for the id, which its card must equal; ``None``
    for a training-only id."""
    language: str | None = None
    label_set_id: str | None = None
    licence_id: str | None = None
    catalogue_policy: str | None = None
    """Protocol 3's language, licence id and catalogue policy and 4.1's label set of
    the id, which the manifest and card must equal; ``None`` for an unlisted id."""


def protocol_dataset_rule(dataset_id: str) -> DatasetRule | None:
    """The rule of protocol section 3's table and 4.1's maps for ``dataset_id``.

    ``None`` for an id starting with ``SYNTHETIC_DATASET_PREFIX``: generated test data,
    any role, qualification and category map unchecked. Every other id the table does
    not list gets ``DatasetRule(frozenset(), False, None)``.
    """
    if dataset_id.startswith(SYNTHETIC_DATASET_PREFIX):
        return None
    return _PROTOCOL_DATASETS.get(dataset_id, _UNLISTED)


_PROTOCOL_DATASETS: Final[Mapping[str, DatasetRule]] = {
    "crema-d": DatasetRule(
        frozenset({"train_dev_test"}),
        False,
        types.MappingProxyType(
            {
                "ANG": "angry",
                "DIS": "disgust",
                "FEA": "fearful",
                "HAP": "happy",
                "NEU": "neutral",
                "SAD": "sad",
            }
        ),
        "en",
        "crema-d-6-v1",
        "odbl-1.0",
        "share_alike",
    ),
    "mesd": DatasetRule(
        frozenset({"test_only", "train_dev_test"}),
        True,
        types.MappingProxyType(
            {
                "anger": "angry",
                "disgust": "disgust",
                "fear": "fearful",
                "happiness": "happy",
                "neutral": "neutral",
                "sadness": "sad",
            }
        ),
        "es",
        "mesd-6-v1",
        "cc-by-4.0",
        "open",
    ),
    "ravdess": DatasetRule(
        frozenset({"train_dev_test"}),
        False,
        types.MappingProxyType(
            {
                "01": "neutral",
                "02": "calm",
                "03": "happy",
                "04": "sad",
                "05": "angry",
                "06": "fearful",
                "07": "disgust",
                "08": "surprised",
            }
        ),
        "en",
        "ravdess-8-v1",
        "cc-by-nc-sa-4.0",
        "noncommercial",
    ),
}
"""Protocol section 3's table and 4.1's maps for the datasets the document names. The
source policy may hold further entries the document does not list; the policy file is
private and not in a bundle, so they are refused like any other unlisted id."""
_UNLISTED: Final = DatasetRule(frozenset(), False, None)


@dataclass(frozen=True, slots=True)
class LoadedBundle:
    """A bundle that passed L1 to L8; every sequence is in its file's order."""

    root: Path
    manifest: BundleManifest
    manifest_sha256: str
    rows: tuple[BundleRow, ...]
    split_ledger: tuple[SplitLedgerEntry, ...]
    identity_ledger: tuple[IdentityLedgerEntry, ...]
    cards: Mapping[str, DatasetCard]
    card_sha256: Mapping[str, str]
    split_ledger_sha256: str
    """Recomputed from the file's bytes; the manifest's value may differ (A1)."""
    identity_ledger_sha256: str
    """Recomputed from the file's bytes; the manifest's value may differ (A1)."""
    source_listings: Mapping[str, tuple[ListingRecord, ...]]
    """``identity.parse_listing`` of ``listings/<dataset>.txt``, by dataset; the index of
    a record is ``<n>`` of a source-row id."""


def load_bundle(root: Path) -> LoadedBundle:
    """Reads the bundle at ``root`` without reading any audio.

    Raises:
        BundleError: ``bundle_unreadable`` (check ``files``) if a fixed file or a
            listing is missing or not a regular file, or a JSON file is not strict
            JSON (``canonical_json.loads_strict``; a listing is not JSON and is parsed
            at L3); ``protocol_mismatch`` (``L1``) if the
            manifest names another protocol document; ``bundle_invalid`` with ``check``
            set to the first failed check of L2 to L8, run in that order. L9 reads
            audio and runs later (``verify_scored_audio``). Digest and coverage defects
            the audit reports (A1, A2) are recorded, not refused.
    """
    files = _read_files(root)
    manifest_value = files.manifest
    if isinstance(manifest_value, dict):
        protocol = manifest_value.get("protocol")
        if _has_inexact(protocol) or not json_equal(protocol, _PROTOCOL):
            raise BundleError("protocol_mismatch", "L1", "manifest names another protocol document")
    manifest = cast("BundleManifest", manifest_value)
    _check_schemas(files)
    _check_call(manifest)
    rows = cast("tuple[BundleRow, ...]", tuple(files.rows))
    split_ledger = cast("tuple[SplitLedgerEntry, ...]", tuple(files.split_ledger))
    identity_ledger = cast("tuple[IdentityLedgerEntry, ...]", tuple(files.identity_ledger))
    cards = cast("dict[str, DatasetCard]", files.cards)
    datasets = {d["id"]: d for d in manifest["datasets"]}
    listings = _check_rows(manifest, rows, files)
    _check_cards(manifest, rows, cards, files)
    _check_datasets(manifest, cards)
    _check_records(manifest, rows, cards, files)
    if serialise_split_ledger(split_ledger) != files.split_ledger_bytes:
        raise _invalid("L6", "the split ledger is not canonical")
    if serialise_identity_ledger(identity_ledger) != files.identity_ledger_bytes:
        raise _invalid("L6", "the identity ledger is not canonical")
    check_identity_ledger(
        identity_ledger,
        rows,
        split_ledger,
        {d: v["speaker_identity"] for d, v in datasets.items()},
        cards,
    )
    _check_ledger(datasets, rows, split_ledger, cards)
    return LoadedBundle(
        root=root,
        manifest=manifest,
        manifest_sha256=sha256_hex(files.manifest_bytes),
        rows=rows,
        split_ledger=split_ledger,
        identity_ledger=identity_ledger,
        cards=cards,
        card_sha256={d: sha256_hex(b) for d, b in files.card_bytes.items()},
        split_ledger_sha256=sha256_hex(files.split_ledger_bytes),
        identity_ledger_sha256=sha256_hex(files.identity_ledger_bytes),
        source_listings=listings,
    )


def scored_entries(bundle: LoadedBundle, dataset: str) -> tuple[SplitLedgerEntry, ...]:
    """``split == "test"`` and non-null ``label`` rows of ``dataset``, in ledger order."""
    return tuple(
        e
        for e in bundle.split_ledger
        if e["dataset"] == dataset and e["split"] == "test" and e["label"] is not None
    )


def row_for(bundle: LoadedBundle, dataset: str, sample_id: str) -> BundleRow:
    """The rows-file entry of one ledger row (A2 having passed, it exists)."""
    rows = bundle.rows
    key = (dataset, sample_id)
    index = bisect.bisect_left(rows, key, key=_row_key)
    if index == len(rows) or _row_key(rows[index]) != key:
        raise KeyError(sample_id)
    return rows[index]


def verify_scored_audio(bundle: LoadedBundle) -> None:
    """L9: every scored row's file exists in the bundle and has its ``source_sha256``.

    Raises:
        BundleError: check ``L9``: ``bundle_invalid`` if the path resolves outside
            ``audio/<dataset>/`` or through a symbolic link; ``bundle_audio_missing``
            if there is no regular file; ``bundle_audio_changed`` if its SHA-256
            differs. The message names the ``sample_id``, never a path.
    """
    for dataset in sorted(bundle.cards):
        for entry in scored_entries(bundle, dataset):
            audio_bytes(bundle, row_for(bundle, dataset, entry["sample_id"]))


def audio_bytes(bundle: LoadedBundle, row: BundleRow) -> bytes:
    """Raw bytes of ``audio/<dataset>/<audio_path>``, read once and returned only if
    their SHA-256 is the row's ``source_sha256``: the bytes given to a decoder are the
    bytes L9 checks, at every use.

    Raises:
        BundleError: check ``L9``, with the codes of ``verify_scored_audio``.
    """
    path = row["audio_path"]
    if path is None:
        raise BundleError("bundle_audio_missing", "L9", row["sample_id"])
    try:
        data = read_regular_file(bundle.root, f"{AUDIO_DIR}/{row['dataset']}/{path}")
    except BundleError as error:
        code: BenchErrorCode = (
            "bundle_invalid" if error.code == "bundle_invalid" else "bundle_audio_missing"
        )
        raise BundleError(code, "L9", row["sample_id"]) from None
    if sha256_hex(data) != row["source_sha256"]:
        raise BundleError("bundle_audio_changed", "L9", row["sample_id"])
    return data


_PROTOCOL: Final = {
    "id": PROTOCOL_ID,
    "version": PROTOCOL_VERSION,
    "document_sha256": PROTOCOL_DOCUMENT_SHA256,
}
_DATASET_ID: Final = re.compile(r"[a-z0-9][a-z0-9-]*")
_SCORED_ROLES: Final[frozenset[DatasetRole]] = frozenset({"train_dev_test", "test_only"})


def _row_key(row: BundleRow) -> tuple[str, str]:
    return (row["dataset"], row["sample_id"])


def _invalid(check: BundleCheck, message: str) -> BundleError:
    return BundleError("bundle_invalid", check, message)


@dataclass(slots=True)
class _Files:
    manifest_bytes: bytes
    manifest: object
    rows_bytes: bytes
    rows: list[object]
    split_ledger_bytes: bytes
    split_ledger: list[object]
    identity_ledger_bytes: bytes
    identity_ledger: list[object]
    card_bytes: dict[str, bytes]
    cards: dict[str, object]
    listing_bytes: dict[str, bytes]
    record_bytes: dict[str, bytes]
    records: dict[str, object]


def _json(data: bytes) -> object:
    try:
        return loads_strict(data, mark_inexact=True)
    except ValueError:
        raise BundleError("bundle_unreadable", "files", "not strict JSON") from None


def _json_lines(data: bytes) -> list[object]:
    if not data:
        return []
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    return [_json(line) for line in lines]


def _manifest_dataset_ids(manifest: object, *, with_record: bool = False) -> list[str]:
    """Ids of ``manifest``'s datasets that can name a file; the rest are L2's to refuse.

    ``with_record`` keeps only those whose ``qualification_record_sha256`` is a string.
    """
    if not isinstance(manifest, dict):
        return []
    datasets = manifest.get("datasets")
    if not isinstance(datasets, list):
        return []
    ids = []
    for entry in datasets:
        value = entry.get("id") if isinstance(entry, dict) else None
        if with_record and not isinstance(entry.get("qualification_record_sha256"), str):
            continue
        if isinstance(value, str) and _DATASET_ID.fullmatch(value) and value not in ids:
            ids.append(value)
    return ids


MAX_BUNDLE_BYTES = 1 << 30
"""Read budget of all the non-audio files of one bundle together, in bytes (decision 1)."""


class _Reader:
    """``read_regular_file`` within one aggregate budget, every refusal being
    ``bundle_unreadable`` at the files check."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.left = MAX_BUNDLE_BYTES

    def __call__(self, relative: str) -> bytes:
        try:
            data = read_regular_file(self.root, relative, limit=min(self.left, MAX_FILE_BYTES))
        except BundleError as error:
            raise BundleError(
                "bundle_unreadable", "files", f"cannot read {relative}: {error}"
            ) from None
        self.left -= len(data)
        return data


def _read_files(root: Path) -> _Files:
    read = _Reader(root)
    manifest_bytes = read(BUNDLE_MANIFEST_FILE)
    manifest = _json(manifest_bytes)
    rows_bytes = read(BUNDLE_ROWS_FILE)
    split_bytes = read(SPLIT_LEDGER_FILE)
    identity_bytes = read(IDENTITY_LEDGER_FILE)
    ids = _manifest_dataset_ids(manifest)
    card_bytes = {d: read(f"{CARDS_DIR}/{d}.json") for d in ids}
    listing_bytes = {d: read(f"{LISTINGS_DIR}/{d}.txt") for d in ids}
    record_bytes = {
        d: read(f"{RECORDS_DIR}/{d}.json")
        for d in _manifest_dataset_ids(manifest, with_record=True)
    }
    return _Files(
        manifest_bytes=manifest_bytes,
        manifest=manifest,
        rows_bytes=rows_bytes,
        rows=_json_lines(rows_bytes),
        split_ledger_bytes=split_bytes,
        split_ledger=_json_lines(split_bytes),
        identity_ledger_bytes=identity_bytes,
        identity_ledger=_json_lines(identity_bytes),
        card_bytes=card_bytes,
        cards={d: _json(b) for d, b in card_bytes.items()},
        listing_bytes=listing_bytes,
        record_bytes=record_bytes,
        records={d: _json(b) for d, b in record_bytes.items()},
    )


def _check_schemas(files: _Files) -> None:
    checks: tuple[tuple[SchemaId, Sequence[object]], ...] = (
        (SCHEMA_BUNDLE, [files.manifest]),
        (SCHEMA_BUNDLE_ROWS, files.rows),
        (SCHEMA_SPLIT_LEDGER, files.split_ledger),
        (SCHEMA_IDENTITY_LEDGER, files.identity_ledger),
        (SCHEMA_DATASET_CARD, list(files.cards.values())),
        (SCHEMA_QUALIFICATION_RECORD, list(files.records.values())),
    )
    for schema_id, instances in checks:
        for instance in instances:
            if _has_inexact(instance):
                raise _invalid("L2", "a number is not exactly the value it reads as")
            try:
                validate(schema_id, instance)
            except SchemaValidationError as error:
                raise _invalid("L2", str(error)) from None


def _has_inexact(value: object) -> bool:
    """Whether ``value`` holds a number read from a token it does not equal exactly."""
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, InexactFloat):
            return True
        if isinstance(item, dict):
            pending.extend(cast("dict[str, object]", item).values())
        elif isinstance(item, list):
            pending.extend(cast("list[object]", item))
    return False


def _check_call(manifest: BundleManifest) -> None:
    """The call rules of L2 on the exact numbers of ``analysis_config``.

    Every float here equals its token exactly (no ``InexactFloat`` passed L2), so the
    exact value of a float is that of its ``repr``. An integer for a float setting must
    be a binary64 exactly. The rules then hold for the token and the loaded value alike.
    """
    config = cast("dict[str, object]", manifest["preprocessing"]["call"]["analysis_config"])
    for field in (*ANALYSIS_CONFIG_POSITIVE, "silence_rms_dbfs"):
        _exact_float(field, config[field])
    timeout_value: object = manifest["preprocessing"]["timeout_seconds"]
    timeout = _exact_float("timeout_seconds", timeout_value)

    def number(field: str) -> Fraction:
        return _exact_float(field, config[field])

    for field in ANALYSIS_CONFIG_POSITIVE:
        if number(field) <= 0:
            raise _invalid("L2", f"{field} is not above 0")
    for field, limit in (
        ("timeout_floor_s", MAX_TIMEOUT_FLOOR_S),
        ("timeout_per_audio_second", MAX_TIMEOUT_PER_AUDIO_SECOND),
        ("worker_start_timeout_s", MAX_WORKER_START_TIMEOUT_S),
    ):
        if number(field) > limit:
            raise _invalid("L2", f"{field} is above the analyser's bound of {limit:g}")
    if number("silence_rms_dbfs") > ANALYSIS_CONFIG_SILENCE_MAX_DBFS:
        raise _invalid("L2", "silence_rms_dbfs is above the analyser's bound")
    for field, (low, high) in ANALYSIS_CONFIG_INTEGER_RANGES.items():
        value = config[field]
        if type(value) is not int or value < low or (high is not None and value > high):
            raise _invalid("L2", f"{field} is not an integer the analyser accepts")
    if timeout != PROTOCOL_TIMEOUT_SECONDS:
        raise _invalid("L2", "timeout_seconds is not the protocol's")
    if number("timeout_floor_s") != timeout:
        raise _invalid("L2", "timeout_floor_s is not timeout_seconds")
    if number("timeout_per_audio_second") * number("max_duration_s") > timeout:
        raise _invalid("L2", "the analyser's deadline can exceed timeout_seconds")
    if not number("min_duration_s") <= NATIVE_PROBE_SECONDS <= number("max_duration_s"):
        raise _invalid("L2", "the native-rate probe is outside the duration bounds")


def _exact_float(field: str, value: object) -> Fraction:
    """The exact value of ``field``, refused unless the analyser gets it as a binary64."""
    if isinstance(value, float) and not isinstance(value, InexactFloat):
        return Fraction(repr(value))
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            if Fraction(float(value)) == value:
                return Fraction(value)
        except OverflowError:
            pass
    raise _invalid("L2", f"{field} is not a number the analyser gets exactly")


def _segment_of(parts: SampleIdParts) -> Segment | None:
    if parts.start is None or parts.end is None:
        return None
    return {"end": parts.end, "start": parts.start}


def _check_rows(
    manifest: BundleManifest, rows: Sequence[BundleRow], files: _Files
) -> dict[str, tuple[ListingRecord, ...]]:
    if sha256_hex(files.rows_bytes) != manifest["rows_sha256"]:
        raise _invalid("L3", "rows do not hash to rows_sha256")
    keys = [_row_key(r) for r in rows]
    if any(a >= b for a, b in itertools.pairwise(keys)):
        raise _invalid("L3", "rows are not sorted and unique")
    datasets = {d["id"] for d in manifest["datasets"]}
    for row in rows:
        try:
            parts = parse_sample_id(row["sample_id"])
        except ValueError:
            raise _invalid("L3", f"malformed sample_id {row['sample_id']}") from None
        if parts.dataset != row["dataset"] or row["dataset"] not in datasets:
            raise _invalid("L3", f"{row['sample_id']} is not of its dataset")
        audio = (row["audio_path"], row["segment"], row["source_sha256"])
        if row["audio_path"] is None:
            if audio != (None, None, None) or row["native_sample_rate_hz"] is not None:
                raise _invalid("L3", f"{row['sample_id']} has partial audio fields")
        elif (
            parts.path != row["audio_path"]
            or row["segment"] != _segment_of(parts)
            or row["source_sha256"] is None
            or row["native_sample_rate_hz"] is None
        ):
            raise _invalid("L3", f"{row['sample_id']} disagrees with its audio fields")
    listings: dict[str, tuple[ListingRecord, ...]] = {}
    for dataset in manifest["datasets"]:
        data = files.listing_bytes[dataset["id"]]
        if sha256_hex(data) != dataset["source_listing_sha256"]:
            raise _invalid("L3", f"listing of {dataset['id']} does not hash to its digest")
        try:
            records = parse_listing(data)
        except ValueError:
            raise _invalid("L3", f"listing of {dataset['id']} does not parse") from None
        _check_listing(dataset["id"], records, {k[1] for k in keys if k[0] == dataset["id"]})
        listings[dataset["id"]] = records
    return listings


def _check_listing(dataset: str, records: Sequence[ListingRecord], sample_ids: set[str]) -> None:
    matched: set[str] = set()
    for index, record in enumerate(records):
        sample_id = listing_sample_id(dataset, record) or f"{dataset}!{index}"
        if sample_id not in sample_ids or sample_id in matched:
            raise _invalid("L3", f"listing record {index} of {dataset} has no row of its own")
        matched.add(sample_id)
    if matched != sample_ids:
        raise _invalid("L3", f"a row of {dataset} has no listing record")


def _sorted_unique(values: Sequence[Any]) -> bool:
    return all(a < b for a, b in itertools.pairwise(values))


def _check_cards(
    manifest: BundleManifest,
    rows: Sequence[BundleRow],
    cards: Mapping[str, DatasetCard],
    files: _Files,
) -> None:
    ids = [d["id"] for d in manifest["datasets"]]
    if not _sorted_unique(ids):
        raise _invalid("L4", "datasets are not sorted and unique")
    for dataset in manifest["datasets"]:
        name = dataset["id"]
        card = cards[name]
        if sha256_hex(files.card_bytes[name]) != dataset["card_sha256"]:
            raise _invalid("L4", f"card of {name} does not hash to card_sha256")
        own = [r for r in rows if r["dataset"] == name]
        rates = sorted({r for row in own if (r := row["native_sample_rate_hz"]) is not None})
        if (
            card["dataset"] != name
            or card["speaker_identity"] != dataset["speaker_identity"]
            or card["row_count"] != len(own)
            or card["native_sample_rates_hz"] != rates
            or card["revision"] != dataset["source_revision"]
        ):
            raise _invalid("L4", f"card of {name} disagrees with the manifest or rows")
        if not (
            _sorted_unique(card["source_collections"])
            and _sorted_unique([m["dataset"] for m in card["may_share"]])
            and all(_sorted_unique(m["shares"]) for m in card["may_share"])
            and all(_sorted_unique(pair) for pair in card["same_identity"])
            and _sorted_unique(card["same_identity"])
        ):
            raise _invalid("L4", f"a list of the card of {name} is not sorted and unique")
        for share in card["may_share"]:
            other = cards.get(share["dataset"])
            if other is None:
                continue
            back = [m for m in other["may_share"] if m["dataset"] == name]
            if back != [{"dataset": name, "shares": share["shares"]}]:
                raise _invalid("L4", f"may_share of {name} is not symmetric")
        label_set_id = dataset["label_set_id"]
        labels = [] if label_set_id is None else manifest["label_sets"].get(label_set_id)
        if labels is None or not set(card["category_map"].values()) <= set(labels):
            raise _invalid("L4", f"category_map of {name} leaves its label set")


def _check_datasets(manifest: BundleManifest, cards: Mapping[str, DatasetCard]) -> None:
    if manifest["source_policy_sha256"] != SOURCE_POLICY_SHA256:
        raise _invalid("L5", "the manifest names another source policy")
    if manifest["label_sets"].get(REFERENCE_LABEL_SET_ID) != list(REFERENCE_LABELS):
        raise _invalid("L5", "the reference label set is not REFERENCE_LABELS")
    for label_set_id, labels in manifest["label_sets"].items():
        if not _sorted_unique(labels):
            raise _invalid("L5", f"label set {label_set_id} is not in code-point order")
    for dataset in manifest["datasets"]:
        name, role = dataset["id"], dataset["role"]
        if role == "train_dev_test" and not dataset["speaker_identity"]:
            raise _invalid("L5", f"{name} is train_dev_test without speaker identity")
        if (role == "training_only") != (dataset["label_set_id"] is None):
            raise _invalid("L5", f"{name} has a label set its role does not allow")
        if role == "training_only" and dataset["speaker_identity"]:
            raise _invalid("L5", f"{name} is training_only with speaker identity")
        if role in _SCORED_ROLES and dataset["language"] not in BENCHMARK_LANGUAGES:
            raise _invalid("L5", f"{name} is scored in a language the benchmark does not cover")
        if name.startswith(SYNTHETIC_DATASET_PREFIX):
            continue
        rule = protocol_dataset_rule(name)
        if rule is None:
            continue
        if role not in rule.roles:
            raise _invalid("L5", f"the protocol does not allow {name} as {role}")
        if (dataset["qualification_record_sha256"] is not None) != rule.qualification_required:
            raise _invalid("L5", f"{name} has a qualification record its rule does not allow")
        if rule.category_map is not None and cards[name]["category_map"] != rule.category_map:
            raise _invalid("L5", f"category_map of {name} is not the protocol's")
        card = cards[name]
        if (dataset["language"], dataset["label_set_id"], card["licence_id"]) != (
            rule.language,
            rule.label_set_id,
            rule.licence_id,
        ) or card["catalogue_policy"] != rule.catalogue_policy:
            raise _invalid("L5", f"{name} is not bound as the protocol binds it")


def _check_records(
    manifest: BundleManifest,
    rows: Sequence[BundleRow],
    cards: Mapping[str, DatasetCard],
    files: _Files,
) -> None:
    """A candidate's record (protocol 3, admission): the pinned bytes, for that dataset at
    the pinned revision and listing, its inventory the card's map and the rows' counts,
    and its speaker statement the dataset's role."""
    for dataset in manifest["datasets"]:
        name = dataset["id"]
        if dataset["qualification_record_sha256"] is None:
            continue
        data = files.record_bytes[name]
        record = cast("QualificationRecord", files.records[name])
        own = [r for r in rows if r["dataset"] == name]
        counts: dict[str, int] = {}
        for row in own:
            if (raw := row["raw_category"]) is not None:
                counts[raw] = counts.get(raw, 0) + 1
        if (
            sha256_hex(data) != dataset["qualification_record_sha256"]
            or data != dumps_line(record)
            or record["dataset"] != name
            or record["source_revision"] != dataset["source_revision"]
            or record["listing_sha256"] != dataset["source_listing_sha256"]
            or record["files"] != len(own)
            or record["raw_category_inventory"].keys() != cards[name]["category_map"].keys()
            or record["raw_category_inventory"] != counts
            or record["speaker_id_per_row"] != (dataset["role"] == "train_dev_test")
        ):
            raise _invalid("L5", f"the qualification record of {name} does not admit it")


def _check_ledger(
    datasets: Mapping[str, BundleDataset],
    rows: Sequence[BundleRow],
    entries: Sequence[SplitLedgerEntry],
    cards: Mapping[str, DatasetCard],
) -> None:
    by_key = {_row_key(r): r for r in rows}
    for entry in entries:
        row = by_key.get((entry["dataset"], entry["sample_id"]))
        if row is None:
            continue
        sample_id, dataset = entry["sample_id"], datasets[entry["dataset"]]
        role, category_map = dataset["role"], cards[dataset["id"]]["category_map"]
        decode_invalid = entry["reason"] == "decode_invalid"
        if entry["language"] != dataset["language"]:
            raise _invalid("L8", f"{sample_id} has another language than its dataset")
        if (entry["audio_sha256"] is None) != decode_invalid or (
            row["source_sha256"] is None
        ) != decode_invalid:
            raise _invalid("L8", f"{sample_id} audio fields disagree with its reason")
        raw = row["raw_category"]
        if role == "training_only":
            if entry["label"] is not None or raw is not None:
                raise _invalid("L8", f"{sample_id} of a training-only dataset has a category")
        else:
            mapped = None if raw is None else category_map.get(raw)
            if entry["label"] != mapped:
                raise _invalid("L8", f"{sample_id} label does not follow its raw category")
            if mapped is None and not (
                entry["split"] == "excluded"
                and entry["reason"] in ("label_not_scored", "decode_invalid")
            ):
                raise _invalid("L8", f"{sample_id} is kept without a mapped label")
            if mapped is not None and entry["reason"] == "label_not_scored":
                raise _invalid("L8", f"{sample_id} has a label but label_not_scored")
        if entry["reason"] not in DISPOSITIONS[role].get(entry["split"], frozenset()):
            raise _invalid("L8", f"{sample_id} has a disposition its role does not allow")
        if role == "train_dev_test" and entry["split"] != "excluded":
            if entry["speaker_group"] is None:
                raise _invalid("L8", f"{sample_id} is kept in {entry['split']} without a group")


__all__ = [
    "DISPOSITIONS",
    "DatasetRule",
    "MAX_BUNDLE_BYTES",
    "LoadedBundle",
    "audio_bytes",
    "load_bundle",
    "protocol_dataset_rule",
    "row_for",
    "scored_entries",
    "verify_scored_audio",
]
