"""Builds a ``ser.bench.bundle/v1`` directory from dataset sources (protocol 2 to 5).

Two phases: ``hash_sources`` lists every source row and hashes its file;
``build_bundle`` reads each file again, refuses it if its bytes changed since they were
hashed, decodes those bytes (protocol 2.1, 2.3), applies the exclusions and the split of
sections 4.1 and 5.1 to 5.4, and writes the bundle. The same sources give the same
bytes in every file.
"""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Final, cast

import numpy as np

from ser._internal.bench.canonical_json import dumps_document, dumps_line, sha256_hex
from ser._internal.bench.contracts import (
    AUDIO_DIR,
    AUDIO_HASH_CONTRACT,
    BUNDLE_MANIFEST_FILE,
    BUNDLE_ROWS_FILE,
    CARDS_DIR,
    DECODER_OPTIONS,
    IDENTITY_LEDGER_FILE,
    LISTING_WHOLE_FILE,
    LISTINGS_DIR,
    PREPROCESSING_CONTRACT,
    PROTOCOL_DOCUMENT_SHA256,
    PROTOCOL_ID,
    PROTOCOL_TIMEOUT_SECONDS,
    PROTOCOL_VERSION,
    RECORDS_DIR,
    REFERENCE_LABEL_SET_ID,
    REFERENCE_LABELS,
    RESAMPLER_OPTIONS,
    SCHEMA_BUNDLE,
    SCHEMA_BUNDLE_ROWS,
    SCHEMA_DATASET_CARD,
    SCHEMA_IDENTITY_LEDGER,
    SCHEMA_QUALIFICATION_RECORD,
    SCHEMA_SOURCE_POLICY,
    SCHEMA_SPLIT_LEDGER,
    SOURCE_POLICY_SHA256,
    SPLIT_LEDGER_FILE,
    SPLIT_SEED,
    TARGET_SAMPLE_RATE_HZ,
    AnalysisCallConfig,
    BundleRow,
    DatasetCard,
    DatasetRole,
    Decoder,
    IdentityLedgerEntry,
    LedgerReason,
    Preprocessing,
    QualificationRecord,
    Resampler,
    Split,
    SplitLedgerEntry,
)
from ser._internal.bench.identity import (
    ListingRecord,
    generated_split_counts,
    generated_split_order,
    listing_sample_id,
    serialise_identity_ledger,
    serialise_split_ledger,
    speaker_groups,
)

CALL_CONFIG: Final[AnalysisCallConfig] = {
    "isolation": "worker",
    "max_duration_s": 120.0,
    "max_threads": 2,
    "min_duration_s": 0.3,
    "silence_rms_dbfs": -60.0,
    "timeout_floor_s": 120.0,
    "timeout_per_audio_second": 1.0,
    "worker_nice": 5,
    "worker_start_timeout_s": 60.0,
}
"""``AnalysisConfig``'s defaults, except the two load check L2 forces:
``timeout_floor_s`` equals ``timeout_seconds`` and ``timeout_per_audio_second ×
max_duration_s`` does not exceed it."""


class BuildError(Exception):
    """The sources cannot give a bundle under the protocol; the message says why."""


class SourceChangedError(BuildError):
    """A source file's bytes differ from those hashed when the sources were listed."""


@dataclass(frozen=True, slots=True)
class DatasetSource:
    """One dataset as the protocol binds it, and how to read its rows from the source."""

    id: str
    root: Path
    """The dataset root: ``<path>`` of a ``sample_id`` is relative to it."""
    language: str
    role: DatasetRole
    label_set_id: str
    labels: tuple[str, ...]
    category_map: Mapping[str, str]
    raw_category_source: str
    normalisation: str
    """``none`` or ``casefold`` (protocol 4.1); ``raw_category`` already applies it."""
    speaker_identity: bool
    licence_id: str
    catalogue_policy: str
    source_url: str
    revision: str
    source_collection: str
    files: Callable[[Path], Sequence[str]]
    """Relative POSIX paths of the source files, one source row each."""
    raw_category: Callable[[str], str | None]
    speaker: Callable[[str], str | None]
    """Speaker id of a row's path, ``None`` without one."""
    qualification_record: Path | None = None
    qualification_record_sha256: str | None = None
    """The digest the record must have, pinned apart from the record file."""


@dataclass(frozen=True, slots=True)
class SourceRow:
    dataset: str
    sample_id: str
    path: str
    source_sha256: str


@dataclass(frozen=True, slots=True)
class SourceInventory:
    """Every source row of every dataset, its file hashed once, and each listing."""

    datasets: tuple[DatasetSource, ...]
    rows: tuple[SourceRow, ...]
    listings: Mapping[str, bytes]


@dataclass(frozen=True, slots=True)
class Observed:
    """Protocol 2.1 and 2.3 for one row: ``None`` fields for ``decode_invalid``."""

    audio_sha256: str | None
    native_sample_rate_hz: int | None


@dataclass(frozen=True, slots=True)
class SourcePolicy:
    """The source policy of protocol section 3, its bytes as read and its entries."""

    data: bytes
    entries: Mapping[str, Mapping[str, Any]]


_COMMON_KEYS: Final = frozenset({"catalogue_policy", "language", "licence_id", "may_train", "role"})
_SCORED_KEYS: Final = frozenset(
    {"label_set", "labels", "normalisation", "raw_category_source", "raw_map"}
)
_POLICY_KEYS: Final[Mapping[str, frozenset[str]]] = {
    "train/dev/test": _COMMON_KEYS | _SCORED_KEYS | {"speaker_identity_verified"},
    "test-only candidate": _COMMON_KEYS | _SCORED_KEYS,
    "training-only": _COMMON_KEYS
    | {
        "copy_of",
        "copy_revision",
        "copy_source",
        "introduced_label_rows",
        "introduced_label_sample_ids_sha256",
        "official_split",
        "speaker_identity_verified",
    },
    "excluded": _COMMON_KEYS | {"exclusion"},
}
"""Protocol 3: the keys an entry of each role has, exactly."""


def load_source_policy(path: Path, pinned_sha256: str = SOURCE_POLICY_SHA256) -> SourcePolicy:
    """Reads the source policy and checks it as protocol section 3 says.

    Raises:
        BuildError: Its bytes do not hash to ``pinned_sha256``, are not the canonical
            serialisation of the object they decode to, or an entry or the object has
            other keys than its role requires.
    """
    data = path.read_bytes()
    if sha256_hex(data) != pinned_sha256:
        raise BuildError("the source policy does not hash to the pinned digest")
    try:
        policy = json.loads(data)
    except ValueError:
        raise BuildError("the source policy is not JSON") from None
    if not isinstance(policy, dict) or dumps_line(policy) != data:
        raise BuildError("the source policy is not canonical JSON")
    if set(policy) != {"datasets", "may_train_unlisted", "nonce", "schema"} or (
        policy["schema"] != SCHEMA_SOURCE_POLICY or not isinstance(policy["datasets"], dict)
    ):
        raise BuildError("the source policy is not a source policy object")
    for name, entry in policy["datasets"].items():
        keys = _POLICY_KEYS.get(str(entry.get("role"))) if isinstance(entry, dict) else None
        if keys is None or set(entry) != keys:
            raise BuildError(f"the policy entry of {name} does not have its role's keys")
    return SourcePolicy(data, policy["datasets"])


def _bind(source: DatasetSource, policy: SourcePolicy) -> Mapping[str, Any]:
    """The policy entry of ``source``, which binds it exactly (protocol 3).

    Raises:
        BuildError: No entry, an entry of a role this builder does not build, or any
            field of ``source`` other than the entry's.
    """
    entry = policy.entries.get(source.id)
    if entry is None or entry["role"] not in ("train/dev/test", "test-only candidate"):
        raise BuildError(f"the source policy does not let {source.id} be built")
    expected = {
        "catalogue_policy": source.catalogue_policy,
        "label_set": source.label_set_id,
        "labels": list(source.labels),
        "language": source.language,
        "licence_id": source.licence_id,
        "normalisation": source.normalisation,
        "raw_category_source": source.raw_category_source,
        "raw_map": dict(source.category_map),
    }
    if any(entry[key] != value for key, value in expected.items()):
        raise BuildError(f"{source.id} is not the dataset its policy entry binds")
    if entry["role"] == "train/dev/test" and (
        source.role != "train_dev_test"
        or entry["speaker_identity_verified"] is not source.speaker_identity
    ):
        raise BuildError(f"{source.id} does not have its policy entry's role")
    return entry


def qualification_record(
    inventory: SourceInventory, dataset_id: str, raw_category_source: str, speaker_id_per_row: bool
) -> bytes:
    """``ser.bench.qualification-record/v1`` of a dataset as ``inventory`` lists it."""
    source = next(d for d in inventory.datasets if d.id == dataset_id)
    record: QualificationRecord = {
        "dataset": dataset_id,
        "files": sum(r.dataset == dataset_id for r in inventory.rows),
        "listing_sha256": sha256_hex(inventory.listings[dataset_id]),
        "raw_category_inventory": _raw_counts(inventory, source),
        "raw_category_source": raw_category_source,
        "schema": SCHEMA_QUALIFICATION_RECORD,
        "source_revision": source.revision,
        "source_url": source.source_url,
        "speaker_id_per_row": speaker_id_per_row,
    }
    return dumps_line(record)


def _raw_counts(inventory: SourceInventory, source: DatasetSource) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in inventory.rows:
        if row.dataset == source.id and (raw := source.raw_category(row.path)) is not None:
            counts[raw] += 1
    return dict(sorted(counts.items()))


def _admitted(source: DatasetSource, inventory: SourceInventory) -> bytes | None:
    """The record bytes that admit a candidate (protocol 3), or ``None``.

    Raises:
        BuildError: The record admits the dataset in a role ``source`` does not have.
    """
    from ser._internal.bench.schemas import SchemaValidationError, validate

    if source.qualification_record is None or source.qualification_record_sha256 is None:
        return None
    try:
        data = source.qualification_record.read_bytes()
    except OSError:
        return None
    if sha256_hex(data) != source.qualification_record_sha256:
        return None
    try:
        record = json.loads(data)
        validate(SCHEMA_QUALIFICATION_RECORD, record)
    except (ValueError, SchemaValidationError):
        return None
    typed = cast(QualificationRecord, record)
    if (
        dumps_line(record) != data
        or typed["dataset"] != source.id
        or typed["source_revision"] != source.revision
        or typed["listing_sha256"] != sha256_hex(inventory.listings[source.id])
        or typed["files"] != sum(r.dataset == source.id for r in inventory.rows)
        or typed["raw_category_inventory"].keys() != source.category_map.keys()
        or typed["raw_category_inventory"] != _raw_counts(inventory, source)
    ):
        return None
    role: DatasetRole = "train_dev_test" if typed["speaker_id_per_row"] else "test_only"
    if role != source.role:
        return None
    return data


def hash_sources(datasets: Iterable[DatasetSource]) -> SourceInventory:
    """Lists each dataset's source rows and hashes every file (the pinned listing, 2.1).

    A root given with ``~`` is expanded once and used for every read. Each file is read
    once here; the dataset's ``revision`` is checked on those digests of exactly the
    listed files (``_verify_revision``), never on a second walk of the tree, and a file
    changed afterwards fails the build when it is read again (``SourceChangedError``).

    Raises:
        BuildError: Two datasets share an id, two rows a ``sample_id``, or a tree is not
            its revision.
    """
    ordered = tuple(
        sorted((replace(d, root=d.root.expanduser()) for d in datasets), key=lambda d: d.id)
    )
    if len({d.id for d in ordered}) != len(ordered):
        raise BuildError("two datasets share an id")
    rows: list[SourceRow] = []
    listings: dict[str, bytes] = {}
    for dataset in ordered:
        lines = sorted(
            (os.fsencode(p).hex().encode() + f"\t{LISTING_WHOLE_FILE}\n".encode(), p)
            for p in dataset.files(dataset.root)
        )
        release = _release_checks().get(dataset.revision)
        extra = release.extra_paths(dataset.root) if release is not None else ()
        captured = {
            path: _digests(dataset.root / path)
            for path in sorted({p for _, p in lines} | set(extra))
        }
        listings[dataset.id] = b"".join(line for line, _ in lines)
        own: list[SourceRow] = []
        for index, (_, path) in enumerate(lines):
            sample_id = listing_sample_id(dataset.id, ListingRecord(os.fsencode(path), None))
            own.append(
                SourceRow(
                    dataset.id,
                    sample_id or f"{dataset.id}!{index}",
                    path,
                    captured[path].sha256,
                )
            )
        _verify_revision(dataset, own, captured, release)
        rows.extend(own)
    keys = [(r.dataset, r.sample_id) for r in rows]
    if len(set(keys)) != len(keys):
        raise BuildError("two rows share a sample_id")
    return SourceInventory(
        ordered, tuple(sorted(rows, key=lambda r: (r.dataset, r.sample_id))), listings
    )


@dataclass(frozen=True, slots=True)
class _Digests:
    """The digests of one read of a file that the revision checks need."""

    sha256: str
    git_blob_sha1: bytes
    size: int


def _digests(path: Path) -> _Digests:
    data = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).digest()
    return _Digests(sha256_hex(data), blob, len(data))


def _content_digest(lines: Iterable[tuple[bytes, str]]) -> str:
    text = b"".join(f"{digest}  ".encode() + path + b"\n" for path, digest in sorted(lines))
    return "sha256:" + sha256_hex(text)


def content_revision(root: Path, paths: Iterable[str]) -> str:
    """``sha256:`` of the lines ``<sha256>  <path>`` LF of ``paths`` under ``root``, in
    the byte order of the paths: the revision of a tree that has no release pin."""
    root = root.expanduser()
    return _content_digest((os.fsencode(p), _file_sha256(root / p)) for p in paths)


@dataclass(frozen=True, slots=True)
class _ReleaseCheck:
    """How a release revision is checked on captured digests."""

    matches: Callable[[Mapping[str, _Digests], Sequence[str]], bool]
    """Given the digests of every captured path and the listed paths."""
    extra_paths: Callable[[Path], Sequence[str]]
    """Release files outside the listing that the release's pin covers."""


def _verify_revision(
    dataset: DatasetSource,
    rows: Sequence[SourceRow],
    captured: Mapping[str, _Digests],
    release: _ReleaseCheck | None,
) -> None:
    """Refuses a listing that is not ``dataset.revision``: a release revision is checked
    with the release's own pin on the captured digests, any other must be the listing's
    ``content_revision``."""
    if release is not None:
        if not release.matches(captured, [r.path for r in rows]):
            raise BuildError(f"the {dataset.id} tree is not the pinned release {dataset.revision}")
        return
    actual = _content_digest((os.fsencode(r.path), r.source_sha256) for r in rows)
    if dataset.revision != actual:
        raise BuildError(f"the {dataset.id} tree is not its revision {dataset.revision}")


def _release_checks() -> dict[str, _ReleaseCheck]:
    from ser._internal.data.adapters import crema_d as crema_d_adapter
    from ser._internal.data.adapters import ravdess as ravdess_adapter
    from ser._internal.data.catalog import public_datasets
    from ser._internal.data.curation_ledger import _LFS_POINTER_TEMPLATE, git_tree_sha1

    def ravdess_tree(captured: Mapping[str, _Digests], listed: Sequence[str]) -> bool:
        tree = git_tree_sha1({p: captured[p].git_blob_sha1 for p in listed})
        return tree == ravdess_adapter.RAVDESS_AUDIO_TREE_SHA1

    def crema_d_tree(captured: Mapping[str, _Digests], listed: Sequence[str]) -> bool:
        prefix = "AudioWAV/"
        if not all(p.startswith(prefix) for p in listed):
            return False
        blobs = {}
        for path in listed:
            digest = captured[path]
            pointer = _LFS_POINTER_TEMPLATE.format(oid=digest.sha256, size=digest.size).encode()
            blobs[path[len(prefix) :]] = hashlib.sha1(
                f"blob {len(pointer)}\0".encode("ascii") + pointer
            ).digest()
        return git_tree_sha1(blobs) == crema_d_adapter.CREMA_D_AUDIO_TREE_SHA1

    def mesd_recording(path: str) -> bool:
        parent, _, name = path.rpartition("/")
        return parent == MESD_HUMAN_RECORDINGS and name.endswith(".wav")

    def mesd_inventory(captured: Mapping[str, _Digests], listed: Sequence[str]) -> bool:
        if not all(mesd_recording(path) for path in listed):
            return False
        lines = "".join(f"{captured[p].sha256}  {p}\n" for p in sorted(captured, key=PurePosixPath))
        return (
            sha256_hex(lines.encode("utf-8", errors="surrogateescape"))
            == public_datasets.MESD_SOURCE_INVENTORY_SHA256
        )

    def mesd_support_files(root: Path) -> Sequence[str]:
        marker = (
            f".extract-ok-{public_datasets.MESD_MENDELEY_DATASET_ID}"
            f"-{public_datasets.MESD_DEFAULT_VERSION}.zip.json"
        )
        extras: list[str] = []
        for path in root.rglob("*"):
            relative = path.relative_to(root).as_posix()
            if relative != marker and not mesd_recording(relative) and path.is_file():
                extras.append(relative)
        return extras

    def none(_: Path) -> Sequence[str]:
        return ()

    return {
        crema_d_adapter.CREMA_D_DATASET_REVISION: _ReleaseCheck(crema_d_tree, none),
        public_datasets.MESD_DATASET_REVISION: _ReleaseCheck(mesd_inventory, mesd_support_files),
        ravdess_adapter.RAVDESS_DATASET_REVISION: _ReleaseCheck(ravdess_tree, none),
    }


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def observe(data: bytes, decoder: Decoder, resampler: Resampler) -> Observed:
    """``audio_sha256`` and native rate of a whole-file row, or ``decode_invalid``."""
    from ser._internal.bench.preprocess import decode_mono, pcm16k_sha256, resample_16k

    try:
        decoded = decode_mono(io.BytesIO(data), None, decoder)
    except ValueError:
        return Observed(None, None)
    samples = resample_16k(decoded, resampler)
    if not np.isfinite(samples).all():
        return Observed(None, None)
    return Observed(pcm16k_sha256(samples), decoded.sample_rate_hz)


def _observe_row(task: tuple[Path, str, Path | None, Decoder, Resampler]) -> Observed:
    """A source row (``copy_to`` ``None``) is ``decode_invalid`` and never read (2.1)."""
    source, expected, copy_to, decoder, resampler = task
    if copy_to is None:
        return Observed(None, None)
    data = source.read_bytes()
    if sha256_hex(data) != expected:
        raise SourceChangedError("a source file changed after it was hashed")
    observed = observe(data, decoder, resampler)
    if observed.audio_sha256 is not None:
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        copy_to.write_bytes(data)
    return observed


def installed_preprocessing() -> Preprocessing:
    """The ``preprocessing`` block pinned to the installed decoder and resampler."""
    from ser._internal.bench.preprocess import installed_codecs

    decoder, resampler = installed_codecs()
    return {
        "call": {"analysis_config": dict(CALL_CONFIG), "language": None},  # type: ignore[typeddict-item]
        "contract": PREPROCESSING_CONTRACT,
        "decoder": {**decoder, "options": dict(DECODER_OPTIONS)},
        "resampler": {**resampler, "options": dict(RESAMPLER_OPTIONS)},
        "target_sample_rate_hz": TARGET_SAMPLE_RATE_HZ,
        "timeout_seconds": PROTOCOL_TIMEOUT_SECONDS,
    }


@dataclass(frozen=True, slots=True)
class LedgerInput:
    """What the exclusions and the split of a row read."""

    dataset: str
    sample_id: str
    label: str | None
    audio_sha256: str | None
    nodes: tuple[str, ...]


def assign(
    rows: Sequence[LedgerInput],
    roles: Mapping[str, DatasetRole],
    languages: Mapping[str, str],
) -> list[SplitLedgerEntry]:
    """The split ledger of protocol 5.5: reasons in the order of 2.1, 4.1, 5.1, 5.3, 5.4.

    Two rows in no speaker group have the same (absent) group for 5.1.

    Raises:
        BuildError: A role other than ``train_dev_test`` or ``test_only``.
    """
    for role in roles.values():
        if role not in ("train_dev_test", "test_only"):
            raise BuildError(f"the builder does not build a {role} dataset")
    groups = speaker_groups(
        [
            {"dataset": r.dataset, "kind": "row", "nodes": list(r.nodes), "sample_id": r.sample_id}
            for r in rows
        ]
    )
    group = {(r.dataset, r.sample_id): groups[(r.dataset, r.sample_id)] for r in rows}
    reason: dict[tuple[str, str], LedgerReason] = {}
    split: dict[tuple[str, str], Split] = {}

    def exclude(key: tuple[str, str], why: LedgerReason) -> None:
        if key not in reason:
            reason[key], split[key] = why, "excluded"

    for r in rows:
        key = (r.dataset, r.sample_id)
        if r.audio_sha256 is None:
            exclude(key, "decode_invalid")
        elif r.label is None:
            exclude(key, "label_not_scored")
    _exclude_duplicates(rows, group, exclude)
    _assign_components(rows, roles, group, reason, split)
    for dataset, role in roles.items():
        kept = {split[(r.dataset, r.sample_id)] for r in rows if r.dataset == dataset} - {
            "excluded"
        }
        required = {"test"} if role == "test_only" else {"train", "dev", "test"}
        if not required <= kept:
            for r in rows:
                if r.dataset == dataset and split[(r.dataset, r.sample_id)] != "excluded":
                    reason[(r.dataset, r.sample_id)] = "empty_partition"
                    split[(r.dataset, r.sample_id)] = "excluded"
    return [
        {
            "audio_sha256": r.audio_sha256,
            "dataset": r.dataset,
            "label": r.label,
            "language": languages[r.dataset],
            "reason": reason[(r.dataset, r.sample_id)],
            "sample_id": r.sample_id,
            "speaker_group": group[(r.dataset, r.sample_id)],
            "split": split[(r.dataset, r.sample_id)],
        }
        for r in sorted(rows, key=lambda r: (r.dataset, r.sample_id))
    ]


def _exclude_duplicates(
    rows: Sequence[LedgerInput],
    group: Mapping[tuple[str, str], str | None],
    exclude: Callable[[tuple[str, str], LedgerReason], None],
) -> None:
    """Protocol 5.1 over every row with a non-null ``audio_sha256``."""
    by_audio: dict[str, list[LedgerInput]] = defaultdict(list)
    for r in rows:
        if r.audio_sha256 is not None:
            by_audio[r.audio_sha256].append(r)
    for members in by_audio.values():
        if len(members) < 2:
            continue
        keys = [(m.dataset, m.sample_id) for m in members]
        datasets = {m.dataset for m in members}
        labels = {m.label for m in members}
        member_groups = {group[k] for k in keys}
        if len(datasets) == 1 and len(labels) == 1 and None not in labels:
            if len(member_groups) == 1:
                first = min(keys, key=lambda k: k[1])
                for k in keys:
                    if k != first:
                        exclude(k, "duplicate_same_label")
                continue
        why: LedgerReason = (
            "duplicate_conflicting_label" if len(labels) > 1 else "duplicate_identity_conflict"
        )
        for k in keys:
            exclude(k, why)


def _assign_components(
    rows: Sequence[LedgerInput],
    roles: Mapping[str, DatasetRole],
    group: Mapping[tuple[str, str], str | None],
    reason: dict[tuple[str, str], LedgerReason],
    split: dict[tuple[str, str], Split],
) -> None:
    """Protocol 5.3 rules 3 and 4, then 5.4; quarantine and official splits never apply
    to the datasets this builder takes (no training-only role, no official split)."""
    components: dict[str, list[LedgerInput]] = defaultdict(list)
    for r in rows:
        component = group[(r.dataset, r.sample_id)]
        if component is not None:
            components[component].append(r)
    by_dataset: dict[str, list[str]] = defaultdict(list)
    placed: dict[str, Split] = {}
    for component, members in components.items():
        owners = sorted({m.dataset for m in members if roles[m.dataset] == "train_dev_test"})
        if owners:
            by_dataset[owners[0]].append(component)
        else:
            placed[component] = "test"
    too_few: set[str] = set()
    for dataset, owned in by_dataset.items():
        if len(owned) < 3:
            too_few.update(owned)
            continue
        counts = generated_split_counts(len(owned))
        for index, component in enumerate(generated_split_order(dataset, owned)):
            placed[component] = (
                "train"
                if index < counts.train
                else "dev" if index < counts.train + counts.dev else "test"
            )
    for r in rows:
        key = (r.dataset, r.sample_id)
        if key in reason:
            continue
        component = group[key]
        role = roles[r.dataset]
        if component is None:
            if role == "test_only":
                reason[key], split[key] = "test_only_dataset", "test"
            else:
                reason[key], split[key] = "no_speaker_identity", "excluded"
        elif component in too_few:
            reason[key], split[key] = "too_few_speaker_groups", "excluded"
        elif role == "test_only" and placed[component] != "test":
            reason[key], split[key] = "speaker_in_training_partition", "excluded"
        elif component in {c for owned in by_dataset.values() for c in owned}:
            reason[key], split[key] = "assigned", placed[component]
        else:
            reason[key], split[key] = "test_only_dataset", "test"


@dataclass(frozen=True, slots=True)
class BuildResult:
    manifest_sha256: str
    split_ledger_sha256: str
    identity_ledger_sha256: str
    not_admitted: tuple[str, ...]
    """Candidates left out because their record is missing or fails a check."""


def build_bundle(
    inventory: SourceInventory,
    out: Path,
    bundle_id: str,
    policy: SourcePolicy,
    workers: int = 1,
) -> BuildResult:
    """Writes the bundle into ``out``, which must not exist.

    Each dataset is bound to its policy entry; a candidate enters only if its record
    admits it (protocol 3) and is otherwise absent from the bundle.

    Raises:
        SourceChangedError: A file's bytes differ from those ``hash_sources`` hashed.
        BuildError: ``out`` exists, a dataset is not its policy entry, or ``assign``
            refuses.
    """
    if out.exists():
        raise BuildError("the output directory exists")
    records: dict[str, bytes] = {}
    not_admitted: list[str] = []
    for dataset in inventory.datasets:
        if _bind(dataset, policy)["role"] == "test-only candidate":
            record = _admitted(dataset, inventory)
            if record is None:
                not_admitted.append(dataset.id)
            else:
                records[dataset.id] = record
    if len(not_admitted) == len(inventory.datasets):
        raise BuildError("no dataset is admitted, so there is no bundle to write")
    inventory = SourceInventory(
        tuple(d for d in inventory.datasets if d.id not in not_admitted),
        tuple(r for r in inventory.rows if r.dataset not in not_admitted),
        {d: b for d, b in inventory.listings.items() if d not in not_admitted},
    )
    preprocessing = installed_preprocessing()
    sources = {d.id: d for d in inventory.datasets}
    tasks = [
        (
            sources[r.dataset].root / r.path,
            r.source_sha256,
            (
                None
                if r.sample_id.startswith(f"{r.dataset}!")
                else out / AUDIO_DIR / r.dataset / r.path
            ),
            preprocessing["decoder"],
            preprocessing["resampler"],
        )
        for r in inventory.rows
    ]
    out.mkdir(parents=True)
    if workers > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            observed = list(pool.map(_observe_row, tasks, chunksize=16))
    else:
        observed = [_observe_row(task) for task in tasks]
    bundle_rows: list[BundleRow] = []
    inputs: list[LedgerInput] = []
    identity: list[IdentityLedgerEntry] = []
    for row, seen in zip(inventory.rows, observed, strict=True):
        source = sources[row.dataset]
        raw = _text(source.raw_category(row.path))
        speaker = _text(source.speaker(row.path)) if source.speaker_identity else None
        nodes = (f"{row.dataset}:speaker:{speaker}",) if speaker is not None else ()
        kept = seen.audio_sha256 is not None
        bundle_rows.append(
            {
                "audio_path": row.path if kept else None,
                "dataset": row.dataset,
                "native_sample_rate_hz": seen.native_sample_rate_hz,
                "official_split": None,
                "raw_category": raw,
                "sample_id": row.sample_id,
                "segment": None,
                "source_sha256": row.source_sha256 if kept else None,
            }
        )
        inputs.append(
            LedgerInput(
                row.dataset,
                row.sample_id,
                None if raw is None else source.category_map.get(raw),
                seen.audio_sha256,
                nodes,
            )
        )
        identity.append(
            {
                "dataset": row.dataset,
                "kind": "row",
                "nodes": list(nodes),
                "sample_id": row.sample_id,
            }
        )
    ledger = assign(
        inputs,
        {d.id: d.role for d in inventory.datasets},
        {d.id: d.language for d in inventory.datasets},
    )
    files: dict[str, bytes] = {
        BUNDLE_ROWS_FILE: b"".join(dumps_line(r) for r in bundle_rows),
        SPLIT_LEDGER_FILE: serialise_split_ledger(ledger),
        IDENTITY_LEDGER_FILE: serialise_identity_ledger(identity),
    }
    for dataset in inventory.datasets:
        files[f"{LISTINGS_DIR}/{dataset.id}.txt"] = inventory.listings[dataset.id]
        files[f"{CARDS_DIR}/{dataset.id}.json"] = dumps_document(_card(dataset, bundle_rows))
    for dataset_id, record in records.items():
        files[f"{RECORDS_DIR}/{dataset_id}.json"] = record
    manifest = {
        "bundle_id": bundle_id,
        "contracts": {
            "audio_hash": AUDIO_HASH_CONTRACT,
            "dataset_card": SCHEMA_DATASET_CARD,
            "identity_ledger": SCHEMA_IDENTITY_LEDGER,
            "preprocessing": PREPROCESSING_CONTRACT,
            "rows": SCHEMA_BUNDLE_ROWS,
            "split_ledger": SCHEMA_SPLIT_LEDGER,
        },
        "datasets": [
            {
                "card_sha256": sha256_hex(files[f"{CARDS_DIR}/{d.id}.json"]),
                "id": d.id,
                "label_set_id": d.label_set_id,
                "language": d.language,
                "qualification_record_sha256": (
                    sha256_hex(records[d.id]) if d.id in records else None
                ),
                "role": d.role,
                "source_listing_sha256": sha256_hex(inventory.listings[d.id]),
                "source_revision": d.revision,
                "speaker_identity": d.speaker_identity,
            }
            for d in inventory.datasets
        ],
        "identity_ledger_sha256": sha256_hex(files[IDENTITY_LEDGER_FILE]),
        "label_sets": {REFERENCE_LABEL_SET_ID: list(REFERENCE_LABELS)}
        | {d.label_set_id: list(d.labels) for d in inventory.datasets},
        "preprocessing": preprocessing,
        "protocol": {
            "document_sha256": PROTOCOL_DOCUMENT_SHA256,
            "id": PROTOCOL_ID,
            "version": PROTOCOL_VERSION,
        },
        "rows_sha256": sha256_hex(files[BUNDLE_ROWS_FILE]),
        "schema": SCHEMA_BUNDLE,
        "source_policy_sha256": sha256_hex(policy.data),
        "split_ledger_sha256": sha256_hex(files[SPLIT_LEDGER_FILE]),
        "split_seed": SPLIT_SEED,
    }
    files[BUNDLE_MANIFEST_FILE] = dumps_document(manifest)
    for relative, data in files.items():
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return BuildResult(
        manifest_sha256=sha256_hex(files[BUNDLE_MANIFEST_FILE]),
        split_ledger_sha256=sha256_hex(files[SPLIT_LEDGER_FILE]),
        identity_ledger_sha256=sha256_hex(files[IDENTITY_LEDGER_FILE]),
        not_admitted=tuple(not_admitted),
    )


def _text(value: str | None) -> str | None:
    """``value`` if it can be written as UTF-8; a name field of an undecodable path is not."""
    if value is None:
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value


def _card(dataset: DatasetSource, rows: Sequence[BundleRow]) -> DatasetCard:
    own = [r for r in rows if r["dataset"] == dataset.id]
    return {
        "catalogue_policy": dataset.catalogue_policy,
        "category_map": dict(dataset.category_map),
        "dataset": dataset.id,
        "licence_id": dataset.licence_id,
        "may_share": [],
        "native_sample_rates_hz": sorted(
            {rate for r in own if (rate := r["native_sample_rate_hz"]) is not None}
        ),
        "official_split": {"evidence_url": None, "exists": False, "speaker_disjoint": False},
        "raw_category_source": dataset.raw_category_source,
        "revision": dataset.revision,
        "row_count": len(own),
        "same_identity": [],
        "schema": SCHEMA_DATASET_CARD,
        "source_collections": [dataset.source_collection],
        "source_url": dataset.source_url,
        "speaker_identity": dataset.speaker_identity,
    }


def _wav_files(pattern: str) -> Callable[[Path], Sequence[str]]:
    def files(root: Path) -> Sequence[str]:
        return [p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file()]

    return files


def _field(separator: str, index: int, casefold: bool = False) -> Callable[[str], str | None]:
    def read(path: str) -> str | None:
        fields = Path(path).stem.split(separator)
        if len(fields) <= index or not fields[index]:
            return None
        return fields[index].casefold() if casefold else fields[index]

    return read


def ravdess(root: Path) -> DatasetSource:
    """``ravdess`` (protocol 3, 4.1): ``Actor_*/*.wav``; actor and category in the name."""
    from ser._internal.data.adapters.ravdess import (
        RAVDESS_DATASET_LICENSE_ID,
        RAVDESS_DATASET_POLICY_ID,
        RAVDESS_DATASET_REVISION,
        RAVDESS_SOURCE_URL,
    )

    return DatasetSource(
        id="ravdess",
        root=root,
        language="en",
        role="train_dev_test",
        label_set_id="ravdess-8-v1",
        labels=REFERENCE_LABELS,
        category_map={
            "01": "neutral",
            "02": "calm",
            "03": "happy",
            "04": "sad",
            "05": "angry",
            "06": "fearful",
            "07": "disgust",
            "08": "surprised",
        },
        raw_category_source="third `-`-separated field of the file name",
        normalisation="none",
        speaker_identity=True,
        licence_id=RAVDESS_DATASET_LICENSE_ID,
        catalogue_policy=RAVDESS_DATASET_POLICY_ID,
        source_url=RAVDESS_SOURCE_URL,
        revision=RAVDESS_DATASET_REVISION,
        source_collection="ravdess",
        files=_wav_files("Actor_*/*.wav"),
        raw_category=_field("-", 2),
        speaker=_field("-", 6),
    )


def crema_d(root: Path) -> DatasetSource:
    """``crema-d`` (protocol 3, 4.1): ``AudioWAV/*.wav``; actor and category in the name."""
    from ser._internal.data.adapters.crema_d import (
        CREMA_D_DATASET_LICENSE_ID,
        CREMA_D_DATASET_POLICY_ID,
        CREMA_D_DATASET_REVISION,
        CREMA_D_SOURCE_URL,
    )

    return DatasetSource(
        id="crema-d",
        root=root,
        language="en",
        role="train_dev_test",
        label_set_id="crema-d-6-v1",
        labels=("angry", "disgust", "fearful", "happy", "neutral", "sad"),
        category_map={
            "ANG": "angry",
            "DIS": "disgust",
            "FEA": "fearful",
            "HAP": "happy",
            "NEU": "neutral",
            "SAD": "sad",
        },
        raw_category_source="third `_`-separated field of the file name",
        normalisation="none",
        speaker_identity=True,
        licence_id=CREMA_D_DATASET_LICENSE_ID,
        catalogue_policy=CREMA_D_DATASET_POLICY_ID,
        source_url=CREMA_D_SOURCE_URL,
        revision=CREMA_D_DATASET_REVISION,
        source_collection="crema-d",
        files=_wav_files("AudioWAV/*.wav"),
        raw_category=_field("_", 2),
        speaker=_field("_", 0),
    )


MESD_HUMAN_RECORDINGS: Final = "cy34mh68j9-5/Mexican Emotional Speech Database (MESD)"
"""The folder of MESD's 862 human recordings, relative to the extracted release. The
release's naturalness-reduced files are derived from them by processing: they are not
source recordings of the dataset and not rows."""


MESD_QUALIFICATION_RECORD_SHA256: Final = (
    "6f39c7f8341eb7b9fc25a671141ca907cbdfedbd1864c80252f6c9d96b949c40"
)
"""SHA-256 of ``benchmarks/datasets/records/mesd.json``; any other record is refused."""


def mesd(root: Path, qualification_record: Path | None) -> DatasetSource:
    """``mesd`` (protocol 3, 4.1) as test-only, its root the extracted release: the WAV
    files of the human recordings; the category is the first ``_``-separated field of
    the name, case-folded."""
    from ser._internal.data.catalog.public_datasets import (
        MESD_DATASET_LICENSE_ID,
        MESD_DATASET_POLICY_ID,
        MESD_DATASET_REVISION,
        MESD_SOURCE_URL,
    )

    return DatasetSource(
        id="mesd",
        root=root,
        language="es",
        role="test_only",
        label_set_id="mesd-6-v1",
        labels=("angry", "disgust", "fearful", "happy", "neutral", "sad"),
        category_map={
            "anger": "angry",
            "disgust": "disgust",
            "fear": "fearful",
            "happiness": "happy",
            "neutral": "neutral",
            "sadness": "sad",
        },
        raw_category_source="category named by the source (D4-2 records where)",
        normalisation="casefold",
        speaker_identity=False,
        licence_id=MESD_DATASET_LICENSE_ID,
        catalogue_policy=MESD_DATASET_POLICY_ID,
        source_url=MESD_SOURCE_URL,
        revision=MESD_DATASET_REVISION,
        source_collection="mesd",
        files=_wav_files(f"{MESD_HUMAN_RECORDINGS}/*.wav"),
        raw_category=_field("_", 0, casefold=True),
        speaker=lambda _: None,
        qualification_record=qualification_record,
        qualification_record_sha256=MESD_QUALIFICATION_RECORD_SHA256,
    )


__all__ = [
    "CALL_CONFIG",
    "MESD_HUMAN_RECORDINGS",
    "MESD_QUALIFICATION_RECORD_SHA256",
    "content_revision",
    "SourcePolicy",
    "load_source_policy",
    "qualification_record",
    "BuildError",
    "BuildResult",
    "DatasetSource",
    "LedgerInput",
    "Observed",
    "SourceChangedError",
    "SourceInventory",
    "SourceRow",
    "assign",
    "build_bundle",
    "crema_d",
    "hash_sources",
    "installed_preprocessing",
    "mesd",
    "observe",
    "ravdess",
]
