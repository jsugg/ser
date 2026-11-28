"""Reads a ``ser.bench.bundle/v1`` directory and refuses one that breaks the contract.

Load checks L1 to L9 (ADR 0003, decision 1) are structural: a bundle that passes them
is well formed, not necessarily leak-free. Audit checks A1 to A5 (``audit.py``) decide
that, and need the recomputed digests this module records rather than enforces.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from ser._internal.bench.contracts import (
    BundleManifest,
    BundleRow,
    DatasetCard,
    DatasetRole,
    IdentityLedgerEntry,
    LedgerReason,
    Split,
    SplitLedgerEntry,
)
from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser._internal.bench.identity import ListingRecord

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


def protocol_dataset_rule(dataset_id: str) -> DatasetRule | None:
    """The rule of protocol section 3's table and 4.1's maps for ``dataset_id``.

    ``None`` for an id starting with ``SYNTHETIC_DATASET_PREFIX``: generated test data,
    any role, qualification and category map unchecked. Every other id the table does
    not list gets ``DatasetRule(frozenset(), False, None)``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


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
    raise NotImplementedError(NOT_IMPLEMENTED)


def scored_entries(bundle: LoadedBundle, dataset: str) -> tuple[SplitLedgerEntry, ...]:
    """``split == "test"`` and non-null ``label`` rows of ``dataset``, in ledger order."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def row_for(bundle: LoadedBundle, dataset: str, sample_id: str) -> BundleRow:
    """The rows-file entry of one ledger row (A2 having passed, it exists)."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def verify_scored_audio(bundle: LoadedBundle) -> None:
    """L9: every scored row's file exists in the bundle and has its ``source_sha256``.

    Raises:
        BundleError: check ``L9``: ``bundle_invalid`` if the path resolves outside
            ``audio/<dataset>/`` or through a symbolic link; ``bundle_audio_missing``
            if there is no regular file; ``bundle_audio_changed`` if its SHA-256
            differs. The message names the ``sample_id``, never a path.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def audio_bytes(bundle: LoadedBundle, row: BundleRow) -> bytes:
    """Raw bytes of ``audio/<dataset>/<audio_path>``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "DISPOSITIONS",
    "DatasetRule",
    "LoadedBundle",
    "audio_bytes",
    "load_bundle",
    "protocol_dataset_rule",
    "row_for",
    "scored_entries",
    "verify_scored_audio",
]
