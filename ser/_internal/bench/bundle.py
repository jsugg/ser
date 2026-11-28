"""Reads a ``ser.bench.bundle/v1`` directory and refuses one that breaks the contract.

Load checks L1 to L8 (ADR 0002, decision 1) are structural: a bundle that passes them
is well formed, not necessarily leak-free. Audit checks A1 to A5 (``audit.py``) decide
that, and need the recomputed digests this module records rather than enforces.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ser._internal.bench.contracts import (
    BundleManifest,
    BundleRow,
    DatasetCard,
    IdentityLedgerEntry,
    SplitLedgerEntry,
)
from ser._internal.bench.errors import NOT_IMPLEMENTED


@dataclass(frozen=True, slots=True)
class LoadedBundle:
    """A bundle that passed L1 to L7; every sequence is in its file's order."""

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


def load_bundle(root: Path) -> LoadedBundle:
    """Reads the bundle at ``root`` without reading any audio.

    Raises:
        BundleError: ``bundle_unreadable`` if a fixed file is missing or not UTF-8 JSON;
            ``protocol_mismatch`` if the manifest names another protocol document
            (L1); ``bundle_invalid`` for any failed check L2 to L7.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def scored_entries(bundle: LoadedBundle, dataset: str) -> tuple[SplitLedgerEntry, ...]:
    """``split == "test"`` and non-null ``label`` rows of ``dataset``, in ledger order."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def row_for(bundle: LoadedBundle, dataset: str, sample_id: str) -> BundleRow:
    """The rows-file entry of one ledger row (A2 having passed, it exists)."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def verify_scored_audio(bundle: LoadedBundle) -> None:
    """L8: every scored row's file exists in the bundle and has its ``source_sha256``.

    Raises:
        BundleError: ``bundle_audio_missing`` or ``bundle_audio_changed``; the message
            names the ``sample_id``, never a path.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def audio_bytes(bundle: LoadedBundle, row: BundleRow) -> bytes:
    """Raw bytes of ``audio/<dataset>/<audio_path>``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "LoadedBundle",
    "audio_bytes",
    "load_bundle",
    "row_for",
    "scored_entries",
    "verify_scored_audio",
]
