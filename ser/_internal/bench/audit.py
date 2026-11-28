"""The leakage audit of protocol 6: checks A1 to A7 and the exact text of 6.2.

Pure: it reads a ``LoadedBundle`` and an optional provenance assessment, never a file.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ser._internal.bench.bundle import LoadedBundle
from ser._internal.bench.contracts import AuditProvenance
from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser._internal.bench.provenance import ProvenanceAssessment


@dataclass(frozen=True, slots=True)
class PairCounts:
    train_dev: int
    train_test: int
    dev_test: int


@dataclass(frozen=True, slots=True)
class AuditResult:
    """Every number of the 6.2 block, the offending ids, and the outcome."""

    bundle_id: str
    ledger_recorded: str
    ledger_recomputed: str
    identity_recorded: str
    identity_recomputed: str
    manifest_rows: int
    ledger_rows: int
    missing_from_ledger: int
    missing_from_manifest: int
    rows: int
    split_counts: Mapping[str, int]
    shared_speakers: PairCounts
    unresolved_pairs: int
    shared_audio: PairCounts
    duplicate_audio_scored: int
    model_provenance: AuditProvenance
    test_overlap_datasets: int | None
    source_in_training: frozenset[str]
    """A7: test-only datasets without speaker identity sharing a source collection
    with a dataset that has train rows. Never printed; it sets the dataset flag."""
    offending_ids: tuple[str, ...]
    """Sorted, unique: A2 sample ids, A3 group ids, A4 and A5 audio hashes."""

    @property
    def passed(self) -> bool:
        """A1 to A5 pass; A6, A7 and ``unresolved_pairs`` never fail the audit."""
        raise NotImplementedError(NOT_IMPLEMENTED)


def run_audit(bundle: LoadedBundle, provenance: ProvenanceAssessment | None) -> AuditResult:
    """Checks A1 to A7 over all datasets together.

    ``provenance`` is ``None`` only for the stand-alone audit; the result then has
    ``model_provenance == "not_checked"`` and ``test_overlap_datasets is None``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def render_audit(result: AuditResult) -> str:
    """The ten lines of protocol 6.2, then the offending ids if it failed, each with LF."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["AuditResult", "PairCounts", "render_audit", "run_audit"]
