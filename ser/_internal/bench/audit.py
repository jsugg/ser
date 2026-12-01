"""The leakage audit of protocol 6: checks A1 to A7 and the exact text of 6.2.

Pure: it reads a ``LoadedBundle`` and an optional provenance assessment, never a file.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from ser._internal.bench.bundle import LoadedBundle
from ser._internal.bench.contracts import PROTOCOL_VERSION, AuditProvenance, Split
from ser._internal.bench.provenance import ProvenanceAssessment

_PARTITIONS: Final[tuple[Split, Split, Split]] = ("train", "dev", "test")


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
        return (
            self.ledger_recorded == self.ledger_recomputed
            and self.identity_recorded == self.identity_recomputed
            and not self.offending_ids
        )


def run_audit(bundle: LoadedBundle, provenance: ProvenanceAssessment | None) -> AuditResult:
    """Checks A1 to A7 over all datasets together.

    ``provenance`` is ``None`` only for the stand-alone audit; the result then has
    ``model_provenance == "not_checked"`` and ``test_overlap_datasets is None``.
    """
    manifest = bundle.manifest
    ledger = bundle.split_ledger
    manifest_keys = {(r["dataset"], r["sample_id"]) for r in bundle.rows}
    ledger_count = Counter((e["dataset"], e["sample_id"]) for e in ledger)
    missing_from_ledger = manifest_keys - ledger_count.keys()
    missing_from_manifest = ledger_count.keys() - manifest_keys
    repeated = {key for key, n in ledger_count.items() if n > 1}
    a2 = {sample_id for _, sample_id in missing_from_ledger | missing_from_manifest | repeated}

    groups = _by_partition((e["split"], e["speaker_group"]) for e in ledger)
    audio = _by_partition((e["split"], e["audio_sha256"]) for e in ledger)
    shared_speakers, a3 = _shared(groups)
    shared_audio, a4 = _shared(audio)
    kept_audio = Counter(
        e["audio_sha256"] for e in ledger if e["split"] != "excluded" and e["audio_sha256"]
    )
    a5 = {digest for digest, n in kept_audio.items() if n > 1}

    with_train = {e["dataset"] for e in ledger if e["split"] == "train"}
    collections = {d: frozenset(c["source_collections"]) for d, c in bundle.cards.items()}
    source_in_training = frozenset(
        d["id"]
        for d in manifest["datasets"]
        if d["role"] == "test_only"
        and not d["speaker_identity"]
        and any(
            not collections.get(d["id"], frozenset()).isdisjoint(collections.get(t, frozenset()))
            for t in with_train - {d["id"]}
        )
    )
    return AuditResult(
        bundle_id=manifest["bundle_id"],
        ledger_recorded=manifest["split_ledger_sha256"],
        ledger_recomputed=bundle.split_ledger_sha256,
        identity_recorded=manifest["identity_ledger_sha256"],
        identity_recomputed=bundle.identity_ledger_sha256,
        manifest_rows=len(bundle.rows),
        ledger_rows=len(ledger),
        missing_from_ledger=len(missing_from_ledger),
        missing_from_manifest=len(missing_from_manifest),
        rows=len(ledger),
        split_counts={
            split: sum(1 for e in ledger if e["split"] == split)
            for split in (*_PARTITIONS, "excluded")
        },
        shared_speakers=shared_speakers,
        unresolved_pairs=sum(
            1 for e in bundle.identity_ledger if e["kind"] == "pair" and e["status"] == "unresolved"
        ),
        shared_audio=shared_audio,
        duplicate_audio_scored=len(a5),
        model_provenance="not_checked" if provenance is None else provenance.level,
        test_overlap_datasets=None if provenance is None else len(provenance.test_overlap),
        source_in_training=source_in_training,
        offending_ids=tuple(sorted(a2 | a3 | a4 | a5)),
    )


def _by_partition(pairs: Iterable[tuple[str, str | None]]) -> dict[str, set[str]]:
    """The non-null values of each of train, dev and test."""
    found: dict[str, set[str]] = {split: set() for split in _PARTITIONS}
    for split, value in pairs:
        if value is not None and split in found:
            found[split].add(value)
    return found


def _shared(values: Mapping[str, set[str]]) -> tuple[PairCounts, set[str]]:
    """Per pair of partitions, how many values both hold; and every such value."""
    shared = {(a, b): values[a] & values[b] for a, b in itertools.combinations(_PARTITIONS, 2)}
    counts = PairCounts(
        train_dev=len(shared["train", "dev"]),
        train_test=len(shared["train", "test"]),
        dev_test=len(shared["dev", "test"]),
    )
    return counts, set().union(*shared.values())


def render_audit(result: AuditResult) -> str:
    """The ten lines of protocol 6.2, then the offending ids if it failed, each with LF."""
    r = result
    splits = r.split_counts
    overlap = "null" if r.test_overlap_datasets is None else str(r.test_overlap_datasets)
    lines = [
        f"ser-bench leakage-audit protocol={PROTOCOL_VERSION} bundle={r.bundle_id}",
        f"ledger_sha256={r.ledger_recorded} recomputed={r.ledger_recomputed} "
        f"match={_bool(r.ledger_recorded == r.ledger_recomputed)}",
        f"identity_ledger_sha256={r.identity_recorded} recomputed={r.identity_recomputed} "
        f"match={_bool(r.identity_recorded == r.identity_recomputed)}",
        f"manifest_rows={r.manifest_rows} ledger_rows={r.ledger_rows} "
        f"missing_from_ledger={r.missing_from_ledger} "
        f"missing_from_manifest={r.missing_from_manifest}",
        f"rows={r.rows} train={splits['train']} dev={splits['dev']} test={splits['test']} "
        f"excluded={splits['excluded']}",
        f"shared_speakers {_pairs(r.shared_speakers)} unresolved_pairs={r.unresolved_pairs}",
        f"shared_audio {_pairs(r.shared_audio)}",
        f"duplicate_audio_scored={r.duplicate_audio_scored}",
        f"model_provenance={r.model_provenance} test_overlap_datasets={overlap}",
        f"result={'PASS' if r.passed else 'FAIL'}",
    ]
    if not r.passed:
        lines.extend(r.offending_ids)
    return "".join(line + "\n" for line in lines)


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _pairs(counts: PairCounts) -> str:
    return f"train/dev={counts.train_dev} train/test={counts.train_test} dev/test={counts.dev_test}"


__all__ = ["AuditResult", "PairCounts", "render_audit", "run_audit"]
