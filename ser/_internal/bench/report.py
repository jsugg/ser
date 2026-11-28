"""Builds ``report.json`` (``ser.bench.report/v1``) from archived observations only.

Pure: every input is bytes or a parsed object already checked. The same inputs give the
same bytes, so a replay of a run's ``inputs/`` and ``predictions/`` reproduces it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ser._internal.bench.audit import AuditResult
from ser._internal.bench.bundle import LoadedBundle
from ser._internal.bench.contracts import (
    CodeVersion,
    Configuration,
    OwnRecordings,
    ReplayManifest,
    Report,
    SelectionPlan,
    SelectionPlanRef,
)
from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser._internal.bench.predictions import PredictionsArchive
from ser._internal.bench.provenance import LoadedModelCard, ProvenanceAssessment


@dataclass(frozen=True, slots=True)
class ScoringInputs:
    """Everything a report depends on; nothing else is read."""

    bundle: LoadedBundle
    audit: AuditResult
    model: LoadedModelCard
    model_assessment: ProvenanceAssessment
    comparator: LoadedModelCard
    comparator_assessment: ProvenanceAssessment
    archives: Mapping[Configuration, PredictionsArchive]
    archive_sha256: Mapping[Configuration, str]
    selection_plan: SelectionPlan | None
    selection_plan_sha256: str | None
    selection_plan_ref: SelectionPlanRef | None
    """The designated plan commit and path the plan was read from (decision 10)."""
    own_recordings: OwnRecordings | None
    code: CodeVersion


def build_report(inputs: ScoringInputs, replay_manifest_sha256: str) -> Report:
    """Every value of protocol 8.2, 8.4, 9 and 10.4, as decimal strings and integers.

    ``datasets`` are the bundle's train/dev/test and test-only datasets in code-point
    order; each has results ``model``, ``fast@16k``, ``fast@native``, ``chance`` and
    ``majority``, all on the model's ``K`` (protocol 9: the same test partition and
    scored label set as the model). Separately, for U11, ``fast@16k`` is rescored on
    exactly ``K*_d`` of every ``d ∈ D_ℓ`` (``score_row`` with ``scored = K*_d``) into
    ``acceptance.languages[*].comparator_datasets``; ``comparator_uar`` is their mean.
    Both are reported whether or not a plan is present; only a plan freezes them.
    ``acceptance.accepted`` uses ``decision.portuguese_recorded``, never the ``pt``
    status or turn count.

    Arrays are ordered as decision 5 fixes: flags by code point, ``configurations`` as
    ``CONFIGURATIONS``, languages as ``BENCHMARK_LANGUAGES``, datasets and
    ``comparator_datasets`` by id, ``sample_rates_fed_hz`` ascending without duplicates.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def build_replay_manifest(inputs: ScoringInputs) -> ReplayManifest:
    """Binds every input file of ``inputs`` by name and SHA-256 (``replay.json``), with
    ``selection_plan`` the plan reference ``inputs.selection_plan_ref``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def serialise_report(report: Report) -> bytes:
    """``canonical_json.dumps_document(report)``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["ScoringInputs", "build_replay_manifest", "build_report", "serialise_report"]
