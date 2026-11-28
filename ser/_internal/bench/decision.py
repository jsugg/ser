"""Acceptance (protocol 10.4), "A beats B" (10.2), cost order (10.3) and selection (10.5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ser._internal.bench.contracts import (
    AcceptanceLanguage,
    CallOptions,
    CodeVersion,
    CostCandidate,
    OwnRecordings,
    ProvenanceLevel,
    ResultFlag,
    SelectionPlan,
)
from ser._internal.bench.errors import NOT_IMPLEMENTED


def familywise_levels(m: int) -> tuple[Fraction, Fraction]:
    """``(0.025/M, 1 − 0.025/M)``.

    Raises:
        ValueError: ``m < 1``. With ``M = 0`` there is no confirmatory interval and no
            tail level is computed.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def bonferroni_m(candidates: int, required_contrasts: int) -> int:
    """``M = C(candidates, 2) × required_contrasts``, the literal product of protocol 10.2.

    Pairs are unordered with a fixed orientation (``a`` has the smaller
    ``artifact_sha256``), because the reverse contrast negates the same interval. No
    floor: ``bonferroni_m(1, 2) == 0`` and ``bonferroni_m(3, 2) == 6``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


@dataclass(frozen=True, slots=True)
class LanguageValues:
    """Exact point values of one benchmark language on ``D_ℓ`` and ``K*_d``."""

    language: str
    uar: Fraction | None
    chance: Fraction | None
    comparator_uar: Fraction | None
    ece: Fraction | None
    n_failed: int | None
    own_recordings_turns: int | None
    model_flags_on_required: tuple[ResultFlag, ...]


def acceptance_language(values: LanguageValues, *, plan_present: bool) -> AcceptanceLanguage:
    """Conditions 1 to 5 of 10.4 for one language.

    Each side is rounded half to even to six places, then compared exactly:
    ``R(UAR) ≥ R(2·chance)``, ``R(UAR) ≥ R(UAR_fast + 1/10)``, ``R(ECE) ≤ 1/10``. A
    null side fails. ``comparator_uar`` is ``fast@16k`` rescored on ``D_ℓ`` and
    ``K*_d`` (never its descriptive result on the model's ``K``), and only a plan that
    passed ``check_plan_against_run`` freezes it: with ``plan_present`` false condition
    2 is false and ``comparator_uar`` is reported but not used.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def portuguese_status(own: OwnRecordings | None) -> tuple[str | None, int | None]:
    """``(status, turns)`` of ``pt``, or ``(None, None)`` without an own-recordings file
    or without a ``pt`` entry; reported as given, never compared with a threshold."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def portuguese_recorded(own: OwnRecordings | None) -> bool:
    """The last clause of 10.4: the E3-4 Portuguese check "is recorded".

    A presence condition (O9): true iff ``own`` has an entry for ``pt``, whatever its
    status and turn count (``not_recorded`` with zero or null turns included); false
    without an own-recordings file or without a ``pt`` entry.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def beats(contrasts: Sequence[tuple[Fraction, Fraction] | None]) -> bool:
    """Every interval non-null with upper ``≥ 0``, and at least one lower ``> 0``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def cost_order_key(candidate: CostCandidate) -> tuple[Fraction, int, int, str]:
    """p95 time per audio second, peak memory, file size, then ``artifact_sha256``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def check_plan(plan: SelectionPlan) -> None:
    """Internal consistency of a plan, before any bundle or model is read.

    ``familywise.candidate_pairs == C(len(candidates), 2)``, ``familywise.m ==
    bonferroni_m(len(candidates), familywise.required_contrasts)``; thresholds equal
    10.4; ``candidates`` sorted by ``artifact_sha256`` without duplicates;
    ``languages`` are exactly ``en`` and ``es`` in that order; every candidate's
    ``label_set_id`` is ``ser-8-v1`` and its ``provenance`` is not ``unknown``.

    Raises:
        PlanError: ``plan_invalid``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


@dataclass(frozen=True, slots=True)
class RunIdentity:
    """What a run observes: built by ``run`` before any observation, and by ``replay_run``
    from a run's verified files (its check 7), then compared with the plan."""

    protocol_document_sha256: str
    bundle_id: str
    manifest_sha256: str
    split_ledger_sha256: str
    model_artifact_sha256: str
    model_card_sha256: str
    model_label_set_id: str
    model_provenance: ProvenanceLevel
    """``provenance.effective_level`` of the model card."""
    comparator_artifact_sha256: str
    comparator_card_sha256: str
    call: CallOptions
    timeout_seconds: float
    code: CodeVersion
    required_datasets: Mapping[str, tuple[str, ...]]
    """``D_ℓ`` per benchmark language, recomputed from the bundle."""
    reference_labels: Mapping[str, tuple[str, ...]]
    """``K*_d`` per dataset of every ``D_ℓ``, recomputed from the bundle."""
    mixed_units: frozenset[str]
    """Languages whose ``D_ℓ`` mixes resampling units (8.4)."""


def required_contrast_count(
    required_datasets: Mapping[str, Sequence[str]], mixed_units: frozenset[str]
) -> int:
    """``c`` of 10.2: one contrast per benchmark language, or ``|D_ℓ|`` for a mixed-unit one.

    A language with an empty ``D_ℓ`` still contributes its one contrast: its value is
    null (8.5), so no candidate beats another (10.2).
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def check_plan_against_run(plan: SelectionPlan, run: RunIdentity) -> None:
    """The plan freezes exactly what the run observes (protocol 9, 10.5).

    Checked in this order, by ``run`` before the first observation and by
    ``replay_run`` before any value of an archived run is used:

    1. ``plan.protocol.document_sha256`` and the bundle id, manifest and ledger digests;
    2. ``plan.comparator``: artifact and card SHA-256, ``call`` (``language`` null),
       ``timeout_seconds``, and ``code_revision`` equal to ``run.code.commit`` with
       ``run.code.clean_tree`` true;
    3. every language's ``required_datasets`` equals ``run.required_datasets`` and its
       ``scored_labels`` equals ``run.reference_labels`` restricted to them;
    4. the model is a plan candidate with the same artifact, card, label set and
       ``provenance``;
    5. ``familywise.required_contrasts == required_contrast_count(...)`` of the run.

    Raises:
        PlanError: ``plan_mismatch``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "LanguageValues",
    "RunIdentity",
    "acceptance_language",
    "beats",
    "bonferroni_m",
    "check_plan",
    "check_plan_against_run",
    "cost_order_key",
    "familywise_levels",
    "portuguese_recorded",
    "portuguese_status",
    "required_contrast_count",
]
