"""Acceptance (protocol 10.4), "A beats B" (10.2), cost order (10.3) and selection (10.5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from ser._internal.bench.contracts import (
    AcceptanceLanguage,
    CostCandidate,
    OwnRecordings,
    ResultFlag,
    SelectionPlan,
)
from ser._internal.bench.errors import NOT_IMPLEMENTED


def familywise_levels(m: int) -> tuple[Fraction, Fraction]:
    """``(0.025/M, 1 − 0.025/M)``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def bonferroni_m(candidates: int, required_contrasts: int) -> int:
    """``M = max(1, C(candidates, 2) × required_contrasts)`` (unordered pairs; open question O3)."""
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
    null side fails. Without a selection plan the comparator is not frozen, so
    condition 2 is false and ``comparator_uar`` is reported but not used.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def portuguese_status(own: OwnRecordings | None) -> tuple[str | None, int | None]:
    """``(status, turns)`` of ``pt``, or ``(None, None)`` without an own-recordings file."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def beats(contrasts: Sequence[tuple[Fraction, Fraction] | None]) -> bool:
    """Every interval non-null with upper ``≥ 0``, and at least one lower ``> 0``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def cost_order_key(candidate: CostCandidate) -> tuple[Fraction, int, int, str]:
    """p95 time per audio second, peak memory, file size, then ``artifact_sha256``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def check_plan(plan: SelectionPlan) -> None:
    """``familywise.m`` equals ``bonferroni_m`` of its own counts; thresholds equal 10.4.

    Raises:
        PlanError: ``plan_invalid``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "LanguageValues",
    "acceptance_language",
    "beats",
    "bonferroni_m",
    "check_plan",
    "cost_order_key",
    "familywise_levels",
    "portuguese_status",
]
