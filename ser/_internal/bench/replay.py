"""Scoring from archives: ``replay``, ``compare`` and ``select`` never call a model.

A run directory is self-contained besides the bundle: ``inputs/`` holds byte copies of
every card, inventory, plan and status file the run read, ``predictions/`` the archives,
and ``replay.json`` binds them all by SHA-256. Replay re-reads exactly those files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ser._internal.bench.errors import NOT_IMPLEMENTED


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    report_sha256: str


def replay_run(bundle_root: Path, run_dir: Path, out: Path) -> ReplayOutcome:
    """Rescores ``run_dir`` and writes ``report.json``, ``report.md`` and ``replay.json``.

    The written files are byte-identical to the run's own.

    Raises:
        RunIntegrityError: A file bound by ``run_dir/replay.json`` is missing or differs.
        BundleError: The bundle is not the one the run bound.
        OutputExistsError: ``out`` exists.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def compare_runs(
    bundle_root: Path,
    run_a: Path,
    run_b: Path,
    basis: Literal["reference", "common"],
    out: Path,
) -> str:
    """Descriptive comparison (10.2): unadjusted 95% intervals of the UAR difference on
    ``K*_d`` (``reference``) or ``K_AB`` (``common``). Writes ``comparison.json``;
    returns its SHA-256."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def select_candidates(
    bundle_root: Path,
    plan: Path,
    cost_evidence: Path,
    runs: Sequence[Path],
    out: Path,
) -> str:
    """Confirmatory selection (10.5) over runs whose reports record ``plan``'s SHA-256.

    Writes ``selection.json``; returns its SHA-256.

    Raises:
        PlanError: ``plan_mismatch`` if a run was scored without this plan, or a plan
            candidate has no run; ``cost_evidence_invalid`` if the evidence's SHA-256 is
            not the plan's or a candidate is missing from it.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["ReplayOutcome", "compare_runs", "replay_run", "select_candidates"]
