"""The run log of ADR 0003, decision 10: the order of scoring runs on the record.

The log is a JSON Lines file kept in Git, one line per scoring attempt, appended and
committed before the attempt starts. A log reference is ``<commit>:<path>``, parsed like a
plan reference (``designation.parse_plan_ref``): the log as that commit holds it. The
harness reads it from Git objects only. It can check that no line was removed or changed
in the history it reads, and whether the commit that added a line descends from a
designation. It cannot see an attempt nobody logged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

from ser._internal.bench.contracts import ReplayManifest, SelectionPlan, SelectionPlanRef
from ser._internal.bench.designation import GitRepository, PlanRef
from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser._internal.bench.provenance import LoadedModelCard


class LoggedBundle(TypedDict):
    id: str
    manifest_sha256: str


class LoggedCode(TypedDict):
    commit: str | None
    clean_tree: bool


class RunLogLine(TypedDict):
    """One line of ``ser.bench.run-log/v1``: what one attempt scores, and under which plan."""

    attempt: str
    """Exactly 32 lowercase hexadecimal digits and nothing after them, not even a
    newline (decision 5), drawn from a cryptographic random source when the
    attempt starts and passed to the run as ``--attempt``, which records it as
    ``replay.json``'s ``attempt``. No two lines of a log have the same one."""
    bundle: LoggedBundle
    code: LoggedCode
    """The SER revision the run observes and scores at."""
    model_artifact_sha256: str
    comparator_artifact_sha256: str
    selection_plan: SelectionPlanRef | None
    """The designation the run is made under; ``None`` for a descriptive run."""


def line_of_run(
    replay: ReplayManifest, model: LoadedModelCard, comparator: LoadedModelCard
) -> RunLogLine | None:
    """The line a run must have in the log, built from its verified ``replay.json`` and
    cards: ``attempt``, ``bundle.id`` and ``bundle.manifest_sha256``,
    ``observation_code.commit`` and ``clean_tree``, each card's ``artifact.sha256``,
    and ``selection_plan``; ``None`` when ``attempt`` is null, a run that has no line."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def read_run_log(repository: GitRepository, ref: PlanRef) -> tuple[RunLogLine, ...]:
    """The lines of the log ``ref``, in file order. Checked in this order:

    1. ``repository.blob(ref.commit, ref.path)`` is not ``None``;
    2. the blob is empty or a sequence of LF-terminated lines, each strict JSON
       (``canonical_json.loads_strict``), valid against ``ser.bench.run-log/v1`` and
       equal to its own ``canonical_json.dumps_line``, and no two lines have the same
       ``attempt``;
    3. append-only: for every commit ``C`` of ``repository.history(ref.commit)`` and
       every parent ``C'`` of ``C``, the log at ``C'`` is a byte prefix of the log at
       ``C``. The log at a commit is the blob at ``ref.path`` in its tree, or empty
       bytes when that tree has none.

    Raises:
        PlanError: ``run_log_invalid`` for the first check that fails;
            ``history_incomplete`` (``GitRepository.history``) if the repository does not
            hold the complete parent history of ``ref.commit``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def adding_commits(repository: GitRepository, ref: PlanRef, index: int) -> frozenset[str]:
    """The commits that added line ``index`` (zero-based) of the log ``ref``.

    Every commit of ``repository.history(ref.commit)`` whose log has more than
    ``index`` lines while the log of each of its parents has at most ``index``. Called
    only on a log ``read_run_log`` accepted, so the line has the same bytes in each.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def cohort_lines(lines: Sequence[RunLogLine], plan: SelectionPlan) -> tuple[int, ...]:
    """Indices of the lines of the plan's cohort, whatever their ``selection_plan`` and
    ``code``: ``bundle.manifest_sha256`` is the plan's, and ``model_artifact_sha256`` is
    a candidate's or the comparator's ``artifact_sha256``, or
    ``comparator_artifact_sha256`` is the comparator's. A line with no plan is part of
    the cohort as much as a planned one."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def is_late(
    repository: GitRepository,
    ref: PlanRef,
    lines: Sequence[RunLogLine],
    designation: PlanRef,
    plan: SelectionPlan,
) -> bool:
    """Whether a line of the plan's cohort was added in a commit without the designation
    as a proper ancestor.

    True if some line of ``cohort_lines(lines, plan)`` has an adding commit of which
    ``designation.commit`` is not a proper ancestor (``is_proper_ancestor``): the commit
    is an ancestor of the designation, the designation's own commit, or on history that
    does not contain it.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "LoggedBundle",
    "LoggedCode",
    "RunLogLine",
    "adding_commits",
    "cohort_lines",
    "is_late",
    "line_of_run",
    "read_run_log",
]
