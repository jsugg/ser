"""The run log of ADR 0003, decision 10: the order of scoring runs on the record.

The log is a JSON Lines file kept in Git, one line per scoring attempt, appended and
committed before the attempt starts. A log reference is ``<commit>:<path>``, parsed like a
plan reference (``designation.parse_plan_ref``): the log as that commit holds it. The
harness reads it from Git objects only. It can check that no line was removed or changed
in the history it reads, and whether the commit that added a line descends from a
designation. It cannot see an attempt nobody logged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict, cast

from ser._internal.bench import canonical_json, schemas
from ser._internal.bench.contracts import ReplayManifest, SelectionPlan, SelectionPlanRef
from ser._internal.bench.designation import GitRepository, PlanRef
from ser._internal.bench.errors import PlanError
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
    attempt = replay["attempt"]
    if attempt is None:
        return None
    code = replay["observation_code"]
    plan = replay["selection_plan"]
    return {
        "attempt": attempt,
        "bundle": {
            "id": replay["bundle"]["id"],
            "manifest_sha256": replay["bundle"]["manifest_sha256"],
        },
        "code": {"commit": code["commit"], "clean_tree": code["clean_tree"]},
        "model_artifact_sha256": model.card["artifact"]["sha256"],
        "comparator_artifact_sha256": comparator.card["artifact"]["sha256"],
        "selection_plan": (
            None if plan is None else {"commit": plan["commit"], "path": plan["path"]}
        ),
    }


def _log_at(repository: GitRepository, commit: str, path: str) -> bytes:
    """The log as ``commit`` holds it: empty bytes only when its tree has no entry at
    ``path`` (``GitRepository.entry``); an entry that is not a blob, or an object on the
    way to it that cannot be read, is ``run_log_invalid``."""
    try:
        data = repository.entry(commit, path)
    except LookupError:
        raise PlanError("run_log_invalid") from None
    return b"" if data is None else data


def _history(repository: GitRepository, ref: PlanRef) -> Mapping[str, tuple[str, ...]]:
    history = repository.history(ref.commit)
    if history is None:
        raise PlanError("run_log_invalid")
    return history


class _AddingCommits:
    """``adding_commits`` for one log, its history and line counts read once."""

    def __init__(self, repository: GitRepository, ref: PlanRef) -> None:
        self._history = _history(repository, ref)
        self._counts = {
            commit: _log_at(repository, commit, ref.path).count(b"\n") for commit in self._history
        }

    def __call__(self, index: int) -> frozenset[str]:
        counts = self._counts
        return frozenset(
            commit
            for commit, parents in self._history.items()
            if counts[commit] > index and all(counts[parent] <= index for parent in parents)
        )


def _parse(data: bytes) -> tuple[RunLogLine, ...]:
    if data and not data.endswith(b"\n"):
        raise PlanError("run_log_invalid")
    lines: list[RunLogLine] = []
    attempts: set[str] = set()
    for text in data.split(b"\n")[:-1]:
        try:
            line = canonical_json.loads_strict(text)
            schemas.validate("ser.bench.run-log/v1", line)
            canonical = canonical_json.dumps_line(line)
        except ValueError:
            # UnicodeEncodeError, a ValueError, is how a lone surrogate escape fails.
            raise PlanError("run_log_invalid") from None
        if canonical != text + b"\n":
            raise PlanError("run_log_invalid")
        parsed = cast(RunLogLine, line)
        if parsed["attempt"] in attempts:
            raise PlanError("run_log_invalid")
        attempts.add(parsed["attempt"])
        lines.append(parsed)
    return tuple(lines)


def read_run_log(repository: GitRepository, ref: PlanRef) -> tuple[RunLogLine, ...]:
    """The lines of the log ``ref``, in file order. Checked in this order:

    1. ``repository.blob(ref.commit, ref.path)`` is not ``None``;
    2. the blob is empty or a sequence of LF-terminated lines, each strict JSON
       (``canonical_json.loads_strict``), valid against ``ser.bench.run-log/v1`` and
       equal to its own ``canonical_json.dumps_line``, and no two lines have the same
       ``attempt``;
    3. append-only: for every commit ``C`` of ``repository.history(ref.commit)`` and
       every parent ``C'`` of ``C``, the log at ``C'`` is a byte prefix of the log at
       ``C``, and the log at every commit of the history is empty or ends in LF. The
       log at a commit is the blob at ``ref.path`` in its tree, or empty bytes when that
       tree has no entry at ``ref.path``; an entry that is not a blob, or a tree or blob
       object on the way to it that cannot be read, fails the check.

    Raises:
        PlanError: ``run_log_invalid`` for the first check that fails;
            ``history_incomplete`` (``GitRepository.history``) if the repository does not
            hold the complete parent history of ``ref.commit``.
    """
    data = repository.blob(ref.commit, ref.path)
    if data is None:
        raise PlanError("run_log_invalid")
    lines = _parse(data)
    history = _history(repository, ref)
    logs = {commit: _log_at(repository, commit, ref.path) for commit in history}
    for commit, parents in history.items():
        if logs[commit] and not logs[commit].endswith(b"\n"):
            raise PlanError("run_log_invalid")
        if any(not logs[commit].startswith(logs[parent]) for parent in parents):
            raise PlanError("run_log_invalid")
    return lines


def adding_commits(repository: GitRepository, ref: PlanRef, index: int) -> frozenset[str]:
    """The commits that added line ``index`` (zero-based) of the log ``ref``.

    Every commit of ``repository.history(ref.commit)`` whose log has more than
    ``index`` lines while the log of each of its parents has at most ``index``. Called
    only on a log ``read_run_log`` accepted, so the line has the same bytes in each.
    """
    return _AddingCommits(repository, ref)(index)


def cohort_lines(lines: Sequence[RunLogLine], plan: SelectionPlan) -> tuple[int, ...]:
    """Indices of the lines of the plan's cohort, whatever their ``selection_plan`` and
    ``code``: ``bundle.manifest_sha256`` is the plan's, and ``model_artifact_sha256`` is
    a candidate's or the comparator's ``artifact_sha256``, or
    ``comparator_artifact_sha256`` is the comparator's. A line with no plan is part of
    the cohort as much as a planned one."""
    manifest = plan["bundle"]["manifest_sha256"]
    comparator = plan["comparator"]["artifact_sha256"]
    models = {c["artifact_sha256"] for c in plan["candidates"]} | {comparator}
    return tuple(
        i
        for i, line in enumerate(lines)
        if line["bundle"]["manifest_sha256"] == manifest
        and (
            line["model_artifact_sha256"] in models
            or line["comparator_artifact_sha256"] == comparator
        )
    )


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
    adding = _AddingCommits(repository, ref)
    commits = {commit for index in cohort_lines(lines, plan) for commit in adding(index)}
    return any(
        not repository.is_proper_ancestor(designation.commit, commit) for commit in sorted(commits)
    )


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
