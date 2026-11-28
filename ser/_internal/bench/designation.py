"""The designated plan commit of ADR 0003, decision 10: a plan is read from Git objects.

A plan reference is ``<commit>:<path>``: the full id of the commit that froze the plan
and the plan file's path in that commit's tree. Every command that reads a plan reads
its bytes from that object and checks the scoring revision against that commit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ser._internal.bench.errors import NOT_IMPLEMENTED


@dataclass(frozen=True, slots=True)
class PlanRef:
    commit: str
    """Full lowercase 40-digit id of the designated plan commit ``P``."""
    path: str
    """The plan file's POSIX path relative to the repository root, in ``P``'s tree."""


def parse_plan_ref(text: str) -> PlanRef:
    """``<commit>:<path>`` as ``--selection-plan`` and ``--plan`` take it.

    ``commit`` is exactly 40 lowercase hexadecimal digits (an abbreviation or a ref
    name is refused: a designation is an object, not a name that can move); ``path``
    is non-empty, relative, ``/``-separated, without an empty, ``.`` or ``..``
    component, a backslash or a control character. The whole text is matched
    (``re.fullmatch``, never a ``$`` anchor): a trailing newline after the commit or
    the path is refused.

    Raises:
        ValueError: Any other text; the command line reports it as ``usage``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


@dataclass(frozen=True, slots=True)
class GitRepository:
    """Reads the objects of one Git repository; never its working tree, index, refs or dates."""

    root: Path

    def blob(self, commit: str, path: str) -> bytes | None:
        """Bytes of ``path`` in the tree of ``commit`` (``git cat-file blob <commit>:<path>``).

        ``None`` if ``commit`` is not the full id of a commit object of the repository,
        or ``path`` is not a blob of its tree.
        """
        raise NotImplementedError(NOT_IMPLEMENTED)

    def is_proper_ancestor(self, ancestor: str, descendant: str) -> bool:
        """``ancestor`` differs from ``descendant`` and is a key of
        ``history(descendant)``; false if either is not a commit object. Never
        ``git merge-base --is-ancestor``: with a commit-graph file it answers from the
        graph, and says yes although a commit object on the path is missing.

        Raises:
            PlanError: ``history_incomplete`` as ``history(descendant)``.
        """
        raise NotImplementedError(NOT_IMPLEMENTED)

    def history(self, commit: str) -> Mapping[str, tuple[str, ...]] | None:
        """Every commit reachable from ``commit``, itself included, mapped to its parents
        in order; ``None`` if ``commit`` is not the full id of a commit object of the
        repository.

        ``require_complete_history`` runs first. The map is then read by a full
        traversal of the commit objects, ``git -c core.commitGraph=false rev-list
        --parents <commit>``: with the commit-graph off, Git takes each commit's parents
        from the commit object it reads from the object database, and fails on one it
        cannot read, so no parent is listed unless its object exists.

        Raises:
            PlanError: ``history_incomplete`` as ``require_complete_history``, if the
                traversal exits nonzero, or if a parent of a listed commit is not itself
                listed.
        """
        raise NotImplementedError(NOT_IMPLEMENTED)

    def require_complete_history(self) -> None:
        """Run first by every query that reads parents: Git answers ancestry and history
        from the parents the clone holds, so a shallow clone presents its boundary
        commits as roots and a graft file replaces recorded parents. A missing parent
        object is caught by ``history``'s traversal, not here.

        Raises:
            PlanError: ``history_incomplete`` if ``git rev-parse
                --is-shallow-repository`` prints ``true`` or ``info/grafts`` exists under
                ``git rev-parse --git-common-dir``.
        """
        raise NotImplementedError(NOT_IMPLEMENTED)


def source_repository() -> GitRepository:
    """The repository of the SER checkout that ``run.code_version`` reads.

    Raises:
        PlanError: ``plan_uncommitted`` if SER is not running from a Git checkout.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def read_designated_plan(
    repository: GitRepository, ref: PlanRef, scoring_revision: str | None, clean_tree: bool
) -> bytes:
    """The plan's bytes from ``ref``, checked against the scoring revision ``S`` (decision 10).

    ``scoring_revision`` is the commit the run observes at (``code.commit``) or
    observed at (``observation_code.commit``). Checked in this order:

    1. ``scoring_revision`` is not ``None`` and ``clean_tree`` is true;
    2. ``repository.blob(ref.commit, ref.path)`` is not ``None``;
    3. ``repository.is_proper_ancestor(scoring_revision, ref.commit)``.

    Raises:
        PlanError: ``plan_uncommitted`` for the first check that fails;
            ``history_incomplete`` from check 3, before any ancestry answer, when an
            object of ``ref.commit``'s parent history is missing.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "GitRepository",
    "PlanRef",
    "parse_plan_ref",
    "read_designated_plan",
    "source_repository",
]
