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
    component, a backslash or a control character.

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
        """``ancestor`` is reachable from ``descendant`` through parents and differs from it
        (``git merge-base --is-ancestor``); false if either is not a commit object."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    def history(self, commit: str) -> Mapping[str, tuple[str, ...]] | None:
        """Every commit reachable from ``commit``, itself included, mapped to its parents
        in order (``git rev-list --parents <commit>``); ``None`` if ``commit`` is not the
        full id of a commit object of the repository."""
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
        PlanError: ``plan_uncommitted`` for the first check that fails.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "GitRepository",
    "PlanRef",
    "parse_plan_ref",
    "read_designated_plan",
    "source_repository",
]
