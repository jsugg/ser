"""The designated plan commit of ADR 0003, decision 10: a plan is read from Git objects.

A plan reference is ``<commit>:<path>``: the full id of the commit that froze the plan
and the plan file's path in that commit's tree. Every command that reads a plan reads
its bytes from that object and checks the scoring revision against that commit.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import ser
from ser._internal.bench.errors import PlanError

_COMMIT = re.compile(r"[0-9a-f]{40}")
_PLAN_REF = re.compile(r"([0-9a-f]{40}):(.+)", re.DOTALL)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_DRIVE = re.compile(r"[A-Za-z]:")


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
    match = _PLAN_REF.fullmatch(text)
    if match is None:
        raise ValueError("a plan reference is <40-digit commit id>:<relative path>")
    commit, path = match.groups()
    if (
        "\\" in path
        or _DRIVE.match(path)
        or _CONTROL.search(path)
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise ValueError("the path of a plan reference is a relative POSIX path")
    return PlanRef(commit, path)


def _environment() -> dict[str, str]:
    """The caller's environment without Git's own variables, which could name another
    repository, object directory, graft or shallow file, and with lazy fetching off: a
    missing object is absent, never fetched from a promisor remote.

    This fixes which repository and objects are read against inherited overrides only.
    The default global and system configuration and the repository's own still apply,
    so a setting there, such as ``safe.bareRepository=explicit`` or a ``safe.directory``
    policy, can still make a repository unreadable, which reads as absent. A caller that
    relies on an object store, repository or ``safe.directory`` exception given only
    through ``GIT_*`` variables is no longer served. It is not a sandbox against a
    hostile Git installation or configuration."""
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    environment["GIT_NO_LAZY_FETCH"] = "1"
    environment["GIT_TERMINAL_PROMPT"] = "0"
    return environment


def _run_git(
    cwd: Path, *args: str, stdin: bytes | None = None
) -> subprocess.CompletedProcess[bytes]:
    """Every Git call: replacement refs off, so an id reads as its own object."""
    return subprocess.run(
        ["git", "--no-replace-objects", *args],
        cwd=cwd,
        env=_environment(),
        input=stdin,
        capture_output=True,
        check=False,
    )


@dataclass(frozen=True, slots=True)
class GitRepository:
    """Reads the objects of one Git repository; never its working tree, index, refs or dates."""

    root: Path

    def _is_commit(self, commit: str) -> bool:
        if _COMMIT.fullmatch(commit) is None:
            return False
        completed = _run_git(self.root, "cat-file", "-t", commit)
        return completed.returncode == 0 and completed.stdout == b"commit\n"

    def blob(self, commit: str, path: str) -> bytes | None:
        """Bytes of ``path`` in the tree of ``commit`` (``git cat-file blob <commit>:<path>``).

        ``None`` if ``commit`` is not the full id of a commit object of the repository,
        or ``path`` is not a blob of its tree.
        """
        if not self._is_commit(commit):
            return None
        spec = f"{commit}:{path}"
        kind = _run_git(self.root, "cat-file", "-t", spec)
        if kind.returncode != 0 or kind.stdout != b"blob\n":
            return None
        completed = _run_git(self.root, "cat-file", "blob", spec)
        return completed.stdout if completed.returncode == 0 else None

    def entry(self, commit: str, path: str) -> bytes | None:
        """Bytes of the blob at ``path`` in the tree of the commit object ``commit``, or
        ``None`` only when that tree genuinely has no entry at ``path``.

        The entry is looked up by ``git --literal-pathspecs ls-tree -z <commit> --
        <path>``, which reads every tree on the way to ``path`` and fails on one it cannot
        read, and its blob is then read by id.

        Raises:
            LookupError: The lookup fails, which includes a missing commit, tree or blob
                object; the entry at ``path`` is not a blob; or its blob cannot be read.
        """
        if _COMMIT.fullmatch(commit) is None:
            raise LookupError(commit)
        listed = _run_git(self.root, "--literal-pathspecs", "ls-tree", "-z", commit, "--", path)
        if listed.returncode != 0:
            raise LookupError(path)
        if not listed.stdout:
            return None
        header, separator, rest = listed.stdout.partition(b"\t")
        fields = header.split(b" ")
        if not separator or rest != os.fsencode(path) + b"\0" or len(fields) != 3:
            raise LookupError(path)
        if fields[1] != b"blob":
            raise LookupError(path)
        completed = _run_git(self.root, "cat-file", "blob", os.fsdecode(fields[2]))
        if completed.returncode != 0:
            raise LookupError(path)
        return completed.stdout

    def is_proper_ancestor(self, ancestor: str, descendant: str) -> bool:
        """``ancestor`` differs from ``descendant`` and is a key of
        ``history(descendant)``; false if either is not a commit object. Never
        ``git merge-base --is-ancestor``: with a commit-graph file it answers from the
        graph, and says yes although a commit object on the path is missing.

        Raises:
            PlanError: ``history_incomplete`` as ``history(descendant)``.
        """
        if ancestor == descendant:
            return False
        history = self.history(descendant)
        return history is not None and ancestor in history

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
        self.require_complete_history()
        if not self._is_commit(commit):
            return None
        walk = _run_git(
            self.root, "-c", "core.commitGraph=false", "rev-list", "--parents", commit, "--"
        )
        if walk.returncode != 0:
            raise PlanError("history_incomplete")
        history: dict[str, tuple[str, ...]] = {}
        for line in walk.stdout.decode("ascii").splitlines():
            listed, *parents = line.split(" ")
            history[listed] = tuple(parents)
        if commit not in history or any(
            parent not in history for parents in history.values() for parent in parents
        ):
            raise PlanError("history_incomplete")
        return history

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
        shallow = _run_git(self.root, "rev-parse", "--is-shallow-repository")
        common = _run_git(self.root, "rev-parse", "--git-common-dir")
        if shallow.returncode != 0 or common.returncode != 0 or shallow.stdout != b"false\n":
            raise PlanError("history_incomplete")
        common_dir = self.root / os.fsdecode(common.stdout.removesuffix(b"\n"))
        if (common_dir / "info" / "grafts").exists():
            raise PlanError("history_incomplete")


def source_package_directory() -> Path:
    """The directory Python imports SER's modules from.

    The directory is resolved, never the initialiser file: a link on ``__init__.py``
    into another checkout would name a tree Python does not import siblings from.
    """
    return Path(ser.__file__).parent.resolve()


def source_repository() -> GitRepository:
    """The repository of the SER checkout that ``run.code_version`` reads.

    Raises:
        PlanError: ``plan_uncommitted`` if SER is not running from a Git checkout.
    """
    completed = _run_git(source_package_directory(), "rev-parse", "--show-toplevel")
    if completed.returncode != 0:
        raise PlanError("plan_uncommitted")
    return GitRepository(Path(os.fsdecode(completed.stdout.removesuffix(b"\n"))))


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
    if scoring_revision is None or not clean_tree:
        raise PlanError("plan_uncommitted")
    data = repository.blob(ref.commit, ref.path)
    if data is None:
        raise PlanError("plan_uncommitted")
    if not repository.is_proper_ancestor(scoring_revision, ref.commit):
        raise PlanError("plan_uncommitted")
    return data


__all__ = [
    "GitRepository",
    "PlanRef",
    "parse_plan_ref",
    "read_designated_plan",
    "source_repository",
]
