"""The designated plan commit of ADR 0003, decision 10, on a real temporary Git repository."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from tests.suites.unit.bench import _runs

from ser._internal.bench import designation
from ser._internal.bench.designation import (
    GitRepository,
    PlanRef,
    parse_plan_ref,
    read_designated_plan,
)
from ser._internal.bench.errors import PlanError

PLAN = b'{"schema": "ser.bench.selection-plan/v1"}\n'
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_a_plan_reference_is_a_full_commit_id_and_a_relative_path() -> None:
    assert parse_plan_ref(f"{COMMIT}:bench/plan.json") == PlanRef(COMMIT, "bench/plan.json")


@pytest.mark.parametrize(
    "text",
    [
        "bench/plan.json",
        f"{COMMIT[:12]}:bench/plan.json",
        f"{COMMIT.upper()}:bench/plan.json",
        "HEAD:bench/plan.json",
        f"{COMMIT}:",
        f"{COMMIT}:/bench/plan.json",
        f"{COMMIT}:C:/bench/plan.json",
        f"{COMMIT}:bench/../plan.json",
        f"{COMMIT}:bench//plan.json",
        f"{COMMIT}:bench\\plan.json",
        f"{COMMIT}:bench/plan\n.json",
        f"{COMMIT}\n:bench/plan.json",
        f"{COMMIT}:bench/plan.json\n",
    ],
)
def test_a_reference_that_does_not_name_one_object_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        parse_plan_ref(text)


def test_the_repository_reads_objects_not_the_working_tree(tmp_path: Path) -> None:
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    ref = repo.commit_plan(PLAN)
    (repo.root / ref.path).write_bytes(b"edited after the commit\n")
    git = repo.repository
    assert git.blob(ref.commit, ref.path) == PLAN
    assert git.blob(repo.scoring, ref.path) is None
    assert git.blob(ref.commit, "bench") is None
    tree = _runs.git(repo.root, "rev-parse", f"{ref.commit}^{{tree}}")
    assert git.blob(tree, ref.path) is None
    assert git.is_proper_ancestor(repo.scoring, ref.commit)
    assert git.is_proper_ancestor(repo.earlier, ref.commit)
    assert not git.is_proper_ancestor(ref.commit, repo.scoring)
    assert not git.is_proper_ancestor(ref.commit, ref.commit)
    assert not git.is_proper_ancestor("f" * 40, ref.commit)


def test_the_plan_is_read_from_its_designated_commit(tmp_path: Path) -> None:
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    ref = repo.commit_plan(PLAN)
    (repo.root / ref.path).write_bytes(b"edited after the commit\n")
    assert read_designated_plan(repo.repository, ref, repo.scoring, True) == PLAN


def _designations(repo: _runs.PlanRepository) -> dict[str, tuple[PlanRef, str | None, bool]]:
    ref = repo.commit_plan(PLAN)
    sibling = repo.commit_plan(PLAN, parent=repo.earlier, message="plan on another line")
    return {
        "no-commit": (ref, None, True),
        "dirty-tree": (ref, repo.scoring, False),
        "path-not-in-commit": (PlanRef(ref.commit, "bench/other.json"), repo.scoring, True),
        "not-a-commit": (PlanRef("f" * 40, ref.path), repo.scoring, True),
        "scoring-revision-holds-the-plan": (ref, ref.commit, True),
        "not-descending-from-the-scoring-revision": (sibling, repo.scoring, True),
    }


@pytest.mark.parametrize(
    "case",
    [
        "no-commit",
        "dirty-tree",
        "path-not-in-commit",
        "not-a-commit",
        "scoring-revision-holds-the-plan",
        "not-descending-from-the-scoring-revision",
    ],
)
def test_a_plan_outside_the_workflow_is_refused(tmp_path: Path, case: str) -> None:
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    ref, scoring, clean = _designations(repo)[case]
    with pytest.raises(PlanError) as caught:
        read_designated_plan(repo.repository, ref, scoring, clean)
    assert caught.value.code == "plan_uncommitted"


@pytest.mark.parametrize("case", ["shallow", "grafted"])
def test_ancestry_and_history_are_refused_without_complete_parent_history(
    tmp_path: Path, case: str
) -> None:
    """``P`` on ``scoring`` on ``earlier``. A clone of depth 2 holds ``P`` and ``scoring``
    and shows ``scoring`` as a root; a graft file gives ``P`` the parent ``earlier``."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    ref = repo.commit_plan(PLAN)
    if case == "shallow":
        _runs.git(repo.root, "branch", "designated", ref.commit)
        clone = tmp_path / "clone"
        source = repo.root.as_uri()
        _runs.git(
            tmp_path, "clone", "-q", "--depth=2", "--branch", "designated", source, str(clone)
        )
        assert _runs.git(clone, "rev-parse", "--is-shallow-repository") == "true"
        assert _runs.git(clone, "rev-list", "--parents", ref.commit).splitlines() == [
            f"{ref.commit} {repo.scoring}",
            repo.scoring,
        ]
        git = GitRepository(clone)
    else:
        info = repo.root / ".git" / "info"
        info.mkdir(exist_ok=True)
        (info / "grafts").write_text(f"{ref.commit} {repo.earlier}\n")
        git = repo.repository
    assert git.blob(ref.commit, ref.path) == PLAN
    with pytest.raises(PlanError) as caught:
        git.history(ref.commit)
    assert caught.value.code == "history_incomplete"
    with pytest.raises(PlanError) as caught:
        git.is_proper_ancestor(repo.scoring, ref.commit)
    assert caught.value.code == "history_incomplete"


@pytest.mark.parametrize("commit_graph", [True, False], ids=["commit-graph", "no-commit-graph"])
def test_a_missing_parent_object_is_refused_whatever_the_commit_graph_says(
    tmp_path: Path, commit_graph: bool
) -> None:
    """``P`` on ``scoring`` on ``earlier``, the object of ``earlier`` deleted. With a
    commit-graph file, ``git merge-base --is-ancestor scoring P`` answers yes from the
    graph; without one it answers no. Neither is an answer on complete history."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    ref = repo.commit_plan(PLAN)
    repo.drop_commit(repo.earlier, commit_graph=commit_graph)
    git = repo.repository
    assert git.blob(ref.commit, ref.path) == PLAN
    with pytest.raises(PlanError) as caught:
        git.history(ref.commit)
    assert caught.value.code == "history_incomplete"
    with pytest.raises(PlanError) as caught:
        git.is_proper_ancestor(repo.scoring, ref.commit)
    assert caught.value.code == "history_incomplete"
    with pytest.raises(PlanError) as caught:
        read_designated_plan(git, ref, repo.scoring, True)
    assert caught.value.code == "history_incomplete"


def test_a_replacement_ref_does_not_change_what_a_commit_holds(tmp_path: Path) -> None:
    """``P`` on ``scoring``; ``Q`` holds other bytes on ``earlier``. Replaced by ``Q``,
    ``P`` would lose its plan and its ancestry; replaced by ``P``, ``Q`` would gain an
    ancestry it does not have."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    ref = repo.commit_plan(PLAN)
    other = repo.commit_plan(b"other\n", parent=repo.earlier, message="other plan")
    git = repo.repository
    _runs.git(repo.root, "replace", ref.commit, other.commit)
    assert _runs.git(repo.root, "cat-file", "blob", f"{ref.commit}:{ref.path}") == "other"
    assert git.blob(ref.commit, ref.path) == PLAN
    assert git.history(ref.commit) == {
        ref.commit: (repo.scoring,),
        repo.scoring: (repo.earlier,),
        repo.earlier: (),
    }
    assert git.is_proper_ancestor(repo.scoring, ref.commit)
    assert read_designated_plan(git, ref, repo.scoring, True) == PLAN
    _runs.git(repo.root, "replace", "-d", ref.commit)
    _runs.git(repo.root, "replace", other.commit, ref.commit)
    assert _runs.git(repo.root, "rev-list", "--parents", "-n1", other.commit).endswith(repo.scoring)
    assert git.blob(other.commit, other.path) == b"other\n"
    assert git.history(other.commit) == {other.commit: (repo.earlier,), repo.earlier: ()}
    assert not git.is_proper_ancestor(repo.scoring, other.commit)


def test_the_history_walk_disables_the_commit_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every Git call reads objects only: replacement refs off and lazy fetching off; the
    parent walk also with the commit-graph off."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    ref = repo.commit_plan(PLAN)
    calls: list[tuple[list[str], dict[str, str]]] = []
    run = subprocess.run

    def spy(command: list[str], **options: Any) -> Any:
        calls.append((list(command), dict(options["env"])))
        return run(command, **options)

    monkeypatch.setattr(designation.subprocess, "run", spy)
    assert read_designated_plan(repo.repository, ref, repo.scoring, True) == PLAN
    walks = [command for command, _ in calls if "rev-list" in command]
    assert walks
    for command in walks:
        at = command.index("rev-list")
        assert command[at + 1] == "--parents"
        assert command[at - 2 : at] == ["-c", "core.commitGraph=false"]
    for command, environment in calls:
        assert command[:2] == ["git", "--no-replace-objects"]
        assert environment["GIT_NO_LAZY_FETCH"] == "1"


def _remove_object(root: Path, oid: str) -> None:
    (root / ".git" / "objects" / oid[:2] / oid[2:]).unlink()


def test_a_promisor_repository_is_never_asked_for_a_missing_object(tmp_path: Path) -> None:
    """A promisor remote that holds every object,     and records each request: ``later`` on
    ``P`` on ``scoring`` on ``earlier``, and ``absent`` on ``scoring``; then ``absent``,
    the blob of ``P``'s plan and ``earlier`` are removed from the repository."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    ref = repo.commit_plan(PLAN)
    later = repo.commit_plan(b"later\n", parent=ref.commit, message="later")
    absent = repo.commit_plan(b"absent\n", parent=repo.scoring, message="absent")
    shutil.copytree(repo.root / ".git", tmp_path / "remote.git")
    plan_blob = _runs.git(repo.root, "rev-parse", f"{ref.commit}:{ref.path}")
    for oid in (absent.commit, plan_blob, repo.earlier):
        _remove_object(repo.root, oid)
    asked = tmp_path / "asked"
    upload_pack = tmp_path / "upload-pack"
    upload_pack.write_text(f'#!/bin/sh\ntouch "{asked}"\nexec git-upload-pack "$@"\n')
    upload_pack.chmod(0o755)
    for key, value in (
        ("core.repositoryformatversion", "1"),
        ("extensions.partialClone", "origin"),
        ("remote.origin.url", str(tmp_path / "remote.git")),
        ("remote.origin.promisor", "true"),
        ("remote.origin.uploadpack", str(upload_pack)),
    ):
        _runs.git(repo.root, "config", key, value)
    git = repo.repository
    assert git.blob(absent.commit, absent.path) is None
    assert not git.is_proper_ancestor(repo.scoring, absent.commit)
    assert git.blob(ref.commit, ref.path) is None
    assert git.blob(later.commit, later.path) == b"later\n"
    with pytest.raises(PlanError) as caught:
        git.history(later.commit)
    assert caught.value.code == "history_incomplete"
    with pytest.raises(PlanError) as caught:
        git.is_proper_ancestor(repo.scoring, later.commit)
    assert caught.value.code == "history_incomplete"
    assert not asked.exists()
    _runs.git(repo.root, "cat-file", "-e", repo.earlier)
    assert asked.exists()


def test_a_partial_clone_holding_every_required_object_is_accepted(tmp_path: Path) -> None:
    """A blob-less clone of ``P`` holds every commit, and the plan blob it checked out."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    ref = repo.commit_plan(PLAN)
    _runs.git(repo.root, "branch", "designated", ref.commit)
    _runs.git(repo.root, "config", "uploadpack.allowFilter", "true")
    clone = tmp_path / "clone"
    source = repo.root.as_uri()
    _runs.git(
        tmp_path, "clone", "-q", "--filter=blob:none", "--branch", "designated", source, str(clone)
    )
    assert _runs.git(clone, "config", "remote.origin.promisor") == "true"
    git = GitRepository(clone)
    assert git.history(ref.commit) == {
        ref.commit: (repo.scoring,),
        repo.scoring: (repo.earlier,),
        repo.earlier: (),
    }
    assert read_designated_plan(git, ref, repo.scoring, True) == PLAN
    assert git.blob(repo.earlier, "src.txt") is None
