"""The designated plan commit of ADR 0003, decision 10, on a real temporary Git repository."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.designation import PlanRef, parse_plan_ref, read_designated_plan
from ser._internal.bench.errors import PlanError

PLAN = b'{"schema": "ser.bench.selection-plan/v1"}\n'
COMMIT = "0123456789abcdef0123456789abcdef01234567"


@PENDING
def test_a_plan_reference_is_a_full_commit_id_and_a_relative_path() -> None:
    assert parse_plan_ref(f"{COMMIT}:bench/plan.json") == PlanRef(COMMIT, "bench/plan.json")


@PENDING
@pytest.mark.parametrize(
    "text",
    [
        "bench/plan.json",
        f"{COMMIT[:12]}:bench/plan.json",
        f"{COMMIT.upper()}:bench/plan.json",
        "HEAD:bench/plan.json",
        f"{COMMIT}:",
        f"{COMMIT}:/bench/plan.json",
        f"{COMMIT}:bench/../plan.json",
        f"{COMMIT}:bench//plan.json",
        f"{COMMIT}:bench\\plan.json",
        f"{COMMIT}:bench/plan\n.json",
    ],
)
def test_a_reference_that_does_not_name_one_object_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        parse_plan_ref(text)


@PENDING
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


@PENDING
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


@PENDING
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
