"""The run log of decision 10 (ADR 0003): its reader, the commits that add a line, the
lines of a plan's cohort and a late designation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench import canonical_json, schemas
from ser._internal.bench.contracts import ReplayManifest, SelectionPlan
from ser._internal.bench.designation import PlanRef
from ser._internal.bench.errors import PlanError
from ser._internal.bench.provenance import LoadedModelCard
from ser._internal.bench.runlog import (
    RunLogLine,
    adding_commits,
    cohort_lines,
    is_late,
    line_of_run,
    read_run_log,
)

MANIFEST = "a" * 64
CANDIDATE = "b" * 64
COMPARATOR = "c" * 64
OTHER = "d" * 64


def _loads_strict(data: bytes) -> object:
    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        if len({key for key, _ in items}) != len(items):
            raise ValueError("duplicate key")
        return dict(items)

    def constant(name: str) -> object:
        raise ValueError(name)

    return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)


@pytest.fixture
def contract_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for the strict parser, the canonical line writer and the schema
    validator, written against their documented contracts, so that the reader's own
    checks run before those modules exist. The validator accepts every line."""
    monkeypatch.setattr(canonical_json, "loads_strict", _loads_strict)
    monkeypatch.setattr(canonical_json, "dumps_line", _runs.synth.dumps_line)
    monkeypatch.setattr(schemas, "validate", lambda schema_id, instance: None)


def _line(
    *, model: str = CANDIDATE, comparator: str = COMPARATOR, manifest: str = MANIFEST
) -> dict[str, Any]:
    return {
        "attempt": _runs.new_attempt(),
        "bundle": {"id": "synth", "manifest_sha256": manifest},
        "code": {"clean_tree": True, "commit": "e" * 40},
        "comparator_artifact_sha256": comparator,
        "model_artifact_sha256": model,
        "selection_plan": None,
    }


def _plan() -> SelectionPlan:
    return cast(
        SelectionPlan,
        {
            "bundle": {"id": "synth", "manifest_sha256": MANIFEST, "split_ledger_sha256": "f" * 64},
            "candidates": [{"id": "synth-cand-a", "artifact_sha256": CANDIDATE}],
            "comparator": {"id": "fast@16k", "artifact_sha256": COMPARATOR},
        },
    )


def _card(artifact: str) -> LoadedModelCard:
    return LoadedModelCard(
        card=cast(Any, {"artifact": {"sha256": artifact}}),
        card_bytes=b"",
        card_sha256="0" * 64,
        artifact_path=Path("model.bin"),
        inventory=None,
        inventory_bytes=None,
        inventory_sha256=None,
    )


def _replay(attempt: str | None, plan: PlanRef | None) -> ReplayManifest:
    return cast(
        ReplayManifest,
        {
            "attempt": attempt,
            "bundle": {"id": "synth", "manifest_sha256": MANIFEST, "split_ledger_sha256": "f" * 64},
            "observation_code": {"commit": "e" * 40, "clean_tree": False, "dirty_paths": ["x"]},
            "selection_plan": None if plan is None else {"commit": plan.commit, "path": plan.path},
        },
    )


@pytest.mark.parametrize("designated", [False, True], ids=["descriptive", "under-a-plan"])
def test_the_line_of_a_run_is_built_from_its_replay_and_cards(designated: bool) -> None:
    plan = PlanRef("1" * 40, _runs.PLAN_PATH) if designated else None
    attempt = _runs.new_attempt()
    line = line_of_run(_replay(attempt, plan), _card(CANDIDATE), _card(COMPARATOR))
    assert line == {
        "attempt": attempt,
        "bundle": {"id": "synth", "manifest_sha256": MANIFEST},
        "code": {"clean_tree": False, "commit": "e" * 40},
        "comparator_artifact_sha256": COMPARATOR,
        "model_artifact_sha256": CANDIDATE,
        "selection_plan": None if plan is None else {"commit": plan.commit, "path": plan.path},
    }


def test_a_run_without_an_attempt_has_no_line() -> None:
    assert line_of_run(_replay(None, None), _card(CANDIDATE), _card(COMPARATOR)) is None


def test_the_cohort_is_every_line_on_the_bundle_naming_a_plan_model() -> None:
    lines = [
        _line(),
        _line(model=OTHER),
        _line(model=COMPARATOR, comparator=OTHER),
        _line(model=OTHER, comparator=COMPARATOR),
        _line(manifest=OTHER),
        _line(model=OTHER, comparator=OTHER),
    ]
    assert cohort_lines(cast(list[RunLogLine], lines), _plan()) == (0, 1, 2, 3)


def test_the_commit_adding_a_line_is_the_first_whose_log_holds_it(tmp_path: Path) -> None:
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    first = repo.commit_log([_line()], parent=repo.scoring)
    unchanged = repo.commit_log([], parent=first.commit, message="no line")
    second = repo.commit_log([_line(), _line()], parent=unchanged.commit)
    repository = repo.repository
    assert adding_commits(repository, second, 0) == {first.commit}
    assert adding_commits(repository, second, 1) == {second.commit}
    assert adding_commits(repository, second, 2) == {second.commit}


def test_a_line_brought_in_by_a_merge_is_added_where_it_was_committed(
    tmp_path: Path, contract_json: None
) -> None:
    """Both branches append the same line, so the merge holds a log each parent's log is
    a prefix of and adds no line of its own: the line at index 1 is added by the commit
    of each branch."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    base = repo.commit_log([_line()], parent=repo.scoring)
    line = _line()
    left = repo.commit_log([line], parent=base.commit, message="left")
    right = repo.commit_log([line], parent=base.commit, message="right")
    _runs.git(repo.root, "switch", "-q", "--detach", left.commit)
    _runs.git(
        repo.root, "merge", "-q", "--no-verify", "--no-ff", "-s", "ours", "-m", "m", right.commit
    )
    merge = PlanRef(_runs.git(repo.root, "rev-parse", "HEAD"), _runs.LOG_PATH)
    assert len(read_run_log(repo.repository, merge)) == 2
    assert adding_commits(repo.repository, merge, 0) == {base.commit}
    assert adding_commits(repo.repository, merge, 1) == {left.commit, right.commit}


def _cohort_repository(
    tmp_path: Path, *, early: bool
) -> tuple[_runs.PlanRepository, PlanRef, PlanRef]:
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    plan = repo.commit_plan(b"{}\n")
    parent = repo.scoring if early else plan.commit
    descriptive = repo.commit_log([_line(model=OTHER, comparator=OTHER)], parent=parent)
    if early:
        _runs.git(repo.root, "switch", "-q", "--detach", plan.commit)
        _runs.git(repo.root, "merge", "-q", "--no-verify", "-m", "m", descriptive.commit)
        descriptive = PlanRef(_runs.git(repo.root, "rev-parse", "HEAD"), _runs.LOG_PATH)
    log = repo.commit_log([_line()], parent=descriptive.commit, message="cohort")
    return repo, plan, log


@pytest.mark.parametrize("early", [False, True], ids=["after-the-plan", "unrelated-before"])
def test_a_line_outside_the_cohort_never_makes_a_designation_late(
    tmp_path: Path, early: bool
) -> None:
    repo, plan, log = _cohort_repository(tmp_path, early=early)
    lines = cast(list[RunLogLine], [_line(model=OTHER, comparator=OTHER), _line()])
    assert not is_late(repo.repository, log, lines, plan, _plan())


@pytest.mark.parametrize("where", ["before", "beside", "at"])
def test_a_cohort_line_not_added_below_the_designation_makes_it_late(
    tmp_path: Path, where: str
) -> None:
    """A cohort line added on the plan's parent, on a branch that never contained the
    plan, or in the plan commit itself: the designation does not precede it."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    if where == "at":
        _runs.git(repo.root, "switch", "-q", "--detach", repo.scoring)
        (repo.root / "bench").mkdir()
        (repo.root / _runs.PLAN_PATH).write_bytes(b"{}\n")
        (repo.root / _runs.LOG_PATH).write_bytes(_runs.synth.dumps_line(_line()))
        _runs.git(repo.root, "add", "bench")
        _runs.git(repo.root, "commit", "-q", "--no-verify", "-m", "plan and line")
        head = _runs.git(repo.root, "rev-parse", "HEAD")
        plan, log = PlanRef(head, _runs.PLAN_PATH), PlanRef(head, _runs.LOG_PATH)
    else:
        plan = repo.commit_plan(b"{}\n")
        parent = repo.scoring if where == "before" else repo.earlier
        early = repo.commit_log([_line()], parent=parent)
        _runs.git(repo.root, "switch", "-q", "--detach", plan.commit)
        _runs.git(repo.root, "merge", "-q", "--no-verify", "-m", "m", early.commit)
        log = PlanRef(_runs.git(repo.root, "rev-parse", "HEAD"), _runs.LOG_PATH)
    assert is_late(repo.repository, log, cast(list[RunLogLine], [_line()]), plan, _plan())


def _log_repository(tmp_path: Path, data: bytes) -> tuple[_runs.PlanRepository, PlanRef]:
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    _runs.git(repo.root, "switch", "-q", "--detach", repo.scoring)
    (repo.root / "bench").mkdir()
    (repo.root / _runs.LOG_PATH).write_bytes(data)
    _runs.git(repo.root, "add", _runs.LOG_PATH)
    _runs.git(repo.root, "commit", "-q", "--no-verify", "-m", "log")
    return repo, PlanRef(_runs.git(repo.root, "rev-parse", "HEAD"), _runs.LOG_PATH)


@PENDING
def test_a_log_of_canonical_lines_is_read_in_file_order(tmp_path: Path) -> None:
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    lines = [_line(), _line(model=OTHER)]
    first = repo.commit_log(lines[:1], parent=repo.scoring)
    log = repo.commit_log(lines[1:], parent=first.commit)
    assert read_run_log(repo.repository, log) == tuple(lines)


def test_an_empty_log_has_no_lines(tmp_path: Path) -> None:
    repo, log = _log_repository(tmp_path, b"")
    assert read_run_log(repo.repository, log) == ()


@PENDING
@pytest.mark.parametrize(
    "data",
    [
        _runs.synth.dumps_line(_line()) + b"\n",
        _runs.synth.dumps_line({"attempt": 1}),
        _runs.synth.dumps_line(_line()).replace(b",", b", ", 1),
        _runs.synth.dumps_line({**_line(), "extra": True}),
        b"not json\n",
    ],
    ids=["empty-line", "invalid", "not-canonical", "unknown-field", "not-json"],
)
def test_a_log_that_is_not_canonical_lines_is_refused(tmp_path: Path, data: bytes) -> None:
    repo, log = _log_repository(tmp_path, data)
    with pytest.raises(PlanError) as caught:
        read_run_log(repo.repository, log)
    assert caught.value.code == "run_log_invalid"


def test_a_log_whose_last_line_has_no_lf_is_refused(tmp_path: Path) -> None:
    repo, log = _log_repository(tmp_path, _runs.synth.dumps_line(_line())[:-1])
    with pytest.raises(PlanError) as caught:
        read_run_log(repo.repository, log)
    assert caught.value.code == "run_log_invalid"


@PENDING
def test_a_log_naming_one_attempt_twice_is_refused(tmp_path: Path) -> None:
    line = _line()
    repo, log = _log_repository(tmp_path, _runs.synth.dumps_line(line) * 2)
    with pytest.raises(PlanError) as caught:
        read_run_log(repo.repository, log)
    assert caught.value.code == "run_log_invalid"


def test_a_commit_without_the_log_is_refused(tmp_path: Path) -> None:
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    with pytest.raises(PlanError) as caught:
        read_run_log(repo.repository, PlanRef(repo.scoring, _runs.LOG_PATH))
    assert caught.value.code == "run_log_invalid"


@PENDING
@pytest.mark.parametrize("change", ["removed", "rewritten", "reordered"])
def test_a_log_its_history_did_not_only_append_to_is_refused(tmp_path: Path, change: str) -> None:
    """The log at a parent must be a byte prefix of the log at its child, so a line is
    never removed, changed or moved once committed, even on a merged branch."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    a, b = _line(), _line()
    held = repo.commit_log([a, b], parent=repo.scoring)
    replacement = {
        "removed": [b],
        "rewritten": [a, {**b, "model_artifact_sha256": OTHER}],
        "reordered": [b, a],
    }[change]
    log = repo.commit_log(replacement, parent=held.commit, keep=False)
    with pytest.raises(PlanError) as caught:
        read_run_log(repo.repository, log)
    assert caught.value.code == "run_log_invalid"


@PENDING
def test_a_log_whose_history_is_incomplete_is_refused_as_such(tmp_path: Path) -> None:
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    log = repo.commit_log([_line()], parent=repo.scoring)
    repo.drop_commit(repo.earlier, commit_graph=True)
    with pytest.raises(PlanError) as caught:
        read_run_log(repo.repository, log)
    assert caught.value.code == "history_incomplete"


def _object_file(repo: _runs.PlanRepository, spec: str) -> Path:
    oid = _runs.git(repo.root, "rev-parse", spec)
    return repo.root / ".git" / "objects" / oid[:2] / oid[2:]


@pytest.mark.parametrize(
    ("replacement", "unreadable"),
    [
        ("rewritten", "blob"),
        ("emptied", "blob"),
        ("rewritten", "tree"),
        ("emptied", "tree"),
    ],
)
def test_a_log_whose_earlier_version_cannot_be_read_is_refused(
    tmp_path: Path, contract_json: None, replacement: str, unreadable: str
) -> None:
    """A cohort line is committed, then the plan, then the line is replaced or the log
    emptied. Losing only the old blob, or the old ``bench`` tree, leaves the commits and
    the tip readable but not the log the first commit holds, which is not absent."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    first = repo.commit_log([_line()], parent=repo.scoring)
    plan = repo.commit_plan(b"{}\n", parent=first.commit)
    lines = [_line()] if replacement == "rewritten" else []
    log = repo.commit_log(lines, parent=plan.commit, keep=False)
    spec = f"{first.commit}:{_runs.LOG_PATH}" if unreadable == "blob" else f"{first.commit}:bench"
    _object_file(repo, spec).unlink()
    for read in (
        lambda: read_run_log(repo.repository, log),
        lambda: adding_commits(repo.repository, log, 0),
    ):
        with pytest.raises(PlanError) as caught:
            read()
        assert caught.value.code == "run_log_invalid"


def test_a_log_absent_from_an_earlier_tree_is_empty_there(
    tmp_path: Path, contract_json: None
) -> None:
    """The commits below the first log have no ``bench`` tree at all: absent, not
    unreadable, even when an unrelated tree of the same commit is lost."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    (repo.root / "other").mkdir()
    (repo.root / "other" / "f").write_bytes(b"f\n")
    _runs.git(repo.root, "add", "other")
    _runs.git(repo.root, "commit", "-q", "--no-verify", "-m", "other")
    base = _runs.git(repo.root, "rev-parse", "HEAD")
    line = _line()
    log = repo.commit_log([line], parent=base)
    _object_file(repo, f"{base}:other").unlink()
    assert read_run_log(repo.repository, log) == (line,)
    assert adding_commits(repo.repository, log, 0) == {log.commit}


def _commit_log_bytes(repo: _runs.PlanRepository, data: bytes, *, parent: str) -> str:
    _runs.git(repo.root, "switch", "-q", "--detach", parent)
    (repo.root / "bench").mkdir(exist_ok=True)
    (repo.root / _runs.LOG_PATH).write_bytes(data)
    _runs.git(repo.root, "add", _runs.LOG_PATH)
    _runs.git(repo.root, "commit", "-q", "--no-verify", "-m", "log bytes")
    return _runs.git(repo.root, "rev-parse", "HEAD")


def test_an_earlier_log_without_its_final_lf_is_refused(
    tmp_path: Path, contract_json: None
) -> None:
    """The cohort line is committed before the plan without its LF, and only the LF is
    appended after the plan: the tip is valid and each log a prefix of the next, but the
    early record was not a line, and crediting the late commit with it would hide it."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    line = _runs.synth.dumps_line(_line())
    early = _commit_log_bytes(repo, line[:-1], parent=repo.scoring)
    plan = repo.commit_plan(b"{}\n", parent=early)
    log = PlanRef(_commit_log_bytes(repo, line, parent=plan.commit), _runs.LOG_PATH)
    with pytest.raises(PlanError) as caught:
        read_run_log(repo.repository, log)
    assert caught.value.code == "run_log_invalid"


def test_a_line_whose_plan_path_cannot_be_encoded_is_refused(
    tmp_path: Path, contract_json: None
) -> None:
    """Valid UTF-8 on disk, valid JSON, but ``selection_plan.path`` is the escape of a
    lone surrogate, which no canonical line can encode."""
    marker = "path-to-replace"
    line = {**_line(), "selection_plan": {"commit": "1" * 40, "path": marker}}
    data = _runs.synth.dumps_line(line).replace(marker.encode(), b"\\ud800")
    repo, log = _log_repository(tmp_path, data)
    with pytest.raises(PlanError) as caught:
        read_run_log(repo.repository, log)
    assert caught.value.code == "run_log_invalid"
