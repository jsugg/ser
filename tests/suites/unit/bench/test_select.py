"""A frozen plan, two candidate runs and confirmatory selection, end to end (protocol 10)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench.designation import GitRepository, PlanRef
from ser._internal.bench.errors import BenchError, PlanError, RunIntegrityError
from ser._internal.bench.provenance import load_model_card
from ser._internal.bench.replay import compare_runs, replay_run, select_candidates
from ser._internal.bench.run import RunRequest, run_benchmark
from ser._internal.bench.runlog import adding_commits, read_run_log

EXAMPLES = Path(__file__).parent / "fixtures" / "examples"


def _reference_labels(written: synth.WrittenBundle, dataset: str) -> list[str]:
    return sorted(
        {r.label for r in written.rows if r.dataset == dataset and r.split == "test" and r.label}
    )


OWN_PT = {"language": "pt", "status": "recorded", "turns": 12}
EXTERNAL_STAGES = [
    {"all_rows_known": True, "name": "fit", "source_collections": ["synth-external"]}
]
EXTERNAL_INVENTORY = [
    {"audio_sha256": synth.sha256_hex(b"external training file"), "sample_id": None, "stage": "fit"}
]
"""A candidate fitted on files of a collection no bundle dataset has, each known by its
audio digest: every stage listed, nothing of a test partition named (protocol 6.1)."""


@dataclass(frozen=True)
class Cohort:
    """Two candidate runs made under one designated plan and logged after it (decision 10);
    with ``descriptive``, runs of both candidates logged and made before the plan."""

    written: synth.WrittenBundle
    runs: dict[str, Path]
    plan: PlanRef
    plan_bytes: bytes
    cost: Path
    own: Path
    repo: _runs.PlanRepository
    cards: dict[str, Path]
    comparator: Path
    log: PlanRef
    descriptive: dict[str, Path]
    side: str | None = None
    """With ``history="merged"``, the side-branch commit that added the cohort line."""


def _run_candidate(
    cohort: Cohort, model_id: str, plan: PlanRef | None, out: Path, attempt: str
) -> Path:
    truth = {r.sample_id: r.label for r in cohort.written.rows if r.label is not None}
    run_benchmark(
        RunRequest(
            bundle=cohort.written.root,
            model=cohort.cards[model_id],
            comparator=cohort.comparator,
            out=out,
            selection_plan=plan,
            own_recordings=cohort.own,
            attempt=attempt,
        ),
        observer_factory=_runs.RecordingFactory(respond=_runs.perfect(truth)),
        code_version_provider=cohort.repo.code,
        repository=cohort.repo.repository,
    )
    return out


def _select(
    cohort: Cohort,
    runs: list[Path],
    out: Path,
    plan: PlanRef | None = None,
    run_log: PlanRef | None = None,
) -> str:
    return select_candidates(
        cohort.written.root,
        cohort.plan if plan is None else plan,
        cohort.cost,
        runs,
        out,
        run_log=cohort.log if run_log is None else run_log,
        repository=cohort.repo.repository,
    )


def _line(cohort: Cohort, model_id: str, plan: PlanRef | None) -> dict[str, Any]:
    """The line of a new attempt of ``model_id``."""
    return _runs.log_line(
        cohort.written,
        cohort.cards[model_id],
        cohort.comparator,
        cohort.repo.scoring,
        plan,
        _runs.new_attempt(),
    )


CANDIDATES = ("synth-cand-a", "synth-cand-b")


def _commit_plan_with_line(
    repo: _runs.PlanRepository, plan: bytes, parent: str, line: dict[str, Any]
) -> PlanRef:
    """The plan and one more log line, committed together on ``parent``."""
    _runs.git(repo.root, "switch", "-q", "--detach", parent)
    (repo.root / _runs.PLAN_PATH).parent.mkdir(parents=True, exist_ok=True)
    (repo.root / _runs.PLAN_PATH).write_bytes(plan)
    log = repo.root / _runs.LOG_PATH
    log.write_bytes(log.read_bytes() + synth.dumps_line(line))
    _runs.git(repo.root, "add", _runs.PLAN_PATH, _runs.LOG_PATH)
    _runs.git(repo.root, "commit", "-q", "--no-verify", "-m", "plan and a line")
    return PlanRef(_runs.git(repo.root, "rev-parse", "HEAD"), _runs.PLAN_PATH)


def _setup(
    tmp_path: Path,
    pt: dict[str, Any] | None = OWN_PT,
    *,
    descriptive: bool = False,
    logged: tuple[str, ...] = CANDIDATES,
    lost: bool = False,
    history: str = "linear",
) -> Cohort:
    """The workflow of decision 10 on a real repository: the run log on ``S`` holds a run
    of another bundle; with ``descriptive``, both candidates are logged and run with no
    plan; the plan is committed on that log; the ``logged`` candidates are logged on
    the plan commit; then both candidates run under the plan. With ``lost``, ``S`` is a
    commit that removed a line its parent logged. ``history`` adds a descriptive line of
    the first candidate: ``in-plan`` in the plan commit itself; ``merged`` on a branch
    from the plan's parent, merged into the plan commit before the planned lines."""
    written = synth.write_bundle(synth.three_dataset_spec(), tmp_path / "bundle")
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    models = tmp_path / "models"
    cards = {
        model_id: _runs.write_model(
            models,
            model_id,
            label_set_id="ser-8-v1",
            labels=synth.REFERENCE_LABELS,
            inventory=EXTERNAL_INVENTORY,
            stages=EXTERNAL_STAGES,
        )
        for model_id in CANDIDATES
    }
    comparator = _runs.write_model(
        models, "synth-fast", profile="fast", label_set_id="synth-alpha-4-v1"
    )
    if lost:
        early = _runs.log_line(
            written, cards[CANDIDATES[0]], comparator, repo.scoring, None, _runs.new_attempt()
        )
        held = repo.commit_log([early], parent=repo.scoring, message="an early run")
        removed = repo.commit_log([], parent=held.commit, keep=False, message="line removed")
        repo = replace(repo, scoring=removed.commit)
    loaded = {model_id: load_model_card(path) for model_id, path in cards.items()}
    shas = sorted(card.card["artifact"]["sha256"] for card in loaded.values())
    cost: dict[str, Any] = {
        "candidates": [
            {
                "artifact_sha256": sha,
                "model_file_bytes": 1000,
                "p95_seconds_per_audio_second": "0.041000",
                "peak_memory_bytes": 200 if sha == shas[0] else 100,
            }
            for sha in shas
        ],
        "machine_class": "x86_64-2-threads",
        "schema": "ser.bench.cost-evidence/v1",
    }
    cost_path = tmp_path / "cost.json"
    cost_path.write_bytes(synth.dumps_document(cost))
    comparator_card = load_model_card(comparator)
    plan = {
        "bundle": {
            "id": written.manifest["bundle_id"],
            "manifest_sha256": written.manifest_sha256,
            "split_ledger_sha256": written.split_ledger_sha256,
        },
        "candidates": [
            {
                "artifact_sha256": card.card["artifact"]["sha256"],
                "card_sha256": card.card_sha256,
                "label_set_id": "ser-8-v1",
                "provenance": "declared",
            }
            for card in sorted(loaded.values(), key=lambda c: c.card["artifact"]["sha256"])
        ],
        "comparator": {
            "artifact_sha256": comparator_card.card["artifact"]["sha256"],
            "call": synth.CALL,
            "card_sha256": comparator_card.card_sha256,
            "code_revision": repo.scoring,
            "timeout_seconds": 120,
        },
        "cost_evidence_sha256": synth.sha256_hex(cost_path.read_bytes()),
        "familywise": {"candidate_pairs": 1, "m": 3, "required_contrasts": 3},
        "languages": [
            {
                "language": "en",
                "required_datasets": ["synth-alpha"],
                "scored_labels": {"synth-alpha": _reference_labels(written, "synth-alpha")},
            },
            {
                "language": "es",
                "required_datasets": ["synth-beta", "synth-gamma"],
                "scored_labels": {
                    d: _reference_labels(written, d) for d in ("synth-beta", "synth-gamma")
                },
            },
        ],
        "protocol": synth.PROTOCOL,
        "schema": "ser.bench.selection-plan/v1",
        "thresholds": json.loads((EXAMPLES / "selection-plan.valid.json").read_bytes())[
            "thresholds"
        ],
    }
    plan_bytes = synth.dumps_document(plan)
    own = tmp_path / "own.json"
    own.write_bytes(
        synth.dumps_document(
            {
                "languages": [
                    {"language": "en", "status": "recorded", "turns": 100},
                    {"language": "es", "status": "recorded", "turns": 100},
                ]
                + ([] if pt is None else [pt]),
                "schema": "ser.bench.own-recordings/v1",
            }
        )
    )
    unset = PlanRef("", "")
    cohort = Cohort(
        written, {}, unset, plan_bytes, cost_path, own, repo, cards, comparator, unset, {}
    )
    other = {
        **_line(cohort, "synth-cand-a", None),
        "bundle": {"id": "synth-other-v1", "manifest_sha256": "0" * 64},
    }
    base = repo.commit_log([other], parent=repo.scoring, message="a run on another bundle")
    sha_of = {model_id: loaded[model_id].card["artifact"]["sha256"] for model_id in cards}
    if descriptive:
        early = {model_id: _line(cohort, model_id, None) for model_id in CANDIDATES}
        base = repo.commit_log(list(early.values()), parent=base.commit, message="descriptive")
        for model_id, line in early.items():
            out = tmp_path / "descriptive" / model_id
            run = _run_candidate(cohort, model_id, None, out, line["attempt"])
            cohort.descriptive[sha_of[model_id]] = run
    if history == "in-plan":
        ref = _commit_plan_with_line(
            repo, plan_bytes, base.commit, _line(cohort, CANDIDATES[0], None)
        )
    else:
        ref = repo.commit_plan(plan_bytes, parent=base.commit)
    cohort = replace(cohort, plan=ref)
    tip = ref.commit
    if history == "merged":
        side = repo.commit_log(
            [_line(cohort, CANDIDATES[0], None)], parent=base.commit, message="side branch"
        )
        _runs.git(repo.root, "switch", "-q", "--detach", ref.commit)
        _runs.git(repo.root, "merge", "-q", "--no-ff", "-m", "merge the side branch", side.commit)
        tip = _runs.git(repo.root, "rev-parse", "HEAD")
        cohort = replace(cohort, side=side.commit)
    planned = {model_id: _line(cohort, model_id, ref) for model_id in CANDIDATES}
    lines = [planned[model_id] for model_id in logged]
    cohort = replace(cohort, log=repo.commit_log(lines, parent=tip, message="planned runs"))
    for model_id, line in planned.items():
        out = tmp_path / "runs" / model_id
        cohort.runs[sha_of[model_id]] = _run_candidate(cohort, model_id, ref, out, line["attempt"])
    return cohort


def test_two_tied_candidates_are_ordered_by_cost(tmp_path: Path) -> None:
    cohort = _setup(tmp_path)
    runs = cohort.runs
    a, b = sorted(runs)
    for run in runs.values():
        report = json.loads((run / "report.json").read_bytes())
        assert report["acceptance"]["accepted"] is True
        assert report["acceptance"]["comparator_frozen"] is True
        assert report["acceptance"]["selection_plan_sha256"] == synth.sha256_hex(cohort.plan_bytes)
        es = next(x for x in report["languages"] if x["language"] == "es")
        assert es["flags"] == ["ci_mixed_units"]
    digest = _select(cohort, [runs[b], runs[a]], tmp_path / "sel")
    data = (tmp_path / "sel" / "selection.json").read_bytes()
    assert digest == synth.sha256_hex(data)
    selection = json.loads(data)
    assert (selection["plan_commit"], selection["plan_path"], selection["plan_sha256"]) == (
        cohort.plan.commit,
        cohort.plan.path,
        synth.sha256_hex(cohort.plan_bytes),
    )
    assert [c["artifact_sha256"] for c in selection["candidates"]] == [a, b]
    assert [(c["eligible"], c["wins"]) for c in selection["candidates"]] == [(True, 0), (True, 0)]
    assert selection["tail_levels"] == ["1/120", "119/120"]
    [pair] = selection["comparisons"]
    assert (pair["a"], pair["b"], pair["a_beats_b"], pair["b_beats_a"]) == (a, b, False, False)
    assert pair["contrasts"] == [
        {"basis": "language", "id": "en", "lower": "0.000000", "upper": "0.000000"},
        {"basis": "dataset", "id": "synth-beta", "lower": "0.000000", "upper": "0.000000"},
        {"basis": "dataset", "id": "synth-gamma", "lower": "0.000000", "upper": "0.000000"},
    ]
    assert (selection["selected"], selection["tie_break"]) == (b, [b, a])
    names = [f["name"] for f in selection["files"]]
    assert names == sorted(
        f"{sha}/{name}"
        for sha in (a, b)
        for name in (
            "inputs/comparator-card.json",
            "inputs/model-card.json",
            "inputs/model-inventory.jsonl",
            "inputs/own-recordings.json",
            "inputs/selection-plan.json",
            "predictions/fast-16k.jsonl",
            "predictions/fast-native.jsonl",
            "predictions/model.jsonl",
            "replay.json",
            "report.json",
        )
    )
    for f in selection["files"]:
        sha, name = f["name"].split("/", 1)
        assert f["sha256"] == synth.sha256_hex((runs[sha] / name).read_bytes())


def test_selection_bytes_do_not_depend_on_the_order_of_runs(tmp_path: Path) -> None:
    cohort = _setup(tmp_path)
    a, b = sorted(cohort.runs)
    _select(cohort, [cohort.runs[a], cohort.runs[b]], tmp_path / "one")
    _select(cohort, [cohort.runs[b], cohort.runs[a]], tmp_path / "two")
    one, two = _runs.tree(tmp_path / "one"), _runs.tree(tmp_path / "two")
    assert sorted(one) == sorted(two) == ["selection.json"]
    assert one == two


@pytest.mark.parametrize(
    ("pt", "accepted"),
    [
        ({"language": "pt", "status": "not_recorded", "turns": 0}, True),
        ({"language": "pt", "status": "not_recorded", "turns": None}, True),
        (None, False),
    ],
    ids=["not-recorded-zero", "not-recorded-null", "missing"],
)
def test_the_portuguese_entry_decides_acceptance_by_presence_only(
    tmp_path: Path, pt: dict[str, Any] | None, accepted: bool
) -> None:
    for run in _setup(tmp_path, pt).runs.values():
        report = json.loads((run / "report.json").read_bytes())
        assert report["acceptance"]["accepted"] is accepted
        expected = (None, None) if pt is None else (pt["status"], pt["turns"])
        own = report["acceptance"]["portuguese_own_recordings"]
        assert (own["status"], own["turns"]) == expected


def test_a_run_whose_report_was_edited_is_refused(tmp_path: Path) -> None:
    cohort = _setup(tmp_path, None)
    runs = cohort.runs
    a, b = sorted(runs)
    report = json.loads((runs[a] / "report.json").read_bytes())
    assert report["acceptance"]["accepted"] is False
    report["acceptance"]["accepted"] = True
    (runs[a] / "report.json").write_bytes(synth.dumps_document(report))
    with pytest.raises(RunIntegrityError) as caught:
        _select(cohort, [runs[a], runs[b]], tmp_path / "sel")
    assert caught.value.code == "run_invalid"
    assert not (tmp_path / "sel").exists()


def test_a_run_whose_archived_plan_is_not_the_designated_blob_is_refused(tmp_path: Path) -> None:
    cohort = _setup(tmp_path)
    runs = cohort.runs
    a, b = sorted(runs)
    archived = runs[a] / "inputs/selection-plan.json"
    archived.write_bytes(archived.read_bytes() + b"\n")
    _runs.rebind(runs[a])
    with pytest.raises(PlanError) as caught:
        _select(cohort, [runs[a], runs[b]], tmp_path / "sel")
    assert caught.value.code == "plan_mismatch"
    assert not (tmp_path / "sel").exists()


def test_a_run_made_under_another_designation_is_refused(tmp_path: Path) -> None:
    """A plan committed after a score of its cohort exists: the earlier run was made under
    the first designation, so nothing shows it was made after the second."""
    cohort = _setup(tmp_path)
    a, b = sorted(cohort.runs)
    later = cohort.repo.commit_plan(cohort.plan_bytes, message="the same plan, committed again")
    assert later.commit != cohort.plan.commit
    model_b = next(m for m, c in cohort.cards.items() if cohort.runs[b].name == m)
    rerun = _run_candidate(cohort, model_b, later, tmp_path / "rerun", _runs.new_attempt())
    with pytest.raises(PlanError) as caught:
        _select(cohort, [cohort.runs[a], rerun], tmp_path / "sel", plan=later)
    assert caught.value.code == "plan_mismatch"
    assert not (tmp_path / "sel").exists()


def _regenerated(cohort: Cohort, run: Path, out: Path) -> None:
    """Rewrites ``run``'s report as a replay that accepted it would: a consistent forgery.
    A replay that refuses it leaves the old report, which ``select`` must refuse anyway."""
    try:
        replay_run(cohort.written.root, run, out, repository=cohort.repo.repository)
    except BenchError:
        return
    (run / "report.json").write_bytes((out / "report.json").read_bytes())


@pytest.mark.parametrize(
    ("archives", "whole_run", "code"),
    [
        (["predictions/fast-16k.jsonl"], False, "run_invalid"),
        (["predictions/fast-native.jsonl"], False, "run_invalid"),
        (list(_runs.CONFIGURATION_FILES.values()), True, "plan_mismatch"),
    ],
    ids=["fast-16k", "fast-native", "whole-run"],
)
def test_a_rebound_archive_from_another_clean_revision_is_refused(
    tmp_path: Path, archives: list[str], whole_run: bool, code: str
) -> None:
    """Same bundle, artifact and call, observed at ``earlier``, a clean revision the plan
    commit descends from; every digest rebound and the report regenerated."""
    cohort = _setup(tmp_path)
    a, b = sorted(cohort.runs)
    run = cohort.runs[a]
    earlier = cohort.repo.earlier
    _runs.observed_at(run, archives, earlier)
    fields = {"observation_code": cohort.repo.code(earlier)} if whole_run else {}
    _runs.rebind(run, **fields)
    _regenerated(cohort, run, tmp_path / "regenerated")
    with pytest.raises(BenchError) as caught:
        _select(cohort, [run, cohort.runs[b]], tmp_path / "sel")
    assert caught.value.code == code
    assert not (tmp_path / "sel").exists()


def test_runs_logged_after_the_designation_are_admitted(tmp_path: Path) -> None:
    """The workflow of decision 10, with a run on another bundle logged before the plan
    and a descriptive run of the cohort logged after it."""
    cohort = _setup(tmp_path)
    log = cohort.repo.commit_log(
        [_line(cohort, "synth-cand-a", None)], parent=cohort.log.commit, message="descriptive"
    )
    a, b = sorted(cohort.runs)
    digest = _select(cohort, [cohort.runs[a], cohort.runs[b]], tmp_path / "sel", run_log=log)
    data = (tmp_path / "sel" / "selection.json").read_bytes()
    assert digest == synth.sha256_hex(data)
    selection = json.loads(data)
    held = _runs.blob_bytes(cohort.repo.root, log)
    assert (
        selection["run_log_commit"],
        selection["run_log_path"],
        selection["run_log_sha256"],
    ) == (log.commit, log.path, synth.sha256_hex(held))


def test_a_designation_after_logged_descriptive_runs_is_late(tmp_path: Path) -> None:
    """Evasion 1 on the record: both candidates and ``fast@16k`` scored with no plan, the
    plan designated, then only fresh runs under it submitted."""
    cohort = _setup(tmp_path, descriptive=True)
    a, b = sorted(cohort.runs)
    with pytest.raises(PlanError) as caught:
        _select(cohort, [cohort.runs[a], cohort.runs[b]], tmp_path / "sel")
    assert caught.value.code == "late_designation"
    assert not (tmp_path / "sel").exists()


@pytest.mark.parametrize("relogged", [False, True], ids=["as-logged", "logged-again"])
def test_descriptive_runs_rebound_to_the_designation_are_refused(
    tmp_path: Path, relogged: bool
) -> None:
    """Evasion 2: the runs made before the plan, rebound to it with every file
    regenerated and no prediction changed; ``logged-again`` also logs them anew under the
    plan, after it, as new attempts."""
    cohort = _setup(tmp_path, descriptive=True)
    for run in cohort.descriptive.values():
        predictions = {n: (run / n).read_bytes() for n in _runs.CONFIGURATION_FILES.values()}
        (run / "inputs/selection-plan.json").write_bytes(cohort.plan_bytes)
        designation = {"commit": cohort.plan.commit, "path": cohort.plan.path}
        fresh = {"attempt": _runs.new_attempt()} if relogged else {}
        _runs.rebind(run, selection_plan=designation, **fresh)
        _regenerated(cohort, run, tmp_path / f"regenerated-{run.name}")
        assert {n: (run / n).read_bytes() for n in predictions} == predictions
    a, b = sorted(cohort.descriptive)
    rebound = [cohort.descriptive[a], cohort.descriptive[b]]
    log = cohort.log
    if relogged:
        lines = [_runs.run_log_line(run) for run in rebound]
        log = cohort.repo.commit_log(lines, parent=log.commit, message="rebound runs")
    with pytest.raises(PlanError) as caught:
        _select(cohort, rebound, tmp_path / "sel", run_log=log)
    assert caught.value.code == "late_designation"
    assert not (tmp_path / "sel").exists()


def test_a_run_without_a_log_line_is_not_admitted(tmp_path: Path) -> None:
    cohort = _setup(tmp_path, logged=("synth-cand-a",))
    a, b = sorted(cohort.runs)
    with pytest.raises(PlanError) as caught:
        _select(cohort, [cohort.runs[a], cohort.runs[b]], tmp_path / "sel")
    assert caught.value.code == "run_not_logged"
    assert not (tmp_path / "sel").exists()


@pytest.mark.parametrize("change", ["removed", "altered"])
def test_a_log_whose_history_lost_or_changed_a_line_is_refused(tmp_path: Path, change: str) -> None:
    """The descriptive lines logged before the plan, then dropped from the log, or
    rewritten as made under the plan, in a later commit."""
    cohort = _setup(tmp_path, descriptive=True)
    held = _runs.git(cohort.repo.root, "show", f"{cohort.log.commit}:{cohort.log.path}")
    lines = [json.loads(line) for line in held.splitlines()]
    early = [_runs.run_log_line(run) for run in cohort.descriptive.values()]
    assert all(line in lines for line in early)
    designation = {"commit": cohort.plan.commit, "path": cohort.plan.path}
    if change == "removed":
        lines = [line for line in lines if line not in early]
    else:
        lines = [
            {**line, "selection_plan": designation} if line in early else line for line in lines
        ]
    log = cohort.repo.commit_log(lines, parent=cohort.log.commit, keep=False, message=change)
    a, b = sorted(cohort.runs)
    with pytest.raises(PlanError) as caught:
        _select(cohort, [cohort.runs[a], cohort.runs[b]], tmp_path / "sel", run_log=log)
    assert caught.value.code == "run_log_invalid"
    assert not (tmp_path / "sel").exists()


def test_an_unlogged_retry_is_not_admitted_until_it_is_logged(tmp_path: Path) -> None:
    """A retry of a candidate on the same bundle at the same revision under the same plan
    as its logged first attempt, made as a new attempt: refused until its id is logged."""
    cohort = _setup(tmp_path)
    a, b = sorted(cohort.runs)
    first = cohort.runs[a]
    retry = _run_candidate(cohort, first.name, cohort.plan, tmp_path / "retry", _runs.new_attempt())
    line = _runs.run_log_line(retry)
    assert {**line, "attempt": _runs.run_log_line(first)["attempt"]} == _runs.run_log_line(first)
    with pytest.raises(PlanError) as caught:
        _select(cohort, [retry, cohort.runs[b]], tmp_path / "unlogged")
    assert caught.value.code == "run_not_logged"
    assert not (tmp_path / "unlogged").exists()
    log = cohort.repo.commit_log([line], parent=cohort.log.commit, message="the retry")
    _select(cohort, [retry, cohort.runs[b]], tmp_path / "logged", run_log=log)
    selection = json.loads((tmp_path / "logged" / "selection.json").read_bytes())
    bound = {f["name"]: f["sha256"] for f in selection["files"]}
    assert bound[f"{a}/replay.json"] == synth.sha256_hex((retry / "replay.json").read_bytes())


@pytest.mark.parametrize(
    ("times", "code"),
    [(1, "run_not_logged"), (2, "run_log_invalid")],
    ids=["logged-once", "logged-twice"],
)
def test_two_runs_claiming_one_log_line_are_refused(tmp_path: Path, times: int, code: str) -> None:
    """A second attempt made under the first one's id: the log holds its line once, so
    neither run shows which attempt it is, or twice, so the log is not one of attempts."""
    cohort = _setup(tmp_path)
    a, _ = sorted(cohort.runs)
    first = cohort.runs[a]
    line = _runs.run_log_line(first)
    second = _run_candidate(cohort, first.name, cohort.plan, tmp_path / "second", line["attempt"])
    assert _runs.run_log_line(second) == line
    log = cohort.log
    if times == 2:
        log = cohort.repo.commit_log([line], parent=log.commit, message="the line again")
    with pytest.raises(PlanError) as caught:
        compare_runs(
            cohort.written.root,
            first,
            second,
            "reference",
            tmp_path / "cmp",
            run_log=log,
            repository=cohort.repo.repository,
        )
    assert caught.value.code == code
    assert not (tmp_path / "cmp").exists()


@pytest.mark.parametrize(
    ("clone", "code"), [("full", "run_log_invalid"), ("shallow", "history_incomplete")]
)
def test_a_clone_without_complete_history_is_refused(tmp_path: Path, clone: str, code: str) -> None:
    """A line logged and then removed before ``S``. A clone of depth 4 at ``H`` holds
    ``H``, ``P``, the commit below it and ``S``, all with their recorded parents, and
    shows ``S`` as a root, so the removal is not in the history it holds."""
    cohort = _setup(tmp_path, lost=True)
    repository = cohort.repo.repository
    if clone == "shallow":
        _runs.git(cohort.repo.root, "branch", "results", cohort.log.commit)
        target = tmp_path / "clone"
        source = cohort.repo.root.as_uri()
        _runs.git(tmp_path, "clone", "-q", "--depth=4", "--branch", "results", source, str(target))
        assert _runs.git(target, "rev-parse", "--is-shallow-repository") == "true"
        roots = _runs.git(target, "rev-list", "--max-parents=0", cohort.log.commit)
        assert roots == cohort.repo.scoring
        repository = GitRepository(target)
    a, b = sorted(cohort.runs)
    with pytest.raises(PlanError) as caught:
        select_candidates(
            cohort.written.root,
            cohort.plan,
            cohort.cost,
            [cohort.runs[a], cohort.runs[b]],
            tmp_path / "sel",
            run_log=cohort.log,
            repository=repository,
        )
    assert caught.value.code == code
    assert not (tmp_path / "sel").exists()


def test_a_line_added_in_the_designation_commit_is_late(tmp_path: Path) -> None:
    """A cohort line committed together with the plan in ``P``: ``P`` is not its own
    proper ancestor, so the line is not shown to follow the designation."""
    cohort = _setup(tmp_path, history="in-plan")
    a, b = sorted(cohort.runs)
    with pytest.raises(PlanError) as caught:
        _select(cohort, [cohort.runs[a], cohort.runs[b]], tmp_path / "sel")
    assert caught.value.code == "late_designation"
    assert not (tmp_path / "sel").exists()


def test_a_line_merged_from_a_branch_without_the_designation_is_late(tmp_path: Path) -> None:
    """A cohort line first added on a branch that never had ``P``, merged after ``P``:
    the commit that added it is the branch's, not the merge."""
    cohort = _setup(tmp_path, history="merged")
    lines = read_run_log(cohort.repo.repository, cohort.log)
    index = next(
        i
        for i, line in enumerate(lines)
        if line["selection_plan"] is None
        and line["bundle"]["id"] == cohort.written.manifest["bundle_id"]
    )
    assert adding_commits(cohort.repo.repository, cohort.log, index) == frozenset({cohort.side})
    a, b = sorted(cohort.runs)
    with pytest.raises(PlanError) as caught:
        _select(cohort, [cohort.runs[a], cohort.runs[b]], tmp_path / "sel")
    assert caught.value.code == "late_designation"
    assert not (tmp_path / "sel").exists()
