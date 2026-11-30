"""Replay from archived predictions is byte-identical and leaks no machine detail."""

from __future__ import annotations

import getpass
import json
import re
import socket
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench.decision import required_contrast_count
from ser._internal.bench.designation import PlanRef
from ser._internal.bench.errors import (
    AuditFailedError,
    EnvironmentMismatchError,
    OutputExistsError,
    PlanError,
    RunIntegrityError,
)
from ser._internal.bench.render import render_markdown
from ser._internal.bench.replay import (
    compare_runs,
    replay_run,
    scoring_code_sha256,
    select_candidates,
)
from ser._internal.bench.schemas import validate

TIMESTAMP = re.compile(rb"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


def _archived(
    tmp_path: Path, spec: synth.BundleSpec, **options: Any
) -> tuple[synth.WrittenBundle, Path]:
    bundle = synth.write_bundle(spec, tmp_path / "bundle")
    run_dir = tmp_path / "run"
    _runs.write_run_dir(bundle, run_dir, **options)
    return bundle, run_dir


def _report(path: Path) -> dict[str, Any]:
    return json.loads((path / "report.json").read_bytes())  # type: ignore[no-any-return]


def _dataset(report: dict[str, Any], dataset: str) -> dict[str, Any]:
    return next(d for d in report["datasets"] if d["id"] == dataset)


def test_two_replays_write_identical_bytes(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    first = replay_run(bundle.root, run_dir, tmp_path / "a")
    second = replay_run(bundle.root, run_dir, tmp_path / "b")
    a, b = _runs.tree(tmp_path / "a"), _runs.tree(tmp_path / "b")
    assert sorted(a) == ["replay.json", "report.json", "report.md"]
    assert a == b
    assert first.report_sha256 == second.report_sha256 == synth.sha256_hex(a["report.json"])
    assert a["replay.json"] == (run_dir / "replay.json").read_bytes()
    assert a["report.md"].decode("utf-8") == render_markdown(json.loads(a["report.json"]))
    validate("ser.bench.report/v1", json.loads(a["report.json"]))


def test_outputs_hold_no_time_host_user_or_path(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    replay_run(bundle.root, run_dir, tmp_path / "out")
    forbidden = [
        str(tmp_path).encode(),
        str(Path.home()).encode(),
        f"/{getpass.getuser()}/".encode(),
    ]
    host = socket.gethostname()
    if len(host) > 3:
        forbidden.append(host.encode())
    for name, data in _runs.tree(tmp_path / "out").items():
        for text in forbidden:
            assert text not in data, name
        assert TIMESTAMP.search(data) is None, name
        for key in (b'"duration', b'"elapsed', b'"timing', b'"created', b'"hostname'):
            assert key not in data, name


def test_a_changed_archive_is_refused(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    archive = run_dir / "predictions" / "model.jsonl"
    archive.write_bytes(archive.read_bytes().replace(b'"0.55"', b'"0.56"', 1))
    with pytest.raises(RunIntegrityError):
        replay_run(bundle.root, run_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_existing_output_is_refused(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    (tmp_path / "out").mkdir()
    with pytest.raises(OutputExistsError):
        replay_run(bundle.root, run_dir, tmp_path / "out")


def test_a_dataset_without_speaker_identity_reports_row_units_and_nulls(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.no_speaker_spec())
    replay_run(bundle.root, run_dir, tmp_path / "out")
    report = json.loads((tmp_path / "out" / "report.json").read_bytes())
    gamma = next(d for d in report["datasets"] if d["id"] == "synth-gamma")
    assert (gamma["role"], gamma["resampling_unit"], gamma["n_units"], gamma["n_speakers"]) == (
        "test_only",
        "row",
        4,
        None,
    )
    assert gamma["flags"] == ["ci_utterance_unit", "underpowered"]
    assert gamma["results"]["majority"]["flags"] == ["majority_from_test"]
    chance = gamma["results"]["chance"]
    assert (
        chance["ece"],
        chance["confusion"],
        chance["ece_bins"],
        chance["n_failed"],
        chance["coverage"],
    ) == (
        None,
        None,
        None,
        None,
        None,
    )
    assert chance["intervals"] == {"uar": None, "macro_f1": None, "ece": None}


def test_replay_reads_inventories_from_the_run_not_from_the_card_paths(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec(), inventories=True)
    assert not (tmp_path / "synth-candidate.inventory.jsonl").exists()
    replay_run(bundle.root, run_dir, tmp_path / "out")
    report = _report(tmp_path / "out")
    inventory = (run_dir / "inputs/model-inventory.jsonl").read_bytes()
    assert report["model"]["training_inventory_sha256"] == synth.sha256_hex(inventory)
    assert (tmp_path / "out" / "replay.json").read_bytes() == (run_dir / "replay.json").read_bytes()


def test_a_consistently_rehashed_archive_missing_a_row_is_refused(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    archive = run_dir / "predictions" / "model.jsonl"
    lines = archive.read_bytes().splitlines(keepends=True)
    header = json.loads(lines[0])
    header["rows"] -= 1
    archive.write_bytes(synth.dumps_line(header) + b"".join(lines[1:-1]))
    _runs.rebind(run_dir)
    with pytest.raises(RunIntegrityError):
        replay_run(bundle.root, run_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_extra_bound_file_is_refused(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    (run_dir / "inputs" / "notes.txt").write_bytes(b"x\n")
    _runs.rebind(run_dir)
    with pytest.raises(RunIntegrityError):
        replay_run(bundle.root, run_dir, tmp_path / "out")


def test_bound_files_out_of_name_order_are_refused(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    replay = json.loads((run_dir / "replay.json").read_bytes())
    replay["files"].reverse()
    (run_dir / "replay.json").write_bytes(synth.dumps_document(replay))
    with pytest.raises(RunIntegrityError):
        replay_run(bundle.root, run_dir, tmp_path / "out")


def test_another_numpy_version_is_refused(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    replay = json.loads((run_dir / "replay.json").read_bytes())
    replay["observation_code"]["numpy_version"] = "0.0.1"
    (run_dir / "replay.json").write_bytes(synth.dumps_document(replay))
    with pytest.raises(EnvironmentMismatchError):
        replay_run(bundle.root, run_dir, tmp_path / "out")


def test_the_scoring_code_identity_is_the_digest_of_the_package_files() -> None:
    assert scoring_code_sha256() == _runs.scoring_code_sha256()


def test_another_scoring_code_is_refused(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    replay = json.loads((run_dir / "replay.json").read_bytes())
    assert replay["observation_code"]["ser_version"] == _runs.CODE["ser_version"]
    replay["scoring_code_sha256"] = "0" * 64
    (run_dir / "replay.json").write_bytes(synth.dumps_document(replay))
    with pytest.raises(EnvironmentMismatchError):
        replay_run(bundle.root, run_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def _reported_run(tmp_path: Path, bundle: synth.WrittenBundle, name: str) -> Path:
    """An archived run with the report files its replay writes, as ``run`` leaves it."""
    run_dir = tmp_path / name
    _runs.write_run_dir(bundle, run_dir)
    replay_run(bundle.root, run_dir, tmp_path / f"{name}-replayed")
    for file in ("report.json", "report.md"):
        (run_dir / file).write_bytes((tmp_path / f"{name}-replayed" / file).read_bytes())
    return run_dir


def _logged(tmp_path: Path, runs: list[Path]) -> tuple[_runs.PlanRepository, PlanRef]:
    """A repository whose run log holds the line of each of ``runs`` (decision 10)."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    return repo, repo.commit_log([_runs.run_log_line(r) for r in runs], parent=repo.scoring)


def test_a_comparison_binds_every_file_it_reads(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    runs = {side: _reported_run(tmp_path, bundle, side) for side in ("a", "b")}
    repo, log = _logged(tmp_path, list(runs.values()))
    compare_runs(
        bundle.root,
        runs["a"],
        runs["b"],
        "reference",
        tmp_path / "cmp",
        run_log=log,
        repository=repo.repository,
    )
    comparison = json.loads((tmp_path / "cmp" / "comparison.json").read_bytes())
    held = _runs.blob_bytes(repo.root, log)
    assert (
        comparison["run_log_commit"],
        comparison["run_log_path"],
        comparison["run_log_sha256"],
    ) == (log.commit, log.path, synth.sha256_hex(held))
    expected = {}
    for side, run_dir in runs.items():
        bound = json.loads((run_dir / "replay.json").read_bytes())["files"]
        for name in [f["name"] for f in bound] + ["replay.json", "report.json"]:
            expected[f"{side}/{name}"] = synth.sha256_hex((run_dir / name).read_bytes())
    assert [f["name"] for f in comparison["files"]] == sorted(expected)
    assert {f["name"]: f["sha256"] for f in comparison["files"]} == expected


def _plan(
    bundle: synth.WrittenBundle,
    run_dir: Path,
    repo: _runs.PlanRepository,
    cost_evidence_sha256: str = "0" * 64,
) -> bytes:
    """A plan whose one candidate and comparator are the cards of ``run_dir``."""
    cards = {
        role: json.loads((run_dir / f"inputs/{role}-card.json").read_bytes())
        for role in ("model", "comparator")
    }
    languages = _runs.plan_languages(bundle)
    contrasts = required_contrast_count(
        {x["language"]: x["required_datasets"] for x in languages}, frozenset()
    )
    examples = Path(__file__).parent / "fixtures" / "examples"
    plan = {
        "bundle": {
            "id": bundle.manifest["bundle_id"],
            "manifest_sha256": bundle.manifest_sha256,
            "split_ledger_sha256": bundle.split_ledger_sha256,
        },
        "candidates": [
            {
                "artifact_sha256": cards["model"]["artifact"]["sha256"],
                "card_sha256": synth.sha256_hex((run_dir / "inputs/model-card.json").read_bytes()),
                "label_set_id": "ser-8-v1",
                "provenance": "declared",
            }
        ],
        "comparator": {
            "artifact_sha256": cards["comparator"]["artifact"]["sha256"],
            "call": synth.CALL,
            "card_sha256": synth.sha256_hex((run_dir / "inputs/comparator-card.json").read_bytes()),
            "code_revision": repo.scoring,
            "timeout_seconds": 120,
        },
        "cost_evidence_sha256": cost_evidence_sha256,
        "familywise": {"candidate_pairs": 0, "m": 0, "required_contrasts": contrasts},
        "languages": languages,
        "protocol": synth.PROTOCOL,
        "schema": "ser.bench.selection-plan/v1",
        "thresholds": json.loads((examples / "selection-plan.valid.json").read_bytes())[
            "thresholds"
        ],
    }
    return synth.dumps_document(plan)


def _planned_runs(
    tmp_path: Path, bundle: synth.WrittenBundle, cost_evidence_sha256: str = "0" * 64
) -> tuple[_runs.PlanRepository, list[Path]]:
    """Two reported runs of one reference-label candidate, observed at the scoring
    revision and made under one designated plan."""
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    runs = []
    for side in ("a", "b"):
        run_dir = tmp_path / side
        _runs.write_run_dir(
            bundle, run_dir, model_labels=synth.REFERENCE_LABELS, model_label_set_id="ser-8-v1"
        )
        runs.append(run_dir)
    data = _plan(bundle, runs[0], repo, cost_evidence_sha256)
    ref = repo.commit_plan(data)
    for run_dir in runs:
        (run_dir / "inputs/selection-plan.json").write_bytes(data)
        _runs.observed_at(run_dir, list(_runs.CONFIGURATION_FILES.values()), repo.scoring)
        _runs.rebind(
            run_dir,
            observation_code=repo.code(),
            selection_plan={"commit": ref.commit, "path": ref.path},
        )
        replayed = tmp_path / f"{run_dir.name}-replayed"
        replay_run(bundle.root, run_dir, replayed, repository=repo.repository)
        for file in ("report.json", "report.md"):
            (run_dir / file).write_bytes((replayed / file).read_bytes())
    return repo, runs


def test_a_comparison_reads_the_log_it_is_given(tmp_path: Path) -> None:
    """The same two planned runs against three logs: one without ``b``'s line, one that
    logged both before the designation, and one that logged both after it."""
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    repo, runs = _planned_runs(tmp_path, bundle)
    lines = [_runs.run_log_line(r) for r in runs]
    plan = json.loads((runs[0] / "replay.json").read_bytes())["selection_plan"]
    logs = {
        "missing": repo.commit_log(lines[:1], parent=repo.scoring),
        "late": repo.commit_log(lines, parent=repo.scoring),
        "timely": repo.commit_log(lines, parent=plan["commit"]),
    }

    def compare(log: PlanRef, out: Path) -> dict[str, Any]:
        compare_runs(
            bundle.root, runs[0], runs[1], "reference", out, run_log=log, repository=repo.repository
        )
        return json.loads((out / "comparison.json").read_bytes())  # type: ignore[no-any-return]

    with pytest.raises(PlanError) as caught:
        compare(logs["missing"], tmp_path / "missing")
    assert caught.value.code == "run_not_logged"
    assert not (tmp_path / "missing").exists()

    for name, late in (("late", True), ("timely", False)):
        comparison = compare(logs[name], tmp_path / name)
        assert (comparison["run_log_commit"], comparison["run_log_path"]) == (
            logs[name].commit,
            logs[name].path,
        )
        held = _runs.blob_bytes(repo.root, logs[name])
        assert comparison["run_log_sha256"] == synth.sha256_hex(held)
        entries = comparison["datasets"] + comparison["languages"]
        assert entries
        assert all(("late_designation" in e["flags"]) is late for e in entries), name


def test_a_comparison_of_a_run_whose_report_was_edited_is_refused(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    run_a, run_b = (_reported_run(tmp_path, bundle, side) for side in ("a", "b"))
    report = json.loads((run_a / "report.json").read_bytes())
    report["acceptance"]["accepted"] = not report["acceptance"]["accepted"]
    (run_a / "report.json").write_bytes(synth.dumps_document(report))
    repo, log = _logged(tmp_path, [run_a, run_b])
    with pytest.raises(RunIntegrityError):
        compare_runs(
            bundle.root,
            run_a,
            run_b,
            "reference",
            tmp_path / "cmp",
            run_log=log,
            repository=repo.repository,
        )
    assert not (tmp_path / "cmp").exists()


def test_a_changed_and_rebound_prediction_changes_exactly_its_cell(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    replay_run(bundle.root, run_dir, tmp_path / "before")
    archive = run_dir / "predictions" / "model.jsonl"
    lines = archive.read_bytes().splitlines(keepends=True)
    rows = [json.loads(line) for line in lines[1:]]
    index, row = next(
        (i, r) for i, r in enumerate(rows) if r["dataset"] == "synth-alpha" and r["probabilities"]
    )
    truth = bundle.row(row["sample_id"]).label
    scored = sorted(
        {r.label or "" for r in _runs.scored_rows(bundle) if r.dataset == "synth-alpha"}
    )
    assert truth in scored and len(scored) == 2
    old_top = min(scored, key=lambda k: (-Fraction(row["probabilities"][k]), k))
    new_top = next(label for label in scored if label != old_top)
    row["probabilities"] = {k: "0.55" if k == new_top else "0.15" for k in synth.SYNTH_LABELS}
    rows[index] = row
    archive.write_bytes(lines[0] + b"".join(synth.dumps_line(r) for r in rows))
    _runs.rebind(run_dir)
    replay_run(bundle.root, run_dir, tmp_path / "after")
    before = _dataset(_report(tmp_path / "before"), "synth-alpha")["results"]["model"]["confusion"]
    after = _dataset(_report(tmp_path / "after"), "synth-alpha")["results"]["model"]["confusion"]
    columns = before["columns"]
    assert after["columns"] == columns
    changes = {
        (b["label"], columns[j]): a["counts"][j] - b["counts"][j]
        for b, a in zip(before["rows"], after["rows"], strict=True)
        for j in range(len(columns))
        if a["counts"][j] != b["counts"][j]
    }
    assert changes == {(truth, old_top): -1, (truth, new_top): 1}


def test_a_dataset_with_every_row_excluded_has_the_n_0_null_shape(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.too_few_groups_spec())
    replay_run(bundle.root, run_dir, tmp_path / "out")
    report = _report(tmp_path / "out")
    delta = _dataset(report, "synth-delta")
    assert "degenerate_label_set" in delta["flags"]
    assert (delta["n_units"], delta["n_speakers"], delta["reference_labels"]) == (0, 0, [])
    en = next(x for x in report["languages"] if x["language"] == "en")
    assert en["required_datasets"] == ["synth-alpha"]
    model = delta["results"]["model"]
    assert (model["n_rows"], model["per_class"], model["confusion"], model["ece_bins"]) == (
        0,
        [],
        None,
        None,
    )
    for key in ("uar", "macro_f1", "accuracy", "ece", "coverage", "mean_out_of_set_mass"):
        assert model[key] is None, key
    assert model["intervals"] == {"uar": None, "macro_f1": None, "ece": None}


def test_a_model_with_one_scored_label_is_descriptive_only(tmp_path: Path) -> None:
    bundle, run_dir = _archived(
        tmp_path, synth.clean_spec(), model_labels=["angry"], model_label_set_id="synth-1-v1"
    )
    replay_run(bundle.root, run_dir, tmp_path / "out")
    report = _report(tmp_path / "out")
    alpha = _dataset(report, "synth-alpha")
    assert "degenerate_label_set" not in alpha["flags"]
    assert alpha["results"]["model"]["scored_labels"] == ["angry"]
    assert alpha["results"]["model"]["rows_label_not_in_model"] == 1
    assert "degenerate_label_set" in alpha["results"]["model"]["flags"]
    en = next(x for x in report["languages"] if x["language"] == "en")
    assert en["required_datasets"] == ["synth-alpha"]


def test_majority_comes_from_train_rows_where_the_dataset_has_them(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    replay_run(bundle.root, run_dir, tmp_path / "out")
    report = _report(tmp_path / "out")
    assert (
        "majority_from_test" not in _dataset(report, "synth-alpha")["results"]["majority"]["flags"]
    )
    assert _dataset(report, "synth-beta")["results"]["majority"]["flags"] == ["majority_from_test"]


def test_a_run_whose_audit_fails_is_refused_by_replay_and_comparison(tmp_path: Path) -> None:
    """Shared audio across splits fails A4 and A5 (protocol 6): nothing is scored."""
    bundle = synth.write_bundle(synth.shared_audio_spec(), tmp_path / "bundle")
    runs = []
    for side in ("a", "b"):
        _runs.write_run_dir(bundle, tmp_path / side)
        runs.append(tmp_path / side)
    with pytest.raises(AuditFailedError) as caught:
        replay_run(bundle.root, runs[0], tmp_path / "out")
    assert caught.value.code == "audit_failed"
    assert not (tmp_path / "out").exists()
    repo, log = _logged(tmp_path, runs)
    with pytest.raises(AuditFailedError):
        compare_runs(
            bundle.root,
            runs[0],
            runs[1],
            "reference",
            tmp_path / "cmp",
            run_log=log,
            repository=repo.repository,
        )
    assert not (tmp_path / "cmp").exists()


@pytest.mark.parametrize("codec", ["decoder", "resampler"])
def test_a_recorded_codec_other_than_the_bundles_pin_is_refused(tmp_path: Path, codec: str) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    replay = json.loads((run_dir / "replay.json").read_bytes())
    version = replay["environment"][codec]["version"]
    replay["environment"][codec]["version"] = ("9" if version[0] != "9" else "8") + version[1:]
    (run_dir / "replay.json").write_bytes(synth.dumps_document(replay))
    with pytest.raises(EnvironmentMismatchError):
        replay_run(bundle.root, run_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_recorded_platform_is_not_compared(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    replay = json.loads((run_dir / "replay.json").read_bytes())
    replay["environment"]["platform"] = "another-platform"
    (run_dir / "replay.json").write_bytes(synth.dumps_document(replay))
    replay_run(bundle.root, run_dir, tmp_path / "out")
    assert (tmp_path / "out" / "replay.json").read_bytes() == (run_dir / "replay.json").read_bytes()


def test_a_one_candidate_selection_writes_no_tail_level_and_is_schema_valid(
    tmp_path: Path,
) -> None:
    """``M = 0``: no pair is compared, so no familywise level exists (protocol 10.2)."""
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    _runs.write_run_dir(
        bundle,
        tmp_path / "probe",
        model_labels=synth.REFERENCE_LABELS,
        model_label_set_id="ser-8-v1",
    )
    artifact = json.loads((tmp_path / "probe/inputs/model-card.json").read_bytes())["artifact"]
    cost = tmp_path / "cost.json"
    cost.write_bytes(
        synth.dumps_document(
            {
                "candidates": [
                    {
                        "artifact_sha256": artifact["sha256"],
                        "model_file_bytes": 1000,
                        "p95_seconds_per_audio_second": "0.041000",
                        "peak_memory_bytes": 100,
                    }
                ],
                "machine_class": "x86_64-2-threads",
                "schema": "ser.bench.cost-evidence/v1",
            }
        )
    )
    repo, runs = _planned_runs(tmp_path, bundle, synth.sha256_hex(cost.read_bytes()))
    designation = json.loads((runs[0] / "replay.json").read_bytes())["selection_plan"]
    plan = PlanRef(designation["commit"], designation["path"])
    log = repo.commit_log([_runs.run_log_line(runs[0])], parent=plan.commit)
    select_candidates(
        bundle.root, plan, cost, runs[:1], tmp_path / "sel", run_log=log, repository=repo.repository
    )
    selection = json.loads((tmp_path / "sel" / "selection.json").read_bytes())
    assert (selection["tail_levels"], selection["comparisons"]) == ([], [])
    validate("ser.bench.selection/v1", selection)


def test_tail_levels_are_required_exactly_when_pairs_are_compared() -> None:
    examples = Path(__file__).parent / "fixtures" / "examples"
    selection = json.loads((examples / "selection.valid.json").read_bytes())
    assert selection["comparisons"] and len(selection["tail_levels"]) == 2
    validate("ser.bench.selection/v1", selection)
    for levels in ([], ["1/80"]):
        with pytest.raises(ValueError):
            validate("ser.bench.selection/v1", {**selection, "tail_levels": levels})
    validate("ser.bench.selection/v1", {**selection, "comparisons": [], "tail_levels": []})


def _candidate(tmp_path: Path, bundle: synth.WrittenBundle, model_id: str, flagged: bool) -> Path:
    """An archived run of ``model_id`` that predicts every reference label perfectly, with a
    comparator that always raises; ``flagged`` names a test dataset (``test_overlap``)."""
    run = tmp_path / model_id
    _runs.write_run_dir(
        bundle,
        run,
        model_labels=synth.REFERENCE_LABELS,
        model_label_set_id="ser-8-v1",
        inventories=True,
    )
    inventory = run / "inputs/model-inventory.jsonl"
    external = {
        "audio_sha256": synth.sha256_hex(b"external audio"),
        "sample_id": None,
        "stage": "fit",
    }
    inventory.write_bytes(synth.dumps_line(external))
    card = json.loads((run / "inputs/model-card.json").read_bytes())
    card["model_id"] = model_id
    card["artifact"]["sha256"] = synth.sha256_hex(_runs.artifact_bytes(model_id))
    card["provenance"]["inventory"]["sha256"] = synth.sha256_hex(inventory.read_bytes())
    card["provenance"]["named"] = ["synth-alpha"] if flagged else []
    (run / "inputs/model-card.json").write_bytes(synth.dumps_document(card))
    truth = {r.sample_id: r.label for r in _runs.scored_rows(bundle)}
    for configuration, name in _runs.CONFIGURATION_FILES.items():
        header, *lines = (json.loads(line) for line in (run / name).read_bytes().splitlines())
        for row in lines:
            if configuration == "model":
                row.update(outcome="returned", status="ok", error=None)
                row["probabilities"] = {
                    k: "1.0" if k == truth[row["sample_id"]] else "0.0"
                    for k in synth.REFERENCE_LABELS
                }
            else:
                row.update(outcome="raised", status=None, error="AnalysisModelError")
                row["probabilities"] = None
        if configuration == "model":
            header["model"].update(model_id=model_id, artifact_sha256=card["artifact"]["sha256"])
        (run / name).write_bytes(b"".join(synth.dumps_line(x) for x in (header, *lines)))
    own = {
        "languages": [
            {"language": x, "status": "recorded", "turns": 100} for x in ("en", "es", "pt")
        ],
        "schema": "ser.bench.own-recordings/v1",
    }
    (run / "inputs/own-recordings.json").write_bytes(synth.dumps_document(own))
    return run


def _cohort(tmp_path: Path, flagged: dict[str, bool]) -> tuple[Any, ...]:
    """Candidates ``flagged`` designated by one plan, run, logged after it and replayed."""
    bundle = synth.write_bundle(synth.three_dataset_spec(), tmp_path / "bundle")
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    runs = [_candidate(tmp_path, bundle, model_id, f) for model_id, f in flagged.items()]
    cards = sorted(
        (json.loads(data)["artifact"]["sha256"], synth.sha256_hex(data))
        for data in ((r / "inputs/model-card.json").read_bytes() for r in runs)
    )
    cost = tmp_path / "cost.json"
    cost.write_bytes(
        synth.dumps_document(
            {
                "candidates": [
                    {
                        "artifact_sha256": sha,
                        "model_file_bytes": 1000,
                        "p95_seconds_per_audio_second": "0.041000",
                        "peak_memory_bytes": 100,
                    }
                    for sha, _ in cards
                ],
                "machine_class": "x86_64-2-threads",
                "schema": "ser.bench.cost-evidence/v1",
            }
        )
    )
    plan = json.loads(_plan(bundle, runs[0], repo, synth.sha256_hex(cost.read_bytes())))
    contrasts = required_contrast_count(
        {x["language"]: x["required_datasets"] for x in plan["languages"]}, frozenset({"es"})
    )
    pairs = len(cards) * (len(cards) - 1) // 2
    plan["familywise"] = {
        "candidate_pairs": pairs,
        "m": pairs * contrasts,
        "required_contrasts": contrasts,
    }
    plan["candidates"] = [
        {
            "artifact_sha256": a,
            "card_sha256": c,
            "label_set_id": "ser-8-v1",
            "provenance": "declared",
        }
        for a, c in cards
    ]
    data = synth.dumps_document(plan)
    ref = repo.commit_plan(data)
    for run in runs:
        (run / "inputs/selection-plan.json").write_bytes(data)
        _runs.observed_at(run, list(_runs.CONFIGURATION_FILES.values()), repo.scoring)
        _runs.rebind(
            run,
            observation_code=repo.code(),
            selection_plan={"commit": ref.commit, "path": ref.path},
        )
        replay_run(bundle.root, run, tmp_path / f"{run.name}-replayed", repository=repo.repository)
        (run / "report.json").write_bytes(
            (tmp_path / f"{run.name}-replayed/report.json").read_bytes()
        )
    log = repo.commit_log([_runs.run_log_line(r) for r in runs], parent=ref.commit)
    return bundle, repo, runs, ref, cost, log


@pytest.mark.parametrize("flagged", [False, True], ids=["clean", "named-overlap"])
def test_acceptance_and_selection_agree_on_a_disqualifying_flag(
    tmp_path: Path, flagged: bool
) -> None:
    """Protocol 1: a result with a model flag never enters 10.2 to 10.5; it is reported."""
    bundle, repo, [run], ref, cost, log = _cohort(tmp_path, {"synth-cand-a": flagged})
    report = _report(run)
    alpha = _dataset(report, "synth-alpha")["results"]["model"]
    assert alpha["uar"] == "1.000000"
    assert ("test_overlap" in alpha["flags"]) is flagged
    assert report["acceptance"]["accepted"] is not flagged
    select_candidates(
        bundle.root, ref, cost, [run], tmp_path / "sel", run_log=log, repository=repo.repository
    )
    [candidate] = json.loads((tmp_path / "sel" / "selection.json").read_bytes())["candidates"]
    assert candidate["eligible"] is not flagged
    assert candidate["ineligible_because"] == (["acceptance", "model_flags"] if flagged else [])


def test_a_flagged_candidate_enters_no_confirmatory_contrast(tmp_path: Path) -> None:
    bundle, repo, runs, ref, cost, log = _cohort(
        tmp_path, {"synth-cand-a": False, "synth-cand-b": True}
    )
    select_candidates(
        bundle.root, ref, cost, runs, tmp_path / "sel", run_log=log, repository=repo.repository
    )
    selection = json.loads((tmp_path / "sel" / "selection.json").read_bytes())
    validate("ser.bench.selection/v1", selection)
    assert selection["tail_levels"] == ["1/120", "119/120"]
    [pair] = selection["comparisons"]
    assert [(c["basis"], c["id"]) for c in pair["contrasts"]] == [
        ("language", "en"),
        ("dataset", "synth-beta"),
        ("dataset", "synth-gamma"),
    ]
    assert all(c["lower"] is None and c["upper"] is None for c in pair["contrasts"])
    assert (pair["a_beats_b"], pair["b_beats_a"]) == (False, False)
    eligible = [c["eligible"] for c in selection["candidates"]]
    assert sorted(eligible) == [False, True]
    clean = next(c for c in selection["candidates"] if c["eligible"])
    assert selection["selected"] == clean["artifact_sha256"]
