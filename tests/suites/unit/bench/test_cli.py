"""``ser bench`` command lines, output streams and exit statuses (ADR 0003, decision 4)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.cli import USAGE, run_bench_command
from ser._internal.bench.designation import GitRepository
from ser._internal.bench.run import RunRequest, run_benchmark

USAGE_TEXT = (
    "usage: ser bench audit --bundle DIR\n"
    "       ser bench run --bundle DIR --model CARD [--comparator CARD]"
    " [--selection-plan COMMIT:PATH] [--own-recordings FILE] [--native-archive FILE]"
    " [--attempt ID] --out DIR\n"
    "       ser bench replay --bundle DIR --run DIR --out DIR\n"
    "       ser bench compare --bundle DIR --run-a DIR --run-b DIR"
    " --basis {reference,common} --run-log COMMIT:PATH --out DIR\n"
    "       ser bench select --bundle DIR --plan COMMIT:PATH --cost-evidence FILE"
    " --run-log COMMIT:PATH --run DIR [--run DIR ...] --out DIR\n"
)


def _call(*argv: str | Path, repository: GitRepository | None = None) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    status = run_bench_command(
        [str(a) for a in argv], stdout=stdout, stderr=stderr, repository=repository
    )
    return status, stdout.getvalue(), stderr.getvalue()


@PENDING
def test_audit_of_a_clean_bundle_prints_the_block_and_exits_0(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    status, out, err = _call("audit", "--bundle", bundle.root)
    assert (status, err) == (0, "")
    lines = out.splitlines()
    assert lines[0] == "ser-bench leakage-audit protocol=1 bundle=synth-clean-v1"
    assert lines[-1] == "result=PASS"
    assert len(lines) == 10
    assert lines[8] == "model_provenance=not_checked test_overlap_datasets=null"


@PENDING
def test_audit_of_a_leaking_bundle_exits_2_and_lists_the_offending_hash(tmp_path: Path) -> None:
    spec = synth.shared_audio_spec()
    bundle = synth.write_bundle(spec, tmp_path / "bundle")
    status, out, err = _call("audit", "--bundle", bundle.root)
    assert (status, err) == (2, "")
    lines = out.splitlines()
    assert lines[9] == "result=FAIL"
    shared = synth.pcm16k_sha256(synth.first_in(spec.rows, "train").audio)
    assert shared in lines[10:]


@PENDING
def test_a_missing_bundle_is_one_error_line_and_exit_1(tmp_path: Path) -> None:
    assert _call("audit", "--bundle", tmp_path / "absent") == (
        1,
        "",
        "ser-bench: error: bundle_unreadable\n",
    )


def test_the_usage_text_is_pinned() -> None:
    assert USAGE == USAGE_TEXT


@PENDING
@pytest.mark.parametrize(
    "argv",
    [
        ("audit", "--bundle", "b", "--verbose"),
        ("audit",),
        ("audit", "--bundle", "b", "--bundle", "c"),
        ("audit", "--bundle", "b", "stray"),
        ("run", "--bundle", "b", "--out", "o"),
        ("verify", "--bundle", "b"),
        (),
        (
            "run",
            "--bundle",
            "b",
            "--model",
            "m",
            "--selection-plan",
            "plan.json",
            "--out",
            "o",
        ),
        (
            "select",
            "--bundle",
            "b",
            "--plan",
            "HEAD:plan.json",
            "--cost-evidence",
            "c",
            "--run",
            "r",
            "--out",
            "o",
        ),
        ("run", "--bundle", "b", "--model", "m", "--attempt", "3F9C1E2A", "--out", "o"),
        ("run", "--bundle", "b", "--model", "m", "--attempt", "0f" * 16 + "\n", "--out", "o"),
    ],
    ids=[
        "unknown-flag",
        "missing-flag",
        "repeated-flag",
        "stray-argument",
        "run-without-model",
        "unknown-command",
        "empty",
        "plan-file-not-a-reference",
        "plan-ref-name-not-a-commit",
        "attempt-not-32-hex-digits",
        "attempt-with-trailing-newline",
    ],
)
def test_a_usage_error_prints_the_usage_then_one_error_line(argv: tuple[str, ...]) -> None:
    assert _call(*argv) == (1, "", USAGE_TEXT + "ser-bench: error: usage\n")


@PENDING
@pytest.mark.parametrize("argv", [("--help",), ("run", "--bundle", "b", "--help")])
def test_help_prints_the_usage_on_stdout(argv: tuple[str, ...]) -> None:
    assert _call(*argv) == (0, USAGE_TEXT, "")


@PENDING
def test_run_refuses_a_bare_artifact_in_place_of_a_card(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    card = _runs.write_model(tmp_path / "models", "synth-fast", profile="fast")
    status, out, err = _call(
        "run",
        "--bundle",
        bundle.root,
        "--model",
        tmp_path / "models" / "synth-fast.ser",
        "--comparator",
        card,
        "--out",
        tmp_path / "out",
    )
    assert (status, out, err) == (1, "", "ser-bench: error: model_card_required\n")


@PENDING
def test_run_refuses_an_existing_output(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    model = _runs.write_model(tmp_path / "models", "synth-candidate")
    comparator = _runs.write_model(tmp_path / "models", "synth-fast", profile="fast")
    (tmp_path / "out").mkdir()
    status, out, err = _call(
        "run",
        "--bundle",
        bundle.root,
        "--model",
        model,
        "--comparator",
        comparator,
        "--out",
        tmp_path / "out",
    )
    assert (status, out, err) == (1, "", "ser-bench: error: output_exists\n")


@PENDING
def test_replay_prints_the_report_digest(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    run_dir = tmp_path / "run"
    _runs.write_run_dir(bundle, run_dir)
    status, out, err = _call(
        "replay", "--bundle", bundle.root, "--run", run_dir, "--out", tmp_path / "out"
    )
    assert (status, err) == (0, "")
    digest = synth.sha256_hex((tmp_path / "out" / "report.json").read_bytes())
    assert out == f"report_sha256={digest}\n"


def _full_run(tmp_path: Path, name: str, bundle: synth.WrittenBundle) -> Path:
    models = tmp_path / "models"
    out = tmp_path / name
    run_benchmark(
        RunRequest(
            bundle=bundle.root,
            model=_runs.write_model(models, f"synth-{name}"),
            comparator=_runs.write_model(models, "synth-fast", profile="fast"),
            out=out,
            selection_plan=None,
            own_recordings=None,
            attempt=_runs.new_attempt(),
        ),
        observer_factory=_runs.RecordingFactory(),
        code_version_provider=lambda: _runs.CODE,
    )
    return out


@PENDING
def test_run_with_a_failed_audit_prints_the_block_exits_2_and_writes_nothing(
    tmp_path: Path,
) -> None:
    spec = synth.shared_audio_spec()
    bundle = synth.write_bundle(spec, tmp_path / "bundle")
    model = _runs.write_model(tmp_path / "models", "synth-candidate")
    comparator = _runs.write_model(tmp_path / "models", "synth-fast", profile="fast")
    status, out, err = _call(
        "run",
        "--bundle",
        bundle.root,
        "--model",
        model,
        "--comparator",
        comparator,
        "--out",
        tmp_path / "out",
    )
    assert (status, err) == (2, "")
    lines = out.splitlines()
    assert lines[0] == "ser-bench leakage-audit protocol=1 bundle=synth-shared-audio-v1"
    assert lines[8] == "model_provenance=declared test_overlap_datasets=0"
    assert lines[9] == "result=FAIL"
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "out.incomplete").exists()


@PENDING
def test_run_refused_after_its_audit_passed_prints_nothing_on_stdout(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    (bundle.root / "audio/synth-beta/a/clip-1.wav").unlink()
    model = _runs.write_model(tmp_path / "models", "synth-candidate")
    comparator = _runs.write_model(tmp_path / "models", "synth-fast", profile="fast")
    assert _call(
        "run",
        "--bundle",
        bundle.root,
        "--model",
        model,
        "--comparator",
        comparator,
        "--out",
        tmp_path / "out",
    ) == (1, "", "ser-bench: error: bundle_audio_missing\n")
    assert not (tmp_path / "out").exists()


@PENDING
@pytest.mark.parametrize("command", ["replay", "compare", "select"])
def test_every_writing_command_refuses_an_existing_output_first(
    tmp_path: Path, command: str
) -> None:
    (tmp_path / "out").mkdir()
    absent = tmp_path / "absent"
    log = f"{'0' * 40}:run-log.jsonl"
    argv = {
        "replay": ("--bundle", absent, "--run", absent),
        "compare": (
            "--bundle",
            absent,
            "--run-a",
            absent,
            "--run-b",
            absent,
            "--basis",
            "common",
            "--run-log",
            log,
        ),
        "select": (
            "--bundle",
            absent,
            "--plan",
            f"{'0' * 40}:plan.json",
            "--cost-evidence",
            absent,
            "--run-log",
            log,
            "--run",
            absent,
        ),
    }[command]
    assert _call(command, *argv, "--out", tmp_path / "out") == (
        1,
        "",
        "ser-bench: error: output_exists\n",
    )
    assert list((tmp_path / "out").iterdir()) == []


@PENDING
def test_compare_prints_the_comparison_digest(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    run_a = _full_run(tmp_path, "a", bundle)
    run_b = _full_run(tmp_path, "b", bundle)
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    lines = [_runs.run_log_line(run) for run in (run_a, run_b)]
    log = repo.commit_log(lines, parent=repo.scoring)
    status, out, err = _call(
        "compare",
        "--bundle",
        bundle.root,
        "--run-a",
        run_a,
        "--run-b",
        run_b,
        "--basis",
        "reference",
        "--run-log",
        f"{log.commit}:{log.path}",
        "--out",
        tmp_path / "cmp",
        repository=repo.repository,
    )
    assert (status, err) == (0, "")
    digest = synth.sha256_hex((tmp_path / "cmp" / "comparison.json").read_bytes())
    assert out == f"comparison_sha256={digest}\n"


@PENDING
def test_select_without_a_plan_bound_run_is_refused(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    run_a = _full_run(tmp_path, "a", bundle)
    examples = Path(__file__).parent / "fixtures/examples"
    cost = tmp_path / "cost.json"
    cost.write_bytes((examples / "cost-evidence.valid.json").read_bytes())
    document = json.loads((examples / "selection-plan.valid.json").read_bytes())
    document["bundle"] = {
        "id": bundle.manifest["bundle_id"],
        "manifest_sha256": bundle.manifest_sha256,
        "split_ledger_sha256": bundle.split_ledger_sha256,
    }
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    plan = repo.commit_plan(synth.dumps_document(document))
    log = repo.commit_log([_runs.run_log_line(run_a)], parent=plan.commit)
    assert _call(
        "select",
        "--bundle",
        bundle.root,
        "--plan",
        f"{plan.commit}:{plan.path}",
        "--cost-evidence",
        cost,
        "--run-log",
        f"{log.commit}:{log.path}",
        "--run",
        run_a,
        "--out",
        tmp_path / "sel",
        repository=repo.repository,
    ) == (1, "", "ser-bench: error: plan_mismatch\n")
    assert not (tmp_path / "sel").exists()
