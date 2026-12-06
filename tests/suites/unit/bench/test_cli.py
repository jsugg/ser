"""``ser bench`` command lines, output streams and exit statuses (ADR 0003, decision 4)."""

from __future__ import annotations

import functools
import io
import json
import os
import subprocess
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.analysis.artifact import LEGACY_MODEL_NOTICE
from ser._internal.bench import run as run_module
from ser._internal.bench.cli import USAGE, run_bench_command
from ser._internal.bench.contracts import CallOptions
from ser._internal.bench.designation import GitRepository
from ser._internal.bench.provenance import LoadedModelCard, load_model_card
from ser._internal.bench.run import RunRequest, run_benchmark
from ser.config import AppConfig

LABEL_SET = "synth-alpha-4-v1"
"""A bundle label set with the synthetic labels: a card must name its labels so (decision 3)."""
USAGE_TEXT = (
    "usage: ser bench audit --bundle DIR\n"
    "       ser bench run --bundle DIR --model CARD [--comparator CARD]"
    " [--selection-plan COMMIT:PATH] [--own-recordings FILE] [--native-archive FILE]"
    " [--attempt ID] --out DIR\n"
    "       ser bench eval-policy --bundle DIR --model PATH --out DIR [--split {test,dev}] [--force]\n"
    "       ser bench replay --bundle DIR --run DIR --out DIR\n"
    "       ser bench compare --bundle DIR --run-a DIR --run-b DIR"
    " --basis {reference,common} --run-log COMMIT:PATH --out DIR\n"
    "       ser bench select --bundle DIR --plan COMMIT:PATH --cost-evidence FILE"
    " --run-log COMMIT:PATH --run DIR [--run DIR ...] --out DIR\n"
    "       ser bench make-card --model PATH --out PATH [--profile {fast,medium,accurate}]"
    " [--inventory PATH] [--card-id ID] [--notes TEXT] [--force]\n"
)


def _call(*argv: str | Path, repository: GitRepository | None = None) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    status = run_bench_command(
        [str(a) for a in argv], stdout=stdout, stderr=stderr, repository=repository
    )
    return status, stdout.getvalue(), stderr.getvalue()


def test_audit_of_a_clean_bundle_prints_the_block_and_exits_0(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    status, out, err = _call("audit", "--bundle", bundle.root)
    assert (status, err) == (0, "")
    lines = out.splitlines()
    assert lines[0] == "ser-bench leakage-audit protocol=1 bundle=synth-clean-v1"
    assert lines[-1] == "result=PASS"
    assert len(lines) == 10
    assert lines[8] == "model_provenance=not_checked test_overlap_datasets=null"


def test_audit_of_a_leaking_bundle_exits_2_and_lists_the_offending_hash(tmp_path: Path) -> None:
    spec = synth.shared_audio_spec()
    bundle = synth.write_bundle(spec, tmp_path / "bundle")
    status, out, err = _call("audit", "--bundle", bundle.root)
    assert (status, err) == (2, "")
    lines = out.splitlines()
    assert lines[9] == "result=FAIL"
    shared = synth.pcm16k_sha256(synth.first_in(spec.rows, "train").audio)
    assert shared in lines[10:]


def test_a_missing_bundle_is_one_error_line_and_exit_1(tmp_path: Path) -> None:
    assert _call("audit", "--bundle", tmp_path / "absent") == (
        1,
        "",
        "ser-bench: error: bundle_unreadable\n",
    )


def test_the_usage_text_is_pinned() -> None:
    assert USAGE == USAGE_TEXT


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
            "--run-log",
            f"{'0' * 40}:bench/run-log.jsonl",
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


HELP_TEXT = USAGE_TEXT + (
    "\n"
    "Without --comparator, run derives the comparator from the installed fast model, which\n"
    "must be the pinned legacy artifact. The default model file, ser_model.ser, is refused\n"
    "(comparator_invalid): put that artifact in the models folder and set\n"
    "SER_MODEL_FILE_NAME=ser_model.pkl, or pass --comparator CARD.\n"
    "A refusal is one line, ser-bench: error: <code>; docs/benchmark-harness.md lists the codes.\n"
    "make-card inspects a safe .ser artifact without loading it and writes a validated model card.\n"
    "Its profile is read from the artifact; --profile, if given, must match it (model_mismatch).\n"
)


@pytest.mark.parametrize("argv", [("--help",), ("run", "--bundle", "b", "--help")])
def test_help_prints_the_usage_and_the_comparator_recovery_on_stdout(
    argv: tuple[str, ...],
) -> None:
    assert _call(*argv) == (0, HELP_TEXT, "")


@pytest.mark.parametrize("command", ["compare", "select"])
@pytest.mark.parametrize(
    "run_log",
    [
        None,
        "HEAD:bench/run-log.jsonl",
        "0" * 39 + ":bench/run-log.jsonl",
        "0" * 40 + ":../log",
        "0" * 40 + ":bench/run-log.jsonl\n",
    ],
    ids=["missing", "ref-name", "short-commit", "parent-path", "trailing-newline"],
)
def test_compare_and_select_refuse_a_missing_or_malformed_run_log(
    tmp_path: Path, command: str, run_log: str | None
) -> None:
    (tmp_path / "out").mkdir()
    absent = tmp_path / "absent"
    commands: dict[str, tuple[str | Path, ...]] = {
        "compare": ("--bundle", absent, "--run-a", absent, "--run-b", absent, "--basis", "common"),
        "select": (
            "--bundle",
            absent,
            "--plan",
            f"{'0' * 40}:plan.json",
            "--cost-evidence",
            absent,
            "--run",
            absent,
        ),
    }
    argv = commands[command]
    if run_log is not None:
        argv = (*argv, "--run-log", run_log)
    assert _call(command, *argv, "--out", tmp_path / "out") == (
        1,
        "",
        USAGE_TEXT + "ser-bench: error: usage\n",
    )
    assert list((tmp_path / "out").iterdir()) == []


def test_run_refuses_a_bare_artifact_in_place_of_a_card(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    card = _runs.write_model(
        tmp_path / "models", "synth-fast", profile="fast", label_set_id=LABEL_SET
    )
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


def test_run_refuses_an_existing_output(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    model = _runs.write_model(tmp_path / "models", "synth-candidate", label_set_id=LABEL_SET)
    comparator = _runs.write_model(
        tmp_path / "models", "synth-fast", profile="fast", label_set_id=LABEL_SET
    )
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
            model=_runs.write_model(models, f"synth-{name}", label_set_id=LABEL_SET),
            comparator=_runs.write_model(
                models, "synth-fast", profile="fast", label_set_id=LABEL_SET
            ),
            out=out,
            selection_plan=None,
            own_recordings=None,
            attempt=_runs.new_attempt(),
        ),
        observer_factory=_runs.RecordingFactory(),
        code_version_provider=lambda: _runs.CODE,
    )
    return out


def test_run_with_a_failed_audit_prints_the_block_exits_2_and_writes_nothing(
    tmp_path: Path,
) -> None:
    spec = synth.shared_audio_spec()
    bundle = synth.write_bundle(spec, tmp_path / "bundle")
    model = _runs.write_model(tmp_path / "models", "synth-candidate", label_set_id=LABEL_SET)
    comparator = _runs.write_model(
        tmp_path / "models", "synth-fast", profile="fast", label_set_id=LABEL_SET
    )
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


def test_run_refused_after_its_audit_passed_prints_nothing_on_stdout(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    (bundle.root / "audio/synth-beta/a/clip-1.wav").unlink()
    model = _runs.write_model(tmp_path / "models", "synth-candidate", label_set_id=LABEL_SET)
    comparator = _runs.write_model(
        tmp_path / "models", "synth-fast", profile="fast", label_set_id=LABEL_SET
    )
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


def _noisy(factory: Any) -> Any:
    """``factory``, with the analyser's legacy-model notice raised on every open, as
    loading the pinned legacy comparator raises it."""

    @contextmanager
    def opened(card: LoadedModelCard, call: CallOptions, settings: AppConfig) -> Iterator[Any]:
        warnings.warn(LEGACY_MODEL_NOTICE, FutureWarning, stacklevel=2)
        with factory(card, call, settings) as observer:
            yield observer

    return opened


@pytest.mark.parametrize("outcome", ["success", "refused-after-loading"])
def test_the_legacy_model_notice_never_reaches_the_streams(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str
) -> None:
    """With warnings as errors: a run that loads the legacy comparator prints only its
    block, inventory counts and digest, and a run refused after loading it only its one error line.
    """
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    model = _runs.write_model(
        tmp_path / "models",
        "synth-candidate",
        label_set_id=LABEL_SET,
        inventory=_runs.separating_inventory(bundle),
    )
    comparator = _runs.write_model(
        tmp_path / "models", "synth-fast", profile="fast", label_set_id=LABEL_SET
    )
    failing = None if outcome == "success" else ("returned", "timeout", None)
    factory = _noisy(_runs.RecordingFactory(failing=failing))

    def resolver(settings: AppConfig) -> LoadedModelCard:
        warnings.warn(LEGACY_MODEL_NOTICE, FutureWarning, stacklevel=2)
        return load_model_card(comparator)

    monkeypatch.setattr(
        run_module,
        "run_benchmark",
        functools.partial(
            run_benchmark,
            observer_factory=factory,
            comparator_resolver=resolver,
            code_version_provider=lambda: _runs.CODE,
        ),
    )
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("error")
        status, out, err = _call(
            "run", "--bundle", bundle.root, "--model", model, "--out", tmp_path / "out"
        )
    assert shown == []
    if outcome == "success":
        assert (status, err) == (0, "")
        digest = synth.sha256_hex((tmp_path / "out" / "report.json").read_bytes())
        archived = (tmp_path / "out" / "inputs" / "model-inventory.jsonl").read_bytes()
        assert out.splitlines()[-2:] == [
            f"model_inventory_rows={len(archived.splitlines())} comparator_inventory_rows=0",
            f"report_sha256={digest}",
        ]
    else:
        assert (status, out, err) == (1, "", "ser-bench: error: native_probe_inconclusive\n")


def _ser_bench(cwd: Path, *argv: str | Path) -> tuple[int, str, str]:
    """``ser bench`` in a process of its own, as a user runs it."""
    completed = subprocess.run(
        [sys.executable, "-m", "ser", "bench", *map(str, argv)],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONWARNINGS": "error"},
    )
    return completed.returncode, completed.stdout, completed.stderr


def test_replay_creates_the_missing_parents_of_its_output(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    _runs.write_run_dir(bundle, tmp_path / "run")
    status, out, err = _ser_bench(
        tmp_path, "replay", "--bundle", "bundle", "--run", "run", "--out", "new/parent/out"
    )
    assert (status, err) == (0, "")
    digest = synth.sha256_hex((tmp_path / "new/parent/out/report.json").read_bytes())
    assert out == f"report_sha256={digest}\n"


def test_a_refusal_leaves_no_parent_it_created(tmp_path: Path) -> None:
    assert _ser_bench(
        tmp_path, "replay", "--bundle", "absent", "--run", "absent", "--out", "new/parent/out"
    ) == (1, "", "ser-bench: error: run_invalid\n")
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_a_refusal_keeps_an_empty_directory_that_was_already_there(tmp_path: Path) -> None:
    (tmp_path / "already-here").mkdir()
    out = "missing/../already-here/out"
    assert _ser_bench(
        tmp_path, "replay", "--bundle", "absent", "--run", "absent", "--out", out
    ) == (
        1,
        "",
        "ser-bench: error: run_invalid\n",
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["already-here"]


@pytest.mark.parametrize(
    ("command", "out"),
    [
        ("replay", "a-file/out"),
        ("replay", "."),
        ("run", "a-file/out"),
        ("replay", "locked/out"),
        ("replay", "sealed/out"),
        ("replay", "n" * 300),
    ],
    ids=[
        "replay-below-a-file",
        "replay-nameless",
        "run-below-a-file",
        "permission-denied",
        "no-search-permission",
        "name-too-long",
    ],
)
def test_an_output_that_cannot_be_created_is_one_error_line(
    tmp_path: Path, command: str, out: str
) -> None:
    (tmp_path / "a-file").write_bytes(b"not a directory\n")
    (tmp_path / "locked").mkdir()
    (tmp_path / "sealed").mkdir()
    argv = {
        "replay": ("--bundle", "absent", "--run", "absent"),
        "run": ("--bundle", "absent", "--model", "absent"),
    }[command]
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    (tmp_path / "locked").chmod(0o555)
    (tmp_path / "sealed").chmod(0o000)
    try:
        result = _ser_bench(tmp_path, command, *argv, "--out", out)
    finally:
        (tmp_path / "locked").chmod(0o755)
        (tmp_path / "sealed").chmod(0o755)
    assert result == (1, "", "ser-bench: error: output_unwritable\n")
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    "other",
    [LEGACY_MODEL_NOTICE + " unrelated suffix", LEGACY_MODEL_NOTICE.swapcase()],
    ids=["suffixed", "case-changed"],
)
def test_a_warning_that_only_resembles_the_legacy_model_notice_is_shown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, other: str
) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    model = _runs.write_model(tmp_path / "models", "synth-candidate", label_set_id=LABEL_SET)
    comparator = _runs.write_model(
        tmp_path / "models", "synth-fast", profile="fast", label_set_id=LABEL_SET
    )

    def resolver(settings: AppConfig) -> LoadedModelCard:
        warnings.warn(other, FutureWarning, stacklevel=2)
        return load_model_card(comparator)

    monkeypatch.setattr(
        run_module,
        "run_benchmark",
        functools.partial(
            run_benchmark,
            observer_factory=_runs.RecordingFactory(),
            comparator_resolver=resolver,
            code_version_provider=lambda: _runs.CODE,
        ),
    )
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        status, _, err = _call(
            "run", "--bundle", bundle.root, "--model", model, "--out", tmp_path / "out"
        )
    assert (status, err) == (0, "")
    assert [str(w.message) for w in shown] == [other]
