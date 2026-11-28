"""``ser bench`` command lines, output streams and exit statuses (ADR 0002, decision 4)."""

from __future__ import annotations

import io
from pathlib import Path

from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.cli import run_bench_command


def _call(*argv: str | Path) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    status = run_bench_command([str(a) for a in argv], stdout=stdout, stderr=stderr)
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
    assert "model_provenance=not_checked" in lines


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


@PENDING
def test_an_unknown_flag_is_a_usage_error(tmp_path: Path) -> None:
    status, out, err = _call("audit", "--bundle", tmp_path, "--verbose")
    assert (status, out) == (1, "")
    assert err.startswith("usage: ")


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
