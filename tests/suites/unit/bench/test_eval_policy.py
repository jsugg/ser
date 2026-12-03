from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest
from tests.suites.contract._safe_model import write_safe_model
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench.test_cli import _call

from ser._internal.bench.scoring import RowScore


def test_selective_metrics_weight_kept_rows_and_bin_public_confidence() -> None:
    from ser._internal.bench.eval_policy import summarize

    # The 0.59 error and 0.60 correct prediction fall in different ECE bins.
    kept = [
        RowScore("happy", "happy", Fraction("0.60"), Fraction(0)),
        RowScore("happy", "happy", Fraction("0.69"), Fraction(0)),
        RowScore("sad", "happy", Fraction("0.59"), Fraction(0)),
    ]
    assert summarize(kept, {"too_short": 1}) == {
        "total": 4,
        "kept": 3,
        "coverage": "0.750000",
        "withheld_by_status": {"too_short": 1},
        "selective_accuracy": "0.666667",
        "selective_uar": "0.500000",
        "selective_macro_f1": "0.400000",
        "ece": "0.433333",
    }


@pytest.mark.parametrize(("floor", "split"), [(0.1, "test"), (1.0, "dev")])
def test_evaluates_both_policy_rules_with_the_public_analyzer(
    tmp_path: Path, floor: float, split: str
) -> None:
    spec = synth.clean_spec()
    synth.first_in(spec.rows, split).audio = synth.wav_bytes([synth.tone(783, seconds=0.1)])
    bundle = synth.write_bundle(spec, tmp_path / "bundle")
    model = write_safe_model(
        tmp_path / "policy.ser", known=True, confidence_floor=floor, proven_languages=("en",)
    )
    out = tmp_path / "out"
    out.mkdir()
    args = ("eval-policy", "--bundle", bundle.root, "--model", model.path, "--out", out)
    if split == "dev":
        (out / "keep").write_text("unrelated")
        for name in ("policy-eval.json", "policy-eval.md"):
            (out / name).write_text("old")
        assert _call(*args) == (1, "", "ser-bench: error: output_exists\n")
    status, stdout, stderr = _call(
        *args, *(("--split", "dev", "--force") if split == "dev" else ())
    )
    assert (status, stderr) == (0, "")
    data = (out / "policy-eval.json").read_bytes()
    assert stdout.rstrip().endswith(f"policy_eval_sha256={synth.sha256_hex(data)}")
    report = json.loads(data)
    assert report["split"] == split
    assert report["model"]["sha256"] == model.sha256
    pooled = report["pooled"]
    alpha = report["datasets"]["synth-alpha"]
    assert alpha["total"] == 2
    if split == "test":
        assert alpha["kept"] == 1
        assert alpha["coverage"] == "0.500000"
        assert report["datasets"]["synth-beta"]["withheld_by_status"] == {"language_unproven": 8}
        assert pooled["total"] == 10
        assert pooled["coverage"] == "0.100000"
        assert pooled["selective_accuracy"] == "0.000000"
        assert pooled["ece"] == "0.222222"
        assert pooled["withheld_by_status"] == {"language_unproven": 8, "too_short": 1}
    else:
        assert (out / "keep").read_text() == "unrelated"
        assert pooled["total"] == 2
        assert pooled["coverage"] == "0.000000"
        assert pooled["withheld_by_status"] == {"low_confidence": 1, "too_short": 1}
        for metric in ("selective_accuracy", "selective_uar", "selective_macro_f1", "ece"):
            assert pooled[metric] is None
        assert report["datasets"]["synth-beta"]["coverage"] is None
    markdown = (out / "policy-eval.md").read_text()
    for word in ("synth-alpha", "Pooled", *pooled["withheld_by_status"]):
        assert word in markdown


def test_failed_audit_keeps_previous_reports(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.shared_audio_spec(), tmp_path / "bundle")
    out = tmp_path / "out"
    out.mkdir()
    old = out / "policy-eval.json"
    old.write_bytes(b"previous")
    status, stdout, stderr = _call(
        "eval-policy",
        "--bundle",
        bundle.root,
        "--model",
        tmp_path / "missing",
        "--out",
        out,
        "--force",
    )
    assert (status, stderr) == (2, "")
    assert "result=FAIL" in stdout
    assert list(out.iterdir()) == [old]
    assert old.read_bytes() == b"previous"
    assert not (tmp_path / "out.incomplete").exists()


def test_changed_dev_audio_fails_without_publishing(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    row = synth.first_in(bundle.rows, "dev")
    (bundle.root / "audio" / row.dataset / row.path).write_bytes(b"changed")
    model = write_safe_model(tmp_path / "policy.ser", confidence_floor=0.3)
    out = tmp_path / "reports"
    assert _call(
        "eval-policy",
        "--bundle",
        bundle.root,
        "--model",
        model.path,
        "--out",
        out,
        "--split",
        "dev",
    ) == (1, "", "ser-bench: error: bundle_audio_changed\n")
    assert not out.exists()
    assert not (tmp_path / "reports.incomplete").exists()


def test_failed_second_write_preserves_both_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.bench.eval_policy import write_reports

    out = tmp_path / "out"
    out.mkdir()
    files = {name: b"new" for name in ("policy-eval.json", "policy-eval.md")}
    for name in files:
        (out / name).write_bytes(b"old")
    replace = Path.replace

    def fail_second(source: Path, target: Path) -> Path:
        if source.name == "policy-eval.md" and target == out / source.name:
            raise OSError("simulated publish failure")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_second)
    from ser._internal.bench.errors import BenchError

    with pytest.raises(BenchError) as caught:
        write_reports(out, files, force=True)
    assert caught.value.code == "output_unwritable"
    assert {p.name: p.read_bytes() for p in out.iterdir()} == dict.fromkeys(files, b"old")
    assert not (tmp_path / "out.incomplete").exists()


@pytest.mark.parametrize(
    "extra", [("--split", "train"), ("--split", "dev", "--split", "test"), ("--force", "--force")]
)
def test_invalid_options_are_usage_errors(extra: tuple[str, ...]) -> None:
    code, stdout, stderr = _call(
        "eval-policy", "--bundle", "absent", "--model", "absent", "--out", "absent", *extra
    )
    assert (code, stdout) == (1, "")
    assert stderr.endswith("ser-bench: error: usage\n")


def test_invalid_model_is_a_clean_refusal(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    model = tmp_path / "invalid.ser"
    model.write_bytes(b"invalid artifact")
    out = tmp_path / "out"
    assert _call("eval-policy", "--bundle", bundle.root, "--model", model, "--out", out) == (
        1,
        "",
        "ser-bench: error: model_load_failed\n",
    )
    assert not out.exists()
