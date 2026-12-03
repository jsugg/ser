from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Literal

import pytest
from tests.suites.contract._safe_model import write_safe_model
from tests.suites.unit.models.test_safe_artifact import _ENCODER_RUNTIME_SOURCES, _fit

from ser._internal.bench import eval_policy, schemas
from ser._internal.bench.cli import run_bench_command
from ser._internal.bench.errors import BenchError
from ser._internal.bench.provenance import load_model_card
from ser._internal.config.schema import default_profile_model_id
from ser._internal.models.artifact_safe import (
    Calibration,
    EncoderRuntime,
    declare_calibration,
    encode_model,
    verify_artifact,
)
from ser.api import AnalysisConfig
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

type Variant = Literal["fast", "medium", "medium-onnx", "accurate"]

_PROFILE: dict[Variant, str] = {
    "fast": "fast",
    "medium": "medium",
    "medium-onnx": "medium",
    "accurate": "accurate",
}
_RUNTIME = EncoderRuntime(
    onnx_sha256="b" * 64, onnx_size_bytes=354_942_976, source_sha256=dict(_ENCODER_RUNTIME_SOURCES)
)
_CALIBRATION = Calibration(temperature=1.25, n_samples=40, pre_ece=0.125, post_ece=1e-05)


def _call(*args: str | Path) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = run_bench_command([str(value) for value in args], stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def _artifact(path: Path, variant: Variant, *, calibrated: bool = False) -> Path:
    if variant == "fast":
        data = write_safe_model(path).path.read_bytes()
    else:
        profile: Literal["medium", "accurate"] = "accurate" if variant == "accurate" else "medium"
        data = encode_model(
            _fit(16),
            profile=profile,
            model_id=f"{variant}-head",
            encoder_model_id=default_profile_model_id(profile),
            pooling_strategy="mean_std",
            frame_size_seconds=1.0,
            frame_stride_seconds=0.5,
            feature_version=1,
            training_audio=TrainingAudioForm(16_000, 1, True),
            datasets=(LicenceRecord("fixture", "test", "open", "fixture"),),
            encoder_runtime=_RUNTIME if variant == "medium-onnx" else None,
        )
    if calibrated:
        data = declare_calibration(verify_artifact(data), _CALIBRATION)
    path.write_bytes(data)
    return path


@pytest.fixture
def no_runtimes(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("torch", "transformers", "onnxruntime"):
        monkeypatch.setitem(sys.modules, name, None)


@pytest.mark.parametrize("variant", ["fast", "medium", "medium-onnx", "accurate"])
@pytest.mark.parametrize("explicit", [False, True], ids=["detected", "explicit"])
def test_make_card_records_the_artifact_profile_offline(
    tmp_path: Path, no_runtimes: None, variant: Variant, explicit: bool
) -> None:
    model = _artifact(tmp_path / "model.ser", variant)
    profile = _PROFILE[variant]
    out = tmp_path / "card.json"
    flags = ("--profile", profile) if explicit else ()
    assert _call("make-card", "--model", model, "--out", out, *flags) == (0, "", "")
    card = load_model_card(out).card
    schemas.validate("ser.bench.model-card/v1", card)
    artifact = card["artifact"]
    assert artifact["profile"] == profile
    assert artifact["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert "calibration" not in artifact
    if variant == "medium-onnx":
        assert artifact.get("encoder_runtime") == {
            "kind": "onnx-int8",
            "onnx_sha256": _RUNTIME.onnx_sha256,
            "onnx_size_bytes": _RUNTIME.onnx_size_bytes,
        }
    else:
        assert "encoder_runtime" not in artifact


def test_fast_card_keeps_its_previous_shape(tmp_path: Path) -> None:
    model = _artifact(tmp_path / "model.ser", "fast")
    out = tmp_path / "card.json"
    assert _call("make-card", "--model", model, "--out", out)[0] == 0
    artifact = json.loads(out.read_text())["artifact"]
    assert set(artifact) == {"path", "sha256", "profile", "allow_legacy_baseline"}


@pytest.mark.parametrize("variant", ["medium", "medium-onnx", "accurate"])
def test_make_card_records_calibration(tmp_path: Path, no_runtimes: None, variant: Variant) -> None:
    model = _artifact(tmp_path / "model.ser", variant, calibrated=True)
    out = tmp_path / "card.json"
    assert _call("make-card", "--model", model, "--out", out)[0] == 0
    card = load_model_card(out).card
    assert card["artifact"].get("calibration") == {
        "method": "temperature_scaling",
        "fitted_on": "dev",
        "n_samples": 40,
        "temperature": "1.25",
        "pre_ece": "0.125",
        "post_ece": "1e-05",
    }
    assert ("encoder_runtime" in card["artifact"]) == (variant == "medium-onnx")


@pytest.mark.parametrize(
    ("variant", "requested"),
    [
        ("fast", "medium"),
        ("medium", "fast"),
        ("medium-onnx", "accurate"),
        ("accurate", "medium"),
    ],
)
def test_make_card_refuses_a_profile_other_than_the_artifacts(
    tmp_path: Path, variant: Variant, requested: str
) -> None:
    model = _artifact(tmp_path / "model.ser", variant)
    out = tmp_path / "card.json"
    assert _call("make-card", "--model", model, "--out", out, "--profile", requested) == (
        1,
        "",
        "ser-bench: error: model_mismatch\n",
    )
    assert not out.exists()


@pytest.mark.parametrize("profile", ["accurate-research", "FAST", ""])
def test_make_card_unknown_profile_is_a_usage_error(tmp_path: Path, profile: str) -> None:
    model = _artifact(tmp_path / "model.ser", "fast")
    code, stdout, stderr = _call(
        "make-card", "--model", model, "--out", tmp_path / "card.json", "--profile", profile
    )
    assert (code, stdout) == (1, "")
    assert stderr.endswith("ser-bench: error: usage\n")


@pytest.mark.parametrize(
    "card",
    [
        {"encoder_runtime": {"kind": "onnx-fp16", "onnx_sha256": "b" * 64, "onnx_size_bytes": 1}},
        {"encoder_runtime": {"kind": "onnx-int8", "onnx_sha256": "b" * 64}},
        {
            "calibration": {
                "method": "temperature_scaling",
                "fitted_on": "dev",
                "n_samples": 40,
                "temperature": 1.25,
                "pre_ece": "0.1",
                "post_ece": "0.1",
            }
        },
    ],
    ids=["runtime-kind", "runtime-size-missing", "temperature-not-string"],
)
def test_schema_refuses_malformed_runtime_and_calibration(
    tmp_path: Path, card: dict[str, object]
) -> None:
    model = _artifact(tmp_path / "model.ser", "medium")
    out = tmp_path / "card.json"
    assert _call("make-card", "--model", model, "--out", out)[0] == 0
    document = json.loads(out.read_text())
    document["artifact"].update(card)
    with pytest.raises(schemas.SchemaValidationError):
        schemas.validate("ser.bench.model-card/v1", document)


@pytest.mark.parametrize("variant", ["fast", "medium", "medium-onnx", "accurate"])
def test_eval_policy_loads_with_the_artifacts_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: Variant
) -> None:
    model = _artifact(tmp_path / "model.ser", variant)
    seen: dict[str, object] = {}

    def load(**kwargs: object) -> object:
        seen.update(kwargs)
        raise BenchError("model_load_failed")

    monkeypatch.setattr(eval_policy.UtteranceAnalyzer, "load", staticmethod(load))
    with pytest.raises(BenchError):
        eval_policy._load(model, AnalysisConfig())
    assert seen["profile"] == _PROFILE[variant]
    assert seen["expected_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
