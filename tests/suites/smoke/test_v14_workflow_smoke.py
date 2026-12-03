"""Exercise the CLI and consumer record contract with generated inputs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.suites.contract._safe_model import write_safe_model
from tests.suites.unit.analysis._json_schema_subset import validate
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser.api import AnalysisConfig, UtteranceAnalyzer, utterance_record_json_schema

pytestmark = pytest.mark.smoke


def _ser(
    workspace: Path, *args: str, expected_codes: tuple[int, ...] = (0,)
) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("SER_")}
    env.update(
        HOME=str(workspace),
        USERPROFILE=str(workspace),
        XDG_CONFIG_HOME=str(workspace / "config"),
        XDG_DATA_HOME=str(workspace / "data"),
        XDG_CACHE_HOME=str(workspace / "cache"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    result = subprocess.run(
        [sys.executable, "-m", "ser", *args],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode in expected_codes, (result.args, result.stdout, result.stderr)
    return result


def test_v14_cli_and_consumer_workflow(tmp_path: Path) -> None:
    doctor = _ser(tmp_path, "doctor", "--json", expected_codes=(0, 2))
    health = json.loads(doctor.stdout)
    assert set(health) == {"ok", "ser_version", "findings", "summary"}
    assert health["ok"] is (doctor.returncode == 0)
    assert health["ser_version"]
    for finding in health["findings"]:
        assert {"code", "severity", "message"} <= finding.keys()
    assert health["summary"] == {
        severity: sum(finding["severity"] == severity for finding in health["findings"])
        for severity in ("info", "warning", "error")
    }

    model = write_safe_model(tmp_path / "model.ser", hidden=2, known=True)
    shown = json.loads(_ser(tmp_path, "models", "show", model.path.name).stdout)
    assert shown["manifest"]["model_id"] == model.manifest["model_id"]

    _ser(tmp_path, "bench", "make-card", "--model", model.path.name, "--out", "card.json")
    card = json.loads((tmp_path / "card.json").read_text(encoding="utf-8"))
    assert card["schema"] == "ser.bench.model-card/v1"
    assert card["artifact"]["sha256"] == model.sha256
    assert card["model_id"] == shown["manifest"]["model_id"]

    policy = {
        "confidence_floor": 0.2,
        "proven_language_set": {"id": "smoke-en", "languages": ["en"]},
    }
    (tmp_path / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    declared = tmp_path / "declared.ser"
    _ser(
        tmp_path, "models", "set-policy", "--policy", "policy.json", model.path.name, declared.name
    )
    assert hashlib.sha256(model.path.read_bytes()).hexdigest() == model.sha256
    declared_sha = hashlib.sha256(declared.read_bytes()).hexdigest()
    assert declared_sha != model.sha256

    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    _ser(
        tmp_path,
        "bench",
        "eval-policy",
        "--bundle",
        bundle.root.name,
        "--model",
        declared.name,
        "--out",
        "evaluation",
    )
    report = json.loads((tmp_path / "evaluation/policy-eval.json").read_text(encoding="utf-8"))
    assert report["model"]["sha256"] == declared_sha
    assert report["split"] == "test"
    assert report["pooled"]["coverage"] == "0.200000"
    assert report["pooled"]["withheld_by_status"] == {"language_unproven": 8}
    assert (tmp_path / "evaluation/policy-eval.md").is_file()

    row = synth.first_in(bundle.rows, "test")
    clip = bundle.root / "audio" / row.dataset / row.path
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=declared,
        expected_sha256=declared_sha,
        config=AnalysisConfig(isolation="inline"),
    ) as analyzer:
        kept = analyzer.analyze(clip, language="en")
        withheld = analyzer.analyze(clip, language="es")
    assert kept["status"] == "ok"
    assert kept["top_label"] == "surprised"
    assert withheld["status"] == "language_unproven"
    assert withheld["top_label"] is None

    schema = utterance_record_json_schema("ser.utterance/v2")
    for record in (kept, withheld):
        assert record["model_sha256"] == declared_sha
        assert record["confidence_floor"] == policy["confidence_floor"]
        assert record["proven_language_set_id"] == "smoke-en"
        assert validate(json.loads(json.dumps(record)), schema) == []
