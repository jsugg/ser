"""U16: the published, packaged utterance schema validates analyzer records."""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from typing import cast

import numpy as np
from tests.suites.contract._safe_model import write_safe_model
from tests.suites.contract._support import samples_of
from tests.suites.contract.conftest import Served
from tests.suites.unit.analysis._json_schema_subset import unsupported_keywords, validate

from ser.api import AnalysisConfig, UtteranceAnalyzer, utterance_record_json_schema


def _schema() -> dict[str, object]:
    raw = files("ser").joinpath("schemas/utterance.v2.schema.json").read_text(encoding="utf-8")
    return cast(dict[str, object], json.loads(raw))


def test_packaged_schema_validates_real_analyzer_records(
    served: Served, tmp_path: Path, warm_inline_features: None
) -> None:
    schema = _schema()
    unreadable = tmp_path / "unreadable.wav"
    unreadable.touch()
    records = [
        served.first_record,
        served.analyzer.analyze(samples_of(0.1), sample_rate_hz=16_000),
        served.analyzer.analyze(np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000),
        served.analyzer.analyze(unreadable),
    ]
    policy_path = tmp_path / "policy.ser"
    policy_model = write_safe_model(
        policy_path,
        known=True,
        confidence_floor=0.5,
        proven_languages=("en",),
    )
    with UtteranceAnalyzer.load(
        profile="fast", model_path=policy_model.path, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        records.extend(
            [
                analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000, language="en"),
                analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000, language="es"),
            ]
        )
    long_record = served.analyzer.analyze(
        np.zeros(121 * 16_000, dtype=np.float32), sample_rate_hz=16_000
    )
    records.append(long_record)
    expected = {
        "ok",
        "low_confidence",
        "language_unproven",
        "too_short",
        "too_long",
        "silent",
        "unreadable",
    }
    assert {record["status"] for record in records} == expected
    for record in records:
        assert validate(record, schema) == []


def test_schema_rejects_malformed_records(served: Served) -> None:
    schema = _schema()
    valid = dict(served.first_record)
    mutations: list[dict[str, object]] = []
    mutations.append({**valid, "typo": True})
    mutations.append({**valid, "labels": None})
    mutations.append({**valid, "status": "too_short", "labels": valid["labels"]})
    mutations.append(
        {
            **valid,
            "status": "low_confidence",
            "labels": None,
            "top_label": None,
            "confidence": None,
            "frames": None,
        }
    )
    missing_floor = {
        **valid,
        "status": "low_confidence",
        "labels": None,
        "top_label": None,
        "confidence": None,
        "frames": None,
        "unaccepted_model_output": {
            "scores": valid["labels"],
            "confidence": valid["confidence"],
            "language": "en",
        },
    }
    mutations.append(missing_floor)
    bad_confidence = dict(valid)
    bad_confidence["confidence"] = 1.1
    mutations.append(bad_confidence)
    assert all(validate(cast(object, record), schema) for record in mutations)


def test_schema_declares_all_nine_statuses() -> None:
    schema = _schema()
    assert schema["$id"] == "https://github.com/jsugg/ser/schemas/ser.utterance/v2"
    assert unsupported_keywords(schema) == set()
    properties = cast(dict[str, object], schema["properties"])
    status = cast(dict[str, object], properties["status"])
    assert set(cast(list[str], status["enum"])) == {
        "ok",
        "low_confidence",
        "language_unproven",
        "too_short",
        "too_long",
        "silent",
        "unreadable",
        "timeout",
        "model_error",
    }


def test_api_import_does_not_load_optional_or_heavy_schema_dependencies() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, ser.api; assert not {'jsonschema', 'scipy', 'torch'} & sys.modules.keys()",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    schema = _schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema == utterance_record_json_schema("ser.utterance/v2")
