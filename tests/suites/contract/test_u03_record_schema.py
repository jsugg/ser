"""U3: output validates against the `ser.utterance/v2` schema; probabilities sum to
1 within 1e-6; all identity fields and both policy fields are present. A scored
record's frames are the documented windows over the whole source duration.
``dimensions`` is null (ADR 0001), in the schema and in every record.

Every record is emitted as v2, ``ok`` and input errors included (ADR 0001, D9). The v1
schema is still served unchanged, for records stored earlier, and refuses every v2
record. Schemas are requested by their published ids and the version is compared
with that literal, never with the implementation's constant.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from tests.suites.contract._audio import noise
from tests.suites.contract._support import (
    POLICY_FIELDS,
    SCHEMA_V1,
    SCHEMA_V2,
    assert_scored_record,
    expected_frames,
    frame_spans,
    proven_language,
    samples_of,
    schema_errors,
)
from tests.suites.contract.conftest import ContractModel, Served

import ser
from ser.api import UtteranceAnalyzer, UtteranceRecord, utterance_record_json_schema

SUM_TOLERANCE = 1e-6
V1_FIELDS = (
    "schema_version",
    "ser_version",
    "model_id",
    "model_sha256",
    "label_set_id",
    "labels",
    "top_label",
    "confidence",
    "frames",
    "dimensions",
    "audio",
    "status",
    "timing_ms",
)
V1_STATUSES = ["ok", "too_short", "too_long", "silent", "unreadable", "timeout", "model_error"]


def _records(contract_served: Served, tmp_path: Path) -> list[UtteranceRecord]:
    empty = tmp_path / "empty.wav"
    empty.touch()
    analyzer = contract_served.analyzer
    language = proven_language(analyzer.model_manifest)
    return [
        contract_served.first_record,
        analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000, language=language),
        analyzer.analyze(
            np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000, language=language
        ),
        analyzer.analyze(samples_of(0.1), sample_rate_hz=16_000, language=language),
        analyzer.analyze(empty, language=language),
    ]


def test_the_published_v1_schema_is_available_by_its_id() -> None:
    schema = utterance_record_json_schema("ser.utterance/v1")
    assert schema["title"] == "ser.utterance/v1"
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert properties["schema_version"] == {"const": "ser.utterance/v1"}
    assert properties["dimensions"] == {"type": "null"}
    assert schema["additionalProperties"] is False
    required = schema["required"]
    assert isinstance(required, list)
    assert sorted(properties) == sorted(required) == sorted(V1_FIELDS)
    assert properties["status"] == {"enum": V1_STATUSES}


def test_the_published_v2_schema_is_available_by_its_id() -> None:
    schema = utterance_record_json_schema("ser.utterance/v2")
    assert schema["title"] == "ser.utterance/v2"
    assert schema["additionalProperties"] is False
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert properties["schema_version"] == {"const": "ser.utterance/v2"}
    assert properties["dimensions"] == {"type": "null"}
    assert sorted(properties) == sorted([*V1_FIELDS, *POLICY_FIELDS, "unaccepted_model_output"])
    required = schema["required"]
    assert isinstance(required, list)
    assert sorted(required) == sorted([*V1_FIELDS, *POLICY_FIELDS])
    assert properties["status"] == {"enum": [*V1_STATUSES, "low_confidence", "language_unproven"]}


def test_the_v1_schema_refuses_every_v2_record_and_accepts_its_v1_form(
    contract_served: Served, tmp_path: Path
) -> None:
    for record in _records(contract_served, tmp_path):
        errors = schema_errors(record, SCHEMA_V1)
        assert "$.schema_version: expected 'ser.utterance/v1'" in errors, errors
        for field in POLICY_FIELDS:
            assert f"$: unexpected property {field!r}" in errors, errors
        if record["status"] in V1_STATUSES:
            v1_form = {key: value for key, value in record.items() if key not in POLICY_FIELDS}
            assert schema_errors({**v1_form, "schema_version": SCHEMA_V1}, SCHEMA_V1) == []


def test_every_record_validates_and_names_its_versions_and_model(
    contract_served: Served, contract_model: ContractModel, tmp_path: Path
) -> None:
    records = _records(contract_served, tmp_path)
    identity = contract_served.analyzer.model_manifest.identity
    inspected = UtteranceAnalyzer.inspect_model(
        profile=contract_model.profile, model_path=contract_model.artifact.path
    )
    language = proven_language(inspected)

    for scored in records[:2]:
        assert_scored_record(scored, inspected, language=language)
    assert [r["status"] for r in records[2:]] == ["silent", "too_short", "unreadable"]
    assert inspected.identity == identity
    expected_policy = (inspected.confidence_floor, inspected.proven_language_set_id)
    for record in records:
        assert schema_errors(record) == []
        assert json.loads(json.dumps(record, allow_nan=False)) == record
        assert record["schema_version"] == SCHEMA_V2
        assert record["dimensions"] is None
        assert record["ser_version"] == ser.__version__
        assert record["model_sha256"] == contract_model.artifact.sha256
        assert record["model_id"] == identity.model_id != ""
        assert record["label_set_id"] == identity.label_set_id != ""
        assert (record["confidence_floor"], record["proven_language_set_id"]) == expected_policy
        if record["status"] in {"low_confidence", "language_unproven"}:
            assert "unaccepted_model_output" in record
        else:
            assert "unaccepted_model_output" not in record
    assert (inspected.confidence_floor, inspected.proven_language_set_id) == (
        contract_model.confidence_floor,
        contract_model.proven_language_set_id,
    )
    assert inspected.proven_languages == contract_model.proven_languages


def test_ok_probabilities_sum_to_one_and_failures_carry_none(
    contract_served: Served, contract_model: ContractModel, tmp_path: Path
) -> None:
    manifest = contract_served.analyzer.model_manifest
    labels_of_model = set(manifest.identity.labels)
    language = proven_language(manifest)
    frame_size_s, frame_stride_s = contract_model.frame_window
    records = _records(contract_served, tmp_path)
    assert [r["audio"]["duration_s"] for r in records[:2]] == [0.5, 1.0]
    checked = [
        *records,
        contract_served.analyzer.analyze(
            noise(2.0, seed=7), sample_rate_hz=16_000, language=language
        ),
    ]
    for record in checked:
        if record["status"] != "ok":
            assert (record["labels"], record["top_label"], record["confidence"]) == (None,) * 3
            assert record["frames"] is None
            if record["status"] in {"low_confidence", "language_unproven"}:
                withheld = record.get("unaccepted_model_output")
                assert withheld is not None
                scores = withheld["scores"]
                assert set(scores) == labels_of_model
                assert math.isclose(math.fsum(scores.values()), 1.0, abs_tol=SUM_TOLERANCE)
                assert withheld["confidence"] == max(scores.values())
            continue
        labels, frames, top = record["labels"], record["frames"], record["top_label"]
        assert labels is not None and frames is not None and top is not None
        scores = labels
        assert set(scores) == labels_of_model
        assert math.isclose(math.fsum(scores.values()), 1.0, abs_tol=SUM_TOLERANCE)
        assert top == min(scores, key=lambda name: (-scores[name], name))
        assert record["confidence"] == scores[top]
        duration_s = record["audio"]["duration_s"]
        assert duration_s is not None and frame_spans(record) == expected_frames(
            duration_s, frame_size_s=frame_size_s, frame_stride_s=frame_stride_s
        )
        for frame in frames:
            assert set(frame["labels"]) == labels_of_model
            assert math.isclose(math.fsum(frame["labels"].values()), 1.0, abs_tol=SUM_TOLERANCE)
