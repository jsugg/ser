"""U3: output validates against the `ser.utterance/v1` schema; probabilities sum to
1 within 1e-6; all identity fields are present. A scored record's frames are the
documented windows over the whole source duration. ``dimensions`` is null in v1
(ADR 0001), in the schema and in every record.

The schema is requested by its published id and the version is compared with that
literal, never with the implementation's constant.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from tests.suites.contract._support import (
    SCHEMA_V1,
    expected_frames,
    frame_spans,
    samples_of,
    schema_errors,
)
from tests.suites.contract.conftest import Models, Served

import ser
from ser.api import UtteranceAnalyzer, UtteranceRecord, utterance_record_json_schema

SUM_TOLERANCE = 1e-6


def _records(served: Served, tmp_path: Path) -> list[UtteranceRecord]:
    empty = tmp_path / "empty.wav"
    empty.touch()
    analyzer = served.analyzer
    return [
        served.first_record,
        analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000),
        analyzer.analyze(np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000),
        analyzer.analyze(samples_of(0.1), sample_rate_hz=16_000),
        analyzer.analyze(empty),
    ]


def test_the_published_v1_schema_is_available_by_its_id() -> None:
    schema = utterance_record_json_schema("ser.utterance/v1")
    assert schema["title"] == "ser.utterance/v1"
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert properties["schema_version"] == {"const": "ser.utterance/v1"}
    assert properties["dimensions"] == {"type": "null"}


def test_every_record_validates_and_names_its_versions_and_model(
    served: Served, models: Models, tmp_path: Path
) -> None:
    records = _records(served, tmp_path)
    identity = served.analyzer.model_manifest.identity
    inspected = UtteranceAnalyzer.inspect_model(profile="fast", model_path=models.primary.path)

    assert [r["status"] for r in records] == ["ok", "ok", "silent", "too_short", "unreadable"]
    assert inspected.identity == identity
    for record in records:
        assert schema_errors(record) == []
        assert json.loads(json.dumps(record, allow_nan=False)) == record
        assert record["schema_version"] == SCHEMA_V1
        assert record["dimensions"] is None
        assert record["ser_version"] == ser.__version__
        assert record["model_sha256"] == models.primary.sha256
        assert record["model_id"] == identity.model_id != ""
        assert record["label_set_id"] == identity.label_set_id != ""


def test_ok_probabilities_sum_to_one_and_failures_carry_none(
    served: Served, tmp_path: Path
) -> None:
    labels_of_model = set(served.analyzer.model_manifest.identity.labels)
    records = _records(served, tmp_path)
    assert [r["audio"]["duration_s"] for r in records[:2]] == [0.5, 1.0]
    for record in records:
        if record["status"] != "ok":
            assert (record["labels"], record["top_label"], record["confidence"]) == (None,) * 3
            assert record["frames"] is None
            continue
        labels, frames, top = record["labels"], record["frames"], record["top_label"]
        assert labels is not None and frames is not None and top is not None
        scores = labels
        assert set(scores) == labels_of_model
        assert math.isclose(math.fsum(scores.values()), 1.0, abs_tol=SUM_TOLERANCE)
        assert top == min(scores, key=lambda name: (-scores[name], name))
        assert record["confidence"] == scores[top]
        duration_s = record["audio"]["duration_s"]
        assert duration_s is not None and frame_spans(record) == expected_frames(duration_s)
        for frame in frames:
            assert set(frame["labels"]) == labels_of_model
            assert math.isclose(math.fsum(frame["labels"].values()), 1.0, abs_tol=SUM_TOLERANCE)
