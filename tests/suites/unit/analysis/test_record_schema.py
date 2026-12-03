"""Versioned utterance schemas: example records, rejections and type parity."""

from __future__ import annotations

import json
import math
import types
import typing
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.suites.unit.analysis._contract import record_type_errors
from tests.suites.unit.analysis._json_schema_subset import unsupported_keywords, validate

from ser._internal.analysis.record_json_schema import load_utterance_record_schema
from ser.api import (
    UTTERANCE_SCHEMA_VERSION,
    UnacceptedModelOutput,
    UtteranceAudio,
    UtteranceFrame,
    UtteranceRecord,
    UtteranceStatus,
    UtteranceTiming,
    utterance_record_json_schema,
)

_V1_FIXTURE = Path(__file__).parent / "fixtures" / "utterance_v1_ok.json"
_FAILURE_STATUSES = ["too_short", "too_long", "silent", "unreadable", "timeout", "model_error"]
_IDENTITY_FIELDS = ["schema_version", "ser_version", "model_id", "model_sha256", "label_set_id"]
_LABEL_FIELDS: dict[str, object] = {
    "labels": {"neutral": 1.0},
    "top_label": "neutral",
    "confidence": 0.41,
    "frames": [{"start_s": 0.0, "end_s": 1.0, "labels": {"neutral": 1.0}}],
}


def _v1_record() -> dict[str, object]:
    """The committed v1 example: once published, it must stay valid."""
    return typing.cast(dict[str, object], json.loads(_V1_FIXTURE.read_text()))


def _ok_record() -> dict[str, object]:
    return {
        **_v1_record(),
        "schema_version": UTTERANCE_SCHEMA_VERSION,
        "confidence_floor": None,
        "proven_language_set_id": None,
    }


def _failure_record(status: str) -> dict[str, object]:
    record = _ok_record()
    record.update(
        labels=None,
        top_label=None,
        confidence=None,
        frames=None,
        status=status,
        timing_ms={"features": 0, "predict": 0},
    )
    if status == "unreadable":
        record["audio"] = {"duration_s": None, "input_sample_rate_hz": None}
    return record


def test_published_v1_record_validates_against_v1() -> None:
    schema = utterance_record_json_schema("ser.utterance/v1")
    assert validate(_v1_record(), schema) == []
    assert validate(_v1_record(), utterance_record_json_schema()) != []


def test_unknown_schema_version_is_refused() -> None:
    with pytest.raises(ValueError):
        utterance_record_json_schema(typing.cast(typing.Any, "ser.utterance/v0"))


@pytest.mark.parametrize("status", ["low_confidence", "language_unproven"])
def test_v2_requires_raw_output_and_forbids_verdict_on_no_reading(status: str) -> None:
    record = _failure_record(status)
    record.update(
        schema_version="ser.utterance/v2",
        confidence_floor=0.8,
        proven_language_set_id="fixture/v1",
    )
    schema = utterance_record_json_schema()
    assert validate(record, schema) != []
    record["unaccepted_model_output"] = {
        "scores": {"neutral": 0.7, "sad": 0.3},
        "confidence": 0.7,
        "language": "en",
    }
    assert validate(record, schema) == []
    assert validate(record, utterance_record_json_schema("ser.utterance/v1")) != []
    for field, value in _LABEL_FIELDS.items():
        assert validate({**record, field: value}, schema) != []
    assert validate({**record, "status": "timeout"}, schema) != []
    assert (
        validate(
            {**_ok_record(), "unaccepted_model_output": record["unaccepted_model_output"]}, schema
        )
        != []
    )


@pytest.mark.parametrize("status", _FAILURE_STATUSES)
def test_every_failure_status_validates_with_null_labels(status: str) -> None:
    assert validate(_failure_record(status), utterance_record_json_schema()) == []


@pytest.mark.parametrize("status", _FAILURE_STATUSES)
@pytest.mark.parametrize("field", list(_LABEL_FIELDS))
def test_failure_statuses_reject_every_label_field(status: str, field: str) -> None:
    record = _failure_record(status)
    record[field] = _LABEL_FIELDS[field]
    assert validate(record, utterance_record_json_schema()) != []


@pytest.mark.parametrize("field", _IDENTITY_FIELDS)
def test_every_identity_field_is_required(field: str) -> None:
    record = _ok_record()
    del record[field]
    assert validate(record, utterance_record_json_schema()) != []


def _set(path: tuple[str, ...], value: object) -> Callable[[dict[str, object]], None]:
    def mutate(record: dict[str, object]) -> None:
        target: dict[str, object] = record
        for key in path[:-1]:
            target = typing.cast(dict[str, object], target[key])
        target[path[-1]] = value

    return mutate


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(_set(("schema_version",), "ser.utterance/v1"), id="version"),
        pytest.param(_set(("status",), "error"), id="unknown-status"),
        pytest.param(_set(("turn_id",), "t-1"), id="extra-field"),
        pytest.param(_set(("model_sha256",), "ABC"), id="bad-sha"),
        pytest.param(_set(("model_id",), "has space"), id="model-id-space"),
        pytest.param(_set(("labels",), None), id="ok-without-labels"),
        pytest.param(_set(("frames",), []), id="ok-without-frames"),
        pytest.param(_set(("confidence",), 1.5), id="confidence-range"),
        pytest.param(_set(("labels", "sad"), -0.1), id="negative-probability"),
        pytest.param(_set(("dimensions",), {"valence": 0.1}), id="dimensions"),
        pytest.param(_set(("audio", "duration_s"), None), id="ok-no-duration"),
        pytest.param(_set(("timing_ms", "predict"), 4.5), id="timing-fraction"),
        pytest.param(_set(("timing_ms", "predict"), True), id="timing-bool"),
        pytest.param(_set(("timing_ms", "total"), 9), id="timing-extra"),
    ],
)
def test_schema_rejects_contract_violations(mutate: Callable[[dict[str, object]], None]) -> None:
    record = _ok_record()
    mutate(record)
    assert validate(record, utterance_record_json_schema()) != []


def test_integral_floats_are_json_integers_but_not_record_ints() -> None:
    record = _ok_record()
    record["timing_ms"] = {"features": 310.0, "predict": 4}

    assert validate(record, utterance_record_json_schema()) == []
    assert record_type_errors(record) != []


@pytest.mark.parametrize(
    ("instance", "valid"),
    [(310, True), (310.0, True), (10**400, True), (310.5, False), (True, False), (math.inf, False)],
    ids=["int", "integral-float", "huge-int", "fraction", "bool", "infinity"],
)
def test_the_integer_rule_follows_draft_2020_12(instance: object, valid: bool) -> None:
    assert (validate(instance, {"type": "integer"}) == []) is valid


def test_schema_uses_only_checked_keywords() -> None:
    assert unsupported_keywords(utterance_record_json_schema()) == set()


def test_packaged_v2_schema_matches_published_schema() -> None:
    assert load_utterance_record_schema() == utterance_record_json_schema("ser.utterance/v2")


def _node(schema: object, *path: str) -> dict[str, object]:
    node = typing.cast(dict[str, object], schema)
    for key in path:
        node = typing.cast(
            dict[str, object], typing.cast(dict[str, object], node["properties"])[key]
        )
    return node


def _annotation_types(annotation: object) -> set[str]:
    if annotation is None or annotation is type(None):
        return {"null"}
    if isinstance(annotation, typing.TypeAliasType):
        return _annotation_types(annotation.__value__)
    origin = typing.get_origin(annotation)
    if origin is typing.NotRequired:
        return _annotation_types(typing.get_args(annotation)[0])
    if origin in (types.UnionType, typing.Union):
        return set().union(*(_annotation_types(arg) for arg in typing.get_args(annotation)))
    if origin is typing.Literal:
        return {"string"}
    if origin is dict or typing.is_typeddict(annotation):
        return {"object"}
    if origin is list:
        return {"array"}
    return {{int: "integer", float: "number", str: "string"}[typing.cast(type, annotation)]}


def _schema_types(node: dict[str, object]) -> set[str]:
    if "type" in node:
        declared = node["type"]
        return {declared} if isinstance(declared, str) else set(typing.cast(list[str], declared))
    values = [node["const"]] if "const" in node else typing.cast(list[object], node["enum"])
    return {"string" for value in values if isinstance(value, str)}


def test_schema_matches_record_types() -> None:
    schema = utterance_record_json_schema()
    frame_schema = typing.cast(
        dict[str, object], _node(typing.cast(dict[str, object], schema["then"]), "frames")["items"]
    )
    pairs: list[tuple[type, dict[str, object]]] = [
        (UtteranceRecord, schema),
        (UtteranceAudio, _node(schema, "audio")),
        (UtteranceTiming, _node(schema, "timing_ms")),
        (UtteranceFrame, frame_schema),
        (UnacceptedModelOutput, _node(schema, "unaccepted_model_output")),
    ]
    for record_type, node in pairs:
        hints = typing.get_type_hints(record_type, include_extras=True)
        assert set(typing.cast(list[str], node["required"])) == {
            name
            for name, hint in hints.items()
            if typing.get_origin(hint) is not typing.NotRequired
        }
        assert set(typing.cast(dict[str, object], node["properties"])) == set(hints)
        assert node["additionalProperties"] is False
        for key, hint in hints.items():
            assert _annotation_types(hint) == _schema_types(_node(node, key)), key

    assert _node(schema, "status")["enum"] == list(typing.get_args(UtteranceStatus.__value__))
    assert _node(schema, "schema_version")["const"] == UTTERANCE_SCHEMA_VERSION
