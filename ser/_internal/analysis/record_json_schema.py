"""Access and validate the packaged utterance record schema."""

from __future__ import annotations

import json
from functools import cache
from importlib import import_module, resources
from typing import Literal, cast

_PACKAGED_SCHEMA_PATHS: dict[str, str] = {
    "ser.utterance/v2": "schemas/utterance.v2.schema.json",
    "ser.utterance/v3": "schemas/utterance.v3.schema.json",
}


@cache
def load_utterance_record_schema(
    schema_version: Literal["ser.utterance/v2", "ser.utterance/v3"] = "ser.utterance/v2",
) -> dict[str, object]:
    """Loads the packaged ``ser.utterance/v2`` or ``ser.utterance/v3`` JSON Schema."""
    rel_path = _PACKAGED_SCHEMA_PATHS.get(schema_version)
    if rel_path is None:
        raise ValueError(f"Unknown packaged utterance schema version: {schema_version!r}.")
    text = resources.files("ser").joinpath(rel_path).read_text(encoding="utf-8")
    return cast(dict[str, object], json.loads(text))


def validate_utterance_record(
    record: object,
    *,
    schema_version: Literal["ser.utterance/v2", "ser.utterance/v3"] = "ser.utterance/v2",
) -> None:
    """Validates one utterance record using the optional ``jsonschema`` package.

    Raises:
        ImportError: ``jsonschema`` is not installed.
        jsonschema.ValidationError: ``record`` does not satisfy the schema.
    """
    jsonschema = import_module("jsonschema")
    validator = jsonschema.Draft202012Validator(load_utterance_record_schema(schema_version))
    validator.validate(record)


_PACKAGED_STREAM_SCHEMA_PATHS: dict[str, str] = {
    "ser.stream/v1": "schemas/stream.v1.schema.json",
}


@cache
def load_stream_event_schema(
    schema_version: Literal["ser.stream/v1"] = "ser.stream/v1",
) -> dict[str, object]:
    """Loads the packaged ``ser.stream/v1`` JSON Schema."""
    rel_path = _PACKAGED_STREAM_SCHEMA_PATHS.get(schema_version)
    if rel_path is None:
        raise ValueError(f"Unknown packaged stream schema version: {schema_version!r}.")
    text = resources.files("ser").joinpath(rel_path).read_text(encoding="utf-8")
    return cast(dict[str, object], json.loads(text))


__all__ = [
    "load_stream_event_schema",
    "load_utterance_record_schema",
    "validate_utterance_record",
]
