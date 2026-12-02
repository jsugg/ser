"""Access and validate the packaged utterance record schema."""

from __future__ import annotations

import json
from functools import cache
from importlib import import_module, resources
from typing import cast


@cache
def load_utterance_record_schema() -> dict[str, object]:
    """Loads the packaged ``ser.utterance/v2`` JSON Schema."""
    text = resources.files("ser").joinpath("schemas/utterance.v2.schema.json").read_text()
    return cast(dict[str, object], json.loads(text))


def validate_utterance_record(record: object) -> None:
    """Validates one v2 record using the optional ``jsonschema`` package.

    Raises:
        ImportError: ``jsonschema`` is not installed.
        jsonschema.ValidationError: ``record`` does not satisfy the schema.
    """
    jsonschema = import_module("jsonschema")
    validator = jsonschema.Draft202012Validator(load_utterance_record_schema())
    validator.validate(record)


__all__ = ["load_utterance_record_schema", "validate_utterance_record"]
