"""Every example of ADR 0003 validates; one wrong example per schema is rejected."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.contracts import SchemaId
from ser._internal.bench.schemas import (
    SCHEMA_FILES,
    SchemaValidationError,
    load_schema,
    schema_uri,
    validate,
)

EXAMPLES = Path(__file__).parent / "fixtures" / "examples"
BY_NAME: dict[str, SchemaId] = {
    file.removesuffix(".schema.json"): sid for sid, file in SCHEMA_FILES.items()
}


def _schema_id(example: Path) -> SchemaId:
    return BY_NAME[example.name.split(".")[0]]


VALID = sorted(EXAMPLES.glob("*.valid*.json"))
INVALID = sorted(EXAMPLES.glob("*.invalid*.json"))


@PENDING
@pytest.mark.parametrize("schema_id", sorted(SCHEMA_FILES))
def test_each_schema_loads_with_its_id_and_has_both_examples(schema_id: SchemaId) -> None:
    schema = load_schema(schema_id)
    assert schema_uri(schema_id) == f"https://github.com/jsugg/ser/schemas/{schema_id}"
    assert schema["$id"] == schema_uri(schema_id)
    name = SCHEMA_FILES[schema_id].removesuffix(".schema.json")
    assert any(p.name.startswith(f"{name}.valid") for p in VALID)
    assert any(p.name.startswith(f"{name}.invalid") for p in INVALID)


@PENDING
@pytest.mark.parametrize("example", VALID, ids=lambda p: p.name)
def test_valid_examples_validate(example: Path) -> None:
    validate(_schema_id(example), json.loads(example.read_bytes()))


@PENDING
@pytest.mark.parametrize("example", INVALID, ids=lambda p: p.name)
def test_invalid_examples_are_rejected(example: Path) -> None:
    with pytest.raises(SchemaValidationError) as caught:
        validate(_schema_id(example), json.loads(example.read_bytes()))
    assert caught.value.schema_id == _schema_id(example)


def _newline_pointers(value: object, pointer: str = "") -> list[str]:
    if isinstance(value, dict):
        return [
            p for key, item in value.items() for p in _newline_pointers(item, f"{pointer}/{key}")
        ]
    if isinstance(value, list):
        return [
            p for i, item in enumerate(value) for p in _newline_pointers(item, f"{pointer}/{i}")
        ]
    return [pointer] if isinstance(value, str) and value.endswith("\n") else []


TRAILING_NEWLINE = sorted(EXAMPLES.glob("*.invalid.*-trailing-newline.json"))


@PENDING
@pytest.mark.parametrize("example", TRAILING_NEWLINE, ids=lambda p: p.name)
def test_an_identifier_or_digest_with_a_trailing_newline_is_rejected(example: Path) -> None:
    """Each is a valid example with one identifier or digest followed by LF, which
    Python's ``re``, as a standard Draft 2020-12 validator uses it, lets ``$`` match."""
    document = json.loads(example.read_bytes())
    (pointer,) = _newline_pointers(document)
    with pytest.raises(SchemaValidationError) as caught:
        validate(_schema_id(example), document)
    assert (caught.value.pointer, caught.value.keyword) in {
        (pointer, "pattern"),
        (pointer, "maxLength"),
    }
