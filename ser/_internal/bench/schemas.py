"""JSON Schemas of every benchmark file and the validator the harness runs on input.

The schemas live next to this module in ``schemas/<name>.schema.json``, one per schema
id, and ship in the wheel. They use only the JSON Schema keywords the in-repo validator
supports (ADR 0003, decision 5): ``$schema``, ``$id``, ``title``, ``type``, ``const``,
``enum``, ``required``, ``properties``, ``additionalProperties``, ``minProperties``,
``propertyNames``, ``minLength``, ``maxLength``, ``pattern``, ``minimum``, ``maximum``,
``minItems``, ``items`` (a single schema) and ``if``/``then``/``else``. No ``$ref``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from functools import cache
from importlib import resources
from typing import Final, cast

from ser._internal.bench.canonical_json import loads_strict
from ser._internal.bench.contracts import SchemaId

SCHEMA_URI_PREFIX: Final = "https://github.com/jsugg/ser/schemas/"
"""Every schema's ``$id`` is this prefix followed by its short wire id."""

SCHEMA_FILES: Final[dict[SchemaId, str]] = {
    "ser.bench.bundle/v1": "bundle.schema.json",
    "ser.bench.bundle-rows/v1": "bundle-rows.schema.json",
    "ser.bench.comparison/v1": "comparison.schema.json",
    "ser.bench.cost-evidence/v1": "cost-evidence.schema.json",
    "ser.bench.dataset-card/v1": "dataset-card.schema.json",
    "ser.bench.identity-ledger/v1": "identity-ledger.schema.json",
    "ser.bench.model-card/v1": "model-card.schema.json",
    "ser.bench.own-recordings/v1": "own-recordings.schema.json",
    "ser.bench.predictions/v1": "predictions.schema.json",
    "ser.bench.replay-manifest/v1": "replay-manifest.schema.json",
    "ser.bench.report/v1": "report.schema.json",
    "ser.bench.run-log/v1": "run-log.schema.json",
    "ser.bench.selection/v1": "selection.schema.json",
    "ser.bench.selection-plan/v1": "selection-plan.schema.json",
    "ser.bench.split-ledger/v1": "split-ledger.schema.json",
    "ser.bench.training-inventory/v1": "training-inventory.schema.json",
}
"""For a JSON Lines file the schema describes one line. ``predictions`` describes both
line kinds: the header (``schema`` present) and a row (``schema`` absent)."""


class SchemaValidationError(ValueError):
    """An instance breaks its schema; ``pointer`` is the JSON Pointer of the first error."""

    def __init__(self, schema_id: SchemaId, pointer: str, keyword: str) -> None:
        super().__init__(f"{schema_id}: {pointer or '/'}: {keyword}")
        self.schema_id: SchemaId = schema_id
        self.pointer = pointer
        self.keyword = keyword


def schema_uri(schema_id: SchemaId) -> str:
    """``SCHEMA_URI_PREFIX + schema_id``, the ``$id`` of the schema file."""
    return SCHEMA_URI_PREFIX + schema_id


def load_schema(schema_id: SchemaId) -> Mapping[str, object]:
    """The schema document for ``schema_id`` exactly as read from package data.

    Its ``$id`` is ``schema_uri(schema_id)``; files are written canonically
    (``canonical_json.dumps_document``).
    """
    return _load(schema_id)


def validate(schema_id: SchemaId, instance: object) -> None:
    r"""Validates ``instance`` (a parsed document or one parsed JSON Lines record).

    Full-value patterns are anchored with ``^`` and ``$``; the bundle-row sample-ID
    classifier is prefix-only. The validator compiles ``$`` anchors as ``\Z``. The
    pattern-constrained token families also
    end ``$(?!\n)``, so that a standard Draft 2020-12 validator, whose ``$`` may match
    before a final newline, refuses one as well: SHA-256 digests, Git commit ids and
    attempt ids, each with ``minLength`` and ``maxLength`` equal to its length (64, 40,
    32); label names; dataset ids; label-set and public label-set ids; bundle ids;
    language tags; identity nodes; source collection names; and the exception class
    name of a raised prediction row. The path and full sample-ID patterns use a leading
    C0/DEL guard, not that suffix. The guard rejects C0 and DEL under Python ``re``;
    under ECMAScript it can miss them after U+2028 or U+2029. Only the path pattern has
    a drive-prefix guard. Opaque values (model ids, stage names,
    source-derived categories and other free text) are governed by their own field
    contracts: where a check compares them it compares them verbatim, and this rule
    neither trims nor constrains them.

    Raises:
        SchemaValidationError: The first violation, in document order.
    """
    failure = _check(instance, load_schema(schema_id), "")
    if failure is not None:
        raise SchemaValidationError(schema_id, *failure)


_SUPPORTED_KEYWORDS: Final = frozenset(
    {
        "$schema",
        "$id",
        "title",
        "type",
        "const",
        "enum",
        "required",
        "properties",
        "additionalProperties",
        "minProperties",
        "propertyNames",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "minItems",
        "items",
        "if",
        "then",
        "else",
    }
)

type _Schema = Mapping[str, object]
type _Failure = tuple[str, str]


@cache
def _load(schema_id: SchemaId) -> _Schema:
    data = resources.files(__package__).joinpath("schemas", SCHEMA_FILES[schema_id]).read_bytes()
    schema = cast(_Schema, loads_strict(data))
    unsupported = _unsupported_keywords(schema)
    if unsupported:
        raise ValueError(f"{schema_id}: unsupported keywords {sorted(unsupported)}")
    if schema.get("$id") != schema_uri(schema_id):
        raise ValueError(f"{schema_id}: $id does not match")
    return schema


def _unsupported_keywords(schema: object) -> set[str]:
    if not isinstance(schema, Mapping):
        return set()
    node = cast(_Schema, schema)
    found = set(node) - _SUPPORTED_KEYWORDS
    for key in ("propertyNames", "items", "if", "then", "else", "additionalProperties"):
        found |= _unsupported_keywords(node.get(key))
    properties = node.get("properties")
    if isinstance(properties, Mapping):
        for child in cast(_Schema, properties).values():
            found |= _unsupported_keywords(child)
    return found


@cache
def _compile(pattern: str) -> re.Pattern[str]:
    """Compiles ``pattern`` with every unescaped ``$`` outside a class as ``\\Z``."""
    out: list[str] = []
    in_class = False
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            out.append(pattern[index : index + 2])
            index += 2
            continue
        if in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
            if pattern[index + 1 : index + 2] == "]":
                out.append("[]")
                index += 2
                continue
        elif char == "$":
            char = "\\Z"
        out.append(char)
        index += 1
    return re.compile("".join(out))


def _pointer(base: str, token: str | int) -> str:
    return f"{base}/{str(token).replace('~', '~0').replace('/', '~1')}"


def _check(instance: object, schema: _Schema, pointer: str) -> _Failure | None:
    if "type" in schema and not _matches_type(instance, schema["type"]):
        return pointer, "type"
    if "const" in schema and not _json_equal(instance, schema["const"]):
        return pointer, "const"
    if "enum" in schema and not any(
        _json_equal(instance, option) for option in cast(Sequence[object], schema["enum"])
    ):
        return pointer, "enum"
    failure = _check_value(instance, schema, pointer)
    if failure is not None:
        return failure
    condition = schema.get("if")
    if isinstance(condition, Mapping):
        holds = _check(instance, cast(_Schema, condition), pointer) is None
        branch = schema.get("then" if holds else "else")
        if isinstance(branch, Mapping):
            return _check(instance, cast(_Schema, branch), pointer)
    return None


def _check_value(instance: object, schema: _Schema, pointer: str) -> _Failure | None:
    if isinstance(instance, str):
        length = len(instance)
        if "minLength" in schema and length < cast(int, schema["minLength"]):
            return pointer, "minLength"
        if "maxLength" in schema and length > cast(int, schema["maxLength"]):
            return pointer, "maxLength"
        pattern = schema.get("pattern")
        if isinstance(pattern, str) and _compile(pattern).search(instance) is None:
            return pointer, "pattern"
    elif _is_number(instance):
        number = cast(float, instance)
        if "minimum" in schema and number < cast(float, schema["minimum"]):
            return pointer, "minimum"
        if "maximum" in schema and number > cast(float, schema["maximum"]):
            return pointer, "maximum"
    elif isinstance(instance, list):
        items = cast(list[object], instance)
        if "minItems" in schema and len(items) < cast(int, schema["minItems"]):
            return pointer, "minItems"
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, item in enumerate(items):
                failure = _check(item, cast(_Schema, item_schema), _pointer(pointer, index))
                if failure is not None:
                    return failure
    elif isinstance(instance, dict):
        return _check_object(cast(dict[str, object], instance), schema, pointer)
    return None


def _check_object(instance: dict[str, object], schema: _Schema, pointer: str) -> _Failure | None:
    if any(key not in instance for key in cast(Sequence[str], schema.get("required", ()))):
        return pointer, "required"
    if "minProperties" in schema and len(instance) < cast(int, schema["minProperties"]):
        return pointer, "minProperties"
    names = schema.get("propertyNames")
    properties = cast(_Schema, schema.get("properties", {}))
    additional = schema.get("additionalProperties", True)
    for key, value in instance.items():
        child = _pointer(pointer, key)
        if isinstance(names, Mapping) and _check(key, cast(_Schema, names), child) is not None:
            return child, "propertyNames"
        if key in properties:
            failure = _check(value, cast(_Schema, properties[key]), child)
        elif additional is False:
            return child, "additionalProperties"
        elif isinstance(additional, Mapping):
            failure = _check(value, cast(_Schema, additional), child)
        else:
            failure = None
        if failure is not None:
            return failure
    return None


def _matches_type(instance: object, expected: object) -> bool:
    names = [expected] if isinstance(expected, str) else cast(Sequence[str], expected)
    return any(_is_type(instance, name) for name in names)


def _is_type(instance: object, name: str) -> bool:
    if name == "null":
        return instance is None
    if name == "boolean":
        return isinstance(instance, bool)
    if name == "integer":
        # Draft 2020-12: a number with a zero fractional part, such as 1.0, is an integer.
        if isinstance(instance, bool):
            return False
        if isinstance(instance, int):
            return True
        return isinstance(instance, float) and math.isfinite(instance) and instance.is_integer()
    if name == "number":
        return _is_number(instance)
    if name == "string":
        return isinstance(instance, str)
    if name == "array":
        return isinstance(instance, list)
    if name == "object":
        return isinstance(instance, dict)
    raise ValueError(f"unknown JSON type {name!r}")


def _is_number(instance: object) -> bool:
    if isinstance(instance, bool) or not isinstance(instance, int | float):
        return False
    return not isinstance(instance, float) or math.isfinite(instance)


def _json_equal(left: object, right: object) -> bool:
    if _is_number(left) and _is_number(right):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        a, b = cast(list[object], left), cast(list[object], right)
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(left, dict) and isinstance(right, dict):
        a2, b2 = cast(dict[str, object], left), cast(dict[str, object], right)
        return a2.keys() == b2.keys() and all(_json_equal(a2[k], b2[k]) for k in a2)
    return type(left) is type(right) and left == right


__all__ = [
    "SCHEMA_FILES",
    "SCHEMA_URI_PREFIX",
    "SchemaValidationError",
    "load_schema",
    "schema_uri",
    "validate",
]
