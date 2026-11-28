"""JSON Schemas of every benchmark file and the validator the harness runs on input.

The schemas live next to this module in ``schemas/<name>.schema.json``, one per schema
id, and ship in the wheel. They use only the JSON Schema keywords the in-repo validator
supports (ADR 0002, decision 5): ``$schema``, ``$id``, ``title``, ``type``, ``const``,
``enum``, ``required``, ``properties``, ``additionalProperties``, ``minProperties``,
``propertyNames``, ``minLength``, ``pattern``, ``minimum``, ``maximum``, ``minItems``,
``items`` (a single schema) and ``if``/``then``/``else``. No ``$ref``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from ser._internal.bench.contracts import SchemaId
from ser._internal.bench.errors import NOT_IMPLEMENTED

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


def load_schema(schema_id: SchemaId) -> Mapping[str, object]:
    """The parsed schema document for ``schema_id``, read from package data."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def validate(schema_id: SchemaId, instance: object) -> None:
    """Validates ``instance`` (a parsed document or one parsed JSON Lines record).

    Raises:
        SchemaValidationError: The first violation, in document order.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["SCHEMA_FILES", "SchemaValidationError", "load_schema", "validate"]
