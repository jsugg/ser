"""JSON Schemas (draft 2020-12) for versioned utterance records."""

from __future__ import annotations

import copy
from typing import Literal

from ser.runtime.schema import (
    _NO_READING_STATUSES,
    STREAM_SCHEMA_VERSION,
    UTTERANCE_SCHEMA_VERSION,
)

_PROBABILITY: dict[str, object] = {"type": "number", "minimum": 0.0, "maximum": 1.0}
_LABELS: dict[str, object] = {
    "type": "object",
    "minProperties": 1,
    "propertyNames": {"minLength": 1},
    "additionalProperties": _PROBABILITY,
}
_IDENTIFIER: dict[str, object] = {"type": "string", "pattern": r"^\S+$"}
_V1_STATUSES = ["ok", "too_short", "too_long", "silent", "unreadable", "timeout", "model_error"]

_V1_PROPERTIES: dict[str, object] = {
    "schema_version": {"const": "ser.utterance/v1"},
    "ser_version": {"type": "string", "minLength": 1},
    "model_id": _IDENTIFIER,
    "model_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "label_set_id": _IDENTIFIER,
    "labels": {"type": ["object", "null"]},
    "top_label": {"type": ["string", "null"]},
    "confidence": {"type": ["number", "null"]},
    "frames": {"type": ["array", "null"]},
    "dimensions": {"type": "null"},
    "audio": {
        "type": "object",
        "additionalProperties": False,
        "required": ["duration_s", "input_sample_rate_hz"],
        "properties": {
            "duration_s": {"type": ["number", "null"], "minimum": 0.0},
            "input_sample_rate_hz": {"type": ["integer", "null"], "minimum": 1},
        },
    },
    "status": {"enum": _V1_STATUSES},
    "timing_ms": {
        "type": "object",
        "additionalProperties": False,
        "required": ["features", "predict"],
        "properties": {
            "features": {"type": "integer", "minimum": 0},
            "predict": {"type": "integer", "minimum": 0},
        },
    },
}
_NULL_VERDICT = {key: {"type": "null"} for key in ("labels", "top_label", "confidence", "frames")}
_OK_PROPERTIES: dict[str, object] = {
    "labels": _LABELS,
    "top_label": {"type": "string", "minLength": 1},
    "confidence": _PROBABILITY,
    "frames": {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["start_s", "end_s", "labels"],
            "properties": {
                "start_s": {"type": "number", "minimum": 0.0},
                "end_s": {"type": "number", "minimum": 0.0},
                "labels": _LABELS,
            },
        },
    },
    "audio": {
        "properties": {
            "duration_s": {"type": "number"},
            "input_sample_rate_hz": {"type": "integer"},
        }
    },
}
_V1_SCHEMA: dict[str, object] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "urn:ser:schema:ser.utterance:v1",
    "title": "ser.utterance/v1",
    "type": "object",
    "additionalProperties": False,
    "required": list(_V1_PROPERTIES),
    "properties": _V1_PROPERTIES,
    "if": {"properties": {"status": {"const": "ok"}}},
    "then": {"properties": _OK_PROPERTIES},
    "else": {"properties": _NULL_VERDICT},
}

_FORBID_UNACCEPTED = {"properties": {"unaccepted_model_output": False}}
_V2_PROPERTIES: dict[str, object] = {
    **_V1_PROPERTIES,
    "schema_version": {"const": "ser.utterance/v2"},
    "status": {"enum": [*_V1_STATUSES, *_NO_READING_STATUSES]},
    "confidence_floor": {**_PROBABILITY, "type": ["number", "null"]},
    "proven_language_set_id": {**_IDENTIFIER, "type": ["string", "null"]},
    "unaccepted_model_output": {
        "type": "object",
        "additionalProperties": False,
        "required": ["scores", "confidence", "language"],
        "properties": {
            "scores": _LABELS,
            "confidence": _PROBABILITY,
            "language": {"type": ["string", "null"], "enum": ["en", "es", "pt", None]},
        },
    },
}
_V2_SCHEMA: dict[str, object] = {
    **_V1_SCHEMA,
    "$id": "https://github.com/jsugg/ser/schemas/ser.utterance/v2",
    "title": "ser.utterance/v2",
    "required": [key for key in _V2_PROPERTIES if key != "unaccepted_model_output"],
    "properties": _V2_PROPERTIES,
    "then": {"properties": {**_OK_PROPERTIES, "unaccepted_model_output": False}},
    "else": {
        "properties": _NULL_VERDICT,
        "if": {"properties": {"status": {"enum": list(_NO_READING_STATUSES)}}},
        "then": {
            "required": ["unaccepted_model_output"],
            "if": {"properties": {"status": {"const": "low_confidence"}}},
            "then": {"properties": {"confidence_floor": _PROBABILITY}},
            "else": {"properties": {"proven_language_set_id": _IDENTIFIER}},
        },
        "else": _FORBID_UNACCEPTED,
    },
}

_DIMENSION_COMPONENT: dict[str, object] = {"type": "number", "minimum": -1.0, "maximum": 1.0}
_DIMENSIONS_NULLABLE: dict[str, object] = {
    "type": ["object", "null"],
    "additionalProperties": False,
    "required": ["valence", "arousal", "dominance"],
    "properties": {
        "valence": _DIMENSION_COMPONENT,
        "arousal": _DIMENSION_COMPONENT,
        "dominance": _DIMENSION_COMPONENT,
    },
}
_UNCERTAINTY_OBJECT: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["entropy", "normalized_entropy", "top2_margin"],
    "properties": {
        "entropy": {"type": "number", "minimum": 0.0},
        "normalized_entropy": _PROBABILITY,
        "top2_margin": _PROBABILITY,
    },
}
_UNCERTAINTY_NULLABLE: dict[str, object] = {
    **_UNCERTAINTY_OBJECT,
    "type": ["object", "null"],
}
_NULL_VERDICT_V3 = {
    key: {"type": "null"} for key in ("labels", "top_label", "confidence", "frames", "uncertainty")
}
_FORBID_UNACCEPTED_AND_DIMS = {
    "properties": {"unaccepted_model_output": False, "dimensions": {"type": "null"}}
}
_OK_PROPERTIES_V3: dict[str, object] = {
    **_OK_PROPERTIES,
    "frames": {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["start_s", "end_s", "labels", "dimensions"],
            "properties": {
                "start_s": {"type": "number", "minimum": 0.0},
                "end_s": {"type": "number", "minimum": 0.0},
                "labels": _LABELS,
                "dimensions": _DIMENSIONS_NULLABLE,
            },
        },
    },
    "uncertainty": _UNCERTAINTY_OBJECT,
    "unaccepted_model_output": False,
}
_V3_PROPERTIES: dict[str, object] = {
    **_V2_PROPERTIES,
    "schema_version": {"const": "ser.utterance/v3"},
    "dimensions": _DIMENSIONS_NULLABLE,
    "uncertainty": _UNCERTAINTY_NULLABLE,
    "unaccepted_model_output": {
        "type": "object",
        "additionalProperties": False,
        "required": ["scores", "confidence", "language", "dimensions"],
        "properties": {
            "scores": _LABELS,
            "confidence": _PROBABILITY,
            "language": {"type": ["string", "null"], "enum": ["en", "es", "pt", None]},
            "dimensions": _DIMENSIONS_NULLABLE,
        },
    },
}
_V3_SCHEMA: dict[str, object] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/jsugg/ser/schemas/ser.utterance/v3",
    "title": "ser.utterance/v3",
    "type": "object",
    "additionalProperties": False,
    "required": [key for key in _V3_PROPERTIES if key != "unaccepted_model_output"],
    "properties": _V3_PROPERTIES,
    "if": {"properties": {"status": {"const": "ok"}}},
    "then": {
        "properties": _OK_PROPERTIES_V3,
        "allOf": [
            {
                "if": {"properties": {"dimensions": {"type": "object"}}},
                "then": {
                    "properties": {
                        "frames": {"items": {"properties": {"dimensions": {"type": "object"}}}}
                    }
                },
                "else": {
                    "properties": {
                        "frames": {"items": {"properties": {"dimensions": {"type": "null"}}}}
                    }
                },
            }
        ],
    },
    "else": {
        "properties": _NULL_VERDICT_V3,
        "if": {"properties": {"status": {"enum": list(_NO_READING_STATUSES)}}},
        "then": {
            "required": ["unaccepted_model_output"],
            "if": {"properties": {"status": {"const": "low_confidence"}}},
            "then": {"properties": {"confidence_floor": _PROBABILITY}},
            "else": {
                "properties": {
                    "proven_language_set_id": _IDENTIFIER,
                    "dimensions": {"type": "null"},
                }
            },
        },
        "else": _FORBID_UNACCEPTED_AND_DIMS,
    },
}

_STREAM_PARTIAL_STATUSES = [
    "ok",
    "too_short",
    "too_long",
    "silent",
    "low_confidence",
    "language_unproven",
    "model_error",
]
_STREAM_NULL_VERDICT = {
    key: {"type": "null"}
    for key in (
        "labels",
        "top_label",
        "confidence",
        "uncertainty",
    )
}
_STREAM_FORBID_UNACCEPTED_AND_DIMS = {
    "properties": {
        "unaccepted_model_output": False,
        "dimensions": {"type": "null"},
        "ema_dimensions": {"type": "null"},
    }
}
_STREAM_PARTIAL_PROPERTIES: dict[str, object] = {
    "schema_version": {"const": STREAM_SCHEMA_VERSION},
    "kind": {"const": "partial"},
    "is_final": {"const": False},
    "seq": {"type": "integer", "minimum": 1},
    "elapsed_s": {"type": "number", "minimum": 0.0},
    "hops_processed": {"type": "integer", "minimum": 0},
    "model_id": _IDENTIFIER,
    "model_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "label_set_id": _IDENTIFIER,
    "status": {"enum": _STREAM_PARTIAL_STATUSES},
    "labels": {"type": ["object", "null"]},
    "top_label": {"type": ["string", "null"]},
    "confidence": {"type": ["number", "null"]},
    "dimensions": _DIMENSIONS_NULLABLE,
    "uncertainty": _UNCERTAINTY_NULLABLE,
    "ema_dimensions": _DIMENSIONS_NULLABLE,
    "confidence_floor": {**_PROBABILITY, "type": ["number", "null"]},
    "proven_language_set_id": {**_IDENTIFIER, "type": ["string", "null"]},
    "unaccepted_model_output": _V3_PROPERTIES["unaccepted_model_output"],
}
_STREAM_PARTIAL_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "required": [key for key in _STREAM_PARTIAL_PROPERTIES if key != "unaccepted_model_output"],
    "properties": _STREAM_PARTIAL_PROPERTIES,
    "if": {"properties": {"status": {"const": "ok"}}},
    "then": {
        "properties": {
            "labels": _LABELS,
            "top_label": {"type": "string", "minLength": 1},
            "confidence": _PROBABILITY,
            "uncertainty": _UNCERTAINTY_OBJECT,
            "unaccepted_model_output": False,
        }
    },
    "else": {
        "properties": _STREAM_NULL_VERDICT,
        "if": {"properties": {"status": {"enum": list(_NO_READING_STATUSES)}}},
        "then": {
            "required": ["unaccepted_model_output"],
            "if": {"properties": {"status": {"const": "low_confidence"}}},
            "then": {"properties": {"confidence_floor": _PROBABILITY}},
            "else": {
                "properties": {
                    "proven_language_set_id": _IDENTIFIER,
                    "dimensions": {"type": "null"},
                    "ema_dimensions": {"type": "null"},
                }
            },
        },
        "else": _STREAM_FORBID_UNACCEPTED_AND_DIMS,
    },
}
_STREAM_FINAL_PROPERTIES: dict[str, object] = {
    "schema_version": {"const": STREAM_SCHEMA_VERSION},
    "kind": {"const": "final"},
    "is_final": {"const": True},
    "elapsed_s": {"type": "number", "minimum": 0.0},
    "hops_processed": {"type": "integer", "minimum": 0},
    "timing_ms": _V1_PROPERTIES["timing_ms"],
    "record": {
        key: value for key, value in _V3_SCHEMA.items() if key not in ("$schema", "$id", "title")
    },
}
_STREAM_FINAL_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "required": list(_STREAM_FINAL_PROPERTIES),
    "properties": _STREAM_FINAL_PROPERTIES,
}
_STREAM_V1_SCHEMA: dict[str, object] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/jsugg/ser/schemas/ser.stream/v1",
    "title": "ser.stream/v1",
    "oneOf": [_STREAM_PARTIAL_SCHEMA, _STREAM_FINAL_SCHEMA],
}
_STREAM_SCHEMAS = {STREAM_SCHEMA_VERSION: _STREAM_V1_SCHEMA}

_SCHEMAS = {
    "ser.utterance/v1": _V1_SCHEMA,
    "ser.utterance/v2": _V2_SCHEMA,
    "ser.utterance/v3": _V3_SCHEMA,
}


def utterance_record_json_schema(
    schema_version: Literal[
        "ser.utterance/v1", "ser.utterance/v2", "ser.utterance/v3"
    ] = UTTERANCE_SCHEMA_VERSION,
) -> dict[str, object]:
    """Returns a fresh copy of the JSON Schema of one record version.

    Every published version stays available here, so that older records remain
    readable. Constraints JSON Schema cannot express (probabilities summing to 1,
    ``top_label`` being the most probable label, frames covering the audio) are
    stated in docs/adr/0001-utterance-analysis.md.

    Raises:
        ValueError: ``schema_version`` is not a published version.
    """
    schema = _SCHEMAS.get(schema_version)
    if schema is None:
        raise ValueError("Unknown utterance record schema version.")
    return copy.deepcopy(schema)


def stream_event_json_schema(
    schema_version: Literal["ser.stream/v1"] = STREAM_SCHEMA_VERSION,
) -> dict[str, object]:
    """Returns a fresh copy of the JSON Schema of one streaming event version.

    Raises:
        ValueError: ``schema_version`` is not a published streaming version.
    """
    schema = _STREAM_SCHEMAS.get(schema_version)
    if schema is None:
        raise ValueError("Unknown stream event schema version.")
    return copy.deepcopy(schema)


__all__ = ["stream_event_json_schema", "utterance_record_json_schema"]
