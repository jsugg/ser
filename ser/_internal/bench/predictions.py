"""The predictions archive ``ser.bench.predictions/v1``: one JSON Lines file per configuration.

Line 1 is the header; then one line per ledger row with ``split == "test"`` and a
non-null ``label``, of every dataset, sorted by ``(dataset, sample_id)``. The set of rows
observed does not depend on the model's label set. Every line is ``canonical_json.dumps_line``. Probabilities are
``repr(float)`` strings keyed by label, exactly as the analyser returned them, so the
archive alone reproduces every argmax, confidence and bin (protocol 11).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import cast

from ser._internal.bench.canonical_json import check_probability_text, dumps_line, loads_strict
from ser._internal.bench.contracts import SCHEMA_PREDICTIONS, PredictionRow, PredictionsHeader
from ser._internal.bench.errors import RunIntegrityError
from ser._internal.bench.identity import parse_sample_id
from ser._internal.bench.schemas import SchemaValidationError, validate
from ser.runtime.schema import UtteranceRecord


@dataclass(frozen=True, slots=True)
class PredictionsArchive:
    header: PredictionsHeader
    rows: tuple[PredictionRow, ...]


def row_from_record(dataset: str, sample_id: str, record: UtteranceRecord) -> PredictionRow:
    """``outcome: returned`` with the record's status and its ``labels`` as strings.

    A record whose ``labels`` hold a non-finite value gives ``outcome: non_finite``,
    the record's status, and ``probabilities: null``. A non-``ok`` record has
    ``probabilities: null`` (the analyser returns no labels for it). An ``ok`` record
    keeps its vector as returned, even empty or of the wrong length: the archive is
    valid and ``score_row`` fails that row (protocol 4.3).
    """
    labels = record["labels"]
    status = record["status"]
    if labels is not None and not all(math.isfinite(v) for v in labels.values()):
        return _row(dataset, sample_id, "non_finite", status, None, None)
    probabilities = None
    if status == "ok" and labels is not None:
        probabilities = {label: repr(float(value)) for label, value in labels.items()}
    return _row(dataset, sample_id, "returned", status, None, probabilities)


def row_from_exception(dataset: str, sample_id: str, error: BaseException) -> PredictionRow:
    """``outcome: raised``, ``status: null``, ``error`` = the exception's class name only."""
    return _row(dataset, sample_id, "raised", None, type(error).__name__, None)


def _row(
    dataset: str,
    sample_id: str,
    outcome: str,
    status: str | None,
    error: str | None,
    probabilities: dict[str, str] | None,
) -> PredictionRow:
    return cast(
        "PredictionRow",
        {
            "dataset": dataset,
            "sample_id": sample_id,
            "outcome": outcome,
            "status": status,
            "error": error,
            "probabilities": probabilities,
        },
    )


def _key(row: PredictionRow) -> tuple[str, str]:
    return (row["dataset"], row["sample_id"])


def serialise_predictions(archive: PredictionsArchive) -> bytes:
    """Header line, then rows in ``(dataset, sample_id)`` order, each canonical with LF.

    Raises:
        ValueError: Rows out of order, duplicated, or ``header.rows`` differs from the
            row count.
    """
    if archive.header["rows"] != len(archive.rows):
        raise ValueError("header.rows differs from the row count")
    if any(_key(a) >= _key(b) for a, b in itertools.pairwise(archive.rows)):
        raise ValueError("rows are out of order or duplicated")
    return dumps_line(archive.header) + b"".join(dumps_line(row) for row in archive.rows)


def parse_predictions(data: bytes) -> PredictionsArchive:
    """Inverse of ``serialise_predictions``; refuses any byte that would not round-trip.

    Each line is read with ``canonical_json.loads_strict``, validated against the
    schema, and must re-serialise to its own bytes; every probability must pass
    ``canonical_json.check_probability_text``; every ``sample_id`` must pass
    ``identity.parse_sample_id`` with its row's dataset as prefix; ``header.rows`` must
    equal the row count;
    rows are strictly increasing in ``(dataset, sample_id)``.

    Raises:
        RunIntegrityError: ``run_invalid`` for any of the above.
    """
    if not data.endswith(b"\n"):
        raise RunIntegrityError()
    values = [_line(line) for line in data[:-1].split(b"\n")]
    header, rows = values[0], values[1:]
    if not isinstance(header, dict) or "schema" not in header:
        raise RunIntegrityError()
    for row in rows:
        if not isinstance(row, dict) or "schema" in row:
            raise RunIntegrityError()
        try:
            prefix = parse_sample_id(row["sample_id"]).dataset
        except ValueError:
            raise RunIntegrityError() from None
        if prefix != row["dataset"]:
            raise RunIntegrityError()
        probabilities = row["probabilities"]
        for text in probabilities.values() if isinstance(probabilities, dict) else ():
            try:
                check_probability_text(text)
            except ValueError:
                raise RunIntegrityError() from None
    archive = PredictionsArchive(
        header=cast("PredictionsHeader", header),
        rows=tuple(cast("PredictionRow", row) for row in rows),
    )
    try:
        serialise_predictions(archive)
    except ValueError:
        raise RunIntegrityError() from None
    return archive


def _line(line: bytes) -> object:
    """One strict, schema-valid, canonical line."""
    try:
        value = loads_strict(line)
        validate(SCHEMA_PREDICTIONS, value)
        canonical = dumps_line(value) == line + b"\n"
    except (SchemaValidationError, ValueError):
        raise RunIntegrityError() from None
    if not canonical:
        raise RunIntegrityError()
    return value


__all__ = [
    "PredictionsArchive",
    "parse_predictions",
    "row_from_exception",
    "row_from_record",
    "serialise_predictions",
]
