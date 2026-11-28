"""The predictions archive ``ser.bench.predictions/v1``: one JSON Lines file per configuration.

Line 1 is the header; then one line per ledger row with ``split == "test"`` and a
non-null ``label``, of every dataset, sorted by ``(dataset, sample_id)``. The set of rows
observed does not depend on the model's label set. Every line is ``canonical_json.dumps_line``. Probabilities are
``repr(float)`` strings keyed by label, exactly as the analyser returned them, so the
archive alone reproduces every argmax, confidence and bin (protocol 11).
"""

from __future__ import annotations

from dataclasses import dataclass

from ser._internal.bench.contracts import PredictionRow, PredictionsHeader
from ser._internal.bench.errors import NOT_IMPLEMENTED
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
    raise NotImplementedError(NOT_IMPLEMENTED)


def row_from_exception(dataset: str, sample_id: str, error: BaseException) -> PredictionRow:
    """``outcome: raised``, ``status: null``, ``error`` = the exception's class name only."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def serialise_predictions(archive: PredictionsArchive) -> bytes:
    """Header line, then rows in ``(dataset, sample_id)`` order, each canonical with LF.

    Raises:
        ValueError: Rows out of order, duplicated, or ``header.rows`` differs from the
            row count.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def parse_predictions(data: bytes) -> PredictionsArchive:
    """Inverse of ``serialise_predictions``; refuses any byte that would not round-trip.

    Each line is read with ``canonical_json.loads_strict``, validated against the
    schema, and must re-serialise to its own bytes; every probability must pass
    ``canonical_json.check_probability_text``; ``header.rows`` must equal the row count;
    rows are strictly increasing in ``(dataset, sample_id)``.

    Raises:
        RunIntegrityError: ``run_invalid`` for any of the above.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "PredictionsArchive",
    "parse_predictions",
    "row_from_exception",
    "row_from_record",
    "serialise_predictions",
]
