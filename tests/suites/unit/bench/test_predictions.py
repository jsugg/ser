"""The predictions archive ``ser.bench.predictions/v1`` (ADR 0003, decision 5)."""

from __future__ import annotations

import math
import typing

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench import _toy as toy

from ser._internal.bench.contracts import PredictionsHeader
from ser._internal.bench.errors import RunIntegrityError
from ser._internal.bench.predictions import (
    PredictionsArchive,
    parse_predictions,
    row_from_exception,
    row_from_record,
    serialise_predictions,
)
from ser.api import UtteranceRecord, UtteranceStatus

SAMPLE = "synth-alpha:s01/take-1.wav"

STATUSES: tuple[str, ...] = typing.get_args(UtteranceStatus.__value__)


def _record(status: str, labels: dict[str, float] | None) -> UtteranceRecord:
    return {
        "schema_version": "ser.utterance/v2",
        "ser_version": "0.0.0",
        "model_id": "synth-candidate",
        "model_sha256": "0" * 64,
        "label_set_id": "synth-4-v1",
        "labels": labels,
        "top_label": max(labels, key=lambda k: labels[k]) if labels else None,
        "confidence": max(labels.values()) if labels else None,
        "frames": None,
        "dimensions": None,
        "audio": {"duration_s": 0.5, "input_sample_rate_hz": 16000},
        "status": status,  # type: ignore[typeddict-item]
        "timing_ms": {"features": 3, "predict": 4},
        "confidence_floor": None,
        "proven_language_set_id": None,
    }


def test_a_returned_vector_is_kept_as_repr_strings() -> None:
    labels = {"angry": 0.1 + 0.2, "happy": 0.5, "neutral": 0.1, "sad": 0.09999999999999996}
    row = row_from_record("synth-alpha", SAMPLE, _record("ok", labels))
    assert row == {
        "dataset": "synth-alpha",
        "sample_id": SAMPLE,
        "outcome": "returned",
        "status": "ok",
        "error": None,
        "probabilities": {k: repr(v) for k, v in labels.items()},
    }


@pytest.mark.parametrize("status", [s for s in STATUSES if s != "ok"])
def test_a_non_ok_status_has_null_probabilities(status: str) -> None:
    row = row_from_record("synth-alpha", SAMPLE, _record(status, None))
    assert (row["outcome"], row["status"], row["error"], row["probabilities"]) == (
        "returned",
        status,
        None,
        None,
    )


@pytest.mark.parametrize("status", ["language_unproven", "low_confidence"])
def test_a_reading_policy_refusal_archives_no_scores(status: str) -> None:
    record = _record(status, None)
    record["unaccepted_model_output"] = {
        "scores": {"angry": 0.7, "happy": 0.1, "neutral": 0.1, "sad": 0.1},
        "confidence": 0.7,
        "language": None,
    }
    row = row_from_record("synth-alpha", SAMPLE, record)
    assert (row["outcome"], row["status"], row["error"], row["probabilities"]) == (
        "returned",
        status,
        None,
        None,
    )


def test_a_non_finite_vector_is_archived_without_values() -> None:
    labels = {"angry": math.nan, "happy": 0.5, "neutral": 0.25, "sad": 0.25}
    row = row_from_record("synth-alpha", SAMPLE, _record("ok", labels))
    assert (row["outcome"], row["status"], row["error"], row["probabilities"]) == (
        "non_finite",
        "ok",
        None,
        None,
    )


def test_an_exception_keeps_only_its_class_name() -> None:
    row = row_from_exception("synth-alpha", SAMPLE, TimeoutError("/private/path took too long"))
    assert row == {
        "dataset": "synth-alpha",
        "sample_id": SAMPLE,
        "outcome": "raised",
        "status": None,
        "error": "TimeoutError",
        "probabilities": None,
    }


def _toy_rows() -> list[dict[str, object]]:
    """Protocol 12's rows with ids in the grammar of 2.1: section 12 departs from it."""
    rows = toy.prediction_rows()
    for row in rows:
        speaker, take = str(row["sample_id"]).removeprefix("toy-").split("-")
        row["sample_id"] = f"toy:{speaker}/{take}.wav"
    return rows


def _toy_archive() -> PredictionsArchive:
    header: PredictionsHeader = {
        "schema": "ser.bench.predictions/v1",
        "configuration": "model",
        "bundle_id": "toy-v1",
        "manifest_sha256": "1" * 64,
        "split_ledger_sha256": toy.LEDGER_SHA256,
        "model": {
            "artifact_sha256": "2" * 64,
            "model_id": "toy-model",
            "label_set_id": toy.LABEL_SET_ID,
            "labels": list(toy.LABELS),
            "profile": "medium",
            "public_label_set_id": toy.LABEL_SET_ID,
        },
        "input_rate": "16k",
        "call": synth.CALL,  # type: ignore[typeddict-item]
        "timeout_seconds": 120,
        "code": _runs.CODE,
        "rows": 20,
    }
    return PredictionsArchive(header=header, rows=tuple(_toy_rows()))  # type: ignore[arg-type]


def test_an_archive_is_canonical_lines_and_round_trips() -> None:
    archive = _toy_archive()
    data = serialise_predictions(archive)
    lines = data.splitlines(keepends=True)
    assert len(lines) == 21
    assert lines[0] == toy.dumps_line(archive.header)
    assert lines[1:] == [toy.dumps_line(r) for r in _toy_rows()]
    assert parse_predictions(data) == archive


def test_rows_out_of_order_are_not_serialised() -> None:
    archive = _toy_archive()
    with pytest.raises(ValueError):
        serialise_predictions(PredictionsArchive(archive.header, tuple(reversed(archive.rows))))


def test_a_non_canonical_archive_is_refused() -> None:
    data = serialise_predictions(_toy_archive())
    assert parse_predictions(data) == _toy_archive()
    with pytest.raises(RunIntegrityError):
        parse_predictions(data.replace(b'"outcome":', b'"outcome": '))


def test_an_ok_row_with_a_wrong_length_vector_is_archived_as_returned() -> None:
    row = row_from_record("synth-alpha", SAMPLE, _record("ok", {}))
    assert (row["outcome"], row["status"], row["probabilities"]) == ("returned", "ok", {})
    archive = _toy_archive()
    rows = list(archive.rows)
    rows[0] = {**rows[0], "probabilities": {}}
    edited = PredictionsArchive(archive.header, tuple(rows))
    assert parse_predictions(serialise_predictions(edited)) == edited


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b'"timeout_seconds":120', b'"timeout_seconds":NaN'),
        (b'"rows":20', b'"rows":19'),
        (b'"0.95"', b'"0.95000000000000001"'),
        (b'"outcome":"returned"', b'"outcome":"returned","outcome":"returned"'),
    ],
    ids=["nan-timeout", "row-count", "probability-repr", "duplicate-key"],
)
def test_a_malformed_archive_is_refused(old: bytes, new: bytes) -> None:
    data = serialise_predictions(_toy_archive())
    assert parse_predictions(data) == _toy_archive()
    assert old in data
    with pytest.raises(RunIntegrityError):
        parse_predictions(data.replace(old, new, 1))


@pytest.mark.parametrize(
    ("dataset", "sample_id"),
    [
        ("toy", "toy:./file.wav"),
        ("toy", "toy:/file.wav"),
        ("toy", "toy:é.wav"),
        ("toy", "other:s1/01.wav"),
    ],
    ids=["dot-component", "absolute-path", "not-nfc", "prefix-of-another-dataset"],
)
def test_a_row_id_outside_the_sample_id_grammar_is_refused(dataset: str, sample_id: str) -> None:
    archive = _toy_archive()
    first = archive.rows[0]
    baseline = PredictionsArchive({**archive.header, "rows": 1}, (first,))
    data = serialise_predictions(baseline)
    assert parse_predictions(data) == baseline
    row = {**first, "dataset": dataset, "sample_id": sample_id}
    with pytest.raises(RunIntegrityError):
        parse_predictions(serialise_predictions(PredictionsArchive(baseline.header, (row,))))  # type: ignore[arg-type]
