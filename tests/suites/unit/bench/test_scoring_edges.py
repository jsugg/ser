"""Edge cases of protocol 4.3, 7, 8.5 and 9 that the toy example does not reach."""

from __future__ import annotations

from fractions import Fraction

import pytest

from ser._internal.bench import canonical_json
from ser._internal.bench.baselines import chance_values, majority_label
from ser._internal.bench.contracts import PredictionRow
from ser._internal.bench.scoring import RowScore, compute_metrics, score_row, scored_labels, tally

LABELS = ("angry", "happy", "neutral")


@pytest.fixture(autouse=True)
def _probability_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(canonical_json, "parse_probability", Fraction)


def _row(probabilities: dict[str, str] | None, *, status: str = "ok") -> PredictionRow:
    return PredictionRow(
        dataset="synth-alpha",
        sample_id="synth-alpha:s01/take-1.wav",
        outcome="returned",
        status=status,  # type: ignore[typeddict-item]
        error=None,
        probabilities=probabilities,
    )


@pytest.mark.parametrize(
    "probabilities",
    [
        {},
        {"angry": "0.5", "happy": "0.5"},
        {"angry": "0.5", "happy": "0.25", "neutral": "0.25", "sad": "0.0"},
        {"angry": "1.2", "happy": "-0.1", "neutral": "-0.1"},
        {"angry": "0.5", "happy": "0.3", "neutral": "0.1"},
    ],
    ids=["empty", "short", "extra-key", "negative", "sum-off"],
)
def test_an_invalid_vector_is_a_failed_row(probabilities: dict[str, str]) -> None:
    assert score_row("angry", _row(probabilities), LABELS, LABELS) == RowScore(
        "angry", None, None, None
    )


def test_a_sum_within_the_tolerance_is_valid() -> None:
    score = score_row(
        "angry", _row({"angry": "0.5", "happy": "0.3", "neutral": "0.20009"}), LABELS, LABELS
    )
    assert score.prediction == "angry"


def test_argmax_tie_uses_first_label_in_code_point_order() -> None:
    observed = _row({"happy": "0.4", "angry": "0.4", "neutral": "0.2"})
    labels = ("happy", "angry", "neutral")
    assert score_row("angry", observed, labels, labels) == RowScore(
        "angry", "angry", Fraction(2, 5), Fraction(0)
    )


def test_exact_tolerance_boundary_and_out_of_set_mass() -> None:
    score = score_row(
        "angry",
        _row({"angry": "0.24", "happy": "0.16", "neutral": "0.6001"}),
        LABELS,
        ("angry", "happy"),
    )
    assert score == RowScore("angry", "angry", Fraction(3, 5), Fraction(3, 5))
    metrics = compute_metrics(tally([score], ("angry", "happy")), ("angry", "happy"))
    assert metrics is not None
    assert metrics.mean_out_of_set_mass == Fraction(3, 5)
    assert metrics.bins[6].confidence == Fraction(3, 5)


def test_no_mass_on_the_scored_labels_is_a_failed_row() -> None:
    score = score_row(
        "angry",
        _row({"angry": "0.0", "happy": "0.0", "neutral": "1.0"}),
        LABELS,
        ("angry", "happy"),
    )
    assert score.prediction is None


def test_a_label_the_comparator_cannot_predict_counts_as_zero() -> None:
    """O4: rescoring a 3-label comparator on a 4-label ``K*_d``; nothing is invented."""
    observed = _row({"angry": "0.2", "happy": "0.5", "neutral": "0.3"})
    reference = ("angry", "happy", "neutral", "sad")
    score = score_row("sad", observed, LABELS, reference)
    assert score == RowScore("sad", "happy", Fraction(1, 2), Fraction(0))
    assert observed["probabilities"] == {"angry": "0.2", "happy": "0.5", "neutral": "0.3"}


def test_a_status_other_than_ok_is_a_failed_row() -> None:
    observed = _row({"angry": "0.5", "happy": "0.3", "neutral": "0.2"}, status="timeout")
    assert score_row("angry", observed, LABELS, LABELS) == RowScore("angry", None, None, None)


def test_every_row_failed_gives_coverage_zero_and_no_ece() -> None:
    rows = [RowScore("angry", None, None, None), RowScore("happy", None, None, None)]
    metrics = compute_metrics(tally(rows, ("angry", "happy")), ("angry", "happy"))
    assert metrics is not None
    assert (metrics.n_rows, metrics.n_failed, metrics.coverage) == (2, 2, Fraction(0))
    assert (metrics.uar, metrics.macro_f1, metrics.accuracy) == (Fraction(0),) * 3
    assert metrics.ece is None
    assert metrics.mean_out_of_set_mass is None
    assert metrics.confusion == ((0, 0, 1), (0, 0, 1))
    assert all(b.count == 0 and b.accuracy is None for b in metrics.bins)


def test_no_eligible_row_has_no_metrics() -> None:
    assert compute_metrics(tally([], ("angry",)), ("angry",)) is None


def test_scored_labels_drop_labels_without_test_rows_and_outside_the_model() -> None:
    assert scored_labels(
        ("angry", "happy", "sad"), ("angry", "happy", "sad"), ["sad", "angry"]
    ) == (
        "angry",
        "sad",
    )
    assert scored_labels(("angry", "happy", "sad"), ("angry", "sad"), ["sad", "angry"]) == (
        "angry",
        "sad",
    )
    assert scored_labels(("angry", "happy"), ("angry",), ["angry"]) == ("angry",)
    assert scored_labels(("angry", "happy"), ("sad",), ["angry"]) == ()


def test_the_majority_tie_goes_to_the_first_label_in_code_point_order() -> None:
    assert majority_label({"happy": 3, "angry": 3, "neutral": 1}, LABELS) == "angry"
    assert majority_label({"neutral": 2}, LABELS) == "neutral"
    assert majority_label({"angry": 1, "happy": 3, "neutral": 2}, LABELS) == "happy"


def test_chance_on_one_label_is_certainty() -> None:
    values = chance_values({"angry": 5}, ("angry",))
    assert (values.uar, values.accuracy, values.macro_f1) == (Fraction(1),) * 3
