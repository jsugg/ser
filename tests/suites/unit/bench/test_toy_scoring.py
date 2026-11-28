"""Every number of protocol section 12, through the scoring, baseline and bootstrap stubs."""

from __future__ import annotations

import hashlib
from fractions import Fraction

import numpy as np
import pytest
from tests.suites.unit.bench import _toy as toy
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench import canonical_json
from ser._internal.bench.baselines import chance_values, majority_label, majority_rows
from ser._internal.bench.bootstrap import (
    bootstrap_seed,
    draw_indices,
    interval,
    linear_percentile,
)
from ser._internal.bench.canonical_json import format_decimal
from ser._internal.bench.contracts import PredictionRow
from ser._internal.bench.identity import (
    generated_split_counts,
    generated_split_order,
    serialise_split_ledger,
)
from ser._internal.bench.scoring import (
    RowScore,
    Tally,
    compute_metrics,
    ece_bin,
    score_row,
    scored_labels,
    tally,
)


@pytest.fixture(autouse=True)
def _probability_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(canonical_json, "parse_probability", Fraction)


def _observations() -> list[PredictionRow]:
    rows: list[PredictionRow] = []
    for raw in toy.prediction_rows():
        rows.append(
            PredictionRow(
                dataset="toy",
                sample_id=str(raw["sample_id"]),
                outcome="raised" if raw["probabilities"] is None else "returned",
                status=None if raw["probabilities"] is None else "ok",
                error="AnalysisModelError" if raw["probabilities"] is None else None,
                probabilities=raw["probabilities"],  # type: ignore[typeddict-item]
            )
        )
    return rows


def _scores() -> list[tuple[str, RowScore]]:
    labels = list(toy.LABELS)
    return [
        (speaker, score_row(true, observed, labels, labels))
        for (_, speaker, true, _), observed in zip(toy.ROWS, _observations(), strict=True)
    ]


def _tally_by_speaker() -> dict[str, Tally]:
    scores = _scores()
    return {s: tally([r for spk, r in scores if spk == s], toy.LABELS) for s in toy.SPEAKERS}


def test_scored_labels_are_the_toy_label_set() -> None:
    assert scored_labels(toy.LABELS, toy.LABELS, [t for _, _, t, _ in toy.ROWS]) == toy.LABELS


def test_each_row_is_scored_as_in_12_1() -> None:
    for (sample_id, _, true, _), (_, score) in zip(toy.ROWS, _scores(), strict=True):
        assert score.true_label == true
        if sample_id == toy.FAILED_SAMPLE_ID:
            assert (score.prediction, score.confidence) == (None, None)
            continue
        prediction, confidence, bin_index = toy.PREDICTED[sample_id]
        assert (score.prediction, score.confidence) == (prediction, confidence)
        assert ece_bin(confidence) == bin_index
        assert score.out_of_set_mass == 0


def test_confidence_point_six_lands_in_bin_seven() -> None:
    assert ece_bin(Fraction("0.6")) == 7
    assert ece_bin(Fraction(1)) == 10
    assert ece_bin(Fraction(0)) == 1


def test_model_metrics_match_12_2_and_12_3() -> None:
    total = tally([s for _, s in _scores()], toy.LABELS)
    metrics = compute_metrics(total, toy.LABELS)
    assert metrics is not None
    assert metrics.confusion == toy.CONFUSION
    assert {c.label: c.support for c in metrics.per_class} == toy.SUPPORTS
    assert {c.label: c.recall for c in metrics.per_class} == toy.RECALL
    assert {c.label: c.precision for c in metrics.per_class} == toy.PRECISION
    assert {c.label: c.f1 for c in metrics.per_class} == toy.F1
    assert (metrics.uar, metrics.macro_f1, metrics.accuracy) == (
        toy.UAR,
        toy.MACRO_F1,
        toy.ACCURACY,
    )
    assert (metrics.n_rows, metrics.n_failed, metrics.coverage) == (
        toy.N_ROWS,
        toy.N_FAILED,
        toy.COVERAGE,
    )
    assert metrics.mean_out_of_set_mass == 0
    assert metrics.ece == toy.ECE
    by_bin = {b.bin: b for b in metrics.bins}
    assert sorted(by_bin) == list(range(1, 11))
    for index in range(1, 11):
        if index in toy.BINS:
            count, correct, confidence = toy.BINS[index]
            assert (by_bin[index].count, by_bin[index].accuracy, by_bin[index].confidence) == (
                count,
                Fraction(correct, count),
                confidence,
            )
        else:
            assert (by_bin[index].count, by_bin[index].accuracy, by_bin[index].confidence) == (
                0,
                None,
                None,
            )


@PENDING
def test_model_metrics_print_as_the_protocol_decimals() -> None:
    assert [
        format_decimal(v) for v in (toy.UAR, toy.MACRO_F1, toy.ACCURACY, toy.ECE, toy.COVERAGE)
    ] == [
        "0.694444",
        "0.714646",
        "0.700000",
        "0.052632",
        "0.950000",
    ]
    assert format_decimal(toy.F1["neutral"]) == "0.727273"
    assert format_decimal(toy.CHANCE_MACRO_F1) == "0.331738"
    assert format_decimal(toy.MAJORITY_MACRO_F1) == "0.190476"
    assert format_decimal(toy.HAND_DRAW_UAR) == "0.748810"


def test_chance_baseline_matches_12_4() -> None:
    chance = chance_values(toy.SUPPORTS, toy.LABELS)
    assert (chance.uar, chance.accuracy, chance.macro_f1) == (
        toy.CHANCE_UAR,
        toy.CHANCE_ACCURACY,
        toy.CHANCE_MACRO_F1,
    )


def test_majority_baseline_matches_12_4() -> None:
    label = majority_label(toy.SUPPORTS, toy.LABELS)
    assert label == toy.MAJORITY_LABEL
    rows = majority_rows([t for _, _, t, _ in toy.ROWS], label)
    assert all(r.confidence == 1 and r.prediction == "angry" for r in rows)
    metrics = compute_metrics(tally(rows, toy.LABELS), toy.LABELS)
    assert metrics is not None
    assert (metrics.uar, metrics.macro_f1, metrics.accuracy, metrics.ece, metrics.coverage) == (
        toy.MAJORITY_UAR,
        toy.MAJORITY_MACRO_F1,
        toy.MAJORITY_ACCURACY,
        toy.MAJORITY_ECE,
        toy.MAJORITY_COVERAGE,
    )


def test_the_hand_drawn_resample_of_12_5() -> None:
    by_speaker = _tally_by_speaker()
    draw = by_speaker[toy.HAND_DRAW[0]]
    for speaker in toy.HAND_DRAW[1:]:
        draw = draw + by_speaker[speaker]
    metrics = compute_metrics(draw, toy.LABELS)
    assert metrics is not None
    assert {c.label: c.recall for c in metrics.per_class} == toy.HAND_DRAW_RECALL
    assert metrics.uar == toy.HAND_DRAW_UAR


def test_an_absent_true_label_leaves_uar_and_k() -> None:
    rows = [
        RowScore("angry", "angry", Fraction(9, 10), Fraction(0)),
        RowScore("angry", "happy", Fraction(7, 10), Fraction(0)),
    ]
    metrics = compute_metrics(tally(rows, ("angry", "happy")), ("angry", "happy"))
    assert metrics is not None
    assert metrics.uar == Fraction(1, 2)
    assert [c.label for c in metrics.per_class] == ["angry"]


def test_seed_and_interpolation_points_of_12_5() -> None:
    assert bootstrap_seed("toy") == toy.SEED
    indices = draw_indices("toy", 4)
    rng = np.random.Generator(np.random.PCG64(toy.SEED))
    expected = np.stack([rng.integers(0, 4, size=4, dtype=np.int64) for _ in range(10_000)])
    assert indices.dtype == np.int64
    assert np.array_equal(indices, expected)
    values = [Fraction(i) for i in range(10_000)]
    assert linear_percentile(values, Fraction(1, 40)) == toy.H_LOWER
    assert linear_percentile(values, Fraction(39, 40)) == toy.H_UPPER
    assert interval([*values[:-1], None]) is None


@PENDING
def test_ledger_digest_of_12_6() -> None:
    data = serialise_split_ledger(toy.ledger_entries())  # type: ignore[arg-type]
    assert data.startswith(toy.FIRST_LEDGER_LINE.encode())
    assert len(data) == toy.LEDGER_BYTES
    assert hashlib.sha256(data).hexdigest() == toy.LEDGER_SHA256


@PENDING
def test_generated_split_of_12_6_and_5_3() -> None:
    assert generated_split_order("toy", ["S1", "S2", "S3", "S4"]) == toy.SPLIT_ORDER
    for group, digest in toy.SPLIT_HASHES.items():
        assert hashlib.sha256(f"17:toy:{group}".encode()).hexdigest() == digest
    counts = generated_split_counts(4)
    assert (counts.train, counts.dev, counts.test) == (2, 1, 1)
    assert [(c.train, c.dev, c.test) for c in map(generated_split_counts, (24, 91))] == [
        (14, 5, 5),
        (55, 18, 18),
    ]
