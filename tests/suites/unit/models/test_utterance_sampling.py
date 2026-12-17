"""Tests for corpus/class balanced utterance sampling."""

from __future__ import annotations

import math

import pytest

from ser._internal.models.utterance_sampling import (
    UtteranceSamplingItem,
    select_training_windows,
    utterance_sampling_distribution,
)


def test_distribution_defaults_to_sqrt_corpus_and_instance_uniform_within_corpus() -> None:
    """Default policy avoids n_k^{-3/2} inversion by staying instance-uniform within corpus."""
    items = [
        UtteranceSamplingItem("a:happy:1", "a", "happy", 10),
        UtteranceSamplingItem("a:happy:2", "a", "happy", 20),
        UtteranceSamplingItem("a:sad:1", "a", "sad", 1),
        UtteranceSamplingItem("b:sad:1", "b", "sad", 1),
    ]
    rows = utterance_sampling_distribution(items)
    corpus_a = sum(row.probability for row in rows if row.corpus == "a")
    corpus_b = sum(row.probability for row in rows if row.corpus == "b")
    expected_a = math.sqrt(3) / (math.sqrt(3) + 1)

    assert math.isclose(corpus_a, expected_a)
    assert math.isclose(corpus_b, 1.0 - expected_a)
    by_id = {row.sample_id: row.probability for row in rows}
    assert math.isclose(by_id["a:happy:1"], by_id["a:happy:2"])
    assert math.isclose(by_id["a:happy:1"], by_id["a:sad:1"])
    happy_mass = by_id["a:happy:1"] + by_id["a:happy:2"]
    sad_mass = by_id["a:sad:1"]
    assert math.isclose(happy_mass, 2.0 * sad_mass)


def test_distribution_supports_tempered_sqrt_legacy_inverse_sqrt_and_corpus_caps() -> None:
    """Explicit class weighting modes and corpus_max_share caps behave as specified."""
    items = [UtteranceSamplingItem(f"a:maj:{i}", "a", "maj", 1) for i in range(9)] + [
        UtteranceSamplingItem("a:min:0", "a", "min", 1),
        UtteranceSamplingItem("b:min:0", "b", "min", 1),
    ]
    tempered = utterance_sampling_distribution(items, class_weighting="tempered_sqrt")
    t_maj = sum(r.probability for r in tempered if r.corpus == "a" and r.label == "maj")
    t_min = sum(r.probability for r in tempered if r.corpus == "a" and r.label == "min")
    assert math.isclose(t_maj / t_min, 3.0)

    legacy = utterance_sampling_distribution(items, class_weighting="inverse_sqrt")
    l_maj = sum(r.probability for r in legacy if r.corpus == "a" and r.label == "maj")
    l_min = sum(r.probability for r in legacy if r.corpus == "a" and r.label == "min")
    assert math.isclose(l_min / l_maj, 3.0)

    capped = utterance_sampling_distribution(items, corpus_max_share={"b": 0.10})
    assert math.isclose(sum(r.probability for r in capped if r.corpus == "b"), 0.10)
    assert math.isclose(sum(r.probability for r in capped if r.corpus == "a"), 0.90)

    with pytest.raises(ValueError, match="less than 1.0"):
        utterance_sampling_distribution(items, corpus_max_share={"a": 0.2, "b": 0.2})


def test_training_window_selection_is_bounded_seeded_and_epoch_varying() -> None:
    """Long utterances never materialize an unbounded training-window contribution."""
    first = select_training_windows(
        sample_id="corpus:1", window_count=100, max_windows=4, seed=7, epoch=0
    )
    repeated = select_training_windows(
        sample_id="corpus:1", window_count=100, max_windows=4, seed=7, epoch=0
    )
    next_epoch = select_training_windows(
        sample_id="corpus:1", window_count=100, max_windows=4, seed=7, epoch=1
    )

    assert len(first) == 4
    assert first == repeated
    assert first != next_epoch
