"""Check temperature fitting and dev-set calibration error."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from ser._internal.data import Utterance
from ser._internal.models import fast_training


def test_expected_calibration_error_uses_ten_top_label_bins() -> None:
    probabilities = np.array([[0.6, 0.4], [0.4, 0.6], [0.65, 0.35], [1.0, 0.0]])
    targets = np.array([0, 0, 0, 0])
    assert fast_training.expected_calibration_error(probabilities, targets) == pytest.approx(
        0.75 * abs((0.6 + 0.6 + 0.65) / 3 - 2 / 3)
    )


def test_expected_calibration_error_keeps_scores_just_below_a_bin_edge() -> None:
    below = np.nextafter(0.9, 0.0)
    probabilities = np.array([[below, 1 - below], [0.9, 0.1]])
    assert fast_training.expected_calibration_error(probabilities, np.array([0, 1])) == (
        pytest.approx(0.5)
    )


def test_fit_temperature_reduces_nll_to_known_optimum() -> None:
    logits = np.full((10, 1), 4.0)
    targets = np.array([1] * 8 + [0] * 2)

    def probabilities(temperature: float) -> np.ndarray:
        positive = 1 / (1 + np.exp(-logits[:, 0] / temperature))
        return np.column_stack((1 - positive, positive))

    fit = fast_training.fit_temperature(probabilities, targets)
    assert fit.temperature == pytest.approx(4.0 / np.log(4.0), rel=1e-5)
    np.testing.assert_allclose(probabilities(fit.temperature)[0], [0.2, 0.8], atol=1e-6)
    pre_nll = -np.log(probabilities(1.0)[np.arange(10), targets]).mean()
    post_nll = -np.log(probabilities(fit.temperature)[np.arange(10), targets]).mean()
    assert post_nll < pre_nll
    assert fit.pre_ece == pytest.approx(0.1820137900379084)
    assert fit.post_ece == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("labels", [[], ["happy", "sad"] * 4, ["happy"] * 10])
def test_unusable_dev_skips_before_opening_audio(
    labels: list[str],
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SER_FAST_CALIBRATE", raising=False)
    samples = [
        Utterance(1, str(index), "generated", tmp_path / "missing.wav", label)
        for index, label in enumerate(labels)
    ]
    assert not fast_training._calibration_dev(
        samples, train_labels=["happy", "sad"], logger=logging.getLogger(__name__)
    )
    assert "at least 10 dev utterances and two classes" in caplog.text
