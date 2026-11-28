"""U2: a 16 kHz mono WAV path and an in-memory array are both accepted; 8, 16, 44.1
and 48 kHz versions of the same clip give the same top label and probabilities
within 0.05. Other channel counts are converted inside SER too (plan section 2.2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.suites.contract._support import samples_of, without_timing
from tests.suites.contract.conftest import Served
from tests.suites.unit.analysis._stand_ins import write_wav

PROBABILITY_TOLERANCE = 0.05


def test_a_wav_path_and_an_array_are_both_accepted(served: Served, tmp_path: Path) -> None:
    samples = samples_of(1.0)
    float_wav = write_wav(tmp_path / "clip.wav", samples)
    pcm_wav = write_wav(tmp_path / "clip-pcm16.wav", samples, subtype="PCM_16")
    stereo_wav = write_wav(tmp_path / "clip-stereo.wav", np.stack([samples, samples], axis=1))

    from_array = served.analyzer.analyze(samples, sample_rate_hz=16_000)
    from_path = served.analyzer.analyze(float_wav)
    from_str = served.analyzer.analyze(str(float_wav))
    from_pcm = served.analyzer.analyze(pcm_wav)
    from_stereo = served.analyzer.analyze(stereo_wav)

    records = (from_array, from_path, from_str, from_pcm, from_stereo)
    assert [r["status"] for r in records] == ["ok"] * 5
    assert without_timing(from_path) == without_timing(from_array)
    assert without_timing(from_str) == without_timing(from_array)
    assert without_timing(from_stereo) == without_timing(from_array)
    assert from_pcm["top_label"] == from_array["top_label"]
    pcm_labels, array_labels = from_pcm["labels"], from_array["labels"]
    assert pcm_labels is not None and array_labels is not None
    assert max(abs(pcm_labels[k] - array_labels[k]) for k in array_labels) <= PROBABILITY_TOLERANCE


@pytest.mark.parametrize("source", ["array", "wav"])
def test_every_rate_gives_the_same_scores(served: Served, tmp_path: Path, source: str) -> None:
    def analyze(rate: int) -> dict[str, float]:
        samples = samples_of(2.0, sample_rate_hz=rate)
        if source == "array":
            record = served.analyzer.analyze(samples, sample_rate_hz=rate)
        else:
            path = write_wav(tmp_path / f"clip-{rate}.wav", samples, sample_rate_hz=rate)
            record = served.analyzer.analyze(path)
        assert record["status"] == "ok"
        assert record["audio"]["input_sample_rate_hz"] == rate
        assert record["labels"] is not None
        return record["labels"]

    reference = analyze(16_000)
    top = max(reference, key=lambda label: reference[label])
    for rate in (8_000, 44_100, 48_000):
        labels = analyze(rate)
        assert max(labels, key=lambda label: labels[label]) == top, rate
        assert max(abs(labels[k] - reference[k]) for k in reference) <= PROBABILITY_TOLERANCE, rate
