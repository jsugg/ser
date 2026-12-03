"""U2: a 16 kHz mono WAV path and an in-memory array are both accepted; 8, 16, 44.1
and 48 kHz versions of the same clip give the same top label and probabilities
within 0.05. Other channel counts are converted inside SER too (plan section 2.2): a
stereo file scores as the mean of its two channels, each a different signal.
At every rate the record gives the source's duration and frames that cover it. A valid
clip is scored under each language hint, ``en``, ``es``, ``pt`` and none."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from tests.suites.contract._audio import noise, write_wav
from tests.suites.contract._support import (
    assert_different_scores,
    expected_frames,
    frame_spans,
    samples_of,
    without_timing,
)
from tests.suites.contract.conftest import ContractModel, Served

from ser.api import AnalysisConfig, LanguageHint, UtteranceRecord

PROBABILITY_TOLERANCE = 0.05
CLIP_S = 2.0


def _highest(labels: Mapping[str, float]) -> str:
    return min(labels, key=lambda name: (-labels[name], name))


def test_medium_stand_in_distinguishes_tone_and_noise(generated_medium: ContractModel) -> None:
    with generated_medium.load(AnalysisConfig(isolation="inline")) as analyzer:
        first = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)
        second = analyzer.analyze(noise(1.0), sample_rate_hz=16_000)

    assert first["status"] == second["status"] == "ok"
    labels, other = first["labels"], second["labels"]
    assert labels is not None and other is not None
    assert max(abs(labels[name] - other[name]) for name in labels) > PROBABILITY_TOLERANCE
    assert first["top_label"] != second["top_label"]


def test_a_wav_path_and_an_array_are_both_accepted(contract_served: Served, tmp_path: Path) -> None:
    samples = samples_of(1.0)
    float_wav = write_wav(tmp_path / "clip.wav", samples)
    pcm_wav = write_wav(tmp_path / "clip-pcm16.wav", samples, subtype="PCM_16")
    right = noise(1.0)
    stereo_wav = write_wav(tmp_path / "clip-stereo.wav", np.stack([samples, right], axis=1))
    downmix = (samples + right) / np.float32(2)

    from_array = contract_served.analyzer.analyze(samples, sample_rate_hz=16_000)
    from_path = contract_served.analyzer.analyze(float_wav)
    from_str = contract_served.analyzer.analyze(str(float_wav))
    from_pcm = contract_served.analyzer.analyze(pcm_wav)
    from_stereo = contract_served.analyzer.analyze(stereo_wav)
    from_downmix = contract_served.analyzer.analyze(downmix, sample_rate_hz=16_000)

    records = (from_array, from_path, from_str, from_pcm, from_stereo)
    assert [r["status"] for r in records] == ["ok"] * 5
    assert without_timing(from_path) == without_timing(from_array)
    assert without_timing(from_str) == without_timing(from_array)
    assert without_timing(from_stereo) == without_timing(from_downmix)
    assert from_stereo["labels"] != from_array["labels"]
    assert from_pcm["top_label"] == from_array["top_label"]
    pcm_labels, array_labels = from_pcm["labels"], from_array["labels"]
    assert pcm_labels is not None and array_labels is not None
    assert max(abs(pcm_labels[k] - array_labels[k]) for k in array_labels) <= PROBABILITY_TOLERANCE


@pytest.mark.parametrize("language", ["en", "es", "pt", None])
def test_a_valid_clip_is_scored_under_every_language_hint(
    contract_served: Served, tmp_path: Path, language: LanguageHint | None
) -> None:
    samples = samples_of(1.0)
    wav = write_wav(tmp_path / "clip.wav", samples)

    records = [
        contract_served.analyzer.analyze(samples, sample_rate_hz=16_000, language=language),
        contract_served.analyzer.analyze(wav, language=language),
    ]

    assert [record["status"] for record in records] == ["ok", "ok"]
    assert without_timing(records[0]) == without_timing(records[1])
    different = contract_served.analyzer.analyze(
        noise(1.0), sample_rate_hz=16_000, language=language
    )
    assert_different_scores(records[0], different)


@pytest.mark.parametrize("source", ["array", "wav"])
def test_every_rate_gives_the_same_top_label_and_scores(
    contract_served: Served, tmp_path: Path, source: str
) -> None:
    def analyze(rate: int) -> UtteranceRecord:
        samples = samples_of(CLIP_S, sample_rate_hz=rate)
        if source == "array":
            record = contract_served.analyzer.analyze(samples, sample_rate_hz=rate)
        else:
            path = write_wav(tmp_path / f"clip-{rate}.wav", samples, sample_rate_hz=rate)
            record = contract_served.analyzer.analyze(path)
        assert record["status"] == "ok", rate
        assert record["audio"] == {"duration_s": CLIP_S, "input_sample_rate_hz": rate}
        analyzer = contract_served.analyzer
        expected = (
            expected_frames(CLIP_S)
            if analyzer.model_manifest.identity.profile == "fast"
            else [(0.0, 1.0), (1.0, 2.0)]
        )
        assert frame_spans(record) == expected, rate
        return record

    reference = analyze(16_000)
    reference_labels = reference["labels"]
    assert reference_labels is not None
    assert reference["top_label"] == _highest(reference_labels)
    analyzer = contract_served.analyzer
    different = noise(CLIP_S)
    if source == "array":
        distinct = analyzer.analyze(different, sample_rate_hz=16_000)
    else:
        distinct = analyzer.analyze(write_wav(tmp_path / "different.wav", different))
    assert_different_scores(reference, distinct)
    for rate in (8_000, 44_100, 48_000):
        record = analyze(rate)
        labels = record["labels"]
        assert labels is not None
        assert record["top_label"] == reference["top_label"], rate
        assert record["top_label"] == _highest(labels), rate
        assert max(abs(labels[k] - reference_labels[k]) for k in reference_labels) <= (
            PROBABILITY_TOLERANCE
        ), rate
