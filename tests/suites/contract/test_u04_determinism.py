"""U4: the same file twice gives identical output, timing fields excluded.

ADR 0001 (D14, determinism): for the same input, model, SER version and thread
configuration the record is identical apart from ``timing_ms``. Across thread
configurations every corresponding score (utterance labels, confidence, frame
labels) differs by at most 1e-6, for every pair of configurations, and every other
field but ``timing_ms`` and ``top_label`` is identical; the top label is the
reference record's whenever its highest score leads the runner-up by more than
2e-6, and at or below that margin each record's top label is its own highest score.
The reference here is the one-thread worker.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from tests.suites.contract._audio import mix, noise, tone, voiced, write_wav
from tests.suites.contract._support import (
    assert_different_scores,
    assert_scored_record,
    proven_language,
    record_scores,
    record_top_label,
    without_timing,
)
from tests.suites.contract.conftest import Served

from ser.api import UtteranceRecord

SCORE_TOLERANCE = 1e-6
WINNER_MARGIN = 2e-6
NEAR_TIE_SHA256 = "77e5cbea9545fddc78303a050f01243f6fd4999bc5caf881ac846ad0cf5d675c"


def near_tie() -> NDArray[np.float32]:
    """0.9 s on which the seed-0 stand-in's two best labels differ by about 2.5e-8.

    Found by bisecting a noise-to-voice mix; with this model and this machine's
    OpenBLAS the winner changes at four threads.
    """
    weight = float.fromhex("0x1.e4bf286000000p-2")
    samples = mix(noise(0.9, seed=102), voiced(0.9, seed=102), weight)
    assert hashlib.sha256(np.ascontiguousarray(samples).tobytes()).hexdigest() == NEAR_TIE_SHA256
    return samples


def _scores(record: UtteranceRecord) -> dict[str, float]:
    if record["status"] == "ok":
        labels, frames = record["labels"], record["frames"]
        assert labels is not None and frames is not None and record["confidence"] is not None
        scores = {f"labels.{name}": value for name, value in labels.items()}
        scores["confidence"] = record["confidence"]
        for index, frame in enumerate(frames):
            scores |= {f"frames[{index}].{name}": value for name, value in frame["labels"].items()}
        return scores
    withheld = record.get("unaccepted_model_output")
    assert withheld is not None, record
    scores = {f"labels.{name}": value for name, value in withheld["scores"].items()}
    scores["confidence"] = withheld["confidence"]
    return scores


def _without_scores(record: UtteranceRecord) -> dict[str, object]:
    """Everything but ``timing_ms``, ``top_label`` and the score values; label names stay."""
    rest = without_timing(record)
    if record["status"] == "ok":
        labels, frames = record["labels"], record["frames"]
        assert labels is not None and frames is not None
        rest.update(labels=sorted(labels), confidence=None, top_label=None)
        rest["frames"] = [{**frame, "labels": sorted(frame["labels"])} for frame in frames]
        return rest
    withheld = record.get("unaccepted_model_output")
    assert withheld is not None, record
    rest["unaccepted_model_output"] = {
        **withheld,
        "scores": sorted(withheld["scores"]),
        "confidence": None,
    }
    return rest


def _highest(labels: Mapping[str, float]) -> str:
    return min(labels, key=lambda name: (-labels[name], name))


def _lead(labels: Mapping[str, float]) -> float:
    first, second = sorted(labels.values(), reverse=True)[:2]
    return first - second


def _records_by_thread_count(served: Served, wav: Path) -> dict[int, UtteranceRecord]:
    manifest = served.analyzer.model_manifest
    language = proven_language(manifest)
    records: dict[int, UtteranceRecord] = {}
    for threads, analyzer in (
        (1, served.background("one-thread")[0]),
        (2, served.analyzer),
        (4, served.background("four-threads")[0]),
    ):
        first = analyzer.analyze(wav, language=language)
        again = analyzer.analyze(wav, language=language)
        assert_scored_record(first, manifest, language=language)
        assert without_timing(first) == without_timing(again), threads
        records[threads] = first
    return records


def _assert_agree_across_thread_counts(records: dict[int, UtteranceRecord]) -> None:
    for threads, record in records.items():
        assert _without_scores(record) == _without_scores(records[1]), threads
        if record["status"] == "ok":
            labels = record["labels"]
            assert labels is not None and record["top_label"] == _highest(labels), threads
    for (one, first), (other, second) in itertools.combinations(records.items(), 2):
        scores, others = _scores(first), _scores(second)
        assert scores.keys() == others.keys(), (one, other)
        apart = {key: abs(scores[key] - others[key]) for key in scores}
        beyond = {key: gap for key, gap in apart.items() if not gap <= SCORE_TOLERANCE}
        assert beyond == {}, (one, other)


def test_the_same_file_twice_gives_the_same_record(contract_served: Served, tmp_path: Path) -> None:
    served = contract_served
    manifest = served.analyzer.model_manifest
    language = proven_language(manifest)
    samples = noise(2.0, seed=4)
    wav = write_wav(tmp_path / "noise.wav", samples)

    first = served.analyzer.analyze(wav, language=language)
    second = served.analyzer.analyze(wav, language=language)
    third = served.analyzer.analyze(samples, sample_rate_hz=16_000, language=language)

    assert_scored_record(first, manifest, language=language)
    assert without_timing(first) == without_timing(second) == without_timing(third)
    different = served.analyzer.analyze(write_wav(wav, tone(2.0)), language=language)
    assert_different_scores(first, different, manifest)


def test_another_worker_with_the_same_configuration_gives_the_same_record(
    contract_served: Served, tmp_path: Path
) -> None:
    served = contract_served
    manifest = served.analyzer.model_manifest
    language = proven_language(manifest)
    wav = write_wav(tmp_path / "noise.wav", noise(2.0, seed=5))

    first = served.analyzer.analyze(wav, language=language)
    other = served.background("two-threads")[0]
    second = other.analyze(wav, language=language)

    assert_scored_record(first, manifest, language=language)
    assert without_timing(first) == without_timing(second)
    wav = write_wav(tmp_path / "tone.wav", tone(2.0))
    different = served.analyzer.analyze(wav, language=language)
    assert without_timing(different) == without_timing(other.analyze(wav, language=language))
    assert_different_scores(first, different, manifest)


def test_a_clear_winner_is_the_same_at_one_two_and_four_threads(
    contract_served: Served, tmp_path: Path
) -> None:
    manifest = contract_served.analyzer.model_manifest
    records = _records_by_thread_count(
        contract_served, write_wav(tmp_path / "clear.wav", noise(2.0, seed=5))
    )

    reference_labels = record_scores(records[1])
    assert _lead(reference_labels) > WINNER_MARGIN, "this input must have a clear winner"
    _assert_agree_across_thread_counts(records)
    assert {record_top_label(record) for record in records.values()} == {
        record_top_label(records[1])
    }
    different = _records_by_thread_count(
        contract_served, write_wav(tmp_path / "tone.wav", tone(2.0))
    )
    _assert_agree_across_thread_counts(different)
    assert_different_scores(records[1], different[1], manifest)


def test_inside_the_tie_band_each_record_names_its_own_highest_score(
    served: Served, tmp_path: Path
) -> None:
    records = _records_by_thread_count(served, write_wav(tmp_path / "tie.wav", near_tie()))

    reference_labels = records[1]["labels"]
    assert reference_labels is not None
    assert _lead(reference_labels) <= WINNER_MARGIN, "this input must lie inside the tie band"
    _assert_agree_across_thread_counts(records)
    print("U4 near tie: top label at 1, 2, 4 threads", [r["top_label"] for r in records.values()])
