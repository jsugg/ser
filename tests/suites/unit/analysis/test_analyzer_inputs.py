"""Input forms, and the one canonical conversion every input goes through."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.suites.unit.analysis import _scripted_backend
from tests.suites.unit.analysis._contract import (
    INLINE,
    UNHURRIED,
    assert_valid_record,
    load_artifact,
    load_baseline,
    without_timing,
)
from tests.suites.unit.analysis._scripted_backend import CALLS, CENTROID_LABELS, LANGUAGE_LABELS
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, sine, tone, write_wav
from tests.suites.unit.analysis._synthetic_artifacts import SyntheticSafeFormat, write_artifact

import ser._internal.analysis.artifact as artifact_module
import ser._internal.analysis.backend as backend_module
from ser._internal.utils.audio_utils import CanonicalAudio
from ser.api import AnalysisConfig, AnalysisUsageError, LanguageHint, UtteranceAnalyzer
from ser.runtime.contracts import AnalysisIsolation


def _centroid_model(tmp_path: Path, config: AnalysisConfig | None = None) -> UtteranceAnalyzer:
    path = write_artifact(
        tmp_path / "centroid.ser", script={"mode": "centroid"}, labels=CENTROID_LABELS
    )
    return load_artifact(path, config)


@pytest.fixture(scope="module")
def centroid_worker(tmp_path_factory: pytest.TempPathFactory) -> Iterator[UtteranceAnalyzer]:
    """One started worker for every input rate; none of them needs a fresh one."""
    path = write_artifact(
        tmp_path_factory.mktemp("centroid") / "centroid.ser",
        script={"mode": "centroid"},
        labels=CENTROID_LABELS,
    )
    formats = (SyntheticSafeFormat(), artifact_module.LegacyPickleFormat())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(artifact_module, "artifact_formats", lambda: formats)
        patch.setattr(
            backend_module, "backend_loaders", lambda: {"fast": _scripted_backend.load_scripted}
        )
        analyzer = UtteranceAnalyzer.load(profile="fast", model_path=path, config=UNHURRIED)
    with analyzer:
        yield analyzer


def test_wav_path_may_be_str_or_pathlike(tmp_path: Path, fast_model_path: Path) -> None:
    wav = write_wav(tmp_path / "clip.wav", tone(2.0))
    analyzer = load_baseline(fast_model_path)

    from_path = analyzer.analyze(wav)
    from_str = analyzer.analyze(str(wav))

    assert from_path["status"] == "ok"
    assert_valid_record(from_path, analyzer.model_manifest)
    assert without_timing(from_str) == without_timing(from_path)


def test_samples_and_float_wav_of_the_same_audio_give_the_same_record(
    tmp_path: Path, fast_model_path: Path
) -> None:
    samples = tone(2.0)
    wav = write_wav(tmp_path / "clip.wav", samples, subtype="FLOAT")
    analyzer = load_baseline(fast_model_path)

    from_samples = analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ)
    from_file = analyzer.analyze(wav)

    assert from_samples["status"] == "ok"
    assert without_timing(from_samples) == without_timing(from_file)


@pytest.mark.parametrize("rate", [8_000, 44_100, 48_000])
def test_every_input_rate_is_resampled_to_the_same_scores(
    tmp_path: Path, rate: int, centroid_worker: UtteranceAnalyzer
) -> None:
    analyzer = centroid_worker
    reference = analyzer.analyze(sine(900.0, 2.0), sample_rate_hz=CANONICAL_RATE_HZ)
    samples = sine(900.0, 2.0, sample_rate_hz=rate)
    wav = write_wav(tmp_path / "clip.wav", samples, sample_rate_hz=rate)

    for record in (analyzer.analyze(samples, sample_rate_hz=rate), analyzer.analyze(wav)):
        assert record["status"] == "ok"
        assert record["labels"] is not None and reference["labels"] is not None
        for label in CENTROID_LABELS:
            assert record["labels"][label] == pytest.approx(reference["labels"][label], abs=0.05)
        assert record["top_label"] == reference["top_label"]
        assert record["audio"]["input_sample_rate_hz"] == rate
        assert record["audio"]["duration_s"] == pytest.approx(2.0, abs=1e-3)


@pytest.mark.usefixtures("scripted")
def test_stereo_is_mixed_by_the_canonical_conversion_not_by_dropping_a_channel(
    tmp_path: Path,
) -> None:
    left, right = sine(600.0, 2.0), sine(1_800.0, 2.0)
    stereo = write_wav(tmp_path / "stereo.wav", np.stack([left, right], axis=1))
    mixed = write_wav(tmp_path / "mixed.wav", ((left + right) / 2).astype(np.float32))
    left_only = write_wav(tmp_path / "left.wav", left)
    analyzer = _centroid_model(tmp_path)

    from_stereo, from_mix, from_left = (analyzer.analyze(p) for p in (stereo, mixed, left_only))

    assert from_stereo["labels"] is not None and from_mix["labels"] is not None
    assert from_left["labels"] is not None
    assert from_stereo["labels"]["high"] == pytest.approx(from_mix["labels"]["high"], abs=1e-3)
    assert abs(from_stereo["labels"]["high"] - from_left["labels"]["high"]) > 0.1


@pytest.mark.usefixtures("scripted")
def test_native_channels_and_rate_reach_the_shared_seam(
    tmp_path: Path, canonical_calls: list[tuple[object, ...]]
) -> None:
    stereo = np.stack([sine(600.0, 1.0, sample_rate_hz=44_100)] * 2, axis=1)
    wav = write_wav(tmp_path / "stereo.wav", stereo, sample_rate_hz=44_100)
    analyzer = _centroid_model(tmp_path, INLINE)

    assert analyzer.analyze(wav)["status"] == "ok"

    assert len(canonical_calls) == 1
    samples, rate, channel_axis, result, _ = canonical_calls[0]
    assert isinstance(samples, np.ndarray) and samples.shape == (44_100, 2)
    assert (rate, channel_axis) == (44_100, 1)
    assert isinstance(result, CanonicalAudio)
    assert result.sample_rate == CANONICAL_RATE_HZ and result.samples.ndim == 1


_RATE_44K = 44_100
_OUT_OF_RANGE = {
    "empty": (0, "too_short"),
    "below-min": (round(0.3 * _RATE_44K) - 1, "too_short"),
    "above-max": (120 * _RATE_44K + 1, "too_long"),
}


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize(
    ("count", "expected"), list(_OUT_OF_RANGE.values()), ids=list(_OUT_OF_RANGE)
)
def test_out_of_range_sources_are_classified_before_conversion(
    tmp_path: Path, canonical_calls: list[tuple[object, ...]], count: int, expected: str
) -> None:
    analyzer = _centroid_model(tmp_path, INLINE)

    record = analyzer.analyze(np.zeros(count, dtype=np.float32), sample_rate_hz=_RATE_44K)

    assert record["status"] == expected
    assert record["audio"]["duration_s"] == pytest.approx(count / _RATE_44K, abs=1e-9)
    assert record["audio"]["input_sample_rate_hz"] == _RATE_44K
    assert canonical_calls == []


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("as_file", [False, True], ids=["array", "pcm16"])
def test_source_and_canonical_samples_reach_their_respective_boundaries(
    tmp_path: Path, canonical_calls: list[tuple[object, ...]], as_file: bool
) -> None:
    rate = 8_000
    pcm = np.tile(np.array([1_024, -2_048, 4_096, -8_192], dtype=np.int16), 1_000)
    samples = pcm.astype(np.float32) / np.float32(32_768)
    path = write_artifact(tmp_path / "model.ser", script={"record": "samples"})
    with load_artifact(path, INLINE) as analyzer:
        if as_file:
            wav = write_wav(tmp_path / "clip.wav", samples, sample_rate_hz=rate, subtype="PCM_16")
            record = analyzer.analyze(wav)
        else:
            record = analyzer.analyze(samples, sample_rate_hz=rate)

    assert record["status"] == "ok"
    [(source, source_rate, axis, canonical, _)] = canonical_calls
    assert isinstance(source, np.ndarray)
    if source.dtype == np.int16:
        np.testing.assert_array_equal(source.reshape(-1), pcm)
    else:
        np.testing.assert_array_equal(source.reshape(-1), samples)
    assert (source_rate, axis) == (rate, 1)
    assert isinstance(canonical, CanonicalAudio)
    [received] = CALLS["samples"]
    assert received.sample_rate == CANONICAL_RATE_HZ
    np.testing.assert_array_equal(received.samples, canonical.samples)


@pytest.mark.usefixtures("scripted")
def test_opposite_stereo_channels_cancel_to_silence(tmp_path: Path) -> None:
    samples = sine(600.0, 1.0)
    stereo = write_wav(tmp_path / "stereo.wav", np.stack([samples, -samples], axis=1))
    with _centroid_model(tmp_path, INLINE) as analyzer:
        assert analyzer.analyze(stereo)["status"] == "silent"


def test_integer_pcm_wav_is_accepted(tmp_path: Path, fast_model_path: Path) -> None:
    wav = write_wav(tmp_path / "clip.wav", tone(2.0), subtype="PCM_16")
    analyzer = load_baseline(fast_model_path)

    assert analyzer.analyze(wav)["status"] == "ok"


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("language", [None, "en", "es", "pt"])
def test_the_language_hint_reaches_the_backend(
    tmp_path: Path, language: LanguageHint | None
) -> None:
    path = write_artifact(
        tmp_path / "lang.ser", script={"mode": "language"}, labels=LANGUAGE_LABELS
    )
    analyzer = load_artifact(path)

    record = analyzer.analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ, language=language)

    assert record["top_label"] == (language or "none")


@pytest.mark.usefixtures("scripted")
@pytest.mark.parametrize("language", ["fr", np.array(["en", "es"])], ids=["unknown", "array"])
def test_unknown_language_hint_is_a_usage_error(tmp_path: Path, language: object) -> None:
    analyzer: Any = load_artifact(write_artifact(tmp_path / "model.ser"), INLINE)

    with pytest.raises(AnalysisUsageError):
        analyzer.analyze(tone(2.0), sample_rate_hz=CANONICAL_RATE_HZ, language=language)


# Typed loosely so that calls the signature rejects can still be made.
type Misuse = Callable[[Any, Path], object]

_MISUSES: dict[str, Misuse] = {
    "two-dimensional": lambda a, _: a.analyze(
        np.stack([tone(1.0), tone(1.0)], axis=1), sample_rate_hz=CANONICAL_RATE_HZ
    ),
    "int16": lambda a, _: a.analyze(
        (tone(1.0) * 32767).astype(np.int16), sample_rate_hz=CANONICAL_RATE_HZ
    ),
    "float64": lambda a, _: a.analyze(
        tone(1.0).astype(np.float64), sample_rate_hz=CANONICAL_RATE_HZ
    ),
    "list": lambda a, _: a.analyze(tone(1.0).tolist(), sample_rate_hz=CANONICAL_RATE_HZ),
    "missing-rate": lambda a, _: a.analyze(tone(1.0)),
    "zero-rate": lambda a, _: a.analyze(tone(1.0), sample_rate_hz=0),
    "negative-rate": lambda a, _: a.analyze(tone(1.0), sample_rate_hz=-16_000),
    "float-rate": lambda a, _: a.analyze(tone(1.0), sample_rate_hz=16_000.0),
    "bool-rate": lambda a, _: a.analyze(tone(1.0), sample_rate_hz=True),
    "path-with-rate": lambda a, wav: a.analyze(wav, sample_rate_hz=16_000),
}


# Each misuse is refused by the caller-side argument check, before any worker is used.
@pytest.mark.parametrize("misuse", list(_MISUSES.values()), ids=list(_MISUSES))
def test_malformed_arguments_are_usage_errors(
    tmp_path: Path, fast_model_path: Path, misuse: Misuse
) -> None:
    wav = write_wav(tmp_path / "clip.wav", tone(1.0))
    analyzer = load_baseline(fast_model_path, INLINE)

    with pytest.raises(AnalysisUsageError):
        misuse(analyzer, wav)


def test_a_worker_refuses_malformed_arguments_the_same_way(
    tmp_path: Path, fast_model_path: Path
) -> None:
    analyzer = load_baseline(fast_model_path, UNHURRIED)

    with pytest.raises(AnalysisUsageError):
        _MISUSES["two-dimensional"](analyzer, tmp_path / "unused.wav")


def contrast_model(path: Path, version: int) -> Path:
    from sklearn.neural_network import MLPClassifier

    from ser._internal.models.artifact_safe import encode_model
    from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

    classifier = MLPClassifier(hidden_layer_sizes=(1,), solver="lbfgs", random_state=1)
    classifier.fit(np.random.default_rng(1).normal(size=(12, 7)), ["calm", "happy"] * 6)
    classifier.coefs_[0][:, 0] = [0.02, 0.04, 0.01, 0.04, 0.02, 0.03, 0.2]
    classifier.intercepts_[0][:] = 0
    classifier.coefs_[1][:] = 1
    classifier.intercepts_[1][:] = -3
    path.write_bytes(
        encode_model(
            classifier,
            feature_version=version,
            model_id="contrast",
            enabled_features=("contrast",),
            training_audio=TrainingAudioForm(16_000, 1, True),
            datasets=(LicenceRecord("generated", "CC0-1.0", "open", "generated"),),
        )
    )
    return path


def direct_contrast_scores(
    model: Path, samples: np.ndarray, rate: int, version: int
) -> list[dict[str, float]]:
    from ser._internal.models.artifact_safe import verify_artifact
    from ser._internal.utils.audio_utils import to_canonical_audio
    from ser._internal.utils.dsp import extract_feature_from_signal
    from ser.config import FeatureFlags

    audio = to_canonical_audio(samples, rate, feature_version=version)
    flags = FeatureFlags(mfcc=False, chroma=False, mel=False, contrast=True, tonnetz=False)
    vectors = []
    start = 0
    while True:
        end = start + 48_000
        window = audio.samples[start:end]
        vectors.append(
            extract_feature_from_signal(
                window, 16_000, feature_flags=flags, feature_version=version
            )
        )
        if end >= audio.samples.size:
            break
        start += 16_000
    verified = verify_artifact(model.read_bytes())
    return [
        dict(zip(verified.labels, map(float, row), strict=True))
        for row in verified.classifier.predict_proba(np.stack(vectors))
    ]


@pytest.mark.parametrize("isolation", ["inline", "worker"])
def test_v3_paths_and_arrays_use_the_loaded_feature_version(
    tmp_path: Path, canonical_calls: list[tuple[object, ...]], isolation: AnalysisIsolation
) -> None:
    config = AnalysisConfig(isolation=isolation, worker_nice=0, timeout_floor_s=30)
    model = contrast_model(tmp_path / "v3.ser", 3)
    with load_artifact(model, config) as analyzer:
        for rate, count in ((8_000, 2400), (16_000, 4800), (44_100, 145_531)):
            samples = tone(1, sample_rate_hz=rate, num_samples=count)
            wav = write_wav(tmp_path / f"{rate}.wav", samples, sample_rate_hz=rate)
            expected = direct_contrast_scores(model, samples, rate, 3)
            duration = count / rate
            spans = [(0, duration)] if rate != 44_100 else [(0, 3), (1, duration)]
            for source in ("array", "file"):
                canonical_calls.clear()
                record = (
                    analyzer.analyze(samples, sample_rate_hz=rate)
                    if source == "array"
                    else analyzer.analyze(wav)
                )
                assert record["status"] == "ok"
                assert record["dimensions"] is None
                assert record["audio"]["duration_s"] == duration
                assert record["audio"]["input_sample_rate_hz"] == rate
                assert record["frames"] is not None
                assert [(row["start_s"], row["end_s"]) for row in record["frames"]] == spans
                for row, expected_labels in zip(record["frames"], expected, strict=True):
                    assert row["labels"] == pytest.approx(expected_labels, abs=1e-12, rel=0)
                weights = [1] if len(spans) == 1 else [2 / duration, (duration - 2) / duration]
                assert record["labels"] == pytest.approx(
                    {
                        key: sum(
                            weight * row[key] for weight, row in zip(weights, expected, strict=True)
                        )
                        for key in expected[0]
                    },
                    abs=1e-12,
                    rel=0,
                )
                if isolation == "inline":
                    [call] = canonical_calls
                    assert call[-1] == 3
                    assert isinstance(call[-2], CanonicalAudio)
                    assert call[-2].samples.size == (count * 16_000 + rate - 1) // rate
        silence = analyzer.analyze(np.zeros(2400, dtype=np.float32), sample_rate_hz=8000)
        assert silence["status"] == "silent"

    if isolation == "inline":
        samples = tone(0.3, sample_rate_hz=8000)
        portable = direct_contrast_scores(model, samples, 8000, 3)[0]
        for version in (1, 2):
            other = contrast_model(tmp_path / f"v{version}.ser", version)
            other_scores = direct_contrast_scores(other, samples, 8000, version)[0]
            with load_artifact(other, config) as analyzer:
                record = analyzer.analyze(samples, sample_rate_hz=8000)
            assert record["labels"] == pytest.approx(other_scores, abs=1e-12, rel=0)
            assert other_scores != pytest.approx(portable, abs=1e-6, rel=0)


def test_v3_silence_and_short_feature_boundaries(
    tmp_path: Path, canonical_calls: list[tuple[object, ...]]
) -> None:
    import math

    config = AnalysisConfig(
        isolation="inline", min_duration_s=0.05, silence_rms_dbfs=20 * math.log10(0.125)
    )
    model = contrast_model(tmp_path / "v3.ser", 3)
    with load_artifact(model, config) as analyzer:
        for amplitude, status in (
            (0, "silent"),
            (0.12499, "silent"),
            (0.125, "ok"),
            (0.12501, "ok"),
        ):
            result = analyzer.analyze(
                np.full(4800, amplitude, dtype=np.float32), sample_rate_hz=16000
            )
            assert result["status"] == status
        for size, status in ((1535, "model_error"), (1536, "ok")):
            result = analyzer.analyze(np.full(size, 0.25, dtype=np.float32), sample_rate_hz=16000)
            assert result["status"] == status
    assert {call[-1] for call in canonical_calls} == {3}


def test_restarted_worker_keeps_v3_scores_for_resampled_audio(tmp_path: Path) -> None:
    from dataclasses import replace

    from ser._internal.analysis.worker import WorkerSupervisor

    model = contrast_model(tmp_path / "v3.ser", 3)
    rate = 8_000
    samples = tone(0.5, sample_rate_hz=rate)
    with load_artifact(model, INLINE) as inline:
        expected = inline.analyze(samples, sample_rate_hz=rate)
    assert expected["status"] == "ok"
    assert expected["labels"] is not None

    config = replace(UNHURRIED, timeout_floor_s=120.0, worker_start_timeout_s=120.0)
    with load_artifact(model, config) as analyzer:
        before = analyzer.analyze(samples, sample_rate_hz=rate)
        assert before["status"] == "ok"
        assert before["labels"] == pytest.approx(expected["labels"], abs=1e-12, rel=0)
        runner = analyzer._session.runner
        assert isinstance(runner, WorkerSupervisor)
        child = runner._worker
        assert child is not None
        child.kill()
        with runner._condition:
            assert runner._condition.wait_for(lambda: not child.alive, timeout=10.0)

        after = analyzer.analyze(samples, sample_rate_hz=rate)
        assert runner._worker is not child
        assert after["status"] == "ok"
        assert after["labels"] == pytest.approx(expected["labels"], abs=1e-12, rel=0)
