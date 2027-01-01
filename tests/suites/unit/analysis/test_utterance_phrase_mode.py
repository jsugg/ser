"""Unit tests for opt-in pause-bounded phrase framing in UtteranceAnalyzer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ser._internal.analysis.analyzer import _validate_config
from ser._internal.analysis.backend import BackendFrame, BackendScores
from ser._internal.analysis.errors import AnalysisUsageError
from ser._internal.analysis.pipeline import (
    AnalysisJob,
    run_pipeline,
    segment_active_phrases,
    validated_scores,
)
from ser._internal.utils.audio_utils import CanonicalAudio
from ser.api import AnalysisConfig, LanguageHint, utterance_record_json_schema
from ser.runtime.schema import UTTERANCE_SCHEMA_VERSION_V3

_SR = 16_000
_HOP = 5_120  # 0.32 s at 16 kHz


def _tone(duration_s: float, *, amp: float = 0.25, freq_hz: float = 300.0) -> NDArray[np.float32]:
    t = np.arange(round(duration_s * _SR), dtype=np.float64) / float(_SR)
    return np.asarray(amp * np.sin(2.0 * np.pi * freq_hz * t), dtype=np.float32)


@pytest.mark.parametrize(
    "fields",
    [
        {"frame_mode": "invalid"},
        {"phrase_pause_hops": True},
        {"phrase_pause_hops": 0},
        {"phrase_min_active_hops": True},
        {"phrase_min_active_hops": 0},
        {"phrase_max_hops": True},
        {"phrase_max_hops": 3},
    ],
)
def test_analysis_config_rejects_invalid_phrase_fields(fields: dict[str, Any]) -> None:
    with pytest.raises(AnalysisUsageError, match="Invalid analysis configuration"):
        _validate_config(AnalysisConfig(**fields))


def test_segment_active_phrases_excludes_pauses_and_caps_max_hops() -> None:
    wav = np.concatenate(
        (
            np.zeros(_HOP, dtype=np.float32),  # 0.00..0.32 silent lead
            _tone(1.28, freq_hz=260.0),  # 0.32..1.60 phrase 1 (4 hops)
            np.zeros(2 * _HOP, dtype=np.float32),  # 1.60..2.24 pause (2 hops)
            _tone(2.56, freq_hz=520.0),  # 2.24..4.80 phrase 2 (8 hops)
            np.zeros(_HOP, dtype=np.float32),  # 4.80..5.12 trailing silence
        )
    )
    spans = segment_active_phrases(
        wav,
        _SR,
        silence_rms_dbfs=-45.0,
        phrase_pause_hops=2,
        phrase_min_active_hops=4,
        phrase_max_hops=20,
    )
    assert spans == ((_HOP, 5 * _HOP), (7 * _HOP, 15 * _HOP))

    # Max-hops cap splits continuous speech cleanly and keeps short trailing active tail.
    capped = segment_active_phrases(
        _tone(2.72),
        _SR,
        silence_rms_dbfs=-45.0,
        phrase_pause_hops=2,
        phrase_min_active_hops=4,
        phrase_max_hops=4,
    )
    assert [s / _SR for s, _ in capped] == pytest.approx([0.0, 1.28, 2.56])
    assert [e / _SR for _, e in capped] == pytest.approx([1.28, 2.56, 2.72])


class _DurationAwareStubBackend:
    """Stub backend whose prediction depends strictly on the per-phrase dominant frequency."""

    def __init__(self, *, emit_dims: bool = True) -> None:
        self.extracted_durations: list[float] = []
        self._emit_dims = emit_dims

    def extract(self, audio: CanonicalAudio, *, deadline_monotonic_s: float) -> tuple[float, float]:
        del deadline_monotonic_s
        self.extracted_durations.append(audio.duration_seconds)
        # Estimate rough pitch via zero-crossing rate so 260 Hz vs 520 Hz phrases score differently.
        sig = np.asarray(audio.samples, dtype=np.float32)
        zcr = float(np.mean(sig[:-1] * sig[1:] < 0.0)) if sig.size > 1 else 0.0
        return audio.duration_seconds, zcr

    def score(
        self,
        features: object,
        *,
        language: LanguageHint | None,
        deadline_monotonic_s: float,
    ) -> BackendScores:
        del language, deadline_monotonic_s
        assert isinstance(features, tuple)
        dur_s, zcr = float(features[0]), float(features[1])
        if zcr > 0.05:
            probs = {"happy": 0.80, "neutral": 0.10, "sad": 0.10}
            dims = {"valence": 0.8, "arousal": 0.6, "dominance": 0.4} if self._emit_dims else None
        else:
            probs = {"happy": 0.10, "neutral": 0.80, "sad": 0.10}
            dims = {"valence": 0.0, "arousal": -0.2, "dominance": 0.0} if self._emit_dims else None
        frame = BackendFrame(0.0, dur_s, probs, dimensions=dims)
        return BackendScores(probs, (frame,), dimensions=dims)

    def close(self) -> None:
        return None


def test_run_pipeline_phrase_mode_scores_independently_and_weights_by_duration() -> None:
    # Phrase 1: 1.28 s neutral (260 Hz); Phrase 2: 2.56 s happy (520 Hz) -> weighted 1/3 vs 2/3.
    wav = np.concatenate(
        (
            np.zeros(_HOP, dtype=np.float32),
            _tone(1.28, freq_hz=260.0),
            np.zeros(2 * _HOP, dtype=np.float32),
            _tone(2.56, freq_hz=520.0),
            np.zeros(_HOP // 2, dtype=np.float32),
        )
    )
    backend = _DurationAwareStubBackend(emit_dims=True)
    cfg = AnalysisConfig(
        isolation="inline",
        silence_rms_dbfs=-45.0,
        schema_version=UTTERANCE_SCHEMA_VERSION_V3,
        frame_mode="phrase",
        phrase_pause_hops=2,
        phrase_min_active_hops=4,
        phrase_max_hops=20,
    )
    outcome = run_pipeline(
        backend,
        AnalysisJob(
            path=None, samples=wav, sample_rate_hz=_SR, language="en", include_dimensions=True
        ),
        cfg,
        deadline_monotonic_s=lambda: 1e18,
        report_duration=lambda _d, _r: None,
        labels=("happy", "neutral", "sad"),
    )
    assert outcome.status == "ok" and outcome.scores is not None
    assert backend.extracted_durations == pytest.approx([1.28, 2.56])
    frames = outcome.scores.frames
    assert len(frames) == 2
    assert (frames[0].start_s, frames[0].end_s) == pytest.approx((0.32, 1.60))
    assert (frames[1].start_s, frames[1].end_s) == pytest.approx((2.24, 4.80))

    # Duration-weighted probabilities: 1/3 * 0.10 + 2/3 * 0.80 = 0.566667 for happy
    assert outcome.scores.labels["happy"] == pytest.approx((1.28 * 0.10 + 2.56 * 0.80) / 3.84)
    assert outcome.scores.labels["neutral"] == pytest.approx((1.28 * 0.80 + 2.56 * 0.10) / 3.84)
    assert outcome.scores.dimensions is not None
    assert outcome.scores.dimensions["valence"] == pytest.approx((1.28 * 0.0 + 2.56 * 0.8) / 3.84)
    assert outcome.scores.dimensions["arousal"] == pytest.approx((1.28 * -0.2 + 2.56 * 0.6) / 3.84)


def test_validated_scores_enforces_gap_free_by_default_and_allows_sorted_gaps_in_phrase_mode() -> (
    None
):
    probs = {"happy": 0.5, "neutral": 0.5}
    gapped = BackendScores(
        probs,
        (BackendFrame(0.32, 1.60, probs), BackendFrame(2.24, 3.52, probs)),
    )
    assert validated_scores(gapped, ("happy", "neutral"), 4.0) is None
    assert validated_scores(gapped, ("happy", "neutral"), 4.0, allow_frame_gaps=True) is not None

    # Overlapping or out-of-order frames remain rejected even when allow_frame_gaps=True.
    overlapping = BackendScores(
        probs,
        (BackendFrame(0.32, 1.80, probs), BackendFrame(1.60, 3.00, probs)),
    )
    assert validated_scores(overlapping, ("happy", "neutral"), 4.0, allow_frame_gaps=True) is None
    assert utterance_record_json_schema(UTTERANCE_SCHEMA_VERSION_V3) is not None


def test_phrase_mode_policy_and_short_clip_fallback() -> None:
    from tests.suites.unit.analysis._json_schema_subset import validate

    from ser._internal.analysis.analyzer import _record_v3
    from ser.runtime.contracts import (
        LicenceRecord,
        ModelIdentity,
        ModelManifest,
        ModelProvenance,
        TrainingAudioForm,
    )

    manifest = ModelManifest(
        identity=ModelIdentity(
            profile="medium",
            model_id="test-phrase-parakeet",
            model_sha256="a" * 64,
            label_set_id="test-3",
            labels=("happy", "neutral", "sad"),
        ),
        artifact_format="safe",
        training_audio=TrainingAudioForm(16_000, 1, True),
        provenance=ModelProvenance(
            payload_sha256="b" * 64,
            encoder="none",
            datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
        ),
        baseline=False,
        confidence_floor=0.60,
        proven_language_set_id="en-es-pt-v18",
        proven_languages=("en", "es", "pt"),
    )
    schema = utterance_record_json_schema(UTTERANCE_SCHEMA_VERSION_V3)

    # 1. Mixed turn where weighted max prob = 0.5667 < 0.60 -> low_confidence, frames=None, dimensions kept.
    wav = np.concatenate(
        (
            np.zeros(_HOP, dtype=np.float32),
            _tone(1.28, freq_hz=260.0),
            np.zeros(2 * _HOP, dtype=np.float32),
            _tone(2.56, freq_hz=520.0),
        )
    )
    cfg = AnalysisConfig(
        isolation="inline",
        silence_rms_dbfs=-45.0,
        schema_version=UTTERANCE_SCHEMA_VERSION_V3,
        frame_mode="phrase",
    )
    out_lc = run_pipeline(
        _DurationAwareStubBackend(emit_dims=True),
        AnalysisJob(
            path=None, samples=wav, sample_rate_hz=_SR, language="en", include_dimensions=True
        ),
        cfg,
        deadline_monotonic_s=lambda: 1e18,
        report_duration=lambda _d, _r: None,
        labels=manifest.identity.labels,
    )
    rec_lc = _record_v3(manifest, out_lc, "en")
    assert rec_lc["status"] == "low_confidence"
    assert rec_lc["frames"] is None
    assert rec_lc["dimensions"] is not None
    assert validate(rec_lc, schema) == []

    # 2. All-happy turn -> ok, gapped phrase frames pass ser.utterance/v3 schema!
    wav_ok = np.concatenate(
        (
            np.zeros(_HOP, dtype=np.float32),
            _tone(1.28, freq_hz=520.0),
            np.zeros(2 * _HOP, dtype=np.float32),
            _tone(1.28, freq_hz=520.0),
            np.zeros(_HOP, dtype=np.float32),
        )
    )
    out_ok = run_pipeline(
        _DurationAwareStubBackend(emit_dims=True),
        AnalysisJob(
            path=None, samples=wav_ok, sample_rate_hz=_SR, language="pt", include_dimensions=True
        ),
        cfg,
        deadline_monotonic_s=lambda: 1e18,
        report_duration=lambda _d, _r: None,
        labels=manifest.identity.labels,
    )
    rec_ok = _record_v3(manifest, out_ok, "pt")
    assert rec_ok["status"] == "ok"
    assert rec_ok["top_label"] == "happy"
    assert rec_ok["frames"] is not None and len(rec_ok["frames"]) == 2
    assert validate(rec_ok, schema) == []

    # 3. Unproven language -> language_unproven, frames=None, dimensions=None.
    rec_unp = _record_v3(manifest, out_ok, None)
    assert rec_unp["status"] == "language_unproven"
    assert rec_unp["frames"] is None and rec_unp["dimensions"] is None
    assert validate(rec_unp, schema) == []
