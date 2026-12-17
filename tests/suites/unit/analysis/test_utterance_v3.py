"""Tests for opt-in ser.utterance/v3 records, continuous VAD dimensions, and uncertainty."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import types
import typing
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from tests.suites.unit.analysis._contract import record_type_errors
from tests.suites.unit.analysis._json_schema_subset import unsupported_keywords, validate

from ser._internal.analysis.backend import (
    BackendFrame,
    BackendScores,
    coverage_weighted_dimensions,
)
from ser._internal.analysis.encoder_backend import EncoderBackend, EncoderHead
from ser._internal.analysis.pipeline import validated_scores
from ser._internal.analysis.record_json_schema import load_utterance_record_schema
from ser._internal.models.artifact_safe import (
    DecoupledVadTrunkWeights,
    LayerNormParams,
    NormLinearLayer,
    ReadingPolicy,
    ResidualBlockWeights,
    ResidualHeadWeights,
    ScaledResidualHead,
    encode_model,
    verify_artifact,
)
from ser._internal.repr.backend import EncodedSequence
from ser._internal.utils.audio_utils import CanonicalAudio
from ser.api import (
    UTTERANCE_SCHEMA_VERSION,
    UTTERANCE_SCHEMA_VERSION_V3,
    AnalysisConfig,
    AnalysisUsageError,
    LicenceRecord,
    TrainingAudioForm,
    UnacceptedModelOutputV3,
    UtteranceAnalyzer,
    UtteranceAudio,
    UtteranceDimensions,
    UtteranceFrameV3,
    UtteranceRecordV3,
    UtteranceStatus,
    UtteranceTiming,
    UtteranceUncertainty,
    utterance_record_json_schema,
)


def _tone(duration_s: float, rate: int = 16_000, freq_hz: float = 440.0) -> np.ndarray:
    t = np.arange(round(duration_s * rate), dtype=np.float64) / rate
    return np.asarray(0.25 * np.sin(2.0 * np.pi * freq_hz * t), dtype=np.float32)


def _fit_fast_pipeline(dimension: int = 12) -> Pipeline:
    rng = np.random.default_rng(17)
    x = rng.normal(size=(48, dimension))
    y = ["angry", "calm", "happy", "sad"] * 12
    clf = MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", random_state=17)
    model = make_pipeline(StandardScaler(), clf)
    model.fit(x, y)
    return model


def _make_vad_trunk(
    dimension: int = 12, hidden: int = 10, seed: int = 31
) -> DecoupledVadTrunkWeights:
    rng = np.random.default_rng(seed)

    def _nl(in_d: int, out_d: int) -> NormLinearLayer:
        return NormLinearLayer(
            coefs=rng.normal(scale=0.15, size=(in_d, out_d)).astype(np.float32),
            bias=rng.normal(scale=0.05, size=(out_d,)).astype(np.float32),
            norm=LayerNormParams(
                weight=rng.uniform(0.8, 1.2, size=(out_d,)).astype(np.float32),
                bias=rng.normal(scale=0.05, size=(out_d,)).astype(np.float32),
                eps=1e-5,
            ),
        )

    return DecoupledVadTrunkWeights(
        layers=(_nl(dimension, hidden), _nl(hidden, hidden)),
        output=(
            rng.normal(scale=0.2, size=(hidden, 3)).astype(np.float32),
            rng.normal(scale=0.1, size=(3,)).astype(np.float32),
        ),
    )


def _make_residual_head(dimension: int = 12, hidden: int = 16) -> ScaledResidualHead:
    rng = np.random.default_rng(43)

    def _nl(in_d: int, out_d: int) -> NormLinearLayer:
        return NormLinearLayer(
            coefs=rng.normal(scale=0.1, size=(in_d, out_d)).astype(np.float32),
            bias=rng.normal(scale=0.05, size=(out_d,)).astype(np.float32),
            norm=LayerNormParams(
                weight=rng.uniform(0.8, 1.2, size=(out_d,)).astype(np.float32),
                bias=rng.normal(scale=0.05, size=(out_d,)).astype(np.float32),
                eps=1e-5,
            ),
        )

    return ScaledResidualHead(
        classes=("angry", "calm", "happy", "sad"),
        residual_head=ResidualHeadWeights(
            projection=_nl(dimension, hidden),
            blocks=(ResidualBlockWeights(first=_nl(hidden, hidden), second=_nl(hidden, hidden)),),
            output=(
                rng.normal(scale=0.15, size=(hidden, 4)).astype(np.float32),
                rng.normal(scale=0.05, size=(4,)).astype(np.float32),
            ),
        ),
        mean=rng.normal(scale=0.1, size=(dimension,)).astype(np.float64),
        scale=rng.uniform(0.8, 1.5, size=(dimension,)).astype(np.float64),
    )


def _write_fast_artifact(
    path: Path,
    *,
    use_residual: bool = False,
    with_vad_trunk: bool = False,
    with_legacy_vad_head: bool = False,
    confidence_floor: float | None = None,
    proven_languages: tuple[str, ...] | None = None,
) -> Path:
    model: object = _make_residual_head(12) if use_residual else _fit_fast_pipeline(12)
    policy = ReadingPolicy(
        confidence_floor=confidence_floor,
        proven_language_set_id="v3-test/v1" if proven_languages is not None else None,
        proven_languages=cast(Any, proven_languages),
    )
    vad_head = (
        (
            np.full((8, 3), 2.5, dtype=np.float64),
            np.array([5.0, -5.0, 3.0], dtype=np.float64),
        )
        if with_legacy_vad_head
        else None
    )
    raw = encode_model(
        model,
        model_id="v3-fixture",
        profile="fast",
        feature_version=1,
        enabled_features=("chroma",),
        datasets=(LicenceRecord("fixture", "cc-by-4.0", "open", "https://example.org"),),
        training_audio=TrainingAudioForm(16_000, 1, True),
        reading_policy=policy,
        vad_head=vad_head,
        vad_trunk=_make_vad_trunk(12) if with_vad_trunk else None,
        created_at="2026-12-14T00:00:00Z",
    )
    path.write_bytes(raw)
    return path


def _node(schema: object, *path: str) -> dict[str, object]:
    node = cast(dict[str, object], schema)
    for key in path:
        node = cast(dict[str, object], cast(dict[str, object], node["properties"])[key])
    return node


def _annotation_types(annotation: object) -> set[str]:
    if annotation is None or annotation is type(None):
        return {"null"}
    if isinstance(annotation, typing.TypeAliasType):
        return _annotation_types(annotation.__value__)
    origin = typing.get_origin(annotation)
    if origin is typing.NotRequired:
        return _annotation_types(typing.get_args(annotation)[0])
    if origin in (types.UnionType, typing.Union):
        return set().union(*(_annotation_types(arg) for arg in typing.get_args(annotation)))
    if origin is typing.Literal:
        return {"string"}
    if origin is dict or typing.is_typeddict(annotation):
        return {"object"}
    if origin is list:
        return {"array"}
    return {{int: "integer", float: "number", str: "string"}[cast(type, annotation)]}


def _schema_types(node: dict[str, object]) -> set[str]:
    if "type" in node:
        declared = node["type"]
        return {declared} if isinstance(declared, str) else set(cast(list[str], declared))
    values = [node["const"]] if "const" in node else cast(list[object], node["enum"])
    return {"string" for value in values if isinstance(value, str)}


def test_v3_schema_is_published_packaged_and_matches_typeddicts() -> None:
    assert UTTERANCE_SCHEMA_VERSION == "ser.utterance/v2"
    assert UTTERANCE_SCHEMA_VERSION_V3 == "ser.utterance/v3"

    schema = utterance_record_json_schema("ser.utterance/v3")
    packaged = load_utterance_record_schema("ser.utterance/v3")
    assert schema == packaged
    assert unsupported_keywords(schema) == set()
    assert schema["title"] == "ser.utterance/v3"
    assert schema["$id"] == "https://github.com/jsugg/ser/schemas/ser.utterance/v3"

    frame_schema = cast(
        dict[str, object], _node(cast(dict[str, object], schema["then"]), "frames")["items"]
    )
    pairs: list[tuple[type, dict[str, object]]] = [
        (UtteranceRecordV3, schema),
        (UtteranceAudio, _node(schema, "audio")),
        (UtteranceTiming, _node(schema, "timing_ms")),
        (UtteranceFrameV3, frame_schema),
        (UtteranceDimensions, _node(schema, "dimensions")),
        (UtteranceUncertainty, _node(schema, "uncertainty")),
        (UnacceptedModelOutputV3, _node(schema, "unaccepted_model_output")),
    ]
    for record_type, node in pairs:
        hints = typing.get_type_hints(record_type, include_extras=True)
        assert set(cast(list[str], node["required"])) == {
            name
            for name, hint in hints.items()
            if typing.get_origin(hint) is not typing.NotRequired
        }, record_type.__name__
        assert set(cast(dict[str, object], node["properties"])) == set(hints), record_type.__name__
        assert node["additionalProperties"] is False
        for key, hint in hints.items():
            # Top-level dimensions & uncertainty nodes have type ["object", "null"],
            # whereas the TypedDicts themselves describe the object shape.
            if record_type in (UtteranceDimensions, UtteranceUncertainty):
                assert _annotation_types(hint) == _schema_types(_node(node, key)), key
            else:
                assert _annotation_types(hint) == _schema_types(_node(node, key)), (
                    record_type.__name__,
                    key,
                )

    assert _node(schema, "status")["enum"] == list(typing.get_args(UtteranceStatus.__value__))
    assert _node(schema, "schema_version")["const"] == "ser.utterance/v3"


def test_invalid_schema_version_in_config_raises_usage_error(tmp_path: Path) -> None:
    model_path = _write_fast_artifact(tmp_path / "m.ser", with_vad_trunk=True)
    with pytest.raises(AnalysisUsageError):
        UtteranceAnalyzer.load(
            profile="fast",
            model_path=model_path,
            config=AnalysisConfig(isolation="inline", schema_version=cast(Any, "ser.utterance/v9")),
        )


def test_default_v2_record_is_completely_unchanged_even_with_vad_trunk(tmp_path: Path) -> None:
    model_path = _write_fast_artifact(
        tmp_path / "res_vad.ser", use_residual=True, with_vad_trunk=True
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=model_path,
        config=AnalysisConfig(isolation="inline"),
    ) as analyzer:
        record = analyzer.analyze(_tone(2.0), sample_rate_hz=16_000)
        v3_from_default_cfg = analyzer.analyze_v3(_tone(2.0), sample_rate_hz=16_000)

    assert record["schema_version"] == "ser.utterance/v2"
    assert record["dimensions"] is None
    assert "uncertainty" not in record
    assert record["frames"] is not None
    assert all("dimensions" not in frame for frame in record["frames"])
    assert validate(record, utterance_record_json_schema("ser.utterance/v2")) == []

    # Calling analyze_v3() on a default v2-configured analyzer still emits full v3 with dimensions.
    assert v3_from_default_cfg["schema_version"] == "ser.utterance/v3"
    assert v3_from_default_cfg["dimensions"] is not None
    assert v3_from_default_cfg["uncertainty"] is not None
    assert v3_from_default_cfg["labels"] == record["labels"]
    assert validate(v3_from_default_cfg, utterance_record_json_schema("ser.utterance/v3")) == []


def test_v3_end_to_end_res_head_and_vad_trunk_dimensions_and_uncertainty(tmp_path: Path) -> None:
    model_path = _write_fast_artifact(
        tmp_path / "res_vad.ser", use_residual=True, with_vad_trunk=True
    )
    schema_v3 = utterance_record_json_schema("ser.utterance/v3")
    schema_v2 = utterance_record_json_schema("ser.utterance/v2")
    schema_v1 = utterance_record_json_schema("ser.utterance/v1")

    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=model_path,
        config=AnalysisConfig(isolation="inline", schema_version="ser.utterance/v3"),
    ) as analyzer:
        # 5.0 s clip produces multiple overlapping 3 s / 1 s frames so coverage weighting is tested.
        rec_raw = analyzer.analyze(_tone(5.0), sample_rate_hz=16_000)
        rec = cast(UtteranceRecordV3, cast(object, rec_raw))
        rec_via_v3_method = analyzer.analyze_v3(_tone(5.0), sample_rate_hz=16_000)

    assert rec["schema_version"] == "ser.utterance/v3"
    assert rec["status"] == "ok"
    assert validate(rec, schema_v3) == []
    assert validate(rec, schema_v2) != []
    assert validate(rec, schema_v1) != []
    assert record_type_errors(rec, UtteranceRecordV3) == []
    assert json.loads(json.dumps(rec, allow_nan=False)) == rec

    # Dimensions populated and exact coverage-weighted mean of frame dimensions.
    dims = rec["dimensions"]
    frames = rec["frames"]
    assert dims is not None and frames is not None and len(frames) >= 3
    assert set(dims) == {"valence", "arousal", "dominance"}
    for v in dims.values():
        assert isinstance(v, float) and math.isfinite(v) and -1.0 <= v <= 1.0
    for f in frames:
        assert set(f) == {"start_s", "end_s", "labels", "dimensions"}
        f_dims = f["dimensions"]
        assert f_dims is not None and set(f_dims) == {"valence", "arousal", "dominance"}
        for v in f_dims.values():
            assert isinstance(v, float) and math.isfinite(v) and -1.0 <= v <= 1.0

    # Verify exact coverage-weighted pooling matches backend formula.
    backend_frames = tuple(
        BackendFrame(
            f["start_s"],
            f["end_s"],
            f["labels"],
            cast(dict[str, float] | None, f["dimensions"]),
        )
        for f in frames
    )
    expected_dims = coverage_weighted_dimensions(backend_frames, 5.0)
    assert expected_dims is not None
    for k in ("valence", "arousal", "dominance"):
        assert math.isclose(dims[k], expected_dims[k], abs_tol=1e-12)

    # Verify exact uncertainty math (natural log in nats) against labels.
    labels = rec["labels"]
    unc = rec["uncertainty"]
    assert labels is not None and unc is not None
    probs = list(labels.values())
    expected_entropy = -math.fsum(p * math.log(p) for p in probs if p > 0.0)
    expected_norm_entropy = expected_entropy / math.log(len(probs))
    ordered = sorted(probs, reverse=True)
    expected_margin = ordered[0] - ordered[1]
    assert math.isclose(unc["entropy"], expected_entropy, abs_tol=1e-12)
    assert math.isclose(unc["normalized_entropy"], expected_norm_entropy, abs_tol=1e-12)
    assert math.isclose(unc["top2_margin"], expected_margin, abs_tol=1e-12)
    assert 0.0 <= unc["normalized_entropy"] <= 1.0
    assert 0.0 <= unc["top2_margin"] <= 1.0

    # analyze_v3 produces identical verdict, dimensions, and uncertainty.
    assert rec_via_v3_method["labels"] == rec["labels"]
    assert rec_via_v3_method["dimensions"] == rec["dimensions"]
    assert rec_via_v3_method["uncertainty"] == rec["uncertainty"]


def test_v3_never_populates_dimensions_from_legacy_unbounded_vad_head(tmp_path: Path) -> None:
    model_path = _write_fast_artifact(
        tmp_path / "legacy_vad_head.ser",
        use_residual=False,
        with_vad_trunk=False,
        with_legacy_vad_head=True,
    )
    verified = verify_artifact(model_path.read_bytes())
    # Legacy vad_head exists on SafeClassifier.predict_vad, but NOT on predict_bounded_vad.
    probe = np.zeros((2, 12), dtype=np.float64)
    assert verified.classifier.predict_vad(probe) is not None
    assert verified.classifier.predict_bounded_vad(probe) is None

    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=model_path,
        config=AnalysisConfig(isolation="inline", schema_version="ser.utterance/v3"),
    ) as analyzer:
        rec = analyzer.analyze_v3(_tone(2.0), sample_rate_hz=16_000)

    assert rec["status"] == "ok"
    assert rec["dimensions"] is None
    assert rec["uncertainty"] is not None
    assert rec["frames"] is not None
    assert all(frame["dimensions"] is None for frame in rec["frames"])
    assert validate(rec, utterance_record_json_schema("ser.utterance/v3")) == []
    assert record_type_errors(rec, UtteranceRecordV3) == []


def test_v3_policy_rejections_and_failures_enforce_null_verdict_and_unaccepted_dimensions(
    tmp_path: Path,
) -> None:
    model_path = _write_fast_artifact(
        tmp_path / "policy_vad.ser",
        use_residual=True,
        with_vad_trunk=True,
        confidence_floor=0.9999,
        proven_languages=("en",),
    )
    schema_v3 = utterance_record_json_schema("ser.utterance/v3")
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=model_path,
        config=AnalysisConfig(isolation="inline", schema_version="ser.utterance/v3"),
    ) as analyzer:
        low_conf = analyzer.analyze_v3(_tone(1.5), sample_rate_hz=16_000, language="en")
        unproven = analyzer.analyze_v3(_tone(1.5), sample_rate_hz=16_000, language="es")
        too_short = analyzer.analyze_v3(_tone(0.1), sample_rate_hz=16_000, language="en")
        silent = analyzer.analyze_v3(np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000)

    for status, rec in (("low_confidence", low_conf), ("language_unproven", unproven)):
        assert rec["status"] == status
        assert rec["labels"] is None
        assert rec["top_label"] is None
        assert rec["confidence"] is None
        assert rec["frames"] is None
        if status == "low_confidence":
            assert rec["dimensions"] is not None
            assert set(rec["dimensions"]) == {"valence", "arousal", "dominance"}
        else:
            assert rec["dimensions"] is None
        assert rec["uncertainty"] is None
        assert "unaccepted_model_output" in rec
        unacc = rec["unaccepted_model_output"]
        assert set(unacc) == {"scores", "confidence", "language", "dimensions"}
        assert unacc["dimensions"] is not None
        assert set(unacc["dimensions"]) == {"valence", "arousal", "dominance"}
        assert validate(rec, schema_v3) == []
        assert record_type_errors(rec, UtteranceRecordV3) == []

    for status, rec in (("too_short", too_short), ("silent", silent)):
        assert rec["status"] == status
        assert rec["dimensions"] is None
        assert rec["uncertainty"] is None
        assert "unaccepted_model_output" not in rec
        assert validate(rec, schema_v3) == []
        assert record_type_errors(rec, UtteranceRecordV3) == []


def test_v3_works_in_worker_isolation_and_encoder_backend(tmp_path: Path) -> None:
    model_path = _write_fast_artifact(
        tmp_path / "worker_vad.ser", use_residual=True, with_vad_trunk=True
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=model_path,
        config=AnalysisConfig(
            isolation="worker",
            schema_version="ser.utterance/v3",
            timeout_floor_s=30.0,
            worker_start_timeout_s=60.0,
            worker_nice=0,
        ),
    ) as analyzer:
        rec = analyzer.analyze_v3(_tone(2.0), sample_rate_hz=16_000)

    assert rec["status"] == "ok"
    assert rec["dimensions"] is not None
    assert rec["uncertainty"] is not None
    assert validate(rec, utterance_record_json_schema("ser.utterance/v3")) == []

    # Also verify EncoderBackend populates bounded dimensions when SafeClassifier has vad_trunk.
    dim = 12
    raw = encode_model(
        _make_residual_head(dim),
        model_id="enc-v3",
        profile="medium",
        encoder_model_id="facebook/wav2vec2-xls-r-300m@" + "a" * 40,
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        training_audio=TrainingAudioForm(16_000, 1, True),
        vad_trunk=_make_vad_trunk(dim),
        created_at="2026-12-14T00:00:00Z",
    )
    verified = verify_artifact(raw)

    class _FakeEncoder:
        def encode_sequence(self, audio: np.ndarray, sample_rate: int) -> EncodedSequence:
            n_frames = max(4, round(audio.size / sample_rate * 50))
            t = np.linspace(0.0, audio.size / sample_rate, n_frames, endpoint=False)
            rng = np.random.default_rng(7)
            return EncodedSequence(
                embeddings=rng.normal(size=(n_frames, dim // 2)).astype(np.float32),
                frame_start_seconds=t.astype(np.float64),
                frame_end_seconds=(t + 0.02).astype(np.float64),
                backend_id="hf_xlsr",
            )

    enc_backend = EncoderBackend(
        encoder=_FakeEncoder(),
        head=EncoderHead(
            scorer=verified.classifier,
            labels=verified.labels,
            expected_feature_size=dim,
            encoder_model_id="facebook/wav2vec2-xls-r-300m@" + "a" * 40,
            window_size_seconds=1.0,
            window_stride_seconds=1.0,
            max_chunk_seconds=10.0,
        ),
    )
    audio = CanonicalAudio(_tone(2.5), 16_000, 16_000, 2.5)
    feats = enc_backend.extract(audio, deadline_monotonic_s=1e12)
    scores = enc_backend.score(feats, language="en", deadline_monotonic_s=1e12)
    assert scores.dimensions is not None
    assert all(frame.dimensions is not None for frame in scores.frames)
    validated = validated_scores(scores, verified.labels, 2.5)
    assert validated is not None and validated.dimensions is not None


def test_validated_scores_clamps_tiny_dimension_drift_and_rejects_bad_dimensions() -> None:
    labels = ("a", "b")
    probs = {"a": 0.6, "b": 0.4}
    # Tiny float rounding drift within 1e-9 is clamped cleanly.
    ok_dims = {"valence": 1.0 + 5e-10, "arousal": -1.0 - 5e-10, "dominance": 0.25}
    res_ok = validated_scores(
        BackendScores(probs, (BackendFrame(0.0, 1.0, probs, ok_dims),), ok_dims),
        labels,
        1.0,
    )
    assert res_ok is not None and res_ok.dimensions is not None
    assert res_ok.dimensions == {"valence": 1.0, "arousal": -1.0, "dominance": 0.25}
    assert res_ok.frames[0].dimensions == {"valence": 1.0, "arousal": -1.0, "dominance": 0.25}

    # Bad values fail closed (None -> model_error).
    bad_cases: list[BackendScores] = [
        # Out of range (> 1e-9)
        BackendScores(
            probs,
            (BackendFrame(0.0, 1.0, probs, {"valence": 1.01, "arousal": 0.0, "dominance": 0.0}),),
            {"valence": 1.01, "arousal": 0.0, "dominance": 0.0},
        ),
        # NaN
        BackendScores(
            probs,
            (
                BackendFrame(
                    0.0, 1.0, probs, {"valence": math.nan, "arousal": 0.0, "dominance": 0.0}
                ),
            ),
            {"valence": math.nan, "arousal": 0.0, "dominance": 0.0},
        ),
        # Missing key
        BackendScores(
            probs,
            (BackendFrame(0.0, 1.0, probs, {"valence": 0.0, "arousal": 0.0}),),
            {"valence": 0.0, "arousal": 0.0},
        ),
        # Mismatch: utterance has dimensions, frame does not
        BackendScores(
            probs,
            (BackendFrame(0.0, 1.0, probs, None),),
            {"valence": 0.0, "arousal": 0.0, "dominance": 0.0},
        ),
        # Mismatch: utterance has None, frame has dimensions
        BackendScores(
            probs,
            (BackendFrame(0.0, 1.0, probs, {"valence": 0.0, "arousal": 0.0, "dominance": 0.0}),),
            None,
        ),
        # Bool disguised as float
        BackendScores(
            probs,
            (
                BackendFrame(
                    0.0, 1.0, probs, cast(Any, {"valence": True, "arousal": 0.0, "dominance": 0.0})
                ),
            ),
            cast(Any, {"valence": True, "arousal": 0.0, "dominance": 0.0}),
        ),
    ]
    for bad in bad_cases:
        assert validated_scores(bad, labels, 1.0) is None


@pytest.mark.parametrize(
    "mutation",
    [
        "non-ok-with-dimensions",
        "non-ok-with-uncertainty",
        "missing-uncertainty",
        "mixed-frame-dims-null-when-top-present",
        "mixed-frame-dims-present-when-top-null",
        "frame-missing-dimensions-key",
        "valence-above-max",
        "arousal-below-min",
        "extra-dimension-key",
        "negative-entropy",
        "norm-entropy-above-one",
        "margin-below-zero",
        "unaccepted-missing-dimensions",
    ],
)
def test_v3_json_schema_rejects_contract_violations(tmp_path: Path, mutation: str) -> None:
    model_path = _write_fast_artifact(
        tmp_path / "schema_neg.ser",
        use_residual=True,
        with_vad_trunk=True,
        confidence_floor=0.9999,
        proven_languages=("en",),
    )
    schema_v3 = utterance_record_json_schema("ser.utterance/v3")
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=model_path,
        config=AnalysisConfig(isolation="inline", schema_version="ser.utterance/v3"),
    ) as analyzer:
        low_conf = copy.deepcopy(
            dict(analyzer.analyze_v3(_tone(1.5), sample_rate_hz=16_000, language="en"))
        )
        silent = copy.deepcopy(
            dict(analyzer.analyze_v3(np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000))
        )

    ok_path = _write_fast_artifact(tmp_path / "ok.ser", use_residual=True, with_vad_trunk=True)
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=ok_path,
        config=AnalysisConfig(isolation="inline", schema_version="ser.utterance/v3"),
    ) as analyzer:
        ok = copy.deepcopy(dict(analyzer.analyze_v3(_tone(4.0), sample_rate_hz=16_000)))

    target: dict[str, Any] = ok
    if mutation == "non-ok-with-dimensions":
        target = silent
        target["dimensions"] = {"valence": 0.0, "arousal": 0.0, "dominance": 0.0}
    elif mutation == "non-ok-with-uncertainty":
        target = low_conf
        target["uncertainty"] = {"entropy": 0.5, "normalized_entropy": 0.5, "top2_margin": 0.2}
    elif mutation == "missing-uncertainty":
        del target["uncertainty"]
    elif mutation == "mixed-frame-dims-null-when-top-present":
        target["frames"][0]["dimensions"] = None
    elif mutation == "mixed-frame-dims-present-when-top-null":
        target["dimensions"] = None
    elif mutation == "frame-missing-dimensions-key":
        del target["frames"][0]["dimensions"]
    elif mutation == "valence-above-max":
        target["dimensions"]["valence"] = 1.01
    elif mutation == "arousal-below-min":
        target["dimensions"]["arousal"] = -1.01
    elif mutation == "extra-dimension-key":
        target["dimensions"]["extra"] = 0.0
    elif mutation == "negative-entropy":
        target["uncertainty"]["entropy"] = -0.01
    elif mutation == "norm-entropy-above-one":
        target["uncertainty"]["normalized_entropy"] = 1.01
    elif mutation == "margin-below-zero":
        target["uncertainty"]["top2_margin"] = -0.01
    elif mutation == "unaccepted-missing-dimensions":
        target = low_conf
        unaccepted = cast(dict[str, Any], target["unaccepted_model_output"])
        del unaccepted["dimensions"]

    assert validate(target, schema_v3) != [], mutation


def test_uncertainty_edge_cases_uniform_onehot_single_and_tie() -> None:
    from ser._internal.analysis.pipeline import compute_uncertainty

    # Uniform K=8
    u8 = compute_uncertainty({f"c{i}": 0.125 for i in range(8)})
    assert math.isclose(u8["entropy"], math.log(8), abs_tol=1e-12)
    assert math.isclose(u8["normalized_entropy"], 1.0, abs_tol=1e-12)
    assert math.isclose(u8["top2_margin"], 0.0, abs_tol=1e-12)

    # One-hot K=4
    oh = compute_uncertainty({"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0})
    assert oh == {"entropy": 0.0, "normalized_entropy": 0.0, "top2_margin": 1.0}

    # Single class K=1
    k1 = compute_uncertainty({"only": 1.0})
    assert k1 == {"entropy": 0.0, "normalized_entropy": 0.0, "top2_margin": 1.0}

    # Exact top-2 tie
    tie = compute_uncertainty({"a": 0.5, "b": 0.5, "c": 0.0})
    assert math.isclose(tie["entropy"], math.log(2), abs_tol=1e-12)
    assert math.isclose(tie["normalized_entropy"], math.log(2) / math.log(3), abs_tol=1e-12)
    assert math.isclose(tie["top2_margin"], 0.0, abs_tol=1e-12)


def test_v2_analyze_skips_vad_trunk_forward_pass_while_analyze_v3_runs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.models.artifact_safe import SafeClassifier

    model_path = _write_fast_artifact(
        tmp_path / "skip_vad_v2.ser", use_residual=True, with_vad_trunk=True
    )
    calls = 0
    original = SafeClassifier.predict_bounded_vad

    def spy(self: SafeClassifier, features: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(self, features)

    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=model_path,
        config=AnalysisConfig(isolation="inline"),
    ) as analyzer:
        monkeypatch.setattr(SafeClassifier, "predict_bounded_vad", spy)
        rec_v2 = analyzer.analyze(_tone(2.0), sample_rate_hz=16_000)
        assert rec_v2["schema_version"] == "ser.utterance/v2"
        assert calls == 0

        rec_v3 = analyzer.analyze_v3(_tone(2.0), sample_rate_hz=16_000)
        assert rec_v3["schema_version"] == "ser.utterance/v3"
        assert rec_v3["dimensions"] is not None
        assert calls == 1


def test_v3_legacy_vad_head_low_confidence_unaccepted_dimensions_is_none(tmp_path: Path) -> None:
    model_path = _write_fast_artifact(
        tmp_path / "legacy_vad_low_conf.ser",
        use_residual=False,
        with_vad_trunk=False,
        with_legacy_vad_head=True,
        confidence_floor=0.9999,
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=model_path,
        config=AnalysisConfig(isolation="inline", schema_version="ser.utterance/v3"),
    ) as analyzer:
        rec = analyzer.analyze_v3(_tone(1.5), sample_rate_hz=16_000)

    assert rec["status"] == "low_confidence"
    assert rec["dimensions"] is None
    assert rec["uncertainty"] is None
    assert "unaccepted_model_output" in rec
    assert rec["unaccepted_model_output"]["dimensions"] is None
    assert validate(rec, utterance_record_json_schema("ser.utterance/v3")) == []
    assert record_type_errors(rec, UtteranceRecordV3) == []


def test_v3_worker_mode_non_ok_statuses_and_thread_determinism(tmp_path: Path) -> None:
    schema_v3 = utterance_record_json_schema("ser.utterance/v3")
    policy_path = _write_fast_artifact(
        tmp_path / "worker_policy.ser",
        use_residual=True,
        with_vad_trunk=True,
        confidence_floor=0.9999,
        proven_languages=("en",),
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=policy_path,
        config=AnalysisConfig(
            isolation="worker",
            schema_version="ser.utterance/v3",
            timeout_floor_s=30.0,
            worker_start_timeout_s=60.0,
            worker_nice=0,
        ),
    ) as analyzer:
        low_conf = analyzer.analyze_v3(_tone(1.5), sample_rate_hz=16_000, language="en")
        unproven = analyzer.analyze_v3(_tone(1.5), sample_rate_hz=16_000, language="es")
        silent = analyzer.analyze_v3(np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000)
        too_short = analyzer.analyze_v3(_tone(0.1), sample_rate_hz=16_000, language="en")

    for expected, rec in (
        ("low_confidence", low_conf),
        ("language_unproven", unproven),
        ("silent", silent),
        ("too_short", too_short),
    ):
        assert rec["status"] == expected
        if expected == "low_confidence":
            assert rec["dimensions"] is not None
            assert set(rec["dimensions"]) == {"valence", "arousal", "dominance"}
        else:
            assert rec["dimensions"] is None
        assert rec["uncertainty"] is None
        assert validate(rec, schema_v3) == []
        assert record_type_errors(rec, UtteranceRecordV3) == []
    assert "unaccepted_model_output" in low_conf
    assert "unaccepted_model_output" in unproven
    assert low_conf["unaccepted_model_output"]["dimensions"] is not None
    assert unproven["unaccepted_model_output"]["dimensions"] is not None

    # Thread-count determinism: max_threads=1 vs max_threads=2 agree on dimensions & uncertainty.
    ok_path = _write_fast_artifact(
        tmp_path / "worker_det.ser", use_residual=True, with_vad_trunk=True
    )
    samples = _tone(3.5)
    recs: list[UtteranceRecordV3] = []
    for threads in (1, 2):
        with UtteranceAnalyzer.load(
            profile="fast",
            model_path=ok_path,
            config=AnalysisConfig(
                isolation="worker",
                schema_version="ser.utterance/v3",
                max_threads=threads,
                timeout_floor_s=30.0,
                worker_start_timeout_s=60.0,
                worker_nice=0,
            ),
        ) as analyzer:
            recs.append(analyzer.analyze_v3(samples, sample_rate_hz=16_000))

    assert recs[0]["status"] == "ok" and recs[1]["status"] == "ok"
    d0, d1 = recs[0]["dimensions"], recs[1]["dimensions"]
    u0, u1 = recs[0]["uncertainty"], recs[1]["uncertainty"]
    assert d0 is not None and d1 is not None
    assert u0 is not None and u1 is not None
    assert math.isclose(d0["valence"], d1["valence"], abs_tol=1e-6)
    assert math.isclose(d0["arousal"], d1["arousal"], abs_tol=1e-6)
    assert math.isclose(d0["dominance"], d1["dominance"], abs_tol=1e-6)
    assert math.isclose(u0["entropy"], u1["entropy"], abs_tol=1e-6)
    assert math.isclose(u0["normalized_entropy"], u1["normalized_entropy"], abs_tol=1e-6)
    assert math.isclose(u0["top2_margin"], u1["top2_margin"], abs_tol=1e-6)


def test_api_import_still_leaves_torch_and_scipy_unloaded_after_v3() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, ser.api; assert 'torch' not in sys.modules and 'scipy' not in sys.modules",
        ],
        check=True,
    )
