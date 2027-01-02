"""Tests for ser.stream/v1 stateful streaming analyzer, contract schema, and invariants."""

from __future__ import annotations

import copy
import hashlib
import math
import subprocess
import sys
import types
import typing
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from tests.suites.unit.analysis._contract import record_type_errors
from tests.suites.unit.analysis._json_schema_subset import unsupported_keywords, validate

from ser._internal.analysis.record_json_schema import load_stream_event_schema
from ser._internal.analysis.streaming import validate_stream_config
from ser._internal.models.artifact_safe import (
    DecoupledVadTrunkWeights,
    EncoderRuntime,
    LayerNormParams,
    NormLinearLayer,
    ReadingPolicy,
    ResidualBlockWeights,
    ResidualHeadWeights,
    ScaledResidualHead,
    StreamEncoderRuntime,
    encode_model,
    verify_artifact,
)
from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256
from ser._internal.repr.onnx_stream_xlsr import (
    STREAM_CHUNK_FRAMES,
    STREAM_FRAME_TAIL,
    STREAM_HOP_SAMPLES,
    StatefulStreamEncoder,
    StreamingCausalNorm,
    StreamState,
)
from ser.api import (
    STREAM_SCHEMA_VERSION,
    AnalysisConfig,
    AnalysisModelLoadError,
    AnalysisUsageError,
    LanguageHint,
    LicenceRecord,
    StreamCapacityError,
    StreamClosedError,
    StreamConfig,
    StreamFinalEvent,
    StreamingAnalyzer,
    StreamPartialEvent,
    StreamSession,
    TrainingAudioForm,
    UtteranceAnalyzer,
    UtteranceFrameV3,
    UtteranceRecordV3,
    stream_event_json_schema,
    utterance_record_json_schema,
)

_REPO_ID = "facebook/wav2vec2-xls-r-300m"
_REVISION = "13c621bf60edceade45b15915ef17bfbe73e4979"
_ENCODER_MODEL_ID = f"{_REPO_ID}@{_REVISION}"
_PINNED_SOURCES = dict(PINNED_FILE_SHA256[(_REPO_ID, _REVISION)])


def _tone(duration_s: float, rate: int = 16_000, freq_hz: float = 330.0) -> np.ndarray:
    t = np.arange(round(duration_s * rate), dtype=np.float64) / rate
    # Rich voice-like modulation so mean/std embeddings vary across hops
    sig = (
        0.25
        * (np.sin(2.0 * np.pi * freq_hz * t) + 0.4 * np.sin(2.0 * np.pi * (2.0 * freq_hz) * t))
        * (0.7 + 0.3 * np.sin(2.0 * np.pi * 2.5 * t))
    )
    return np.asarray(sig, dtype=np.float32)


def _make_norm_linear(rng: np.random.Generator, in_d: int, out_d: int) -> NormLinearLayer:
    return NormLinearLayer(
        coefs=rng.normal(scale=0.1, size=(in_d, out_d)).astype(np.float32),
        bias=rng.normal(scale=0.05, size=(out_d,)).astype(np.float32),
        norm=LayerNormParams(
            weight=rng.uniform(0.8, 1.2, size=(out_d,)).astype(np.float32),
            bias=rng.normal(scale=0.05, size=(out_d,)).astype(np.float32),
            eps=1e-5,
        ),
    )


def _make_stream_head(dim: int = 16, hidden: int = 12) -> ScaledResidualHead:
    rng = np.random.default_rng(101)
    return ScaledResidualHead(
        classes=("angry", "calm", "happy", "sad"),
        residual_head=ResidualHeadWeights(
            projection=_make_norm_linear(rng, dim, hidden),
            blocks=(
                ResidualBlockWeights(
                    first=_make_norm_linear(rng, hidden, hidden),
                    second=_make_norm_linear(rng, hidden, hidden),
                ),
            ),
            output=(
                rng.normal(scale=0.2, size=(hidden, 4)).astype(np.float32),
                rng.normal(scale=0.05, size=(4,)).astype(np.float32),
            ),
        ),
        mean=np.zeros((dim,), dtype=np.float64),
        scale=np.ones((dim,), dtype=np.float64),
    )


def _make_vad_trunk(dim: int = 16, hidden: int = 10) -> DecoupledVadTrunkWeights:
    rng = np.random.default_rng(202)
    return DecoupledVadTrunkWeights(
        layers=(_make_norm_linear(rng, dim, hidden), _make_norm_linear(rng, hidden, hidden)),
        output=(
            rng.normal(scale=0.2, size=(hidden, 3)).astype(np.float32),
            rng.normal(scale=0.05, size=(3,)).astype(np.float32),
        ),
    )


def _write_streaming_artifact(
    path: Path,
    *,
    dim: int = 16,
    with_vad_trunk: bool = True,
    confidence_floor: float | None = None,
    proven_languages: tuple[str, ...] | None = None,
    frontend_sha256: str = "1" * 64,
    frontend_size: int = 1234,
    step_sha256: str = "2" * 64,
    step_size: int = 5678,
    layer: int = 2,
    left_frames: int = 32,
) -> tuple[Path, str]:
    runtime = StreamEncoderRuntime(
        frontend_onnx_sha256=frontend_sha256,
        frontend_onnx_size_bytes=frontend_size,
        step_onnx_sha256=step_sha256,
        step_onnx_size_bytes=step_size,
        source_sha256=_PINNED_SOURCES,
        layer=layer,
        chunk_frames=STREAM_CHUNK_FRAMES,
        left_frames=left_frames,
    )
    policy = ReadingPolicy(
        confidence_floor=confidence_floor,
        proven_language_set_id="stream-test/v1" if proven_languages is not None else None,
        proven_languages=cast(Any, proven_languages),
    )
    raw = encode_model(
        _make_stream_head(dim=dim),
        vad_trunk=_make_vad_trunk(dim=dim) if with_vad_trunk else None,
        model_id="stream-v1-fixture",
        profile="medium",
        encoder_model_id=_ENCODER_MODEL_ID,
        feature_version=1,
        frame_size_seconds=0.32,
        frame_stride_seconds=0.32,
        pooling_strategy="mean_std",
        datasets=(LicenceRecord("fixture", "cc-by-4.0", "open", "https://example.org"),),
        training_audio=TrainingAudioForm(16_000, 1, True),
        reading_policy=policy,
        encoder_runtime=runtime,
        created_at="2026-12-14T00:00:00Z",
    )
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


class _SyntheticStatefulEncoder:
    """Deterministic stateful encoder implementing the exact StatefulStreamEncoder protocol."""

    def __init__(self, hidden_size: int = 8, layer: int = 2, left_frames: int = 32) -> None:
        self.hidden_size = hidden_size
        self.layer = layer
        self.chunk_frames = STREAM_CHUNK_FRAMES
        self.left_frames = left_frames
        self.hop_calls = 0

    def init_state(self) -> StreamState:
        return StreamState(
            pos_conv_buf=np.zeros((1, self.hidden_size, 4), dtype=np.float32),
            kv_cache=np.zeros(
                (self.layer, 2, 1, 2, self.left_frames, self.hidden_size // 2), dtype=np.float32
            ),
            valid_past_len=np.zeros((1,), dtype=np.int64),
        )

    def run_hop(
        self, audio_window: np.ndarray, state: StreamState
    ) -> tuple[np.ndarray, StreamState]:
        assert audio_window.shape == (1, STREAM_HOP_SAMPLES + STREAM_FRAME_TAIL)
        self.hop_calls += 1
        # Deterministic causal feature map dependent on both audio_window and carried state
        seg = audio_window[0, STREAM_FRAME_TAIL:].reshape(self.chunk_frames, 320).astype(np.float64)
        carry = float(state.pos_conv_buf.mean())
        feats = np.zeros((self.chunk_frames, self.hidden_size), dtype=np.float32)
        for d in range(self.hidden_size):
            sl = seg[:, d * 40 : (d + 1) * 40]
            feats[:, d] = (sl.mean(axis=1) + 0.1 * sl.std(axis=1) + 0.05 * carry).astype(np.float32)
        new_pos = state.pos_conv_buf.copy()
        new_pos[0, :, :-1] = new_pos[0, :, 1:]
        new_pos[0, :, -1] = feats[-1]
        new_kv = state.kv_cache.copy()
        new_vlen = np.array(
            [min(int(state.valid_past_len[0]) + self.chunk_frames, self.left_frames)],
            dtype=np.int64,
        )
        return feats, StreamState(pos_conv_buf=new_pos, kv_cache=new_kv, valid_past_len=new_vlen)

    def close(self) -> None:
        return None


class _SyntheticRawHopEncoder(_SyntheticStatefulEncoder):
    hop_samples = STREAM_HOP_SAMPLES

    def run_raw_hop(
        self, raw_hop: np.ndarray, state: StreamState
    ) -> tuple[np.ndarray, StreamState]:
        return self.run_hop(np.pad(raw_hop, (STREAM_FRAME_TAIL, 0))[None, :], state)

    def flush_raw_tail(
        self, pending_raw: np.ndarray, state: StreamState, *, force_run: bool
    ) -> tuple[np.ndarray | None, StreamState]:
        if pending_raw.size == 0:
            return None, state
        return self.run_raw_hop(
            np.pad(pending_raw, (0, self.hop_samples - pending_raw.size)), state
        )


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
        args = typing.get_args(annotation)
        if all(isinstance(a, bool) for a in args):
            return {"boolean"}
        return {"string"}
    if origin is dict or typing.is_typeddict(annotation):
        return {"object"}
    if origin is list:
        return {"array"}
    return {
        {int: "integer", float: "number", str: "string", bool: "boolean"}[cast(type, annotation)]
    }


def _schema_types(node: dict[str, object]) -> set[str]:
    if "type" in node:
        declared = node["type"]
        return {declared} if isinstance(declared, str) else set(cast(list[str], declared))
    if "const" in node:
        val = node["const"]
        if isinstance(val, bool):
            return {"boolean"}
        if isinstance(val, str):
            return {"string"}
    values = cast(list[object], node["enum"])
    return {"string" for value in values if isinstance(value, str)}


def test_stream_v1_schema_published_packaged_and_matches_typeddicts() -> None:
    assert STREAM_SCHEMA_VERSION == "ser.stream/v1"
    schema = stream_event_json_schema("ser.stream/v1")
    packaged = load_stream_event_schema("ser.stream/v1")
    assert schema == packaged
    assert unsupported_keywords(schema) == set()
    assert schema["title"] == "ser.stream/v1"
    assert schema["$id"] == "https://github.com/jsugg/ser/schemas/ser.stream/v1"

    one_of = cast(list[dict[str, object]], schema["oneOf"])
    assert len(one_of) == 2
    partial_schema = one_of[0]
    final_schema = one_of[1]

    for record_type, node in (
        (StreamPartialEvent, partial_schema),
        (StreamFinalEvent, final_schema),
    ):
        hints = typing.get_type_hints(record_type, include_extras=True)
        assert set(cast(list[str], node["required"])) == {
            name
            for name, hint in hints.items()
            if typing.get_origin(hint) is not typing.NotRequired
        }, record_type.__name__
        assert set(cast(dict[str, object], node["properties"])) == set(hints), record_type.__name__
        assert node["additionalProperties"] is False
        for key, hint in hints.items():
            assert _annotation_types(hint) == _schema_types(_node(node, key)), (
                record_type.__name__,
                key,
            )


def test_streaming_and_batch_artifacts_are_strictly_isolated(tmp_path: Path) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "stream.ser")
    verified = verify_artifact(stream_path.read_bytes())
    assert verified.encoder_runtime is None
    assert isinstance(verified.stream_encoder_runtime, StreamEncoderRuntime)
    assert verified.stream_encoder_runtime.kind == "onnx-stream-int8"

    # Batch UtteranceAnalyzer must refuse streaming artifacts fail-closed.
    with pytest.raises(AnalysisModelLoadError, match="Streaming"):
        UtteranceAnalyzer.load(
            profile="medium",
            model_path=stream_path,
            config=AnalysisConfig(isolation="inline"),
        )

    # StreamingAnalyzer must refuse batch artifacts fail-closed.
    batch_path = tmp_path / "batch.ser"
    batch_raw = encode_model(
        _make_stream_head(dim=16),
        model_id="batch-fixture",
        profile="medium",
        encoder_model_id=_ENCODER_MODEL_ID,
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        datasets=(LicenceRecord("fixture", "cc-by-4.0", "open", "https://example.org"),),
        training_audio=TrainingAudioForm(16_000, 1, True),
        encoder_runtime=EncoderRuntime(
            onnx_sha256="a" * 64, onnx_size_bytes=1024, source_sha256=_PINNED_SOURCES
        ),
        created_at="2026-12-14T00:00:00Z",
    )
    batch_path.write_bytes(batch_raw)
    with pytest.raises(AnalysisModelLoadError, match="streaming"):
        StreamingAnalyzer.load(
            profile="medium",
            model_path=batch_path,
            config=StreamConfig(isolation="inline"),
        )

    # Mismatched expected_sha256 fails closed before backend construction.
    with pytest.raises(AnalysisModelLoadError):
        StreamingAnalyzer.load(
            profile="medium",
            model_path=stream_path,
            expected_sha256="0" * 64,
            config=StreamConfig(isolation="inline"),
        )
    assert len(stream_sha) == 64


def test_chunk_size_invariance_20ms_vs_100ms_vs_320ms_vs_prime(tmp_path: Path) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "stream.ser", dim=16)
    wav = _tone(3.2, freq_hz=350.0)
    schema_stream = stream_event_json_schema("ser.stream/v1")
    schema_v3 = utterance_record_json_schema("ser.utterance/v3")

    def _run_with_chunk_size(
        chunk_samples: int,
    ) -> tuple[list[StreamPartialEvent], StreamFinalEvent]:
        enc = _SyntheticStatefulEncoder(hidden_size=8)
        with StreamingAnalyzer._from_encoder(
            model_path=stream_path,
            expected_sha256=stream_sha,
            encoder=cast(StatefulStreamEncoder, enc),
            config=StreamConfig(isolation="inline", emit_interval_hops=2, min_emit_hops=2),
        ) as analyzer:
            with analyzer.open_stream(language="en") as stream:
                partials: list[StreamPartialEvent] = []
                for start in range(0, wav.size, chunk_samples):
                    buf = wav[start : start + chunk_samples].copy()
                    partials.extend(stream.push_pcm(buf, sample_rate_hz=16_000))
                    # Caller mutating its own buffer after push_pcm must not corrupt internal state!
                    buf.fill(-999.0)
                final = stream.finalize()
        return partials, final

    ref_partials, ref_final = _run_with_chunk_size(STREAM_HOP_SAMPLES)  # 320 ms
    assert validate(ref_final, schema_stream) == []
    assert validate(ref_final["record"], schema_v3) == []
    assert record_type_errors(ref_final, StreamFinalEvent) == []
    assert record_type_errors(ref_final["record"], UtteranceRecordV3) == []
    assert ref_final["record"]["status"] == "ok"
    assert ref_final["record"]["dimensions"] is not None
    assert ref_final["record"]["uncertainty"] is not None
    assert len(ref_partials) >= 3

    for chunk_size in (320, 1_600, 719):  # 20 ms Pipecat, 100 ms, prime irregular
        partials, final = _run_with_chunk_size(chunk_size)
        assert len(partials) == len(ref_partials), f"chunk_size={chunk_size}"
        assert final["hops_processed"] == ref_final["hops_processed"]
        assert math.isclose(final["elapsed_s"], ref_final["elapsed_s"], abs_tol=1e-9)
        r_ref, r_got = ref_final["record"], final["record"]
        assert r_got["status"] == r_ref["status"] == "ok"
        assert r_got["top_label"] == r_ref["top_label"]
        assert r_got["labels"] is not None and r_ref["labels"] is not None
        for k in r_ref["labels"]:
            assert math.isclose(r_got["labels"][k], r_ref["labels"][k], abs_tol=1e-6)
        assert r_got["dimensions"] is not None and r_ref["dimensions"] is not None
        for dk in ("valence", "arousal", "dominance"):
            assert math.isclose(r_got["dimensions"][dk], r_ref["dimensions"][dk], abs_tol=1e-6)
        assert r_got["uncertainty"] is not None and r_ref["uncertainty"] is not None
        for uk in ("entropy", "normalized_entropy", "top2_margin"):
            assert math.isclose(r_got["uncertainty"][uk], r_ref["uncertainty"][uk], abs_tol=1e-6)


def test_streaming_partials_ema_dimensions_policy_and_nested_v3_final(tmp_path: Path) -> None:
    stream_path, stream_sha = _write_streaming_artifact(
        tmp_path / "policy.ser",
        dim=16,
        with_vad_trunk=True,
        confidence_floor=0.9999,
        proven_languages=("en",),
    )
    schema_stream = stream_event_json_schema("ser.stream/v1")
    schema_v3 = utterance_record_json_schema("ser.utterance/v3")
    wav = _tone(2.2)

    enc = _SyntheticStatefulEncoder(hidden_size=8)
    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(isolation="inline", emit_interval_hops=2, min_emit_hops=2),
    ) as analyzer:
        # 1) Language unproven
        with analyzer.open_stream(language="es") as s_es:
            partials = s_es.push_pcm(wav, sample_rate_hz=16_000)
            final = s_es.finalize()
        assert partials
        for p in partials:
            assert p["status"] == "language_unproven"
            assert p["labels"] is None and p["dimensions"] is None and p["ema_dimensions"] is None
            assert p["uncertainty"] is None
            assert "unaccepted_model_output" in p
            assert p["unaccepted_model_output"]["dimensions"] is not None
            assert validate(p, schema_stream) == []
            assert record_type_errors(p, StreamPartialEvent) == []
        assert final["record"]["status"] == "language_unproven"
        assert validate(final, schema_stream) == []
        assert validate(final["record"], schema_v3) == []

        # 2) Low confidence
        with analyzer.open_stream(language="en") as s_en:
            partials_lc = s_en.push_pcm(wav, sample_rate_hz=16_000)
            final_lc = s_en.finalize()
        assert partials_lc
        assert all(
            p["status"] == "low_confidence"
            and p["labels"] is None
            and p["uncertainty"] is None
            and p["dimensions"] is not None
            and p["ema_dimensions"] is not None
            and validate(p, schema_stream) == []
            for p in partials_lc
        )
        assert final_lc["record"]["status"] == "low_confidence"
        assert final_lc["record"]["labels"] is None
        assert final_lc["record"]["frames"] is None
        assert final_lc["record"]["dimensions"] is not None
        assert validate(final_lc, schema_stream) == []

    # 3) Accepted ok stream verifies exact EMA dimensions update
    ok_path, ok_sha = _write_streaming_artifact(tmp_path / "ok.ser", dim=16, with_vad_trunk=True)
    alpha = 0.4
    enc2 = _SyntheticStatefulEncoder(hidden_size=8)
    with StreamingAnalyzer._from_encoder(
        model_path=ok_path,
        expected_sha256=ok_sha,
        encoder=cast(StatefulStreamEncoder, enc2),
        config=StreamConfig(
            isolation="inline",
            emit_interval_hops=1,
            min_emit_hops=1,
            ema_dimensions_alpha=alpha,
        ),
    ) as analyzer:
        with analyzer.open_stream(language="en") as stream:
            partials_ok = stream.push_pcm(_tone(1.6), sample_rate_hz=16_000)
            final_ok = stream.finalize()
    assert len(partials_ok) >= 4
    ema: dict[str, float] | None = None
    for idx, p in enumerate(partials_ok, start=1):
        assert p["seq"] == idx
        assert p["status"] == "ok"
        dims = p["dimensions"]
        ema_out = p["ema_dimensions"]
        assert dims is not None and ema_out is not None
        assert validate(p, schema_stream) == []
        if ema is None:
            ema = {
                "valence": dims["valence"],
                "arousal": dims["arousal"],
                "dominance": dims["dominance"],
            }
        else:
            ema = {
                "valence": alpha * dims["valence"] + (1.0 - alpha) * ema["valence"],
                "arousal": alpha * dims["arousal"] + (1.0 - alpha) * ema["arousal"],
                "dominance": alpha * dims["dominance"] + (1.0 - alpha) * ema["dominance"],
            }
        assert math.isclose(ema_out["valence"], ema["valence"], abs_tol=1e-9)
        assert math.isclose(ema_out["arousal"], ema["arousal"], abs_tol=1e-9)
        assert math.isclose(ema_out["dominance"], ema["dominance"], abs_tol=1e-9)
    assert validate(final_ok, schema_stream) == []


def test_multiplexed_streams_capacity_cancel_reset_and_state_machine(tmp_path: Path) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "cap.ser", dim=16)
    enc = _SyntheticStatefulEncoder(hidden_size=8)
    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(isolation="inline", max_concurrent_streams=2),
    ) as analyzer:
        s1: StreamSession = analyzer.open_stream(language="en")
        s2: StreamSession = analyzer.open_stream(language="pt")
        assert analyzer.active_streams == 2

        with pytest.raises(StreamCapacityError):
            analyzer.open_stream(language="es")

        # Interleave pushes across concurrent sessions with different audio
        wav_a = _tone(1.6, freq_hz=280.0)
        wav_b = _tone(1.6, freq_hz=520.0)
        s1.push_pcm(wav_a[:12_800], sample_rate_hz=16_000)
        s2.push_pcm(wav_b[:12_800], sample_rate_hz=16_000)
        s1.push_pcm(wav_a[12_800:], sample_rate_hz=16_000)
        s2.push_pcm(wav_b[12_800:], sample_rate_hz=16_000)

        # Cancel s2 frees slot immediately without running final head
        s2.cancel()
        assert analyzer.active_streams == 1
        with pytest.raises(StreamClosedError):
            s2.push_pcm(wav_b[:320], sample_rate_hz=16_000)
        with pytest.raises(StreamClosedError):
            s2.finalize()

        # Can open a new stream now that slot is freed
        s3 = analyzer.open_stream(language="es")
        assert analyzer.active_streams == 2
        s3.close()
        assert analyzer.active_streams == 1

        # finalize(reset=False) blocks further calls until explicit reset()
        f1 = s1.finalize(reset=False)
        with pytest.raises(StreamClosedError):
            s1.push_pcm(wav_a[:320], sample_rate_hz=16_000)
        with pytest.raises(StreamClosedError):
            s1.finalize()

        # reset() restores zero state so replay reproduces turn 1 identically
        s1.reset()
        s1.push_pcm(wav_a, sample_rate_hz=16_000)
        f2 = s1.finalize(reset=True)
        assert f2["record"]["labels"] == f1["record"]["labels"]
        assert f2["record"]["dimensions"] == f1["record"]["dimensions"]
        assert f2["hops_processed"] == f1["hops_processed"]

        # After finalize(reset=True), session is immediately ready for another turn
        s1.push_pcm(wav_a, sample_rate_hz=16_000)
        f3 = s1.finalize(reset=True)
        assert f3["record"]["labels"] == f1["record"]["labels"]
        s1.close()
        assert analyzer.active_streams == 0


def test_duration_bounds_and_invalid_pcm_fail_closed(tmp_path: Path) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "bounds.ser", dim=16)
    schema_stream = stream_event_json_schema("ser.stream/v1")

    with pytest.raises(AnalysisUsageError):
        validate_stream_config(StreamConfig(max_concurrent_streams=0))
    with pytest.raises(AnalysisUsageError):
        validate_stream_config(StreamConfig(min_duration_s=5.0, max_duration_s=1.0))
    with pytest.raises(AnalysisUsageError):
        validate_stream_config(StreamConfig(ema_dimensions_alpha=0.0))

    enc = _SyntheticStatefulEncoder(hidden_size=8)
    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(isolation="inline", min_duration_s=0.3, max_duration_s=1.0),
    ) as analyzer:
        # Invalid PCM arguments raise AnalysisUsageError
        with analyzer.open_stream(language="en") as s:
            with pytest.raises(AnalysisUsageError):
                s.push_pcm(np.zeros(320, dtype=np.float32), sample_rate_hz=8_000)
            with pytest.raises(AnalysisUsageError):
                s.push_pcm(cast(Any, np.zeros(320, dtype=np.float64)), sample_rate_hz=16_000)
            with pytest.raises(AnalysisUsageError):
                s.push_pcm(np.zeros((2, 320), dtype=np.float32), sample_rate_hz=16_000)
            bad_nan = np.zeros(320, dtype=np.float32)
            bad_nan[10] = np.nan
            with pytest.raises(AnalysisUsageError):
                s.push_pcm(bad_nan, sample_rate_hz=16_000)

        # Empty / too_short finalize
        with analyzer.open_stream(language="en") as s:
            f_empty = s.finalize()
            assert f_empty["record"]["status"] == "too_short"
            assert f_empty["record"]["labels"] is None and f_empty["record"]["dimensions"] is None
            assert validate(f_empty, schema_stream) == []

            s.push_pcm(_tone(0.1), sample_rate_hz=16_000)
            f_short = s.finalize()
            assert f_short["record"]["status"] == "too_short"
            assert validate(f_short, schema_stream) == []

        # Silent audio finalize
        with analyzer.open_stream(language="en") as s:
            s.push_pcm(np.zeros(12_000, dtype=np.float32), sample_rate_hz=16_000)
            f_sil = s.finalize()
            assert f_sil["record"]["status"] == "silent"
            assert f_sil["record"]["labels"] is None and f_sil["record"]["dimensions"] is None
            assert validate(f_sil, schema_stream) == []

        # Exceeding max_duration_s stops ORT hops, returns a too_long partial immediately,
        # refuses any further push_pcm with StreamClosedError, and yields terminal too_long.
        with analyzer.open_stream(language="en") as s:
            s.push_pcm(_tone(0.8), sample_rate_hz=16_000)
            hops_before = enc.hop_calls
            breach_events = s.push_pcm(_tone(0.6), sample_rate_hz=16_000)  # total 1.4s > 1.0s
            assert len(breach_events) == 1
            assert breach_events[0]["status"] == "too_long"
            assert breach_events[0]["labels"] is None and breach_events[0]["dimensions"] is None
            assert breach_events[0]["ema_dimensions"] is None
            assert validate(breach_events[0], schema_stream) == []
            assert record_type_errors(breach_events[0], StreamPartialEvent) == []
            hops_after_exceed = enc.hop_calls
            # Subsequent pushes are refused immediately without running ORT or extending duration.
            with pytest.raises(StreamClosedError):
                s.push_pcm(_tone(0.6), sample_rate_hz=16_000)
            assert enc.hop_calls == hops_after_exceed == hops_before
            f_long = s.finalize()
            assert f_long["record"]["status"] == "too_long"
            assert math.isclose(f_long["elapsed_s"], 1.4, abs_tol=1e-6)
            assert f_long["record"]["labels"] is None and f_long["record"]["dimensions"] is None
            assert validate(f_long, schema_stream) == []

        # Single giant first push exceeding max_duration_s on hop 0 also validates cleanly.
        with analyzer.open_stream(language="en") as s:
            breach0 = s.push_pcm(_tone(1.5), sample_rate_hz=16_000)
            assert len(breach0) == 1 and breach0[0]["status"] == "too_long"
            assert breach0[0]["hops_processed"] == 0
            assert validate(breach0[0], schema_stream) == []
            f0 = s.finalize()
            assert f0["record"]["status"] == "too_long"
            assert validate(f0, schema_stream) == []


def test_causal_norm_is_chunk_invariant_and_has_zero_future_leak() -> None:
    wav_a = _tone(2.0, freq_hz=260.0)
    wav_b = wav_a.copy()
    cut = 16_000  # 1.0 s
    wav_b[cut:] = _tone(1.0, freq_hz=880.0) * 3.0

    n_a = StreamingCausalNorm()
    out_a = n_a.push(wav_a)
    n_b = StreamingCausalNorm()
    out_b = n_b.push(wav_b)
    # Zero future leak before cut!
    assert float(np.max(np.abs(out_a[:cut] - out_b[:cut]))) == 0.0
    assert float(np.max(np.abs(out_a[cut:] - out_b[cut:]))) > 0.0

    # Chunk-size invariance: 20 ms chunks == single full push
    n_chunked = StreamingCausalNorm()
    parts = [n_chunked.push(wav_a[i : i + 320]) for i in range(0, wav_a.size, 320)]
    np.testing.assert_allclose(np.concatenate(parts), out_a, atol=1e-6)


def test_real_onnx_streaming_session_and_digest_pin_refusal(tmp_path: Path) -> None:
    import importlib.util

    if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("requires optional onnx and onnxruntime")
    import onnx
    from onnx import TensorProto, helper

    hidden = 8
    heads = 2
    head_dim = hidden // heads
    layer = 2
    left = 32
    pos_pad = 4

    # Build minimal valid frontend.onnx: audio_window (1, 5200) -> cnn_feats (1, 16, 8)
    fe_in = helper.make_tensor_value_info(
        "audio_window", TensorProto.FLOAT, [1, STREAM_HOP_SAMPLES + STREAM_FRAME_TAIL]
    )
    fe_out = helper.make_tensor_value_info(
        "cnn_feats", TensorProto.FLOAT, [1, STREAM_CHUNK_FRAMES, hidden]
    )
    slice_starts = helper.make_tensor("starts", TensorProto.INT64, [2], [0, STREAM_FRAME_TAIL])
    slice_ends = helper.make_tensor(
        "ends", TensorProto.INT64, [2], [1, STREAM_HOP_SAMPLES + STREAM_FRAME_TAIL]
    )
    reshape_shape = helper.make_tensor(
        "rshape", TensorProto.INT64, [4], [1, STREAM_CHUNK_FRAMES, hidden, 40]
    )
    fe_graph = helper.make_graph(
        [
            helper.make_node("Slice", ["audio_window", "starts", "ends"], ["trimmed"]),
            helper.make_node("Reshape", ["trimmed", "rshape"], ["reshaped"]),
            helper.make_node("ReduceMean", ["reshaped"], ["cnn_feats"], axes=[3], keepdims=0),
        ],
        "tiny_frontend",
        [fe_in],
        [fe_out],
        initializer=[slice_starts, slice_ends, reshape_shape],
    )
    fe_path = tmp_path / "frontend.onnx"
    onnx.save(
        helper.make_model(fe_graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]),
        str(fe_path),
    )

    # Build minimal valid step.onnx: identity pass-through preserving exact stateful I/O signatures
    st_inputs = [
        helper.make_tensor_value_info(
            "cnn_feats", TensorProto.FLOAT, [1, STREAM_CHUNK_FRAMES, hidden]
        ),
        helper.make_tensor_value_info("pos_conv_buf_in", TensorProto.FLOAT, [1, hidden, pos_pad]),
        helper.make_tensor_value_info(
            "kv_cache_in", TensorProto.FLOAT, [layer, 2, 1, heads, left, head_dim]
        ),
        helper.make_tensor_value_info("valid_past_len", TensorProto.INT64, [1]),
    ]
    st_outputs = [
        helper.make_tensor_value_info(
            "hidden_out", TensorProto.FLOAT, [1, STREAM_CHUNK_FRAMES, hidden]
        ),
        helper.make_tensor_value_info("pos_conv_buf_out", TensorProto.FLOAT, [1, hidden, pos_pad]),
        helper.make_tensor_value_info(
            "kv_cache_out", TensorProto.FLOAT, [layer, 2, 1, heads, left, head_dim]
        ),
    ]
    st_graph = helper.make_graph(
        [
            helper.make_node("Identity", ["cnn_feats"], ["hidden_out"]),
            helper.make_node("Identity", ["pos_conv_buf_in"], ["pos_conv_buf_out"]),
            helper.make_node("Identity", ["kv_cache_in"], ["kv_cache_out"]),
        ],
        "tiny_step",
        st_inputs,
        st_outputs,
    )
    st_path = tmp_path / "step_dyn_int8.onnx"
    onnx.save(
        helper.make_model(st_graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]),
        str(st_path),
    )

    fe_bytes = fe_path.read_bytes()
    st_bytes = st_path.read_bytes()
    model_path, model_sha = _write_streaming_artifact(
        tmp_path / "real_stream.ser",
        dim=hidden * 2,
        frontend_sha256=hashlib.sha256(fe_bytes).hexdigest(),
        frontend_size=len(fe_bytes),
        step_sha256=hashlib.sha256(st_bytes).hexdigest(),
        step_size=len(st_bytes),
        layer=layer,
        left_frames=left,
    )

    with StreamingAnalyzer.load(
        profile="medium",
        model_path=model_path,
        expected_sha256=model_sha,
        frontend_onnx_path=fe_path,
        step_onnx_path=st_path,
        config=StreamConfig(
            isolation="inline", max_threads=2, emit_interval_hops=2, min_emit_hops=2
        ),
    ) as analyzer:
        with analyzer.open_stream(language="en") as stream:
            partials = stream.push_pcm(_tone(1.6), sample_rate_hz=16_000)
            final = stream.finalize()
        assert len(partials) >= 2
        assert final["record"]["status"] == "ok"
        assert final["record"]["dimensions"] is not None
        assert validate(final, stream_event_json_schema("ser.stream/v1")) == []

    # Tampered ONNX graph fails closed with AnalysisModelLoadError
    bad_st = tmp_path / "tampered_step.onnx"
    tampered = bytearray(st_bytes)
    tampered[-1] ^= 1
    bad_st.write_bytes(bytes(tampered))
    with pytest.raises(AnalysisModelLoadError, match="digest"):
        StreamingAnalyzer.load(
            profile="medium",
            model_path=model_path,
            expected_sha256=model_sha,
            frontend_onnx_path=fe_path,
            step_onnx_path=bad_st,
            config=StreamConfig(isolation="inline"),
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "partial-is-final-true",
        "final-is-final-false",
        "partial-non-ok-with-ema",
        "partial-non-ok-with-dims",
        "partial-ok-with-unaccepted",
        "final-extra-key",
        "final-bad-record-version",
    ],
)
def test_stream_v1_schema_rejects_contract_violations(tmp_path: Path, mutation: str) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "neg.ser", dim=16)
    schema = stream_event_json_schema("ser.stream/v1")
    enc = _SyntheticStatefulEncoder(hidden_size=8)
    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(isolation="inline", emit_interval_hops=1, min_emit_hops=1),
    ) as analyzer:
        with analyzer.open_stream(language="en") as s:
            partial = copy.deepcopy(dict(s.push_pcm(_tone(0.8), sample_rate_hz=16_000)[0]))
            final = copy.deepcopy(dict(s.finalize()))

    if mutation == "partial-is-final-true":
        partial["is_final"] = True
        assert validate(partial, schema) != []
    elif mutation == "final-is-final-false":
        final["is_final"] = False
        assert validate(final, schema) != []
    elif mutation == "partial-non-ok-with-ema":
        partial["status"] = "silent"
        partial["labels"] = None
        partial["top_label"] = None
        partial["confidence"] = None
        partial["dimensions"] = None
        partial["uncertainty"] = None
        # ema_dimensions left non-null -> must reject!
        assert validate(partial, schema) != []
    elif mutation == "partial-non-ok-with-dims":
        partial["status"] = "silent"
        partial["labels"] = None
        partial["top_label"] = None
        partial["confidence"] = None
        partial["uncertainty"] = None
        partial["ema_dimensions"] = None
        assert validate(partial, schema) != []
    elif mutation == "partial-ok-with-unaccepted":
        partial["unaccepted_model_output"] = {
            "scores": partial["labels"],
            "confidence": partial["confidence"],
            "language": "en",
            "dimensions": partial["dimensions"],
        }
        assert validate(partial, schema) != []
    elif mutation == "final-extra-key":
        final["unexpected"] = 1
        assert validate(final, schema) != []
    elif mutation == "final-bad-record-version":
        rec_obj = cast(dict[str, Any], final["record"])
        rec_obj["schema_version"] = "ser.utterance/v2"
        assert validate(final, schema) != []


def test_concurrent_threads_and_rolling_decay_partials(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "mt.ser", dim=16)
    enc = _SyntheticStatefulEncoder(hidden_size=8)
    wav_a = _tone(2.2, freq_hz=260.0)
    wav_b = _tone(2.2, freq_hz=540.0)
    schema = stream_event_json_schema("ser.stream/v1")

    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(
            isolation="inline",
            max_concurrent_streams=2,
            emit_interval_hops=2,
            min_emit_hops=2,
            rolling_decay_tau_s=2.0,
        ),
    ) as analyzer:

        def _drive(wav: np.ndarray, lang: typing.Literal["en", "es"]) -> StreamFinalEvent:
            with analyzer.open_stream(language=lang) as sess:
                for start in range(0, wav.size, 1_600):
                    for part in sess.push_pcm(wav[start : start + 1_600], sample_rate_hz=16_000):
                        assert validate(part, schema) == []
                return sess.finalize()

        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(_drive, wav_a, "en")
            fb = pool.submit(_drive, wav_b, "es")
            ra, rb = fa.result(), fb.result()

        assert analyzer.active_streams == 0
        assert ra["record"]["status"] == "ok" and rb["record"]["status"] == "ok"
        assert validate(ra, schema) == [] and validate(rb, schema) == []


def test_mid_push_hop_exception_fails_session_closed_until_reset(tmp_path: Path) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "fail_hop.ser", dim=16)
    schema_stream = stream_event_json_schema("ser.stream/v1")

    class _FlakyEncoder(_SyntheticStatefulEncoder):
        def __init__(self) -> None:
            super().__init__(hidden_size=8)
            self.fail_on_call = 2

        def run_hop(
            self, audio_window: np.ndarray, state: StreamState
        ) -> tuple[np.ndarray, StreamState]:
            if self.hop_calls + 1 == self.fail_on_call:
                raise RuntimeError("simulated ORT kernel failure")
            return super().run_hop(audio_window, state)

    enc = _FlakyEncoder()
    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(isolation="inline", emit_interval_hops=1, min_emit_hops=1),
    ) as analyzer:
        with analyzer.open_stream(language="en") as s:
            with pytest.raises(RuntimeError, match="simulated ORT"):
                s.push_pcm(_tone(1.0), sample_rate_hz=16_000)
            # Session is now failed: further push_pcm must fail closed, and finalize() MUST yield
            # status='model_error' (never status='ok' with corrupted/shifted state!).
            with pytest.raises(StreamClosedError):
                s.push_pcm(_tone(0.5), sample_rate_hz=16_000)
            final = s.finalize(reset=False)
            assert final["record"]["status"] == "model_error"
            assert final["record"]["labels"] is None and final["record"]["frames"] is None
            assert final["record"]["dimensions"] is None and final["record"]["uncertainty"] is None
            assert validate(final, schema_stream) == []
            assert record_type_errors(final, StreamFinalEvent) == []

            # reset() clears failed state cleanly so the next turn succeeds.
            enc.fail_on_call = 999
            s.reset()
            s.push_pcm(_tone(1.0), sample_rate_hz=16_000)
            recovered = s.finalize()
            assert recovered["record"]["status"] == "ok"
            assert validate(recovered, schema_stream) == []


def test_invalid_hop_scores_fail_turn_to_model_error_without_frame_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.models.artifact_safe import SafeClassifier

    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "nan_hop.ser", dim=16)
    schema_stream = stream_event_json_schema("ser.stream/v1")
    enc = _SyntheticStatefulEncoder(hidden_size=8)

    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(isolation="inline", emit_interval_hops=1, min_emit_hops=1),
    ) as analyzer:
        orig_proba = SafeClassifier.predict_proba
        call_n = 0

        def flaky_proba(self: SafeClassifier, features: Any) -> Any:
            nonlocal call_n
            call_n += 1
            out = np.asarray(orig_proba(self, features), dtype=np.float64).copy()
            if call_n == 2:
                out[0, 0] = np.nan
            return out

        monkeypatch.setattr(SafeClassifier, "predict_proba", flaky_proba)
        with analyzer.open_stream(language="en") as s:
            events = s.push_pcm(_tone(1.2), sample_rate_hz=16_000)
            assert any(e["status"] == "model_error" for e in events)
            for e in events:
                assert validate(e, schema_stream) == []
            with pytest.raises(StreamClosedError):
                s.push_pcm(_tone(0.5), sample_rate_hz=16_000)
            final = s.finalize()
            assert final["record"]["status"] == "model_error"
            assert final["record"]["labels"] is None and final["record"]["frames"] is None
            assert validate(final, schema_stream) == []


def test_partial_respects_min_duration_s_before_emitting_ok(tmp_path: Path) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "min_dur.ser", dim=16)
    schema_stream = stream_event_json_schema("ser.stream/v1")
    enc = _SyntheticStatefulEncoder(hidden_size=8)

    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(
            isolation="inline",
            min_duration_s=1.0,
            min_emit_hops=1,
            emit_interval_hops=1,
        ),
    ) as analyzer:
        with analyzer.open_stream(language="en") as s:
            early = s.push_pcm(_tone(0.70), sample_rate_hz=16_000)  # 2 hops (0.64s < 1.0s)
            assert len(early) >= 1
            for p in early:
                assert p["status"] == "too_short"
                assert p["labels"] is None and p["dimensions"] is None
                assert p["ema_dimensions"] is None and p["uncertainty"] is None
                assert validate(p, schema_stream) == []
            later = s.push_pcm(_tone(0.70), sample_rate_hz=16_000)  # 1.40s >= 1.0s
            assert any(p["status"] == "ok" and p["dimensions"] is not None for p in later)
            for p in later:
                assert validate(p, schema_stream) == []


def test_gc_releases_leaked_stream_slot_and_concurrent_contention_is_bounded(
    tmp_path: Path,
) -> None:
    import gc
    from concurrent.futures import ThreadPoolExecutor

    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "gc.ser", dim=16)
    enc = _SyntheticStatefulEncoder(hidden_size=8)
    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(isolation="inline", max_concurrent_streams=2),
    ) as analyzer:
        # Dropping an unclosed session must release its concurrency slot on GC.
        leaked: StreamSession | None = analyzer.open_stream(language="en")
        assert analyzer.active_streams == 1
        leaked = None
        del leaked
        gc.collect()
        assert analyzer.active_streams == 0

        # Concurrent contention: 6 threads race for 2 slots -> exactly 2 succeed, 4 fail fast.
        def _try_open(_: int) -> StreamSession | None:
            try:
                return analyzer.open_stream(language="en")
            except StreamCapacityError:
                return None

        with ThreadPoolExecutor(max_workers=6) as pool:
            opened = list(pool.map(_try_open, range(6)))
        winners = [s for s in opened if s is not None]
        assert len(winners) == 2
        assert analyzer.active_streams == 2
        for w in winners:
            w.close()
        assert analyzer.active_streams == 0


def test_analyzer_close_racing_with_run_hop_raises_stream_closed_error(tmp_path: Path) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "race.ser", dim=16)

    class _ClosingRaceEncoder(_SyntheticStatefulEncoder):
        def __init__(self) -> None:
            super().__init__(hidden_size=8)
            self.analyzer_ref: StreamingAnalyzer | None = None

        def run_hop(
            self, audio_window: np.ndarray, state: StreamState
        ) -> tuple[np.ndarray, StreamState]:
            assert self.analyzer_ref is not None
            self.analyzer_ref.close()
            raise RuntimeError("Streaming ONNX encoder is closed.")

    enc = _ClosingRaceEncoder()
    analyzer = StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(isolation="inline"),
    )
    enc.analyzer_ref = analyzer
    s = analyzer.open_stream(language="en")
    with pytest.raises(StreamClosedError):
        s.push_pcm(_tone(0.5), sample_rate_hz=16_000)
    s.close()


def test_streaming_load_closes_encoder_if_classifier_load_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ser._internal.analysis.streaming as streaming_mod
    import ser._internal.repr.onnx_stream_xlsr as stream_onnx_mod

    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "leak_load.ser", dim=16)
    closed = False

    class _FakeOnnxBackend(_SyntheticStatefulEncoder):
        def __init__(self, **_kwargs: Any) -> None:
            super().__init__(hidden_size=8)

        def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(stream_onnx_mod, "OnnxStreamXLSRBackend", _FakeOnnxBackend)
    monkeypatch.setattr(
        streaming_mod,
        "load_classifier_payload",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("corrupted payload")),
    )
    with pytest.raises(ValueError, match="corrupted payload"):
        StreamingAnalyzer.load(
            profile="medium",
            model_path=stream_path,
            expected_sha256=stream_sha,
            frontend_onnx_path=tmp_path / "fe.onnx",
            step_onnx_path=tmp_path / "st.onnx",
            config=StreamConfig(isolation="inline"),
        )
    assert closed is True


def test_causal_norm_var_floor_prevents_silence_to_speech_gain_overshoot() -> None:
    rng = np.random.default_rng(7)
    sil = (rng.standard_normal(16_000) * (10.0 ** (-65.0 / 20.0))).astype(np.float32)
    speech = _tone(0.5, freq_hz=300.0)
    wav = np.concatenate([sil, speech])

    unfloored = StreamingCausalNorm(var_floor=0.0).push(wav)
    floored = StreamingCausalNorm().push(wav)
    # Without a variance floor, -65 dBFS silence gets blown up to unit variance and causes
    # larger onset overshoot; the default -50 dBFS floor (1e-5) keeps silence quiet and damps onset.
    assert float(np.std(unfloored[:16_000])) > 0.8
    assert float(np.std(floored[:16_000])) < 0.25
    assert float(np.max(np.abs(floored[16_000 : 16_000 + 800]))) < float(
        np.max(np.abs(unfloored[16_000 : 16_000 + 800]))
    )

    with pytest.raises(ValueError, match="var_floor"):
        StreamingCausalNorm(var_floor=-1e-5)
    with pytest.raises(ValueError, match="var_floor"):
        StreamingCausalNorm(var_floor=float("nan"))


@pytest.mark.parametrize("frame_config", [{}, {"frame_mode": "hop"}], ids=["default", "explicit"])
def test_stream_session_skips_leading_silence_hops_and_preserves_frame_coverage(
    tmp_path: Path,
    frame_config: dict[str, Any],
) -> None:
    stream_path, stream_sha = _write_streaming_artifact(
        tmp_path / "sil_guard.ser", dim=16, with_vad_trunk=True
    )
    enc = _SyntheticStatefulEncoder(hidden_size=8)
    schema_stream = load_stream_event_schema("ser.stream/v1")

    rng = np.random.default_rng(11)
    leading_sil = (rng.standard_normal(4 * STREAM_HOP_SAMPLES) * (10.0 ** (-65.0 / 20.0))).astype(
        np.float32
    )
    speech = _tone(1.6, freq_hz=440.0)

    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(
            min_duration_s=0.3,
            min_emit_hops=2,
            emit_interval_hops=1,
            isolation="inline",
            **frame_config,
        ),
    ) as analyzer:
        with analyzer.open_stream(language="en") as s:
            partials_sil = s.push_pcm(leading_sil, sample_rate_hz=16_000)
            # Leading silent hops must not invoke the encoder or pollute its KV cache.
            assert enc.hop_calls == 0
            assert partials_sil and all(p["status"] == "silent" for p in partials_sil)
            s.push_pcm(speech, sample_rate_hz=16_000)
            assert enc.hop_calls > 0
            final_with_sil = s.finalize()
            assert final_with_sil["record"]["status"] == "ok"
            assert validate(final_with_sil, schema_stream) == []
            assert (
                validate(final_with_sil["record"], utterance_record_json_schema("ser.utterance/v3"))
                == []
            )
            assert record_type_errors(final_with_sil["record"], UtteranceRecordV3) == []
            frames = final_with_sil["record"]["frames"]
            assert frames is not None and frames[0]["start_s"] == 0.0
            assert len(frames) == enc.hop_calls == 6
            assert frames[-1]["end_s"] == pytest.approx(
                final_with_sil["record"]["audio"]["duration_s"], abs=1e-3
            )
            covered_to = 0.0
            for frame in frames:
                assert frame["start_s"] <= covered_to + 1e-9
                covered_to = max(covered_to, frame["end_s"])

        with analyzer.open_stream(language="en") as s_clean:
            s_clean.push_pcm(speech, sample_rate_hz=16_000)
            final_clean = s_clean.finalize()
            assert final_clean["record"]["status"] == "ok"
            assert final_with_sil["record"]["labels"] is not None
            assert final_clean["record"]["labels"] is not None
            max_dp = max(
                abs(final_with_sil["record"]["labels"][k] - final_clean["record"]["labels"][k])
                for k in final_clean["record"]["labels"]
            )
            assert max_dp < 0.05


@pytest.mark.parametrize("frame_mode", ["hop", "phrase"])
def test_stream_config_accepts_frame_modes(frame_mode: typing.Literal["hop", "phrase"]) -> None:
    validate_stream_config(StreamConfig(frame_mode=frame_mode))
    validate_stream_config(
        StreamConfig(
            frame_mode=frame_mode, phrase_pause_hops=1, phrase_min_active_hops=1, phrase_max_hops=1
        )
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"frame_mode": "unknown"},
        {"frame_mode": None},
        {"phrase_pause_hops": True},
        {"phrase_pause_hops": 0},
        {"phrase_pause_hops": 2.0},
        {"phrase_min_active_hops": True},
        {"phrase_min_active_hops": 0},
        {"phrase_max_hops": True},
        {"phrase_max_hops": 0},
        {"phrase_max_hops": 3},
    ],
)
def test_stream_config_rejects_invalid_phrase_fields(fields: dict[str, Any]) -> None:
    with pytest.raises(AnalysisUsageError, match="Invalid stream configuration"):
        validate_stream_config(StreamConfig(**fields))


@pytest.mark.parametrize("raw_hops", [False, True], ids=["xlsr", "raw"])
def test_phrase_frames_exclude_leading_pauses_and_trailing_silence(
    tmp_path: Path, raw_hops: bool
) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "phrases.ser")
    encoder = _SyntheticRawHopEncoder() if raw_hops else _SyntheticStatefulEncoder()
    prefix = 0 if raw_hops else STREAM_FRAME_TAIL
    wav = np.concatenate(
        (
            np.zeros(prefix + STREAM_HOP_SAMPLES, dtype=np.float32),
            _tone(1.28, freq_hz=330.0),
            np.zeros(2 * STREAM_HOP_SAMPLES, dtype=np.float32),
            _tone(1.28, freq_hz=540.0),
            np.zeros(STREAM_HOP_SAMPLES // 2, dtype=np.float32),
        )
    )
    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, encoder),
        config=StreamConfig(frame_mode="phrase"),
    ) as analyzer:
        with analyzer.open_stream(language="en") as stream:
            stream.push_pcm(wav)
            final = stream.finalize()

    record = final["record"]
    assert record["status"] == "ok"
    assert validate(final, stream_event_json_schema("ser.stream/v1")) == []
    assert validate(record, utterance_record_json_schema("ser.utterance/v3")) == []
    frames = record["frames"]
    assert frames is not None and len(frames) == 2
    offset_s = prefix / 16_000
    assert [frame["start_s"] for frame in frames] == pytest.approx(
        [0.32 + offset_s, 2.24 + offset_s]
    )
    assert [frame["end_s"] for frame in frames] == pytest.approx([1.6 + offset_s, 3.52 + offset_s])
    assert frames[-1]["end_s"] < final["elapsed_s"]
    assert frames[0]["labels"] != frames[1]["labels"]
    assert record["dimensions"] is not None
    assert all(frame["dimensions"] is not None for frame in frames)
    assert frames[0]["dimensions"] != frames[1]["dimensions"]


@pytest.mark.parametrize("raw_hops", [False, True], ids=["xlsr", "raw"])
def test_phrase_frames_cap_active_hops_keep_short_tail_and_reset(
    tmp_path: Path, raw_hops: bool
) -> None:
    stream_path, stream_sha = _write_streaming_artifact(
        tmp_path / "phrases.ser", with_vad_trunk=False
    )
    encoder = _SyntheticRawHopEncoder() if raw_hops else _SyntheticStatefulEncoder()
    offset_s = 0.0 if raw_hops else STREAM_FRAME_TAIL / 16_000

    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, encoder),
        config=StreamConfig(frame_mode="phrase", phrase_max_hops=4),
    ) as analyzer:
        with analyzer.open_stream(language="en") as stream:
            stream.push_pcm(_tone(1.6 + offset_s, freq_hz=540.0))
            stream.reset()
            stream.push_pcm(_tone(2.72 + offset_s))
            final = stream.finalize(reset=False)

    record = final["record"]
    assert record["status"] == "ok"
    assert validate(record, utterance_record_json_schema("ser.utterance/v3")) == []
    frames = record["frames"]
    assert frames is not None and len(frames) == 3
    assert [frame["start_s"] for frame in frames] == pytest.approx(
        [offset_s, 1.28 + offset_s, 2.56 + offset_s]
    )
    assert [frame["end_s"] for frame in frames] == pytest.approx(
        [1.28 + offset_s, 2.56 + offset_s, final["elapsed_s"]]
    )
    assert frames[-1]["end_s"] <= final["elapsed_s"]
    assert record["dimensions"] is None
    assert all(frame["dimensions"] is None for frame in frames)


def _phrase_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    raw_hops: bool = False,
    single: bool = False,
    floor: float | None = None,
    language: LanguageHint = "en",
    missing_vad: bool = False,
    invalid_tail: bool = False,
) -> UtteranceRecordV3:
    from ser._internal.models.artifact_safe import SafeClassifier

    def run_hop(
        self: _SyntheticStatefulEncoder, audio_window: np.ndarray, state: StreamState
    ) -> tuple[np.ndarray, StreamState]:
        self.hop_calls += 1
        mean = -1.0 if self.hop_calls <= 4 else 1.0
        return np.full((self.chunk_frames, self.hidden_size), mean, dtype=np.float32), state

    def proba(self: SafeClassifier, pooled: np.ndarray) -> np.ndarray:
        # Between-phrase variance flips the pooled prediction even though each phrase is calm.
        if pooled[0, 8] > 0.5:
            return np.array([[0.2, 0.2, 0.2, 0.4]])
        if pooled[0, 0] < 0:
            return np.array([[0.05, 0.85, 0.05, 0.05]])
        return np.array([[0.05, np.nan if invalid_tail else 0.70, 0.15, 0.10]])

    def vad(self: SafeClassifier, pooled: np.ndarray) -> np.ndarray | None:
        if pooled[0, 0] < 0:
            return np.array([[-0.6, 0.6, 0.3]])
        return None if missing_vad else np.array([[0.6, -0.3, 0.0]])

    monkeypatch.setattr(_SyntheticStatefulEncoder, "run_hop", run_hop)
    monkeypatch.setattr(SafeClassifier, "predict_proba", proba)
    monkeypatch.setattr(SafeClassifier, "predict_bounded_vad", vad)
    path, sha = _write_streaming_artifact(
        tmp_path / "turn.ser", confidence_floor=floor, proven_languages=("en",)
    )
    encoder = _SyntheticRawHopEncoder() if raw_hops else _SyntheticStatefulEncoder()
    parts = [np.zeros(0 if raw_hops else STREAM_FRAME_TAIL, dtype=np.float32), _tone(1.28)]
    if not single:
        parts.extend([np.zeros(2 * STREAM_HOP_SAMPLES, dtype=np.float32), _tone(2.56)])
    with StreamingAnalyzer._from_encoder(
        model_path=path,
        expected_sha256=sha,
        encoder=cast(StatefulStreamEncoder, encoder),
        config=StreamConfig(frame_mode="phrase"),
    ) as analyzer:
        with analyzer.open_stream(language="en") as stream:
            partials = stream.push_pcm(np.concatenate(parts))
            if not single:
                if floor is None:
                    assert partials[-1]["top_label"] == "sad"
                else:
                    assert partials[-1]["status"] == "low_confidence"
            cached = stream._phrase_frames
            final = stream.finalize(language=language)
            if missing_vad:
                assert cached[0]["dimensions"] is not None

    record = final["record"]
    assert validate(final, stream_event_json_schema("ser.stream/v1")) == []
    assert validate(record, utterance_record_json_schema("ser.utterance/v3")) == []
    assert record_type_errors(record, UtteranceRecordV3) == []
    return record


@pytest.mark.parametrize("raw_hops", [False, True], ids=["xlsr", "raw"])
def test_phrase_turn_weights_labels_and_dimensions_by_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_hops: bool
) -> None:
    record = _phrase_turn(tmp_path, monkeypatch, raw_hops=raw_hops)
    assert record["status"] == "ok"
    assert record["top_label"] == "calm"
    frames = record["frames"]
    assert frames is not None and len(frames) == 2
    assert [f["end_s"] - f["start_s"] for f in frames] == pytest.approx([1.28, 2.56])
    first, second = frames
    assert [f["labels"]["calm"] for f in frames] == pytest.approx([0.85, 0.70])
    assert record["labels"] == pytest.approx(
        {k: (v + 2 * second["labels"][k]) / 3 for k, v in first["labels"].items()}
    )
    a, b = first["dimensions"], second["dimensions"]
    assert a is not None and b is not None and a != b
    assert record["dimensions"] == pytest.approx(
        {
            "valence": (a["valence"] + 2 * b["valence"]) / 3,
            "arousal": (a["arousal"] + 2 * b["arousal"]) / 3,
            "dominance": (a["dominance"] + 2 * b["dominance"]) / 3,
        }
    )


@pytest.mark.parametrize("raw_hops", [False, True], ids=["xlsr", "raw"])
def test_single_phrase_matches_frame_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_hops: bool
) -> None:
    record = _phrase_turn(tmp_path, monkeypatch, raw_hops=raw_hops, single=True)
    frames = record["frames"]
    assert frames is not None and len(frames) == 1
    assert record["labels"] == frames[0]["labels"]
    assert record["dimensions"] == frames[0]["dimensions"]


def test_phrase_policy_accepts_confident_phrases_despite_pooled_variance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _phrase_turn(tmp_path, monkeypatch, floor=0.65)
    assert record["status"] == "ok"
    assert record["confidence"] == pytest.approx(0.75)
    assert record["frames"] is not None and len(record["frames"]) == 2


@pytest.mark.parametrize(
    ("language", "status"), [("en", "low_confidence"), ("pt", "language_unproven")]
)
def test_phrase_policy_withholds_weighted_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: LanguageHint, status: str
) -> None:
    record = _phrase_turn(tmp_path, monkeypatch, floor=0.76, language=language)
    assert record["status"] == status
    assert record["frames"] is None
    assert record["labels"] is None
    assert record["top_label"] is None
    assert record["confidence"] is None
    assert record["uncertainty"] is None
    dims = pytest.approx({"valence": 0.2, "arousal": 0.0, "dominance": 0.1})
    assert record["dimensions"] == (dims if status == "low_confidence" else None)
    output = record.get("unaccepted_model_output")
    assert output is not None
    assert output["scores"] == pytest.approx(
        {"angry": 0.05, "calm": 0.75, "happy": 0.35 / 3, "sad": 0.25 / 3}
    )
    assert output["confidence"] == pytest.approx(0.75)
    assert output["language"] == language
    assert output["dimensions"] == dims


def test_phrase_missing_vad_clears_only_emitted_dimensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _phrase_turn(tmp_path, monkeypatch, missing_vad=True)
    assert record["status"] == "ok"
    assert record["dimensions"] is None
    frames = record["frames"]
    assert frames is not None and len(frames) == 2
    assert all(f["dimensions"] is None for f in frames)


def test_phrase_invalid_tail_precedes_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _phrase_turn(tmp_path, monkeypatch, invalid_tail=True, floor=0.65)
    assert record["status"] == "model_error"
    assert record["frames"] is None
    assert record["labels"] is None
    assert record["dimensions"] is None
    assert "unaccepted_model_output" not in record


def test_aggregate_phrase_frames_empty_single_and_zero_duration() -> None:
    from ser._internal.analysis.streaming import _aggregate_phrase_frames

    names = ("calm", "sad")
    first: UtteranceFrameV3 = {
        "start_s": 0.0,
        "end_s": 0.0,
        "labels": {"calm": 0.7, "sad": 0.2999999999999999},
        "dimensions": {"valence": 0.2, "arousal": 0.3, "dominance": -0.4},
    }
    second: UtteranceFrameV3 = {
        "start_s": 1.0,
        "end_s": 1.0,
        "labels": {"calm": 0.1, "sad": 0.9},
        "dimensions": {"valence": 0.4, "arousal": 0.1, "dominance": 0.2},
    }
    assert _aggregate_phrase_frames([], names) == (None, None)
    assert _aggregate_phrase_frames([first], names) == (first["labels"], first["dimensions"])
    scores, dims = _aggregate_phrase_frames([first, second], names)
    assert scores == pytest.approx({"calm": 0.4, "sad": 0.6})
    assert dims == pytest.approx({"valence": 0.3, "arousal": 0.2, "dominance": -0.1})


@pytest.mark.parametrize(
    "labels", [{"calm": math.nan, "sad": 0.2}, {"calm": 1.0}, {"calm": 0.1, "sad": 0.2}]
)
def test_aggregate_phrase_frames_rejects_invalid_scores(labels: dict[str, float]) -> None:
    from ser._internal.analysis.streaming import _aggregate_phrase_frames

    frame: UtteranceFrameV3 = {"start_s": 0.0, "end_s": 1.0, "labels": labels, "dimensions": None}
    assert _aggregate_phrase_frames([frame], ("calm", "sad")) == (None, None)


def test_phrase_mode_falls_back_when_no_hops_are_active(tmp_path: Path) -> None:
    stream_path, stream_sha = _write_streaming_artifact(tmp_path / "fallback.ser")
    # The priming samples pass the whole-turn RMS gate, but the scored hop is silent.
    wav = np.zeros(STREAM_FRAME_TAIL + STREAM_HOP_SAMPLES, dtype=np.float32)
    wav[:STREAM_FRAME_TAIL] = 0.25
    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, _SyntheticStatefulEncoder()),
        config=StreamConfig(frame_mode="phrase"),
    ) as analyzer:
        with analyzer.open_stream(language="en") as stream:
            stream.push_pcm(wav)
            final = stream.finalize()
    record = final["record"]
    assert record["status"] == "ok"
    assert record["frames"] == [
        {
            "start_s": 0.0,
            "end_s": final["elapsed_s"],
            "labels": record["labels"],
            "dimensions": record["dimensions"],
        }
    ]


def test_api_import_still_leaves_torch_scipy_ort_unloaded_after_stream_v1() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, ser.api; "
                "assert not ({'torch', 'scipy', 'sklearn', 'onnxruntime'} & set(sys.modules))"
            ),
        ],
        check=True,
    )


def test_streaming_finalize_language_override_resolves_late_stt_hint(tmp_path: Path) -> None:
    """Opening with language=None and passing verified language at finalize() emits a native ok v3 record."""
    stream_path, stream_sha = _write_streaming_artifact(
        tmp_path / "late_lang.ser",
        dim=16,
        with_vad_trunk=True,
        proven_languages=("en", "es"),
    )
    schema_stream = stream_event_json_schema("ser.stream/v1")
    schema_v3 = utterance_record_json_schema("ser.utterance/v3")
    wav = _tone(2.0, freq_hz=310.0)
    enc = _SyntheticStatefulEncoder(hidden_size=8)

    with StreamingAnalyzer._from_encoder(
        model_path=stream_path,
        expected_sha256=stream_sha,
        encoder=cast(StatefulStreamEncoder, enc),
        config=StreamConfig(isolation="inline", emit_interval_hops=2, min_emit_hops=2),
    ) as analyzer:
        with analyzer.open_stream(language=None) as stream:
            partials = stream.push_pcm(wav, sample_rate_hz=16_000)
            assert partials, "expected provisional partials before finalize"
            # Partials reflect opening hint (None -> language_unproven)
            assert partials[-1]["status"] == "language_unproven"
            # Late verified hint at finalize() resolves terminal policy cleanly
            final_ok = stream.finalize(reset=True, language="en")
            assert validate(final_ok, schema_stream) == []
            assert validate(final_ok["record"], schema_v3) == []
            assert final_ok["record"]["status"] == "ok"
            assert final_ok["record"]["top_label"] is not None
            assert final_ok["record"]["dimensions"] is not None

            # Reset session preserves original opening hint (None), NOT the one-shot override
            stream.push_pcm(wav, sample_rate_hz=16_000)
            final_default = stream.finalize(reset=True)
            assert final_default["record"]["status"] == "language_unproven"
            unacc_default = final_default["record"].get("unaccepted_model_output")
            assert unacc_default is not None
            assert unacc_default["language"] is None

            # Passing an unproven valid LanguageHint ("pt" not in ("en", "es")) records it in unaccepted output
            stream.push_pcm(wav, sample_rate_hz=16_000)
            final_unproven = stream.finalize(reset=False, language="pt")
            assert final_unproven["record"]["status"] == "language_unproven"
            unacc_unproven = final_unproven["record"].get("unaccepted_model_output")
            assert unacc_unproven is not None
            assert unacc_unproven["language"] == "pt"

        # Invalid language raises AnalysisUsageError without corrupting analyzer slot count
        with analyzer.open_stream(language=None) as stream2:
            stream2.push_pcm(wav, sample_rate_hz=16_000)
            with pytest.raises(AnalysisUsageError):
                stream2.finalize(language="invalid-lang-999")  # type: ignore[arg-type]
        assert analyzer.active_streams == 0


def test_running_stats_weights_rolling_ema_by_frame_count() -> None:
    """A 1-frame tail must carry 1/4 the rolling EMA weight of a 4-frame hop."""
    import math as _math

    from ser._internal.analysis.streaming import _RunningStats

    stats = _RunningStats(dim=2, decay_tau_s=1.0, hop_s=0.32)
    stats.update_batch(np.zeros((4, 2), dtype=np.float32))
    stats.update_batch(np.ones((1, 2), dtype=np.float32) * 10.0)
    pooled = stats.pooled_mean_std(use_rolling=True)
    decay_tail = _math.exp(-0.08 / 1.0)
    expected_mean = 10.0 / (4.0 * decay_tail + 1.0)
    assert float(pooled[0, 0]) == pytest.approx(expected_mean, rel=1e-6)


class _SyntheticFastConformerEncoder:
    """Deterministic sequence encoder recording every phrase call for parity tests."""

    def __init__(self, hidden_size: int = 8) -> None:
        self._hidden_size = hidden_size
        self.calls: list[int] = []
        self.closed = False

    @property
    def backend_id(self) -> str:
        return "onnx_fastconformer"

    @property
    def feature_dim(self) -> int:
        return self._hidden_size

    def encode_sequence(self, audio: Any, sample_rate: int) -> Any:
        from ser._internal.repr.backend import EncodedSequence

        assert sample_rate == 16_000
        self.calls.append(int(audio.size))
        n_frames = max(1, int(round(audio.size / 1280)))
        dur = float(audio.size) / float(sample_rate)
        step = dur / float(n_frames)
        starts = np.arange(n_frames, dtype=np.float64) * step
        ends = starts + step
        ends[-1] = dur
        energy = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        zc = float(np.mean(audio[1:] * audio[:-1] < 0.0)) if audio.size > 1 else 0.0
        base = np.linspace(-1.0, 1.0, self._hidden_size, dtype=np.float32)
        frames = np.stack(
            [
                (base * (0.5 + energy * 4.0) + zc * 2.0 + 0.01 * idx).astype(np.float32)
                for idx in range(n_frames)
            ],
            axis=0,
        )
        return EncodedSequence(
            embeddings=frames,
            frame_start_seconds=starts,
            frame_end_seconds=ends,
            backend_id=self.backend_id,
        )

    def close(self) -> None:
        self.closed = True


def _write_fastconformer_batch_artifact(
    path: Path,
    *,
    dim: int = 16,
    with_vad_trunk: bool = True,
) -> tuple[Path, str]:
    from ser._internal.repr.onnx_fastconformer import (
        PINNED_FASTCONFORMER_ONNX_ALTERNATES,
        PINNED_FASTCONFORMER_SOURCE_SHA256,
    )

    (repo_id, revision, layer_policy), graphs = next(
        iter(PINNED_FASTCONFORMER_ONNX_ALTERNATES.items())
    )
    pin = graphs[0]
    source_sha = PINNED_FASTCONFORMER_SOURCE_SHA256[(repo_id, revision)]
    policy = ReadingPolicy(
        confidence_floor=0.30,
        proven_language_set_id="stream-test/v1",
        proven_languages=("en", "es", "pt"),
    )
    raw = encode_model(
        _make_stream_head(dim=dim),
        model_id="fastconformer-phrase-fixture",
        profile="medium",
        encoder_model_id=f"{repo_id}@{revision}",
        encoder_layer_policy=layer_policy,
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=10.0,
        frame_stride_seconds=10.0,
        datasets=(LicenceRecord("fixture", "cc-by-4.0", "open", "https://example.org"),),
        training_audio=TrainingAudioForm(16_000, 1, True),
        reading_policy=policy,
        encoder_runtime=EncoderRuntime(
            kind="onnx-fastconformer-int8",
            onnx_sha256=pin.sha256,
            onnx_size_bytes=pin.size_bytes,
            source_sha256=dict(source_sha),
        ),
        vad_trunk=_make_vad_trunk(dim=dim) if with_vad_trunk else None,
        created_at="2027-01-01T00:00:00Z",
    )
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def test_fastconformer_phrase_streaming_encodes_incrementally_and_matches_batch_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path, model_sha = _write_fastconformer_batch_artifact(tmp_path / "parakeet.ser")

    # 1. Default hop mode MUST still refuse non-streaming FastConformer artifacts fail-closed.
    with pytest.raises(AnalysisModelLoadError, match="requires a streaming model artifact"):
        StreamingAnalyzer.load(
            profile="medium",
            model_path=model_path,
            expected_sha256=model_sha,
            config=StreamConfig(frame_mode="hop"),
        )

    # 2. Phrase mode loads via StreamingAnalyzer.load with pinned FastConformer ONNX loader.
    synth = _SyntheticFastConformerEncoder(hidden_size=8)
    fake_graph = tmp_path / "parakeet.onnx"
    fake_graph.write_bytes(b"fake")
    loaded_args: dict[str, object] = {}

    def fake_loader(
        onnx_path: Path | str,
        *,
        expected_sha256: str,
        expected_size_bytes: int,
        max_threads: int,
        **_kwargs: object,
    ) -> _SyntheticFastConformerEncoder:
        loaded_args.update(
            onnx_path=Path(onnx_path),
            expected_sha256=expected_sha256,
            expected_size_bytes=expected_size_bytes,
            max_threads=max_threads,
        )
        return synth

    monkeypatch.setattr(
        "ser._internal.repr.onnx_fastconformer.load_verified_fastconformer_onnx_encoder",
        fake_loader,
    )

    cfg = StreamConfig(
        frame_mode="phrase",
        silence_rms_dbfs=-45.0,
        phrase_pause_hops=2,
        phrase_min_active_hops=4,
        phrase_max_hops=6,
        emit_interval_hops=2,
        min_emit_hops=2,
    )
    # 0.32s lead sil + 1.28s speech (4 hops) + 0.64s pause (2 hops -> flush 1!)
    # + 2.56s speech (8 hops -> max_hops=6 flush 2 + 2 hops left) + 0.16s active tail (flush 3 in finalize!)
    wav = np.concatenate(
        (
            np.zeros(STREAM_HOP_SAMPLES, dtype=np.float32),
            _tone(1.28, freq_hz=280.0),
            np.zeros(2 * STREAM_HOP_SAMPLES, dtype=np.float32),
            _tone(2.56, freq_hz=520.0),
            _tone(0.16, freq_hz=520.0),
        )
    )
    with StreamingAnalyzer.load(
        profile="medium",
        model_path=model_path,
        expected_sha256=model_sha,
        onnx_path=fake_graph,
        config=cfg,
    ) as analyzer:
        assert loaded_args["onnx_path"] == fake_graph.resolve()
        with analyzer.open_stream(language=None) as stream:
            partials: list[StreamPartialEvent] = []
            for off in range(0, wav.size, STREAM_HOP_SAMPLES):
                partials.extend(stream.push_pcm(wav[off : off + STREAM_HOP_SAMPLES]))
            # Phrases 1 and 2 must already have been encoded DURING push_pcm (before finalize)!
            assert len(synth.calls) == 2
            assert synth.calls == [4 * STREAM_HOP_SAMPLES, 6 * STREAM_HOP_SAMPLES]
            # Partials after phrase 1 closed carry scored results without extra encoder calls.
            assert any(p["status"] == "language_unproven" for p in partials)
            assert len(synth.calls) == 2

            final = stream.finalize(reset=False, language="en")
            # Finalize encodes ONLY the final short phrase (2 hops + 0.16s tail).
            assert len(synth.calls) == 3
            assert synth.calls[-1] == 2 * STREAM_HOP_SAMPLES + int(round(0.16 * 16_000))

    assert synth.closed
    record = final["record"]
    assert record["status"] == "ok"
    assert validate(final, stream_event_json_schema("ser.stream/v1")) == []
    assert validate(record, utterance_record_json_schema("ser.utterance/v3")) == []
    frames = record["frames"]
    assert frames is not None and len(frames) == 3
    from ser._internal.analysis.pipeline import segment_active_phrases

    expected_spans = segment_active_phrases(
        wav,
        16_000,
        silence_rms_dbfs=cfg.silence_rms_dbfs,
        phrase_pause_hops=cfg.phrase_pause_hops,
        phrase_min_active_hops=cfg.phrase_min_active_hops,
        phrase_max_hops=cfg.phrase_max_hops,
    )
    assert [f["start_s"] for f in frames] == pytest.approx([s / 16_000 for s, _ in expected_spans])
    assert [f["end_s"] for f in frames] == pytest.approx([e / 16_000 for _, e in expected_spans])
