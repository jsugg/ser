"""Unit tests for FastConformer 128-mel frontend, offline Parakeet ONNX, and Nemotron streaming ONNX."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ser._internal.analysis.errors import AnalysisModelLoadError
from ser._internal.models.artifact_safe import (
    DecoupledVadTrunkWeights,
    EncoderRuntime,
    InvalidModelDataError,
    LayerNormParams,
    NormLinearLayer,
    ResidualBlockWeights,
    ResidualHeadWeights,
    ScaledResidualHead,
    StreamEncoderRuntime,
    encode_model,
    verify_artifact,
)
from ser._internal.repr import onnx_fastconformer, onnx_stream_nemotron, onnx_xlsr
from ser._internal.repr.mel_frontend import (
    FASTCONFORMER_MEL_BINS,
    StreamingCausalMelFrontend,
    build_hann_window_400_in_512,
    build_slaney_mel_filterbank,
    extract_fastconformer_log_mel,
)
from ser._internal.repr.onnx_fastconformer import (
    FASTCONFORMER_ONNX_INPUT_NAME,
    FASTCONFORMER_ONNX_OUTPUT_NAME,
    load_verified_fastconformer_onnx_encoder,
)
from ser._internal.repr.onnx_xlsr import OnnxGraphDigestMismatch, PinnedOnnxGraph
from ser.api import (
    AnalysisConfig,
    LicenceRecord,
    StreamConfig,
    StreamingAnalyzer,
    TrainingAudioForm,
    UtteranceAnalyzer,
)

_PK_REPO = "nvidia/parakeet-tdt-0.6b-v3"
_PK_REV = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
_PK_MODEL_ID = f"{_PK_REPO}@{_PK_REV}"
_NM_REPO = "nvidia/nemotron-3.5-asr-streaming-0.6b"
_NM_REV = "ea30d66debe3740a08b573244286791d423d6b3e"
_NM_MODEL_ID = f"{_NM_REPO}@{_NM_REV}"
_DUMMY_FC_SOURCES = {
    "config.json": "1" * 64,
    "model.safetensors": "2" * 64,
    "processor_config.json": "3" * 64,
}


def _tone(duration_s: float, rate: int = 16_000, freq_hz: float = 260.0) -> NDArray[np.float32]:
    t = np.arange(round(duration_s * rate), dtype=np.float64) / rate
    sig = 0.2 * np.sin(2.0 * np.pi * freq_hz * t) + 0.05 * np.sin(2.0 * np.pi * 520.0 * t)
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


def _make_head(dim: int = 32, hidden: int = 16) -> ScaledResidualHead:
    rng = np.random.default_rng(7)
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


def _make_vad(dim: int = 32, hidden: int = 12) -> DecoupledVadTrunkWeights:
    rng = np.random.default_rng(11)
    return DecoupledVadTrunkWeights(
        layers=(_make_norm_linear(rng, dim, hidden), _make_norm_linear(rng, hidden, hidden)),
        output=(
            rng.normal(scale=0.2, size=(hidden, 3)).astype(np.float32),
            rng.normal(scale=0.05, size=(3,)).astype(np.float32),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Pure-NumPy 128-mel frontend tests
# ---------------------------------------------------------------------------
def test_mel_filterbank_and_window_invariants() -> None:
    fb = build_slaney_mel_filterbank()
    assert fb.shape == (128, 257)
    assert fb.dtype == np.float32
    assert not fb.flags.writeable
    assert float(fb.min()) >= 0.0
    assert float(fb.sum()) > 0.0

    win = build_hann_window_400_in_512()
    assert win.shape == (512,)
    assert not win.flags.writeable
    assert np.all(win[:56] == 0.0)
    assert np.all(win[456:] == 0.0)
    assert float(win[256]) > 0.99


def test_offline_log_mel_normalized_and_unnormalized() -> None:
    wav = _tone(3.0)
    unnorm = extract_fastconformer_log_mel(wav, normalize_per_feature=False)
    norm = extract_fastconformer_log_mel(wav, normalize_per_feature=True)
    assert unnorm.shape == (300, FASTCONFORMER_MEL_BINS)
    assert norm.shape == (300, FASTCONFORMER_MEL_BINS)
    assert np.all(np.isfinite(unnorm)) and np.all(np.isfinite(norm))
    assert float(np.max(np.abs(norm.mean(axis=0)))) < 2e-4
    assert float(np.max(np.abs(norm.std(axis=0, ddof=1) - 1.0))) < 2e-3


@pytest.mark.parametrize("chunk_size", [100, 777, 3200, 5120])
def test_streaming_causal_mel_matches_offline_exactly(chunk_size: int) -> None:
    rng = np.random.default_rng(42)
    wav = (_tone(3.2) + 0.03 * rng.standard_normal(round(3.2 * 16_000))).astype(np.float32)
    offline = extract_fastconformer_log_mel(wav, normalize_per_feature=False)

    fe = StreamingCausalMelFrontend()
    parts: list[NDArray[np.float32]] = []
    for i in range(0, wav.size, chunk_size):
        out = fe.push(wav[i : i + chunk_size])
        if out.shape[0] > 0:
            parts.append(out)
    flushed = fe.flush()
    if flushed.shape[0] > 0:
        parts.append(flushed)
    streamed = np.vstack(parts)
    assert streamed.shape == offline.shape
    assert float(np.max(np.abs(streamed - offline))) < 1e-5


def test_streaming_causal_mel_has_zero_future_leak() -> None:
    rng = np.random.default_rng(9)
    wav = (_tone(3.0) + 0.02 * rng.standard_normal(48_000)).astype(np.float32)
    wav_mut = wav.copy()
    # Mutate everything after 2.0 s (sample 32_000)
    wav_mut[32_000:] = rng.standard_normal(16_000).astype(np.float32) * 0.8

    def _run(sig: NDArray[np.float32]) -> NDArray[np.float32]:
        fe = StreamingCausalMelFrontend()
        chunks = [fe.push(sig[i : i + 1600]) for i in range(0, sig.size, 1600)]
        chunks.append(fe.flush())
        return np.vstack([c for c in chunks if c.shape[0] > 0])

    a = _run(wav)
    b = _run(wav_mut)
    # Frame 190 covers samples up to 190*160 + 200 = 30_600 < 32_000 -> strictly zero diff!
    assert float(np.max(np.abs(a[:190] - b[:190]))) == 0.0


# ---------------------------------------------------------------------------
# 2. Offline FastConformer ONNX backend + UtteranceAnalyzer tests
# ---------------------------------------------------------------------------
class _FakeFastConformerOfflineSession:
    def __init__(self, hidden_size: int = 16) -> None:
        self.hidden_size = hidden_size
        self.seen_shapes: list[tuple[int, ...]] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                name=FASTCONFORMER_ONNX_INPUT_NAME,
                shape=[1, "time", FASTCONFORMER_MEL_BINS],
                type="tensor(float)",
            )
        ]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                name=FASTCONFORMER_ONNX_OUTPUT_NAME,
                shape=[1, "out_time", self.hidden_size],
                type="tensor(float)",
            )
        ]

    def run(
        self, output_names: list[str] | None, feed: dict[str, NDArray[np.float32]]
    ) -> list[NDArray[np.float32]]:
        assert output_names == [FASTCONFORMER_ONNX_OUTPUT_NAME]
        mel = feed[FASTCONFORMER_ONNX_INPUT_NAME]
        self.seen_shapes.append(tuple(int(x) for x in mel.shape))
        t_out = max(1, (int(mel.shape[1]) + 7) // 8)
        # Deterministic hidden frames derived from mel energy
        out = np.zeros((1, t_out, self.hidden_size), dtype=np.float32)
        for idx in range(t_out):
            seg = mel[0, idx * 8 : (idx + 1) * 8, :]
            out[0, idx, :] = np.resize(seg.mean(axis=0), self.hidden_size)
        return [out]


def test_offline_fastconformer_loader_and_utterance_analyzer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph_bytes = b"fake-parakeet-onnx-int8-graph-payload"
    graph_path = tmp_path / "parakeet.onnx"
    graph_path.write_bytes(graph_bytes)
    graph_sha = hashlib.sha256(graph_bytes).hexdigest()

    fake_sess = _FakeFastConformerOfflineSession(hidden_size=16)
    monkeypatch.setattr(
        onnx_fastconformer, "_create_onnx_session", lambda _p, *, max_threads: fake_sess
    )
    monkeypatch.setattr(
        onnx_fastconformer,
        "PINNED_FASTCONFORMER_SOURCE_SHA256",
        MappingProxyType({(_PK_REPO, _PK_REV): MappingProxyType(_DUMMY_FC_SOURCES)}),
    )
    monkeypatch.setattr(
        onnx_fastconformer,
        "PINNED_FASTCONFORMER_ONNX_GRAPHS",
        MappingProxyType(
            {
                (_PK_REPO, _PK_REV, "layers:10,11"): PinnedOnnxGraph(
                    sha256=graph_sha,
                    size_bytes=len(graph_bytes),
                    opset_version=17,
                    quantization_options=(),
                    layer_policy="layers:10,11",
                )
            }
        ),
    )

    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()

    # 1. Direct loader tamper check
    with pytest.raises(OnnxGraphDigestMismatch):
        load_verified_fastconformer_onnx_encoder(
            graph_path,
            expected_sha256="0" * 64,
            expected_size_bytes=len(graph_bytes),
            max_threads=2,
            staging_dir=stage_dir,
        )

    # 2. Direct loader multi-chunk encode_sequence (>10 s)
    trim_calls = 0

    def _trim() -> None:
        nonlocal trim_calls
        trim_calls += 1

    enc = load_verified_fastconformer_onnx_encoder(
        graph_path,
        expected_sha256=graph_sha,
        expected_size_bytes=len(graph_bytes),
        max_threads=2,
        staging_dir=stage_dir,
        between_chunks=_trim,
    )
    seq = enc.encode_sequence(_tone(12.2), 16_000)
    assert seq.backend_id == "onnx_fastconformer"
    assert seq.embeddings.shape[1] == 16
    assert trim_calls == 1
    assert seq.frame_start_seconds[0] == pytest.approx(0.0)
    assert seq.frame_end_seconds[-1] == pytest.approx(12.2)
    enc.close()

    # 3. End-to-end UtteranceAnalyzer.load(..., profile="medium") with onnx-fastconformer-int8 .ser
    raw_model = encode_model(
        _make_head(dim=32),
        vad_trunk=_make_vad(dim=32),
        model_id="v17-test-parakeet",
        profile="medium",
        encoder_model_id=_PK_MODEL_ID,
        encoder_layer_policy="layers:10,11",
        encoder_runtime=EncoderRuntime(
            onnx_sha256=graph_sha,
            onnx_size_bytes=len(graph_bytes),
            source_sha256=dict(_DUMMY_FC_SOURCES),
            kind="onnx-fastconformer-int8",
        ),
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        created_at="2026-12-15T12:00:00Z",
    )
    model_path = tmp_path / "parakeet.ser"
    model_path.write_bytes(raw_model)
    verified = verify_artifact(raw_model)
    assert verified.encoder_spec is not None
    assert verified.encoder_spec.backend_id == "onnx_fastconformer"
    assert verified.encoder_runtime is not None
    assert verified.encoder_runtime.kind == "onnx-fastconformer-int8"

    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", str(graph_path))
    with UtteranceAnalyzer.load(
        profile="medium",
        model_path=model_path,
        config=AnalysisConfig(isolation="inline", max_threads=2),
    ) as analyzer:
        rec = analyzer.analyze_v3(_tone(2.5), sample_rate_hz=16_000)
        assert rec["status"] == "ok"
        assert rec["labels"] is not None
        assert rec["dimensions"] is not None
        assert set(rec["dimensions"].keys()) == {"valence", "arousal", "dominance"}


# ---------------------------------------------------------------------------
# 3. Stateful Nemotron streaming ONNX + StreamingAnalyzer tests
# ---------------------------------------------------------------------------
class _FakeNemotronFrontendSession:
    def __init__(self, hidden_size: int = 16) -> None:
        self.hidden_size = hidden_size

    def get_inputs(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(name="mel", shape=[1, "mel_len", 128], type="tensor(float)"),
            SimpleNamespace(name="sub0_in", shape=[1, 1, "p0", 131], type="tensor(float)"),
            SimpleNamespace(name="sub1_in", shape=[1, 256, "p1", 68], type="tensor(float)"),
            SimpleNamespace(name="sub2_in", shape=[1, 256, "p2", 36], type="tensor(float)"),
        ]

    def run(
        self, _out: list[str] | None, feed: dict[str, NDArray[np.float32]]
    ) -> list[NDArray[np.float32]]:
        mel = feed["mel"]
        emb = np.zeros((1, 4, self.hidden_size), dtype=np.float32)
        for i in range(4):
            seg = mel[0, i * 6 : (i + 1) * 6, :]
            emb[0, i, :] = np.resize(seg.mean(axis=0), self.hidden_size)
        return [
            emb,
            np.zeros((1, 1, 1, 131), dtype=np.float32),
            np.zeros((1, 256, 1, 68), dtype=np.float32),
            np.zeros((1, 256, 1, 36), dtype=np.float32),
        ]


class _FakeNemotronStepSession:
    def __init__(
        self, *, layer: int = 12, chunk_frames: int = 4, left_frames: int = 56, hidden: int = 16
    ) -> None:
        self.layer = layer
        self.chunk_frames = chunk_frames
        self.left_frames = left_frames
        self.hidden = hidden
        self.past_lens: list[int] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                name="embeds", shape=[1, self.chunk_frames, self.hidden], type="tensor(float)"
            ),
            SimpleNamespace(
                name="kv_cache_in",
                shape=[self.layer, 2, 1, 8, self.left_frames, 128],
                type="tensor(float)",
            ),
            SimpleNamespace(
                name="conv_cache_in",
                shape=[self.layer, 1, self.hidden, 8],
                type="tensor(float)",
            ),
            SimpleNamespace(name="valid_past_len", shape=[1], type="tensor(int64)"),
        ]

    def run(self, _out: list[str] | None, feed: dict[str, Any]) -> list[NDArray[np.float32]]:
        emb: NDArray[np.float32] = feed["embeds"]
        kv: NDArray[np.float32] = feed["kv_cache_in"]
        conv: NDArray[np.float32] = feed["conv_cache_in"]
        vlen = int(feed["valid_past_len"][0])
        self.past_lens.append(vlen)
        # Mild state dependence so multi-stream isolation is genuinely exercised
        scale = np.float32(1.0 + 0.01 * float(vlen))
        return [
            (emb * scale).astype(np.float32),
            kv.copy(),
            conv.copy(),
        ]


def test_nemotron_streaming_end_to_end_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fe_bytes = b"fake-nemotron-frontend-onnx"
    st_bytes = b"fake-nemotron-step-int8-onnx"
    fe_path = tmp_path / "frontend.onnx"
    st_path = tmp_path / "step_dyn_int8.onnx"
    fe_path.write_bytes(fe_bytes)
    st_path.write_bytes(st_bytes)
    fe_sha = hashlib.sha256(fe_bytes).hexdigest()
    st_sha = hashlib.sha256(st_bytes).hexdigest()

    fake_fe = _FakeNemotronFrontendSession(hidden_size=16)
    fake_st = _FakeNemotronStepSession(layer=12, chunk_frames=4, left_frames=56, hidden=16)

    seen_staged_names: list[str] = []

    def _fake_create(path: Path, *, max_threads: int) -> Any:
        seen_staged_names.append(path.name)
        data = path.read_bytes()
        return fake_fe if data == fe_bytes else fake_st

    monkeypatch.setattr(onnx_stream_nemotron, "_create_onnx_session", _fake_create)
    monkeypatch.setattr(
        onnx_fastconformer,
        "PINNED_FASTCONFORMER_SOURCE_SHA256",
        MappingProxyType({(_NM_REPO, _NM_REV): MappingProxyType(_DUMMY_FC_SOURCES)}),
    )

    rt = StreamEncoderRuntime(
        frontend_onnx_sha256=fe_sha,
        frontend_onnx_size_bytes=len(fe_bytes),
        step_onnx_sha256=st_sha,
        step_onnx_size_bytes=len(st_bytes),
        source_sha256=dict(_DUMMY_FC_SOURCES),
        layer=12,
        chunk_frames=4,
        left_frames=56,
        kind="onnx-stream-fastconformer-int8",
        conv_left_frames=8,
    )
    raw = encode_model(
        _make_head(dim=32),
        vad_trunk=_make_vad(dim=32),
        model_id="v17-test-nemotron-l12",
        profile="medium",
        encoder_model_id=_NM_MODEL_ID,
        encoder_runtime=rt,
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=0.32,
        frame_stride_seconds=0.32,
        created_at="2026-12-15T12:00:00Z",
    )
    model_path = tmp_path / "nemotron.ser"
    model_path.write_bytes(raw)
    verified = verify_artifact(raw)
    assert verified.stream_encoder_runtime is not None
    assert verified.stream_encoder_runtime.kind == "onnx-stream-fastconformer-int8"
    assert verified.stream_encoder_runtime.conv_left_frames == 8

    # Offline UtteranceAnalyzer must refuse FastConformer streaming artifact
    with pytest.raises(AnalysisModelLoadError, match="onnx-stream-fastconformer-int8"):
        UtteranceAnalyzer.load(
            profile="medium",
            model_path=model_path,
            config=AnalysisConfig(isolation="inline"),
        )

    # Tampered step graph must fail SHA-256 verification
    bad_st = tmp_path / "bad_step.onnx"
    bad_st.write_bytes(b"X" * len(st_bytes))
    with pytest.raises(AnalysisModelLoadError, match="digest"):
        StreamingAnalyzer.load(
            model_path=model_path,
            frontend_onnx_path=fe_path,
            step_onnx_path=bad_st,
        )

    # Full StreamingAnalyzer lifecycle + pre-speech silence skip + 2 concurrent streams + late language
    with StreamingAnalyzer.load(
        model_path=model_path,
        frontend_onnx_path=fe_path,
        step_onnx_path=st_path,
        config=StreamConfig(max_concurrent_streams=2, max_threads=2, min_emit_hops=2),
    ) as analyzer:
        s1 = analyzer.open_stream()
        s2 = analyzer.open_stream()
        assert analyzer.active_streams == 2

        # Prepend 0.64 s of silence before 2.1 s of voice on s1; pure voice on s2
        silence = np.zeros(10_240, dtype=np.float32)
        pcm1 = np.concatenate([silence, _tone(2.1, freq_hz=220.0)])
        pcm2 = _tone(2.0, freq_hz=440.0)

        partials1 = []
        for i in range(0, pcm1.size, 3200):
            partials1.extend(s1.push_pcm(pcm1[i : i + 3200], sample_rate_hz=16_000))
        partials2 = s2.push_pcm(pcm2, sample_rate_hz=16_000)

        assert len(partials1) >= 1
        assert len(partials2) >= 1

        fin1 = s1.finalize(language="es")
        fin2 = s2.finalize(language="pt")
        assert fin1["record"]["status"] == "ok"
        assert fin2["record"]["status"] == "ok"
        assert fin1["record"]["dimensions"] is not None
        assert fin2["record"]["dimensions"] is not None
        assert fin1["record"]["frames"] is not None
        assert fin1["record"]["frames"][-1]["end_s"] == pytest.approx(pcm1.size / 16_000.0)
        s1.close()
        s2.close()
        assert analyzer.active_streams == 0

    # Ensure valid_past_len stepped by chunk_frames=4 (0, 4, 8, ...) and staged filenames stay distinct
    assert 0 in fake_st.past_lens and 4 in fake_st.past_lens
    assert "frontend.onnx" in seen_staged_names and "step_dyn_int8.onnx" in seen_staged_names


def test_fastconformer_manifest_rejects_missing_conv_left_or_wrong_sources() -> None:
    bad_rt = StreamEncoderRuntime(
        frontend_onnx_sha256="a" * 64,
        frontend_onnx_size_bytes=128,
        step_onnx_sha256="b" * 64,
        step_onnx_size_bytes=256,
        source_sha256=dict(_DUMMY_FC_SOURCES),
        layer=12,
        chunk_frames=4,
        left_frames=56,
        kind="onnx-stream-fastconformer-int8",
        conv_left_frames=None,
    )
    with pytest.raises(InvalidModelDataError, match="stream encoder runtime"):
        encode_model(
            _make_head(dim=32),
            model_id="v17-bad-nemotron",
            profile="medium",
            encoder_model_id=_NM_MODEL_ID,
            encoder_runtime=bad_rt,
            training_audio=TrainingAudioForm(16_000, 1, True),
            datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
            feature_version=1,
            pooling_strategy="mean_std",
            created_at="2026-12-15T12:00:00Z",
        )
    assert onnx_xlsr.ONNX_MAX_CHUNK_SECONDS == 10


def test_optional_input_norm_round_trip_and_scoring_parity() -> None:
    rng = np.random.default_rng(99)
    dim = 16
    in_norm_cat = LayerNormParams(
        weight=rng.uniform(0.5, 1.5, size=(dim,)).astype(np.float32),
        bias=rng.normal(scale=0.1, size=(dim,)).astype(np.float32),
        eps=1e-5,
    )
    in_norm_vad = LayerNormParams(
        weight=rng.uniform(0.5, 1.5, size=(dim,)).astype(np.float32),
        bias=rng.normal(scale=0.1, size=(dim,)).astype(np.float32),
        eps=1e-5,
    )
    base_head = _make_head(dim=dim, hidden=12)
    head_with_norm = ScaledResidualHead(
        classes=base_head.classes,
        residual_head=ResidualHeadWeights(
            projection=base_head.residual_head.projection,
            blocks=base_head.residual_head.blocks,
            output=base_head.residual_head.output,
            input_norm=in_norm_cat,
        ),
        mean=rng.normal(scale=0.3, size=(dim,)).astype(np.float64),
        scale=rng.uniform(0.5, 2.0, size=(dim,)).astype(np.float64),
    )
    base_vad = _make_vad(dim=dim, hidden=10)
    vad_with_norm = DecoupledVadTrunkWeights(
        layers=base_vad.layers,
        output=base_vad.output,
        input_norm=in_norm_vad,
    )

    raw = encode_model(
        head_with_norm,
        vad_trunk=vad_with_norm,
        model_id="v17-test-input-norm",
        profile="medium",
        encoder_model_id=_PK_MODEL_ID,
        encoder_runtime=EncoderRuntime(
            onnx_sha256="a" * 64,
            onnx_size_bytes=512,
            source_sha256=dict(
                onnx_fastconformer.PINNED_FASTCONFORMER_SOURCE_SHA256[(_PK_REPO, _PK_REV)]
            ),
            kind="onnx-fastconformer-int8",
        ),
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
        feature_version=1,
        pooling_strategy="mean_std",
        created_at="2026-12-15T12:00:00Z",
    )
    art = verify_artifact(raw)
    assert art._weights.residual_head is not None
    assert art._weights.residual_head.input_norm is not None
    assert art._weights.vad_trunk is not None
    assert art._weights.vad_trunk.input_norm is not None

    x = rng.normal(scale=2.0, size=(4, dim)).astype(np.float64)
    clf = art.classifier
    probs = clf.predict_proba(x)
    vad = clf.predict_bounded_vad(x)
    assert probs.shape == (4, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert vad is not None and vad.shape == (4, 3)
    assert float(np.max(np.abs(vad))) <= 1.0

    # Verify input_norm actually transforms the logits vs the un-normalized head
    raw_plain = encode_model(
        ScaledResidualHead(
            classes=base_head.classes,
            residual_head=base_head.residual_head,
            mean=head_with_norm.mean,
            scale=head_with_norm.scale,
        ),
        vad_trunk=base_vad,
        model_id="v17-test-no-input-norm",
        profile="medium",
        encoder_model_id=_PK_MODEL_ID,
        encoder_runtime=EncoderRuntime(
            onnx_sha256="a" * 64,
            onnx_size_bytes=512,
            source_sha256=dict(
                onnx_fastconformer.PINNED_FASTCONFORMER_SOURCE_SHA256[(_PK_REPO, _PK_REV)]
            ),
            kind="onnx-fastconformer-int8",
        ),
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
        feature_version=1,
        pooling_strategy="mean_std",
        created_at="2026-12-15T12:00:00Z",
    )
    plain_art = verify_artifact(raw_plain)
    assert not np.allclose(clf.logits(x), plain_art.classifier.logits(x))


def test_fastconformer_per_repo_licence_and_unknown_repo_refusal() -> None:
    pk_raw = encode_model(
        _make_head(dim=32),
        model_id="v17-lic-parakeet",
        profile="medium",
        encoder_model_id=_PK_MODEL_ID,
        encoder_runtime=EncoderRuntime(
            onnx_sha256="a" * 64,
            onnx_size_bytes=128,
            source_sha256=dict(
                onnx_fastconformer.PINNED_FASTCONFORMER_SOURCE_SHA256[(_PK_REPO, _PK_REV)]
            ),
            kind="onnx-fastconformer-int8",
        ),
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
        feature_version=1,
        pooling_strategy="mean_std",
        created_at="2026-12-15T12:00:00Z",
    )
    pk_art = verify_artifact(pk_raw)
    assert isinstance(pk_art.encoder, LicenceRecord)
    assert pk_art.encoder.name == _PK_REPO
    assert pk_art.encoder.licence == "cc-by-4.0"
    assert pk_art.encoder.source == f"https://huggingface.co/{_PK_REPO}"

    nm_raw = encode_model(
        _make_head(dim=32),
        model_id="v17-lic-nemotron",
        profile="medium",
        encoder_model_id=_NM_MODEL_ID,
        encoder_runtime=StreamEncoderRuntime(
            frontend_onnx_sha256="a" * 64,
            frontend_onnx_size_bytes=128,
            step_onnx_sha256="b" * 64,
            step_onnx_size_bytes=256,
            source_sha256=dict(
                onnx_fastconformer.PINNED_FASTCONFORMER_SOURCE_SHA256[(_NM_REPO, _NM_REV)]
            ),
            layer=12,
            chunk_frames=4,
            left_frames=56,
            kind="onnx-stream-fastconformer-int8",
            conv_left_frames=8,
        ),
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
        feature_version=1,
        pooling_strategy="mean_std",
        created_at="2026-12-15T12:00:00Z",
    )
    nm_art = verify_artifact(nm_raw)
    assert isinstance(nm_art.encoder, LicenceRecord)
    assert nm_art.encoder.name == _NM_REPO
    assert nm_art.encoder.licence == "openmdw-1.1"
    assert nm_art.encoder.source == f"https://huggingface.co/{_NM_REPO}"

    with pytest.raises(InvalidModelDataError, match="encoder licence"):
        encode_model(
            _make_head(dim=32),
            model_id="v17-lic-unknown",
            profile="medium",
            encoder_model_id=f"unknown/custom-conformer@{'9' * 40}",
            encoder_runtime=EncoderRuntime(
                onnx_sha256="a" * 64,
                onnx_size_bytes=128,
                source_sha256=dict(_DUMMY_FC_SOURCES),
                kind="onnx-fastconformer-int8",
            ),
            training_audio=TrainingAudioForm(16_000, 1, True),
            datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
            feature_version=1,
            pooling_strategy="mean_std",
            created_at="2026-12-15T12:00:00Z",
        )


def test_nemotron_log_floor_padding_short_click_close_race_and_finalize_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fe_bytes = b"fake-nemotron-frontend-edge"
    st_bytes = b"fake-nemotron-step-edge"
    fe_path = tmp_path / "frontend.onnx"
    st_path = tmp_path / "step_dyn_int8.onnx"
    fe_path.write_bytes(fe_bytes)
    st_path.write_bytes(st_bytes)
    fe_sha = hashlib.sha256(fe_bytes).hexdigest()
    st_sha = hashlib.sha256(st_bytes).hexdigest()

    seen_mels: list[NDArray[np.float32]] = []
    close_target: list[onnx_stream_nemotron.OnnxStreamNemotronBackend] = []

    class _CapturingFrontend(_FakeNemotronFrontendSession):
        def run(
            self, _out: list[str] | None, feed: dict[str, NDArray[np.float32]]
        ) -> list[NDArray[np.float32]]:
            seen_mels.append(feed["mel"].copy())
            if close_target:
                close_target.pop().close()
            return super().run(_out, feed)

    fake_fe = _CapturingFrontend(hidden_size=16)
    fake_st = _FakeNemotronStepSession(layer=12, chunk_frames=4, left_frames=56, hidden=16)
    monkeypatch.setattr(
        onnx_stream_nemotron,
        "_create_onnx_session",
        lambda path, *, max_threads: fake_fe if path.read_bytes() == fe_bytes else fake_st,
    )
    monkeypatch.setattr(
        onnx_fastconformer,
        "PINNED_FASTCONFORMER_SOURCE_SHA256",
        MappingProxyType({(_NM_REPO, _NM_REV): MappingProxyType(_DUMMY_FC_SOURCES)}),
    )

    rt = StreamEncoderRuntime(
        frontend_onnx_sha256=fe_sha,
        frontend_onnx_size_bytes=len(fe_bytes),
        step_onnx_sha256=st_sha,
        step_onnx_size_bytes=len(st_bytes),
        source_sha256=dict(_DUMMY_FC_SOURCES),
        layer=12,
        chunk_frames=4,
        left_frames=56,
        kind="onnx-stream-fastconformer-int8",
        conv_left_frames=8,
    )
    raw = encode_model(
        _make_head(dim=32),
        vad_trunk=_make_vad(dim=32),
        model_id="v17-edge-nemotron",
        profile="medium",
        encoder_model_id=_NM_MODEL_ID,
        encoder_runtime=rt,
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("test", "cc-by-4.0", "open", "https://example.org"),),
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=0.32,
        frame_stride_seconds=0.32,
        created_at="2026-12-15T12:00:00Z",
    )
    model_path = tmp_path / "nemotron_edge.ser"
    model_path.write_bytes(raw)

    # 1. All-silent hops + <160-sample loud click tail must NOT fabricate an ok reading
    with StreamingAnalyzer.load(
        model_path=model_path,
        frontend_onnx_path=fe_path,
        step_onnx_path=st_path,
        config=StreamConfig(max_concurrent_streams=2, max_threads=2, min_duration_s=0.3),
    ) as analyzer:
        s_click = analyzer.open_stream()
        # 5120 silent samples (skipped hop) + 80 loud click samples (<160 samples -> 0 mel frames)
        click_pcm = np.concatenate(
            [np.zeros(5_120, dtype=np.float32), np.full(80, 0.5, dtype=np.float32)]
        )
        s_click.push_pcm(click_pcm, sample_rate_hz=16_000)
        fin_click = s_click.finalize()
        assert fin_click["record"]["status"] == "model_error"
        assert len(seen_mels) == 0
        s_click.close()

        # 2. Short real tail (>=160 samples) pads remaining mel frames with log(2**-24), not 0.0
        s_short = analyzer.open_stream()
        short_pcm = np.concatenate(
            [np.zeros(5_120, dtype=np.float32), _tone(0.05, freq_hz=300.0)]  # 800 samples = 5 mel
        )
        s_short.push_pcm(short_pcm, sample_rate_hz=16_000)
        fin_short = s_short.finalize()
        assert fin_short["record"]["status"] == "ok"
        assert len(seen_mels) == 1
        expected_floor = float(math.log(2.0**-24))
        assert np.allclose(seen_mels[0][0, 5:, :], expected_floor, atol=1e-4)
        s_short.close()

        # 3. Classifier exception during finalize tail scoring marks session broken
        s_err = analyzer.open_stream()
        s_err.push_pcm(short_pcm, sample_rate_hz=16_000)

        def _boom(_x: Any) -> Any:
            raise RuntimeError("classifier failure")

        monkeypatch.setattr(s_err._classifier, "predict_proba", _boom)
        with pytest.raises(RuntimeError, match="classifier failure"):
            s_err.finalize()
        assert s_err._state_mode == "failed"
        s_err.close()

    # 4. Concurrent close() between fe.run and step.run uses local session handles cleanly
    backend = onnx_stream_nemotron.OnnxStreamNemotronBackend(
        frontend_path=fe_path, step_path=st_path, runtime=rt, max_threads=2
    )
    st = backend.init_state()
    close_target.append(backend)
    hidden, _ = backend.run_raw_hop(_tone(0.32), st)
    assert hidden.shape == (4, 16)
    with pytest.raises(RuntimeError, match="closed"):
        backend.run_raw_hop(_tone(0.32), st)


def test_pinned_parakeet_a16w8_graph_metadata() -> None:
    graph = onnx_fastconformer.require_pinned_fastconformer_onnx_graph(
        _PK_MODEL_ID,
        layer_policy="layers:10,11,12,13,14,15,16,17,18,19,20,21",
    )
    assert graph.sha256 == "3d720deb430c8976a41e01410f1449e1a23f4aad2b44d4a92b584568cafc03cb"
    assert graph.size_bytes == 536_312_230
    assert graph.opset_version == 21
    opts = dict(graph.quantization_options)
    assert opts["quantization_mode"] == "static"
    assert opts["quant_format"] == "QDQ"
    assert opts["activation_type"] == "QUInt16"
    assert opts["weight_type"] == "QInt8"
    assert opts["per_channel"] is False
    assert opts["pointwise_conv1d_folded_to_linear"] is True
    assert opts["calibration_clip_count"] == 48


def test_pinned_parakeet_dyn_int8_alternate_graph_metadata() -> None:
    dyn_sha = "4e20e4f7d6f038672a797f7e900189bc6fe7cbc91d2d52d87b8b80d56eceb741"
    graph = onnx_fastconformer.require_pinned_fastconformer_onnx_graph(
        _PK_MODEL_ID,
        layer_policy="layers:10,11,12,13,14,15,16,17,18,19,20,21",
        onnx_sha256=dyn_sha,
    )
    assert graph.sha256 == dyn_sha
    assert graph.size_bytes == 535_817_845
    assert graph.opset_version == 17
    opts = dict(graph.quantization_options)
    assert opts["quantization_mode"] == "dynamic"
    assert opts["weight_type"] == "QInt8"
    assert opts["per_channel"] is False
    assert opts["pointwise_conv1d_folded_to_linear"] is True

    # Unknown digest still resolves to primary so callers emit the standard mismatch refusal.
    primary = onnx_fastconformer.require_pinned_fastconformer_onnx_graph(
        _PK_MODEL_ID,
        layer_policy="layers:10,11,12,13,14,15,16,17,18,19,20,21",
        onnx_sha256="0" * 64,
    )
    assert primary.sha256 == "3d720deb430c8976a41e01410f1449e1a23f4aad2b44d4a92b584568cafc03cb"


def test_fastconformer_multi_chunk_uses_utterance_global_norm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-chunk clips (>10 s) must normalize short tails with global stats, not self-norm."""

    class _CapturingSession(_FakeFastConformerOfflineSession):
        def __init__(self) -> None:
            super().__init__(hidden_size=16)
            self.captured_mels: list[NDArray[np.float32]] = []

        def run(
            self, output_names: list[str] | None, feed: dict[str, NDArray[np.float32]]
        ) -> list[NDArray[np.float32]]:
            self.captured_mels.append(feed[FASTCONFORMER_ONNX_INPUT_NAME].copy())
            return super().run(output_names, feed)

    sess = _CapturingSession()
    graph_path = tmp_path / "pk.onnx"
    graph_bytes = b"fake-pk-global-norm"
    graph_path.write_bytes(graph_bytes)
    monkeypatch.setattr(onnx_fastconformer, "_create_onnx_session", lambda *a, **k: sess)
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    enc = load_verified_fastconformer_onnx_encoder(
        graph_path,
        expected_sha256=hashlib.sha256(graph_bytes).hexdigest(),
        expected_size_bytes=len(graph_bytes),
        max_threads=1,
        staging_dir=stage_dir,
    )
    # 10.0 s loud tone + 0.08 s very quiet tail
    loud = (_tone(10.0, freq_hz=440.0) * 0.5).astype(np.float32)
    quiet_tail = np.full(1_280, 1e-6, dtype=np.float32)
    enc.encode_sequence(np.concatenate([loud, quiet_tail]), 16_000)
    enc.close()
    assert len(sess.captured_mels) == 2
    # Under global normalization the quiet tail sits far below the loud utterance mean (< -1.0),
    # whereas per-chunk self-normalization would center it near 0.0.
    assert float(sess.captured_mels[1].mean()) < -1.0


def test_nemotron_flush_raw_tail_exact_frame_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """flush_raw_tail(force_run=True) must emit 1 + (T - 1) // 8 frames (4 for 4,800 samples)."""
    fe_bytes, st_bytes = b"fe-tail", b"st-tail"
    fe_path, st_path = tmp_path / "fe.onnx", tmp_path / "st.onnx"
    fe_path.write_bytes(fe_bytes)
    st_path.write_bytes(st_bytes)
    fake_fe = _FakeNemotronFrontendSession(hidden_size=16)
    fake_st = _FakeNemotronStepSession(layer=12, chunk_frames=4, left_frames=56, hidden=16)
    monkeypatch.setattr(
        onnx_stream_nemotron,
        "_create_onnx_session",
        lambda p, *, max_threads: fake_fe if Path(p).read_bytes() == fe_bytes else fake_st,
    )
    rt = StreamEncoderRuntime(
        frontend_onnx_sha256=hashlib.sha256(fe_bytes).hexdigest(),
        frontend_onnx_size_bytes=len(fe_bytes),
        step_onnx_sha256=hashlib.sha256(st_bytes).hexdigest(),
        step_onnx_size_bytes=len(st_bytes),
        source_sha256=dict(_DUMMY_FC_SOURCES),
        layer=12,
        chunk_frames=4,
        left_frames=56,
        kind="onnx-stream-fastconformer-int8",
        conv_left_frames=8,
    )
    stage = tmp_path / "stage_nm"
    stage.mkdir()
    backend = onnx_stream_nemotron.OnnxStreamNemotronBackend(
        frontend_path=fe_path, step_path=st_path, runtime=rt, max_threads=1, staging_dir=str(stage)
    )
    try:
        for n_samples, expected_frames in ((4_800, 4), (5_280, 5), (1_000, 1)):
            st = backend.init_state()
            h, _ = backend.flush_raw_tail(np.zeros(n_samples, dtype=np.float32), st, force_run=True)
            assert h is not None and h.shape == (expected_frames, 16)
    finally:
        backend.close()
