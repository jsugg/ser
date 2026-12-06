"""Unit tests for hierarchical window weights, PyTorch head trainer, and encoder layer selection."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ser._internal.data.embedding_cache import EmbeddingCache
from ser._internal.data.pooled_feature_cache import POOLING_ID, PooledFeatureCache, PooledFeatures
from ser._internal.heads.torch_trainer import TorchHeadTrainConfig, train_torch_mlp_head
from ser._internal.models.artifact_safe import (
    EncoderRuntime,
    InvalidModelDataError,
    encode_model,
    verify_artifact,
)
from ser._internal.models.medium_training_preparation import medium_embedding_cache
from ser._internal.models.training_execution import (
    execute_default_profile_training,
    resolve_sample_weighting_mode,
)
from ser._internal.models.training_types import TrainingEvaluation
from ser._internal.models.utterance_sampling import window_sample_weights
from ser._internal.repr.backend import EncodedSequence
from ser._internal.repr.layer_selection import (
    extract_selected_hidden_state,
    parse_layer_selection_policy,
    with_hidden_states_kwarg,
)


def test_window_sample_weights_balances_corpus_class_and_utterance_length() -> None:
    # Big corpus (4 utterances) vs small corpus (1 utterance), plus one long utterance (3 windows).
    sample_ids = ["big_1", "big_1", "big_1", "big_2", "big_3", "big_4", "small_1"]
    corpora = ["en", "en", "en", "en", "en", "en", "pt-br"]
    labels = ["happy", "happy", "happy", "happy", "happy", "sad", "happy"]

    weights = window_sample_weights(sample_ids=sample_ids, corpora=corpora, labels=labels)
    assert len(weights) == len(sample_ids)
    assert np.isclose(np.mean(weights), 1.0)
    # The single-window minority corpus utterance gets higher weight than a single window of the
    # 3-window majority utterance.
    assert weights[-1] > weights[0]
    # All 3 windows of big_1 share equal per-window weight.
    assert np.isclose(weights[0], weights[1]) and np.isclose(weights[1], weights[2])


def test_torch_mlp_head_trains_with_dev_early_stopping_and_encodes_to_safe_ser() -> None:
    rng = np.random.default_rng(7)
    x_a = rng.normal(loc=-2.0, scale=0.4, size=(30, 8)).astype(np.float32)
    x_b = rng.normal(loc=2.0, scale=0.4, size=(30, 8)).astype(np.float32)
    x_c = rng.normal(loc=0.0, scale=0.4, size=(30, 8)).astype(np.float32)
    x_c[:, 0] += 3.0
    x_train = np.vstack([x_a, x_b, x_c])
    y_train = ["angry"] * 30 + ["happy"] * 30 + ["sad"] * 30

    x_dev = np.vstack([x_a[:6], x_b[:6], x_c[:6]])
    y_dev = ["angry"] * 6 + ["happy"] * 6 + ["sad"] * 6
    dev_ids = [f"utt_{i // 2}" for i in range(len(y_dev))]

    aux_vad = rng.uniform(-1.0, 1.0, size=(len(y_train), 3)).astype(np.float32)
    aux_mask = np.zeros(len(y_train), dtype=bool)
    aux_mask[:45] = True

    result = train_torch_mlp_head(
        x_train=x_train,
        y_train=y_train,
        x_dev=x_dev,
        y_dev=y_dev,
        dev_sample_ids=dev_ids,
        auxiliary_targets={"vad": aux_vad},
        auxiliary_masks={"vad": aux_mask},
        config=TorchHeadTrainConfig(
            hidden_dims=(32,),
            dropout=0.1,
            learning_rate=1e-2,
            batch_size=16,
            max_epochs=60,
            patience=15,
            noise_std=0.02,
            mixup_alpha=0.0,
            seed=42,
        ),
    )

    assert result.best_dev_uar is not None
    assert result.best_dev_uar >= 0.9
    preds = [str(item) for item in result.pipeline.predict(x_dev)]
    assert sum(p == t for p, t in zip(preds, y_dev, strict=True)) / len(y_dev) >= 0.9

    # Must encode cleanly into the data-only .ser format and round-trip predictions identically.
    raw_ser = encode_model(
        result.pipeline,
        model_id="test-torch-head",
        profile="fast",
        feature_version=3,
        enabled_features=None,
        datasets=(),
        split_ledger_digest="0" * 64,
        ser_version="1.5.0",
        created_at="2026-12-05T00:00:00Z",
    )
    verified = verify_artifact(raw_ser)
    probs = verified.classifier.predict_proba(x_dev)
    safe_preds = [str(verified.classifier.classes_[idx]) for idx in np.argmax(probs, axis=1)]
    assert safe_preds == preds


def test_encoder_layer_selection_policy_parses_and_averages() -> None:
    assert parse_layer_selection_policy("").mode == "last"
    assert parse_layer_selection_policy("last").needs_hidden_states is False
    assert parse_layer_selection_policy("12:15").indices == (12, 13, 14)
    assert parse_layer_selection_policy("1,3").indices == (1, 3)

    layers = [np.full((4, 3), float(i), dtype=np.float32) for i in range(5)]
    outputs = SimpleNamespace(last_hidden_state=layers[-1], hidden_states=tuple(layers))

    policy_avg = parse_layer_selection_policy("1,3")
    kwargs = with_hidden_states_kwarg({"input_values": "x"}, policy_avg)
    assert kwargs["output_hidden_states"] is True

    avg = extract_selected_hidden_state(
        outputs=outputs,
        policy=policy_avg,
        normalize=lambda arr: np.asarray(arr, dtype=np.float32),
    )
    assert np.allclose(avg, 2.0)

    with pytest.raises(ValueError, match="out of range"):
        extract_selected_hidden_state(
            outputs=outputs,
            policy=parse_layer_selection_policy("99"),
            normalize=lambda arr: np.asarray(arr, dtype=np.float32),
        )


def test_embedding_and_pooled_caches_bind_encoder_layer_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = tmp_path / "clip.wav"
    sf.write(wav, np.zeros(16000, dtype=np.float32), 16000)

    cache = EmbeddingCache(tmp_path / "frames")
    seq_a = EncodedSequence(
        embeddings=np.ones((4, 3), dtype=np.float32),
        frame_start_seconds=np.array([0.0, 0.25, 0.5, 0.75]),
        frame_end_seconds=np.array([0.25, 0.5, 0.75, 1.0]),
        backend_id="hf_xlsr",
    )
    seq_b = EncodedSequence(
        embeddings=np.full((4, 3), 2.0, dtype=np.float32),
        frame_start_seconds=seq_a.frame_start_seconds,
        frame_end_seconds=seq_a.frame_end_seconds,
        backend_id="hf_xlsr",
    )

    monkeypatch.delenv("SER_ENCODER_LAYER_POLICY", raising=False)
    e1 = cache.get_or_compute(
        audio_path=str(wav),
        backend_id="hf_xlsr",
        model_id="m@rev",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        compute=lambda: seq_a,
    )
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", "12:16")
    e2 = cache.get_or_compute(
        audio_path=str(wav),
        backend_id="hf_xlsr",
        model_id="m@rev",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        compute=lambda: seq_b,
    )
    assert e1.cache_key != e2.cache_key
    assert e2.cache_hit is False
    assert np.allclose(e2.encoded.embeddings, 2.0)

    monkeypatch.setenv("SER_MEDIUM_POOLED_CACHE", "true")
    monkeypatch.delenv("SER_ENCODER_LAYER_POLICY", raising=False)
    pc_default = medium_embedding_cache(tmp_path / "ns", dtype="float32")
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", "12:16")
    pc_layers = medium_embedding_cache(tmp_path / "ns", dtype="float32")
    assert isinstance(pc_default, PooledFeatureCache) and isinstance(pc_layers, PooledFeatureCache)
    assert pc_default.encoder_identity != pc_layers.encoder_identity

    pf_a = PooledFeatures(
        features=np.ones((1, 6), dtype=np.float64),
        window_start_seconds=np.array([0.0]),
        window_end_seconds=np.array([1.0]),
        sequence_end_seconds=1.0,
        backend_id="hf_xlsr",
    )
    pf_b = PooledFeatures(
        features=np.full((1, 6), 3.0, dtype=np.float64),
        window_start_seconds=np.array([0.0]),
        window_end_seconds=np.array([1.0]),
        sequence_end_seconds=1.0,
        backend_id="hf_xlsr",
    )
    monkeypatch.delenv("SER_ENCODER_LAYER_POLICY", raising=False)
    _, hit_a = pc_default.get_or_compute_pooled(
        audio_path=str(wav),
        backend_id="hf_xlsr",
        model_id="m@rev",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        pooling=POOLING_ID,
        compute=lambda: pf_a,
    )
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", "12:16")
    val_b, hit_b = pc_layers.get_or_compute_pooled(
        audio_path=str(wav),
        backend_id="hf_xlsr",
        model_id="m@rev",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        pooling=POOLING_ID,
        compute=lambda: pf_b,
    )
    assert hit_a is False and hit_b is False
    assert np.allclose(val_b.features, 3.0)


def test_safe_artifact_records_layer_policy_and_rejects_onnx_non_last() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 4)).astype(np.float32)
    y = ["angry"] * 10 + ["happy"] * 10
    pipe = Pipeline(
        [("scaler", StandardScaler()), ("classifier", MLPClassifier(max_iter=20, random_state=0))]
    )
    pipe.fit(x, y)

    pinned = "facebook/wav2vec2-xls-r-300m@" + ("1" * 40)
    raw = encode_model(
        pipe,
        model_id=pinned,
        encoder_model_id=pinned,
        profile="medium",
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        datasets=(),
        split_ledger_digest="0" * 64,
        ser_version="1.5.0",
        created_at="2026-12-05T00:00:00Z",
        encoder_layer_policy="layers:12,13",
    )
    verified = verify_artifact(raw)
    assert verified.encoder_spec is not None
    assert verified.encoder_spec.layer_policy == "layers:12,13"

    with pytest.raises(InvalidModelDataError, match="onnx runtime"):
        encode_model(
            pipe,
            model_id=pinned,
            encoder_model_id=pinned,
            profile="medium",
            feature_version=1,
            pooling_strategy="mean_std",
            frame_size_seconds=1.0,
            frame_stride_seconds=1.0,
            datasets=(),
            split_ledger_digest="0" * 64,
            ser_version="1.5.0",
            created_at="2026-12-05T00:00:00Z",
            encoder_runtime=EncoderRuntime(
                onnx_sha256="a" * 64,
                onnx_size_bytes=123,
                source_sha256={
                    "config.json": "b" * 64,
                    "model.safetensors": "c" * 64,
                    "preprocessor_config.json": "d" * 64,
                },
            ),
            encoder_layer_policy="layers:12,13",
        )


def test_torch_head_reproducible_from_seed() -> None:
    rng = np.random.default_rng(11)
    x = np.vstack([rng.normal(-1.5, 0.5, (16, 6)), rng.normal(1.5, 0.5, (16, 6))]).astype(
        np.float32
    )
    y = ["angry"] * 16 + ["happy"] * 16
    cfg = TorchHeadTrainConfig(hidden_dims=(16,), max_epochs=10, batch_size=8, seed=123)
    r1 = train_torch_mlp_head(x_train=x, y_train=y, config=cfg)
    r2 = train_torch_mlp_head(x_train=x, y_train=y, config=cfg)
    b1 = encode_model(
        r1.pipeline,
        model_id="repro",
        profile="fast",
        feature_version=3,
        enabled_features=None,
        datasets=(),
        split_ledger_digest="0" * 64,
        ser_version="1.5.0",
        created_at="2026-12-05T00:00:00Z",
    )
    b2 = encode_model(
        r2.pipeline,
        model_id="repro",
        profile="fast",
        feature_version=3,
        enabled_features=None,
        datasets=(),
        split_ledger_digest="0" * 64,
        ser_version="1.5.0",
        created_at="2026-12-05T00:00:00Z",
    )
    assert b1 == b2


def test_unweighted_default_produces_byte_identical_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SER_SAMPLE_WEIGHTING", raising=False)
    monkeypatch.delenv("SER_HEAD_TRAINER", raising=False)
    assert resolve_sample_weighting_mode() == "unweighted"

    rng = np.random.default_rng(5)
    x = np.vstack([rng.normal(-1.0, 0.4, (20, 4)), rng.normal(1.0, 0.4, (20, 4))]).astype(
        np.float32
    )
    y = ["angry"] * 20 + ["happy"] * 20

    def _make_pipe() -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    MLPClassifier(hidden_layer_sizes=(8,), max_iter=30, random_state=42),
                ),
            ]
        )

    baseline = _make_pipe()
    baseline.fit(x, y)

    exec_result = execute_default_profile_training(
        create_classifier=_make_pipe,
        x_train=x,
        y_train=y,
        x_test=x[:4],
        y_test=y[:4],
        test_meta=[],
        min_support=1,
        evaluate_predictions=lambda y_true, y_pred: TrainingEvaluation(1.0, 1.0, 1.0, {}),
        attach_grouped_metrics=lambda **kwargs: kwargs["ser_metrics"],
        build_model_artifact=lambda m: {},
        extract_artifact_metadata=lambda a: {},
        persist_model_artifacts=lambda m, a: m,
        sample_weight=None,
    )
    pinned = "facebook/wav2vec2-xls-r-300m@" + ("1" * 40)
    b_base = encode_model(
        baseline,
        model_id=pinned,
        encoder_model_id=pinned,
        profile="medium",
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        datasets=(),
        split_ledger_digest="0" * 64,
        ser_version="1.5.0",
        created_at="2026-12-05T00:00:00Z",
    )
    b_exec = encode_model(
        exec_result.model,
        model_id=pinned,
        encoder_model_id=pinned,
        profile="medium",
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        datasets=(),
        split_ledger_digest="0" * 64,
        ser_version="1.5.0",
        created_at="2026-12-05T00:00:00Z",
    )
    assert b_base == b_exec


def test_encoder_binds_layer_policy_at_construction_and_ignores_later_env_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker regression: mutating SER_ENCODER_LAYER_POLICY after load must not change features."""
    from ser._internal.repr.hf_xlsr import XLSRBackend

    layers = [np.full((1, 4, 3), float(i + 1), dtype=np.float32) for i in range(4)]

    class _FakeOutput:
        def __init__(self) -> None:
            self.last_hidden_state: object = layers[-1]
            self.hidden_states: tuple[np.ndarray, ...] = tuple(layers)

    class _FakeConfig:
        hidden_size: int = 3

    class _FakeModel:
        config = _FakeConfig()

        def eval(self) -> object:
            return self

        def __call__(self, **kwargs: object) -> _FakeOutput:
            del kwargs
            return _FakeOutput()

    def _fake_fe(
        audio: np.ndarray,
        *,
        sampling_rate: int,
        return_tensors: str,
        padding: bool,
    ) -> dict[str, object]:
        del audio, sampling_rate, return_tensors, padding
        return {"input_values": np.zeros((1, 1600), dtype=np.float32)}

    monkeypatch.delenv("SER_ENCODER_LAYER_POLICY", raising=False)
    backend = XLSRBackend(
        model_id="facebook/wav2vec2-xls-r-300m@" + ("1" * 40),
        device="cpu",
        dtype="float32",
        feature_extractor=_fake_fe,
        model=_FakeModel(),
        layer_policy="last",
    )
    out_before = backend.encode_sequence(np.zeros(1600, dtype=np.float32), 16000)

    # Mutate env to mean_all AFTER backend construction; bound policy must remain 'last' (4.0).
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", "mean_all")
    out_after = backend.encode_sequence(np.zeros(1600, dtype=np.float32), 16000)
    assert np.allclose(out_before.embeddings, 4.0)
    assert np.allclose(out_after.embeddings, 4.0)


def test_torch_export_matches_direct_torch_probabilities_within_1e6() -> None:
    """Numerical exactness probe: exported sklearn/safe pipeline matches PyTorch forward <= 1e-6."""
    import torch

    rng = np.random.default_rng(31)
    x = np.vstack(
        [
            rng.normal(-2.0, 0.5, (20, 6)),
            rng.normal(2.0, 0.5, (20, 6)),
            rng.normal(0.0, 0.5, (20, 6)),
        ]
    ).astype(np.float32)
    y = ["angry"] * 20 + ["happy"] * 20 + ["sad"] * 20

    res = train_torch_mlp_head(
        x_train=x,
        y_train=y,
        config=TorchHeadTrainConfig(hidden_dims=(16, 8), max_epochs=15, batch_size=16, seed=7),
    )
    probe_x = rng.normal(0.0, 1.5, (12, 6)).astype(np.float32)

    # Compute probabilities via sklearn Pipeline, safe .ser SafeClassifier, and direct Torch forward.
    sk_probs = np.asarray(res.pipeline.predict_proba(probe_x), dtype=np.float64)
    raw = encode_model(
        res.pipeline,
        model_id="parity",
        profile="fast",
        feature_version=3,
        enabled_features=None,
        datasets=(),
        split_ledger_digest="0" * 64,
        ser_version="1.5.0",
        created_at="2026-12-05T00:00:00Z",
    )
    safe_probs = np.asarray(
        verify_artifact(raw).classifier.predict_proba(probe_x), dtype=np.float64
    )

    scaler = res.pipeline.steps[0][1]
    clf = res.pipeline.steps[1][1]
    t = torch.from_numpy(np.asarray(scaler.transform(probe_x), dtype=np.float64))
    for i, (w, b) in enumerate(zip(clf.coefs_, clf.intercepts_, strict=True)):
        t = t @ torch.from_numpy(w) + torch.from_numpy(b)
        if i < len(clf.coefs_) - 1:
            t = torch.relu(t)
    torch_probs = torch.softmax(t, dim=1).numpy()

    assert np.max(np.abs(sk_probs - torch_probs)) < 1e-6
    assert np.max(np.abs(safe_probs - torch_probs)) < 1e-6


def test_main_cache_key_format_still_hits_under_default_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Base-format cache compatibility: an entry keyed without encoder_layer_policy still hits."""
    import hashlib
    import json

    wav = tmp_path / "clip.wav"
    sf.write(wav, np.zeros(16000, dtype=np.float32), 16000)

    monkeypatch.delenv("SER_ENCODER_LAYER_POLICY", raising=False)
    cache = EmbeddingCache(tmp_path / "frames")
    # Compute the exact pre-PR #250 key format (no encoder_layer_policy field).
    audio_sha = hashlib.sha256(wav.read_bytes()).hexdigest()
    legacy_payload = {
        "audio_sha256": audio_sha,
        "backend_id": "hf_xlsr",
        "model_id": "m@rev",
        "frame_size_seconds": 1.0,
        "frame_stride_seconds": 1.0,
    }
    legacy_key = hashlib.sha256(
        json.dumps(legacy_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    seq = EncodedSequence(
        embeddings=np.ones((4, 3), dtype=np.float32),
        frame_start_seconds=np.array([0.0, 0.25, 0.5, 0.75]),
        frame_end_seconds=np.array([0.25, 0.5, 0.75, 1.0]),
        backend_id="hf_xlsr",
    )
    entry = cache.get_or_compute(
        audio_path=str(wav),
        backend_id="hf_xlsr",
        model_id="m@rev",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        compute=lambda: seq,
    )
    assert entry.cache_key == legacy_key
    hit = cache.get_or_compute(
        audio_path=str(wav),
        backend_id="hf_xlsr",
        model_id="m@rev",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        compute=lambda: (_ for _ in ()).throw(AssertionError("Expected cache hit")),
    )
    assert hit.cache_hit is True
