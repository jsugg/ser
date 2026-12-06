"""Unit tests for opt-in enriched pooling runtime wiring."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ser._internal.analysis.encoder_backend import (
    EncoderBackend,
    EncoderHead,
    load_safe_encoder_head,
)
from ser._internal.config.schema import default_profile_model_id
from ser._internal.data.pooled_feature_cache import PooledFeatureCache
from ser._internal.heads.torch_trainer import _export_to_sklearn_pipeline
from ser._internal.models.artifact_safe import (
    _POOLING_FEATURE_MULTIPLIERS,
    MAX_FILE_SIZE,
    EncoderSpec,
    InvalidModelDataError,
    encode_model,
    verify_artifact,
)
from ser._internal.models.medium_feature_dataset import medium_pooling_id, pool_medium_sequence
from ser._internal.models.medium_noise_controls import apply_medium_noise_controls
from ser._internal.models.training_orchestration import (
    _run_selected_backend_smoke_unbounded,
    resolve_pooling_strategy_for_profile,
)
from ser._internal.pool import (
    POOLING_STRATEGIES,
    mean_std_pool,
    mean_std_q10_q90_pool,
    pooled_feature_multiplier,
)
from ser._internal.repr.backend import EncodedSequence
from ser._internal.runtime.accurate_execution import run_accurate_inference_once
from ser._internal.runtime.medium_execution import run_medium_inference_once
from ser._internal.utils.audio_utils import CanonicalAudio
from ser.config import reload_settings
from ser.runtime.contracts import TrainingAudioForm


def _synthetic_pipeline(
    input_dim: int,
    hidden_dim: int = 300,
    classes: tuple[str, ...] = ("angry", "happy", "neutral", "sad"),
) -> Any:
    rng = np.random.default_rng(7)
    scaler = StandardScaler()
    scaler.fit(rng.standard_normal((8, input_dim)).astype(np.float64))
    w1 = rng.standard_normal((input_dim, hidden_dim)).astype(np.float32) * 0.01
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    w2 = rng.standard_normal((hidden_dim, len(classes))).astype(np.float32) * 0.01
    b2 = np.zeros(len(classes), dtype=np.float32)
    return _export_to_sklearn_pipeline(
        scaler=scaler,
        linear_layers=[(w1, b1), (w2, b2)],
        classes=classes,
        hidden_dims=(hidden_dim,),
        seed=42,
    )


def _encoded_sequence(
    n_frames: int = 20, feature_dim: int = 8, *, backend_id: str = "hf_xlsr"
) -> EncodedSequence:
    rng = np.random.default_rng(13)
    starts = np.arange(n_frames, dtype=np.float64) * 0.1
    ends = starts + 0.1
    embeddings = rng.standard_normal((n_frames, feature_dim)).astype(np.float32)
    return EncodedSequence(
        embeddings=embeddings,
        frame_start_seconds=starts,
        frame_end_seconds=ends,
        backend_id=backend_id,
    )


def _sklearn_fitted_pipeline(
    input_dim: int,
    hidden_dim: int = 300,
    classes: tuple[str, ...] = ("angry", "happy", "neutral", "sad"),
) -> Pipeline:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((len(classes) * 2, input_dim)).astype(np.float64)
    y = np.asarray(list(classes) * 2, dtype=np.str_)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(hidden_layer_sizes=(hidden_dim,), max_iter=1, random_state=7),
            ),
        ]
    )
    pipeline.fit(x, y)
    return pipeline


def test_default_mean_std_2560_accurate_stays_float64_for_torch_and_sklearn() -> None:
    model_id = default_profile_model_id("accurate")
    torch_pipe = _synthetic_pipeline(2560, hidden_dim=32)
    clf = torch_pipe.named_steps["classifier"]
    assert all(w.dtype == np.float64 for w in clf.coefs_)
    assert all(b.dtype == np.float64 for b in clf.intercepts_)

    raw_first = encode_model(
        torch_pipe,
        model_id=model_id,
        encoder_model_id=model_id,
        profile="accurate",
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        training_audio=TrainingAudioForm(16000, 1, True),
        created_at="2026-01-01T00:00:00Z",
    )
    raw_second = encode_model(
        torch_pipe,
        model_id=model_id,
        encoder_model_id=model_id,
        profile="accurate",
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        training_audio=TrainingAudioForm(16000, 1, True),
        created_at="2026-01-01T00:00:00Z",
    )
    assert raw_first == raw_second
    verified = verify_artifact(raw_first)
    assert all(w.dtype == np.float64 and b.dtype == np.float64 for w, b in verified._weights.layers)


@pytest.mark.parametrize("builder", [_synthetic_pipeline, _sklearn_fitted_pipeline])
def test_encode_and_verify_4096_to_300_enriched_pooling_artifact_under_8mib(
    builder: Any,
) -> None:
    model_id = default_profile_model_id("medium")
    pipeline = builder(4096, hidden_dim=300)

    raw = encode_model(
        pipeline,
        model_id=model_id,
        encoder_model_id=model_id,
        profile="medium",
        feature_version=1,
        pooling_strategy="mean_std_q10_q90",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        training_audio=TrainingAudioForm(16000, 1, True),
        created_at="2026-01-01T00:00:00Z",
    )

    assert len(raw) < MAX_FILE_SIZE
    verified = verify_artifact(raw)
    assert verified.encoder_spec is not None
    assert verified.encoder_spec.pooling_strategy == "mean_std_q10_q90"
    assert verified.encoder_spec.expected_feature_dim == 4096
    assert verified.manifest["required"] == []
    assert all(w.dtype == np.float32 and b.dtype == np.float32 for w, b in verified._weights.layers)

    probs = verified.classifier.predict_proba(np.zeros((2, 4096), dtype=np.float64))
    assert probs.shape == (2, 4)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_encode_rejects_dimension_not_divisible_by_strategy_multiplier() -> None:
    model_id = default_profile_model_id("medium")
    pipeline = _synthetic_pipeline(6, hidden_dim=8)

    with pytest.raises(InvalidModelDataError, match="mean_std_q10_q90 pooled dimension"):
        encode_model(
            pipeline,
            model_id=model_id,
            encoder_model_id=model_id,
            profile="medium",
            feature_version=1,
            pooling_strategy="mean_std_q10_q90",
            frame_size_seconds=1.0,
            frame_stride_seconds=1.0,
            training_audio=TrainingAudioForm(16000, 1, True),
            created_at="2026-01-01T00:00:00Z",
        )


def test_default_mean_std_artifact_is_unchanged() -> None:
    model_id = default_profile_model_id("medium")
    pipeline = _synthetic_pipeline(16, hidden_dim=8)

    raw = encode_model(
        pipeline,
        model_id=model_id,
        encoder_model_id=model_id,
        profile="medium",
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        training_audio=TrainingAudioForm(16000, 1, True),
        created_at="2026-01-01T00:00:00Z",
    )
    verified = verify_artifact(raw)
    assert verified.encoder_spec == EncoderSpec(
        model_id=model_id,
        expected_feature_dim=16,
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        layer_policy="last",
        pooling_strategy="mean_std",
    )
    assert verified.manifest["required"] == []
    assert verified.manifest["features"]["pooling_strategy"] == "mean_std"  # type: ignore[index]


def test_apply_medium_noise_controls_slices_exact_std_block_for_both_strategies() -> None:
    base_dim = 4
    # Row 0: low std (0.01), huge q10/q90 (100.0) -> must be dropped when std block is sliced cleanly.
    # Row 1: high std (2.0), zero q10/q90 -> must be kept.
    mean_block = np.array([[5.0] * base_dim, [0.0] * base_dim], dtype=np.float64)
    std_block = np.array([[0.01] * base_dim, [2.0] * base_dim], dtype=np.float64)
    q10_block = np.array([[100.0] * base_dim, [0.0] * base_dim], dtype=np.float64)
    q90_block = np.array([[100.0] * base_dim, [0.0] * base_dim], dtype=np.float64)

    mean_std_matrix = np.hstack([mean_block, std_block])
    filtered_ms, stats_ms = apply_medium_noise_controls(
        mean_std_matrix,
        min_window_std=0.5,
        max_windows_per_clip=0,
        pooling_strategy="mean_std",
    )
    assert filtered_ms.shape == (1, 2 * base_dim)
    assert np.array_equal(filtered_ms[0], mean_std_matrix[1])
    assert stats_ms.dropped_low_std_windows == 1

    enriched_matrix = np.hstack([mean_block, std_block, q10_block, q90_block])
    filtered_enr, stats_enr = apply_medium_noise_controls(
        enriched_matrix,
        min_window_std=0.5,
        max_windows_per_clip=0,
        pooling_strategy="mean_std_q10_q90",
    )
    assert filtered_enr.shape == (1, 4 * base_dim)
    assert np.array_equal(filtered_enr[0], enriched_matrix[1])
    assert stats_enr.dropped_low_std_windows == 1


def test_encoder_backend_extracts_strategy_width() -> None:
    feature_dim = 6
    encoded = _encoded_sequence(n_frames=20, feature_dim=feature_dim)

    class _StubEncoder:
        def encode_sequence(self, audio: np.ndarray, sample_rate: int) -> EncodedSequence:
            del audio, sample_rate
            return encoded

    class _StubScorer:
        def predict_proba(self, features: np.ndarray) -> np.ndarray:
            return np.full((features.shape[0], 2), 0.5, dtype=np.float64)

    audio = CanonicalAudio(
        samples=np.zeros(32_000, dtype=np.float32),
        sample_rate=16_000,
        original_sample_rate=16_000,
        duration_seconds=2.0,
    )

    head_ms = EncoderHead(
        scorer=_StubScorer(),
        labels=("calm", "happy"),
        expected_feature_size=2 * feature_dim,
        encoder_model_id=default_profile_model_id("medium"),
        window_size_seconds=1.0,
        window_stride_seconds=1.0,
        max_chunk_seconds=30.0,
        pooling_strategy="mean_std",
    )
    feats_ms = EncoderBackend(encoder=_StubEncoder(), head=head_ms).extract(
        audio, deadline_monotonic_s=time.monotonic() + 10.0
    )
    assert feats_ms.vectors.shape[1] == 2 * feature_dim

    head_enr = EncoderHead(
        scorer=_StubScorer(),
        labels=("calm", "happy"),
        expected_feature_size=4 * feature_dim,
        encoder_model_id=default_profile_model_id("medium"),
        window_size_seconds=1.0,
        window_stride_seconds=1.0,
        max_chunk_seconds=30.0,
        pooling_strategy="mean_std_q10_q90",
    )
    feats_enr = EncoderBackend(encoder=_StubEncoder(), head=head_enr).extract(
        audio, deadline_monotonic_s=time.monotonic() + 10.0
    )
    assert feats_enr.vectors.shape[1] == 4 * feature_dim
    assert feats_enr.vectors.shape[0] == feats_ms.vectors.shape[0]


def test_load_safe_encoder_head_preserves_pooling_strategy() -> None:
    model_id = default_profile_model_id("medium")
    pipeline = _synthetic_pipeline(16, hidden_dim=8)
    raw = encode_model(
        pipeline,
        model_id=model_id,
        encoder_model_id=model_id,
        profile="medium",
        feature_version=1,
        pooling_strategy="mean_std_q10_q90",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        training_audio=TrainingAudioForm(16000, 1, True),
        created_at="2026-01-01T00:00:00Z",
    )
    verified = verify_artifact(raw)
    request = SimpleNamespace(
        artifact_format="safe",
        encoder_spec=verified.encoder_spec,
        encoder_runtime=None,
        manifest=SimpleNamespace(identity=SimpleNamespace(labels=verified.labels)),
        payload=verified.payload,
        temperature=None,
    )
    head = load_safe_encoder_head(cast(Any, request), max_chunk_seconds=30.0)
    assert head.pooling_strategy == "mean_std_q10_q90"
    assert head.expected_feature_size == 16


def test_pooled_feature_cache_distinct_keys_for_mean_std_vs_enriched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_file = tmp_path / "clip.wav"
    audio_file.write_bytes(b"RIFF-synthetic-audio")
    cache = PooledFeatureCache(tmp_path / "cache", encoder_identity={"namespace": "test"})
    settings = reload_settings()
    encoded = _encoded_sequence(n_frames=12, feature_dim=4)

    class _StubBackend:
        backend_id = "hf_xlsr"

        def encode_sequence(self, audio: np.ndarray, sample_rate: int) -> EncodedSequence:
            del audio, sample_rate
            return encoded

    monkeypatch.setattr(
        "ser._internal.models.medium_feature_dataset.compute_encoded_sequence",
        lambda **_kwargs: encoded,
    )

    assert medium_pooling_id(pool_features=mean_std_pool) != medium_pooling_id(
        pool_features=mean_std_q10_q90_pool
    )

    pooled_ms = pool_medium_sequence(
        audio_path=str(audio_file),
        backend=cast(Any, _StubBackend()),
        cache=cache,
        model_id="test/model@0000000000000000000000000000000000000000",
        settings=settings,
        pool_features=mean_std_pool,
    )
    pooled_enr = pool_medium_sequence(
        audio_path=str(audio_file),
        backend=cast(Any, _StubBackend()),
        cache=cache,
        model_id="test/model@0000000000000000000000000000000000000000",
        settings=settings,
        pool_features=mean_std_q10_q90_pool,
    )

    assert pooled_ms.features.shape[1] == 8
    assert pooled_enr.features.shape[1] == 16
    cached_files = sorted((tmp_path / "cache").rglob("*.npz"))
    assert len(cached_files) == 2


def test_runtime_execution_dispatches_model_pooling_strategy() -> None:
    model_id = default_profile_model_id("medium")
    feature_dim = 4
    pipeline = _synthetic_pipeline(4 * feature_dim, hidden_dim=8)
    raw = encode_model(
        pipeline,
        model_id=model_id,
        encoder_model_id=model_id,
        profile="medium",
        feature_version=1,
        pooling_strategy="mean_std_q10_q90",
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        training_audio=TrainingAudioForm(16000, 1, True),
        created_at="2026-01-01T00:00:00Z",
    )
    classifier = verify_artifact(raw).classifier
    loaded_model = SimpleNamespace(
        model=classifier,
        expected_feature_size=4 * feature_dim,
        source_name="test.ser",
    )
    encoded = _encoded_sequence(n_frames=20, feature_dim=feature_dim)

    seen_widths: list[int] = []

    def _predict_labels(model: object, features: np.ndarray) -> list[str]:
        seen_widths.append(int(features.shape[1]))
        return [str(label) for label in cast(Any, model).predict(features)]

    def _confidence_and_probs(
        model: object, features: np.ndarray, count: int
    ) -> tuple[list[float], list[dict[str, float] | None]]:
        del model, features
        return [0.9] * count, [None] * count

    settings = reload_settings()
    medium_result = run_medium_inference_once(
        loaded_model=cast(Any, loaded_model),
        encoded=encoded,
        runtime_config=settings.medium_runtime,
        predict_labels=_predict_labels,
        confidence_and_probabilities=_confidence_and_probs,
    )
    accurate_result = run_accurate_inference_once(
        loaded_model=cast(Any, loaded_model),
        encoded=encoded,
        runtime_config=settings.accurate_runtime,
        predict_labels=_predict_labels,
        confidence_and_probabilities=_confidence_and_probs,
    )

    assert seen_widths == [4 * feature_dim, 4 * feature_dim]
    assert len(medium_result.frames) > 0
    assert len(accurate_result.frames) > 0


def test_accurate_research_readiness_and_training_agree_on_mean_std(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SER_POOLING_STRATEGY", "mean_std_q10_q90")
    assert resolve_pooling_strategy_for_profile("medium") == "mean_std_q10_q90"
    assert resolve_pooling_strategy_for_profile("accurate") == "mean_std_q10_q90"
    assert resolve_pooling_strategy_for_profile("accurate-research") == "mean_std"

    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"RIFF-synthetic-audio")
    encoded = _encoded_sequence(n_frames=20, feature_dim=8, backend_id="emotion2vec")

    class _StubResearchBackend:
        backend_id = "emotion2vec"
        feature_dim = 8

        def encode_sequence(self, audio: np.ndarray, sample_rate: int) -> EncodedSequence:
            del audio, sample_rate
            return encoded

    monkeypatch.setattr(
        "ser._internal.models.training_orchestration.resolve_profile_name",
        lambda _settings: "accurate-research",
    )
    monkeypatch.setattr(
        "ser._internal.models.training_orchestration._profile_smoke_runtime",
        lambda _settings: (
            "emotion2vec",
            "iic/emotion2vec_plus_large",
            "cpu",
            "float32",
            _StubResearchBackend(),
        ),
    )
    monkeypatch.setattr(
        "ser._internal.models.training_orchestration.read_audio_file",
        lambda *_args, **_kwargs: (np.zeros(16_000, dtype=np.float32), 16_000),
    )

    sample = SimpleNamespace(
        audio_path=audio_file,
        start_seconds=None,
        duration_seconds=None,
    )
    smoke = _run_selected_backend_smoke_unbounded(
        settings=reload_settings(),
        samples=cast(Any, (sample,)),
        probe_cache_dir=tmp_path / "probe",
    )
    assert smoke.feature_dim == 16
    assert smoke.cache_round_trip is True


def test_artifact_safe_pooling_multipliers_match_stats_pool_registry() -> None:
    expected = {strategy: pooled_feature_multiplier(strategy) for strategy in POOLING_STRATEGIES}
    assert _POOLING_FEATURE_MULTIPLIERS == expected
