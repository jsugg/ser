"""Silence-gated pooling across training caches, artifacts, and inference."""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict, Unpack, cast

import numpy as np
import pytest
import soundfile as sf
from sklearn.pipeline import Pipeline
from tests.suites.unit.models.test_safe_artifact import _fit

from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.analysis.encoder_backend import EncoderBackend, load_safe_encoder_head
from ser._internal.config.schema import default_profile_model_id
from ser._internal.data import EmbeddingCache, Utterance
from ser._internal.data.pooled_feature_cache import PooledFeatureCache
from ser._internal.models import medium_training_preparation as training
from ser._internal.models import training_orchestration
from ser._internal.models.artifact_safe import (
    Calibration,
    InvalidModelDataError,
    declare_calibration,
    encode_model,
    verify_artifact,
)
from ser._internal.models.medium_feature_dataset import (
    build_medium_feature_dataset,
    medium_pooling_id,
    pool_medium_sequence,
)
from ser._internal.models.medium_noise_controls import MediumNoiseControlStats
from ser._internal.pool import mean_std_pool
from ser._internal.repr import EncodedSequence, PoolingWindow, XLSRBackend
from ser._internal.utils.audio_utils import CanonicalAudio
from ser.config import AppConfig, reload_settings
from ser.runtime.contracts import TrainingAudioForm

_GATE_ENV = "SER_POOLING_SILENCE_GATE_DBFS"
_MODEL_ID = default_profile_model_id("medium")
_RATE = 16_000


@pytest.fixture(scope="module")
def classifier() -> Pipeline:
    return _fit(2)


class _GateOptions(TypedDict, total=False):
    silence_gate_dbfs: float | None


def _encode(classifier: Pipeline, **kwargs: Unpack[_GateOptions]) -> bytes:
    return encode_model(
        classifier,
        model_id="silence-gate-fixture",
        profile="medium",
        encoder_model_id=_MODEL_ID,
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=3.0,
        frame_stride_seconds=3.0,
        training_audio=TrainingAudioForm(_RATE, 1, True),
        created_at="2026-01-01T00:00:00Z",
        **kwargs,
    )


def _load_head(data: bytes) -> EncoderBackend:
    verified = verify_artifact(data)
    request = SimpleNamespace(
        artifact_format="safe",
        manifest=SimpleNamespace(identity=SimpleNamespace(labels=verified.labels)),
        payload=verified.payload,
        encoder_spec=verified.encoder_spec,
        encoder_runtime=None,
        temperature=verified.calibration.temperature if verified.calibration else None,
    )
    head = load_safe_encoder_head(cast(BackendLoadRequest, request), max_chunk_seconds=30.0)
    assert verified.encoder_spec is not None
    assert head.silence_gate_dbfs == verified.encoder_spec.silence_gate_dbfs
    return EncoderBackend(encoder=_SegmentEncoder(), head=head)


class _SegmentEncoder:
    backend_id = "hf_xlsr"

    def __init__(self) -> None:
        self.calls = 0

    def encode_sequence(self, audio: np.ndarray, sample_rate: int) -> EncodedSequence:
        self.calls += 1
        frames = audio.reshape(6, sample_rate // 2)
        ends = np.arange(1, 7, dtype=np.float64) * 0.5
        embeddings = np.max(np.abs(frames), axis=1, keepdims=True)
        return EncodedSequence(embeddings, ends - 0.5, ends, self.backend_id)


@pytest.fixture
def samples() -> np.ndarray:
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(_RATE) / _RATE)
    return np.asarray(np.concatenate([np.zeros(_RATE), tone, np.zeros(_RATE)]), dtype=np.float32)


def _settings() -> AppConfig:
    settings = reload_settings()
    return replace(
        settings,
        medium_runtime=replace(
            settings.medium_runtime, pool_window_size_seconds=3.0, pool_window_stride_seconds=3.0
        ),
    )


def test_pooling_id_omits_disabled_gate() -> None:
    legacy = (
        "mean_std_pool/v1|ser._internal.models.medium_feature_dataset._build_pooling_windows"
        "|ser._internal.pool.stats_pool.mean_std_pool"
        "|ser._internal.models.feature_runtime_encoding.read_canonical_audio"
    )
    assert medium_pooling_id() == medium_pooling_id(silence_gate_dbfs=None) == legacy
    assert medium_pooling_id(silence_gate_dbfs=-60.0) == f"{legacy}|silence_gate_dbfs=-60"


def test_disabled_artifact_is_byte_identical(classifier: Pipeline) -> None:
    default = _encode(classifier)
    assert _encode(classifier, silence_gate_dbfs=None) == default
    verified = verify_artifact(default)
    assert "silence_gate_dbfs" not in cast(dict[str, object], verified.manifest["features"])
    assert verified.encoder_spec is not None
    assert verified.encoder_spec.silence_gate_dbfs is None


def test_calibrated_artifact_preserves_gate(classifier: Pipeline) -> None:
    verified = verify_artifact(_encode(classifier, silence_gate_dbfs=-60.0))
    assert verified.encoder_spec is not None
    assert verified.encoder_spec.silence_gate_dbfs == -60.0
    calibrated = declare_calibration(verified, Calibration(2.0, 10, 0.3, 0.1))
    calibrated_spec = verify_artifact(calibrated).encoder_spec
    assert calibrated_spec is not None
    assert calibrated_spec.silence_gate_dbfs == -60.0
    _load_head(calibrated)


@pytest.mark.parametrize("invalid", [True, float("nan"), 10.0, -200.0, None])
def test_verify_rejects_invalid_gate(classifier: Pipeline, invalid: object) -> None:
    data = _encode(classifier)
    verified = verify_artifact(data)
    features = cast(dict[str, object], verified.manifest["features"])
    features["silence_gate_dbfs"] = invalid
    header = json.dumps(verified.manifest).encode()
    body = data[:14] + struct.pack(">I", len(header)) + header + verified.payload
    with pytest.raises(InvalidModelDataError):
        verify_artifact(body + hashlib.sha256(body).digest())


def test_extract_gates_silent_frames(
    classifier: Pipeline, samples: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_GATE_ENV, "0")
    gated = _load_head(_encode(classifier, silence_gate_dbfs=-60.0))
    dithered = samples.copy()
    rng = np.random.default_rng(123)
    for start in (0, 2 * _RATE):
        dithered[start : start + _RATE] = rng.choice([-1, 1], size=_RATE) * 10 ** (-90 / 20)

    def extract(backend: EncoderBackend, signal: np.ndarray) -> np.ndarray:
        audio = CanonicalAudio(signal, _RATE, _RATE, 3.0)
        return backend.extract(audio, deadline_monotonic_s=time.monotonic() + 10).vectors

    np.testing.assert_array_equal(extract(gated, samples), [[0.5, 0.0]])
    np.testing.assert_array_equal(extract(gated, samples), extract(gated, dithered))
    monkeypatch.setenv(_GATE_ENV, "-50")
    legacy = _load_head(_encode(classifier))
    baseline = mean_std_pool(
        _SegmentEncoder().encode_sequence(samples, _RATE), [PoolingWindow(0, 3)]
    )
    np.testing.assert_array_equal(extract(legacy, samples), baseline)
    assert not np.array_equal(extract(legacy, samples), extract(legacy, dithered))


def test_pooled_cache_separates_thresholds(
    tmp_path: Path, samples: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_GATE_ENV, "")
    path = tmp_path / "clip.wav"
    sf.write(path, samples, _RATE, subtype="FLOAT")
    backend = _SegmentEncoder()
    cache = PooledFeatureCache(tmp_path / "cache")
    settings = _settings()

    def pooled(gate: float | None = None) -> np.ndarray:
        return pool_medium_sequence(
            audio_path=str(path),
            backend=cast(XLSRBackend, backend),
            cache=cache,
            model_id=_MODEL_ID,
            settings=settings,
            pooling_strategy="mean_std",
            silence_gate_dbfs=gate,
        ).features

    plain = pooled()
    gated = pooled(-60.0)
    assert backend.calls == 2
    assert not np.array_equal(plain, gated)
    np.testing.assert_array_equal(gated, [[0.5, 0.0]])
    np.testing.assert_array_equal(pooled(), plain)
    monkeypatch.setenv(_GATE_ENV, "-60")
    np.testing.assert_array_equal(pooled(), gated)
    assert backend.calls == 2


def test_frame_cache_training_and_calibration_apply_gate(
    tmp_path: Path, samples: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_GATE_ENV, "-60")
    path = tmp_path / "clip.wav"
    sf.write(path, samples, _RATE, subtype="FLOAT")
    sample = Utterance(1, "clip", "fixture", path, "happy")
    backend = _SegmentEncoder()
    encoded = backend.encode_sequence(samples, _RATE)
    settings = _settings()
    stats = MediumNoiseControlStats()

    features, _, _, _ = build_medium_feature_dataset(
        utterances=[sample],
        backend=cast(XLSRBackend, backend),
        cache=EmbeddingCache(tmp_path / "cache"),
        model_id=_MODEL_ID,
        settings=settings,
        apply_noise_controls=lambda vectors: (vectors, stats),
        merge_noise_stats=lambda _current, new: new,
        window_meta_factory=lambda *fields: fields,
        encode_sequence=lambda **_kwargs: encoded,
        pooling_strategy="mean_std",
    )
    np.testing.assert_array_equal(features, [[0.5, 0.0]])
    _, _, dev_features = training._pool_dev_example(
        sample,
        cast(XLSRBackend, backend),
        EmbeddingCache(tmp_path / "dev"),
        _MODEL_ID,
        settings,
        logging.getLogger(__name__),
    )
    np.testing.assert_array_equal(dev_features, features)


@pytest.mark.parametrize(
    ("policy", "explicit", "expected"),
    [
        (None, None, -55.0),
        ({}, None, None),
        ({"silence_gate_dbfs": -60.0}, None, -60.0),
        (None, -65.0, -65.0),
    ],
)
def test_persist_resolves_gate(
    classifier: Pipeline,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: dict[str, object] | None,
    explicit: float | None,
    expected: float | None,
) -> None:
    monkeypatch.setenv(_GATE_ENV, "-55")
    monkeypatch.setenv("SER_MODEL_CREATED_AT", "2026-01-01T00:00:00Z")
    monkeypatch.delenv("SER_TRAINING_INVENTORY_FILE", raising=False)
    monkeypatch.delenv("SER_MODEL_FILE_NAME", raising=False)
    settings = _settings()
    settings = replace(settings, models=replace(settings.models, folder=tmp_path))
    sample = Utterance(1, "fitted", "crema-d", tmp_path / "train.wav", "happy")
    plan = SimpleNamespace(windowing_policy=policy) if policy is not None else None
    monkeypatch.setattr(training_orchestration, "prepared_plan_for_operation", lambda _: plan)
    path, _ = training.persist_encoder_model(
        classifier,
        settings=settings,
        encoder_model_id=_MODEL_ID,
        train_windows=[sample.sample_id],
        fitted_count=1,
        train_utterances=[sample],
        split_digest="0" * 64,
        profile="medium",
        silence_gate_dbfs=explicit,
    )
    spec = verify_artifact(path.read_bytes()).encoder_spec
    assert spec is not None
    assert spec.silence_gate_dbfs == expected
