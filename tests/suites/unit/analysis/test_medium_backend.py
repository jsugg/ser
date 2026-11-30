"""Contract and unit tests for the ``medium`` analysis backend."""

from __future__ import annotations

import hashlib
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray
from tests.suites.unit.analysis._contract import (
    INLINE,
    UNHURRIED,
    IoGuard,
    assert_valid_record,
    without_timing,
)
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone
from tests.suites.unit.analysis._synthetic_artifacts import SyntheticSafeFormat, write_artifact

import ser._internal.analysis.artifact as artifact_module
import ser._internal.analysis.backend as backend_module
from ser._internal.analysis.backend import AnalysisBackend, BackendLoadRequest
from ser._internal.heads.torch_head import build_torch_mlp_head
from ser._internal.repr.hf_xlsr import XLSRBackend
from ser.api import (
    AnalysisConfig,
    AnalysisModelLoadError,
    UtteranceAnalyzer,
)
from ser.runtime.contracts import LanguageHint

MEDIUM_LABELS: tuple[str, ...] = ("angry", "happy", "neutral", "sad")
TINY_HIDDEN_SIZE = 8


class _TinyConfig:
    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self._commit_hash = "tiny-stand-in-rev"


class _TinyOutput:
    def __init__(self, hidden: NDArray[np.float32]) -> None:
        self.last_hidden_state = hidden


class _TinyFeatureExtractor:
    """Stand-in feature extractor that records every call's sample rate and length."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def __call__(
        self,
        audio: NDArray[np.float32],
        *,
        sampling_rate: int,
        return_tensors: str,
        padding: bool,
    ) -> dict[str, object]:
        self.calls.append((sampling_rate, int(audio.size)))
        return {"input_values": np.asarray(audio, dtype=np.float32)}


class _TinyEncoderModel:
    """Deterministic tiny stand-in encoder with random fixed weights (no download)."""

    def __init__(self, hidden_size: int = TINY_HIDDEN_SIZE, seed: int = 11) -> None:
        self._config = _TinyConfig(hidden_size)
        rng = np.random.default_rng(seed)
        self._proj = rng.normal(0.0, 0.5, size=(4, hidden_size)).astype(np.float32)
        self.eval_calls = 0

    @property
    def config(self) -> _TinyConfig:
        return self._config

    def eval(self) -> object:
        self.eval_calls += 1
        return self

    def __call__(self, **kwargs: object) -> _TinyOutput:
        raw = cast(NDArray[np.float32], kwargs["input_values"])
        frame_step = 320
        frame_count = max(1, int(raw.size) // frame_step)
        frames = np.zeros((frame_count, self._config.hidden_size), dtype=np.float32)
        for index in range(frame_count):
            chunk = raw[index * frame_step : (index + 1) * frame_step]
            if chunk.size == 0:
                chunk = raw[-1:]
            stats = np.array(
                [
                    float(np.mean(chunk)),
                    float(np.std(chunk)),
                    float(np.mean(np.abs(chunk))),
                    float(np.max(np.abs(chunk))),
                ],
                dtype=np.float32,
            )
            frames[index] = stats @ self._proj
        return _TinyOutput(frames[np.newaxis, :, :])


def _fit_tiny_torch_head(
    *,
    input_dim: int = TINY_HIDDEN_SIZE * 2,
    hidden_dims: tuple[int, ...] = (12,),
    labels: tuple[str, ...] = MEDIUM_LABELS,
    seed: int = 7,
) -> object:
    pytest.importorskip("torch")
    import torch

    torch.manual_seed(seed)
    head = build_torch_mlp_head(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        output_dim=len(labels),
        dropout=0.0,
    )
    assert isinstance(head, torch.nn.Module)
    rng = np.random.default_rng(seed)
    x_data = rng.normal(size=(32, input_dim)).astype(np.float32)
    y_data = np.arange(32, dtype=np.int64) % len(labels)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    loss_fn = torch.nn.CrossEntropyLoss()
    head.train()
    x_tensor = torch.from_numpy(x_data)
    y_tensor = torch.from_numpy(y_data)
    for _ in range(15):
        optimizer.zero_grad()
        loss = loss_fn(head(x_tensor), y_tensor)
        loss.backward()
        optimizer.step()
    head.eval()
    return head


def _write_medium_safe_artifact(
    path: Path,
    *,
    input_dim: int = TINY_HIDDEN_SIZE * 2,
    hidden_dims: tuple[int, ...] = (12,),
    labels: tuple[str, ...] = MEDIUM_LABELS,
    encoder_model_id: str = "example/xlsr",
    max_chunk_seconds: float = 30.0,
    confidence_floor: float | None = None,
    proven_languages: tuple[LanguageHint, ...] | None = None,
) -> Path:
    from ser._internal.analysis.medium_head import serialize_torch_mlp_head

    head = _fit_tiny_torch_head(input_dim=input_dim, hidden_dims=hidden_dims, labels=labels)
    payload_bytes = serialize_torch_mlp_head(
        head,
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        labels=labels,
        dropout=0.0,
        encoder_model_id=encoder_model_id,
        max_chunk_seconds=max_chunk_seconds,
    )
    import json

    script = cast(dict[str, object], json.loads(payload_bytes.decode("utf-8")))
    return write_artifact(
        path,
        script=script,
        labels=labels,
        profile="medium",
        backend_id="hf_xlsr",
        model_id="medium-test-head-v1",
        label_set_id="medium-test-labels/v1",
        confidence_floor=confidence_floor,
        proven_language_set_id="test-languages/v1" if proven_languages is not None else None,
        proven_languages=proven_languages,
    )


def _load_stand_in_medium_worker(request: BackendLoadRequest) -> AnalysisBackend:
    """Module-level loader for worker-mode unit tests using the tiny stand-in encoder."""
    import ser._internal.analysis.medium as medium_module

    def _stand_in_encoder(
        model_id: str,
        *,
        max_chunk_seconds: float,
        offline: bool,
    ) -> XLSRBackend:
        return XLSRBackend(
            model_id=model_id,
            max_chunk_seconds=max_chunk_seconds,
            device="cpu",
            dtype="float32",
            feature_extractor=_TinyFeatureExtractor(),
            model=_TinyEncoderModel(),
        )

    return medium_module.load_medium(request, encoder_builder=_stand_in_encoder)


def test_importing_ser_api_does_not_load_torch_or_transformers(repo_root: Path) -> None:
    """Core import of ser.api must not import torch or transformers."""
    script = (
        "import sys, ser.api\n"
        "assert 'torch' not in sys.modules, 'torch was imported by ser.api'\n"
        "assert 'transformers' not in sys.modules, 'transformers was imported by ser.api'\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_medium_imports_numerical_dependencies_through_the_guard(repo_root: Path) -> None:
    script = """
from types import ModuleType

from ser._internal.utils import numerical

import_numerical = numerical.import_numerical
imports = []

def watch(name):
    imports.append(name)
    if name == "torch":
        return ModuleType(name)
    return import_numerical(name)

numerical.import_numerical = watch
from ser._internal.analysis.medium import _configure_worker_runtime

_configure_worker_runtime(1)
assert imports.count("numpy") >= 2 and "torch" in imports, imports
"""
    completed = subprocess.run(
        [sys.executable, "-c", script], cwd=repo_root, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_medium_profile_is_registered_in_backend_loaders() -> None:
    loaders = backend_module.backend_loaders()
    assert "medium" in loaders


def test_offline_encoder_names_the_extra_when_torch_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    from ser._internal.analysis.medium import build_offline_xlsr_encoder

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "torch" else find_spec(name)
    )
    with pytest.raises(AnalysisModelLoadError, match=r"torch.*ser\[medium\]"):
        build_offline_xlsr_encoder("example/xlsr", cache_dir=tmp_path)


def test_explicit_encoder_revision_never_uses_an_unrelated_conversion(tmp_path: Path) -> None:
    from ser._internal.analysis.medium import resolve_cached_xlsr_paths

    repo = tmp_path / "models--example--xlsr"
    pinned = repo / "snapshots" / "pinned"
    pinned.mkdir(parents=True)
    for name in ("config.json", "preprocessor_config.json", "pytorch_model.bin"):
        (pinned / name).touch()
    conversion = repo / "snapshots" / "other"
    conversion.mkdir()
    (conversion / "model.safetensors").touch()
    ref = repo / "refs" / "refs" / "pr" / "1"
    ref.parent.mkdir(parents=True)
    ref.write_text("other", encoding="utf-8")

    resolved = resolve_cached_xlsr_paths("example/xlsr@pinned", cache_dir=tmp_path)

    assert resolved is not None
    assert resolved.weights_dir == pinned


def test_medium_contract_with_fitted_torch_head_and_stand_in_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ser._internal.analysis.medium as medium_module

    monkeypatch.setattr(
        artifact_module,
        "artifact_formats",
        lambda: (SyntheticSafeFormat(), artifact_module.LegacyPickleFormat()),
    )
    encoder_builds = 0
    extractor = _TinyFeatureExtractor()
    encoder_model = _TinyEncoderModel()

    def _build(model_id: str, *, max_chunk_seconds: float, offline: bool) -> XLSRBackend:
        nonlocal encoder_builds
        encoder_builds += 1
        assert offline is True
        return XLSRBackend(
            model_id=model_id,
            max_chunk_seconds=max_chunk_seconds,
            device="cpu",
            dtype="float32",
            feature_extractor=extractor,
            model=encoder_model,
        )

    monkeypatch.setattr(medium_module, "build_offline_xlsr_encoder", _build)
    model_path = _write_medium_safe_artifact(tmp_path / "medium.ser")

    config = AnalysisConfig(isolation="inline", timeout_floor_s=120.0)
    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=config) as analyzer:
        samples = tone(1.5, sample_rate_hz=48_000)[:-1]
        first = analyzer.analyze(samples, sample_rate_hz=48_000, language="es")
        second = analyzer.analyze(samples, sample_rate_hz=48_000, language="es")
        too_short = analyzer.analyze(tone(0.1), sample_rate_hz=CANONICAL_RATE_HZ)
        silent = analyzer.analyze(
            np.zeros(CANONICAL_RATE_HZ, dtype=np.float32), sample_rate_hz=CANONICAL_RATE_HZ
        )
        unreadable = analyzer.analyze(tmp_path / "missing.wav")

    assert encoder_builds == 1
    assert extractor.calls == [(CANONICAL_RATE_HZ, 24_000)] * 2
    assert first["status"] == "ok"
    assert_valid_record(first, analyzer.model_manifest)
    assert without_timing(first) == without_timing(second)
    assert too_short["status"] == "too_short"
    assert silent["status"] == "silent"
    assert unreadable["status"] == "unreadable"


def test_medium_48khz_audio_reaches_encoder_at_16khz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ser._internal.analysis.medium as medium_module

    monkeypatch.setattr(
        artifact_module,
        "artifact_formats",
        lambda: (SyntheticSafeFormat(), artifact_module.LegacyPickleFormat()),
    )
    extractor = _TinyFeatureExtractor()
    encoder_model = _TinyEncoderModel()

    def _build(model_id: str, *, max_chunk_seconds: float, offline: bool) -> XLSRBackend:
        return XLSRBackend(
            model_id=model_id,
            max_chunk_seconds=max_chunk_seconds,
            device="cpu",
            dtype="float32",
            feature_extractor=extractor,
            model=encoder_model,
        )

    monkeypatch.setattr(medium_module, "build_offline_xlsr_encoder", _build)
    model_path = _write_medium_safe_artifact(tmp_path / "medium.ser")
    samples_48k = tone(1.2, sample_rate_hz=48_000)
    wav_48k = tmp_path / "clip_48k.wav"
    sf.write(wav_48k, samples_48k, 48_000, subtype="FLOAT")

    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=INLINE) as analyzer:
        rec_array = analyzer.analyze(samples_48k, sample_rate_hz=48_000)
        rec_file = analyzer.analyze(wav_48k)

    assert rec_array["status"] == "ok"
    assert rec_file["status"] == "ok"
    assert rec_array["audio"]["input_sample_rate_hz"] == 48_000
    assert rec_file["audio"]["input_sample_rate_hz"] == 48_000
    assert_valid_record(rec_array, analyzer.model_manifest)
    assert_valid_record(rec_file, analyzer.model_manifest)
    assert len(extractor.calls) == 2
    for seen_rate, seen_samples in extractor.calls:
        assert seen_rate == CANONICAL_RATE_HZ
        assert seen_samples == round(1.2 * CANONICAL_RATE_HZ)


def test_medium_long_audio_chunks_and_pools_within_record_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ser._internal.analysis.medium as medium_module

    monkeypatch.setattr(
        artifact_module,
        "artifact_formats",
        lambda: (SyntheticSafeFormat(), artifact_module.LegacyPickleFormat()),
    )
    extractor = _TinyFeatureExtractor()
    encoder_model = _TinyEncoderModel()

    def _build(model_id: str, *, max_chunk_seconds: float, offline: bool) -> XLSRBackend:
        return XLSRBackend(
            model_id=model_id,
            max_chunk_seconds=max_chunk_seconds,
            device="cpu",
            dtype="float32",
            feature_extractor=extractor,
            model=encoder_model,
        )

    monkeypatch.setattr(medium_module, "build_offline_xlsr_encoder", _build)
    model_path = _write_medium_safe_artifact(tmp_path / "medium.ser", max_chunk_seconds=2.0)
    config = AnalysisConfig(isolation="inline", max_duration_s=6.0)

    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=config) as analyzer:
        long_ok = analyzer.analyze(tone(5.5), sample_rate_hz=CANONICAL_RATE_HZ)
        calls_after_ok = len(extractor.calls)
        too_long = analyzer.analyze(tone(6.5), sample_rate_hz=CANONICAL_RATE_HZ)

    assert long_ok["status"] == "ok"
    assert_valid_record(long_ok, analyzer.model_manifest)
    assert calls_after_ok == 3
    assert too_long["status"] == "too_long"
    assert len(extractor.calls) == calls_after_ok


def test_medium_missing_encoder_in_cache_fails_at_load_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard: IoGuard
) -> None:
    monkeypatch.setattr(
        artifact_module,
        "artifact_formats",
        lambda: (SyntheticSafeFormat(), artifact_module.LegacyPickleFormat()),
    )
    empty_cache = tmp_path / "empty-hf-cache"
    empty_cache.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(empty_cache))
    monkeypatch.setenv("HF_HOME", str(empty_cache))
    monkeypatch.setenv("XDG_CACHE_HOME", str(empty_cache))
    model_path = _write_medium_safe_artifact(
        tmp_path / "medium.ser",
        encoder_model_id="org-does-not-exist/xlsr-missing-cache-test",
    )

    with guard.watching(), pytest.raises(AnalysisModelLoadError):
        UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=INLINE)

    assert guard.network == []


def test_medium_inline_mode_does_not_mutate_env_or_torch_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")

    import ser._internal.analysis.medium as medium_module

    monkeypatch.setattr(
        artifact_module,
        "artifact_formats",
        lambda: (SyntheticSafeFormat(), artifact_module.LegacyPickleFormat()),
    )
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    threads_before = torch.get_num_threads()

    def _build(model_id: str, *, max_chunk_seconds: float, offline: bool) -> XLSRBackend:
        return XLSRBackend(
            model_id=model_id,
            max_chunk_seconds=max_chunk_seconds,
            device="cpu",
            dtype="float32",
            feature_extractor=_TinyFeatureExtractor(),
            model=_TinyEncoderModel(),
        )

    monkeypatch.setattr(medium_module, "build_offline_xlsr_encoder", _build)
    model_path = _write_medium_safe_artifact(tmp_path / "medium.ser")

    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=INLINE) as analyzer:
        record = analyzer.analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)

    assert record["status"] == "ok"
    assert "HF_HUB_OFFLINE" not in os.environ
    assert "TRANSFORMERS_OFFLINE" not in os.environ
    assert torch.get_num_threads() == threads_before


def test_medium_worker_mode_with_stand_in_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        artifact_module,
        "artifact_formats",
        lambda: (SyntheticSafeFormat(), artifact_module.LegacyPickleFormat()),
    )
    monkeypatch.setattr(
        backend_module,
        "backend_loaders",
        lambda: {"medium": _load_stand_in_medium_worker},
    )
    model_path = _write_medium_safe_artifact(tmp_path / "medium.ser")
    config = replace(UNHURRIED, max_threads=2)

    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=config) as analyzer:
        first = analyzer.analyze(tone(1.5, sample_rate_hz=48_000), sample_rate_hz=48_000)
        second = analyzer.analyze(tone(1.5, sample_rate_hz=48_000), sample_rate_hz=48_000)

    assert first["status"] == "ok"
    assert_valid_record(first, analyzer.model_manifest)
    assert without_timing(first) == without_timing(second)


def test_medium_records_use_the_model_manifest_reading_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(artifact_module, "artifact_formats", lambda: (SyntheticSafeFormat(),))
    monkeypatch.setattr(backend_module, "_load_medium", _load_stand_in_medium_worker)
    model_path = _write_medium_safe_artifact(
        tmp_path / "medium.ser", confidence_floor=1.0, proven_languages=("en",)
    )

    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=INLINE) as analyzer:
        samples = tone(1.0)
        unknown_language = analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ)
        low_confidence = analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ, language="en")

    assert unknown_language["status"] == "language_unproven"
    assert low_confidence["status"] == "low_confidence"
    for record, language in ((unknown_language, None), (low_confidence, "en")):
        assert record["schema_version"] == "ser.utterance/v2"
        assert record["confidence_floor"] == 1.0
        assert record["proven_language_set_id"] == "test-languages/v1"
        assert record["labels"] is None
        unaccepted = record.get("unaccepted_model_output")
        assert unaccepted is not None
        assert unaccepted["language"] == language
        assert_valid_record(record, analyzer.model_manifest)


def test_medium_scores_the_verified_bytes_of_a_named_legacy_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sklearn.neural_network import MLPClassifier

    from ser._internal.models.artifact_envelope import build_model_artifact

    model = MLPClassifier(max_iter=1, random_state=8)
    width = TINY_HIDDEN_SIZE * 2
    labels = np.asarray(MEDIUM_LABELS)
    model.partial_fit(np.zeros((len(labels), width)), labels, classes=labels)
    artifact = build_model_artifact(
        model,
        feature_vector_size=width,
        training_samples=4,
        labels=list(MEDIUM_LABELS),
        backend_id="hf_xlsr",
        profile="medium",
        pooling_strategy="mean_std",
        backend_model_id="example/xlsr",
    )
    data = pickle.dumps(artifact)
    model_path = tmp_path / "named.pkl"
    model_path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(backend_module, "_load_medium", _load_stand_in_medium_worker)
    read_model_file = artifact_module.read_model_file

    def read_and_replace(path: str | os.PathLike[str]) -> bytes:
        assert path == model_path
        verified_bytes = read_model_file(path)
        model_path.write_bytes(b"replaced")
        return verified_bytes

    monkeypatch.setattr(artifact_module, "read_model_file", read_and_replace)
    with (
        pytest.warns(FutureWarning, match="legacy pickle"),
        UtteranceAnalyzer.load(
            profile="medium",
            model_path=model_path,
            expected_sha256=digest,
            allow_legacy_baseline=True,
            config=INLINE,
        ) as analyzer,
    ):
        record = analyzer.analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)

    assert record["status"] == "ok"
    assert record["model_sha256"] == digest
    assert_valid_record(record, analyzer.model_manifest)
