"""Contract and unit tests for the ``medium`` analysis backend."""

from __future__ import annotations

import hashlib
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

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
from tests.suites.unit.repr.test_hf_xlsr_backend import TINY_COMMIT, TINY_REPO, tiny_encoder_files

import ser._internal.analysis.artifact as artifact_module
import ser._internal.analysis.backend as backend_module
import ser._internal.repr.hf_xlsr as hf_xlsr
from ser._internal.analysis.backend import AnalysisBackend, BackendLoadRequest
from ser._internal.heads.torch_head import build_torch_mlp_head
from ser._internal.repr.hf_xlsr import VerifiedEncoder, XLSRBackend
from ser.api import (
    AnalysisConfig,
    AnalysisModelLoadError,
    UtteranceAnalyzer,
)
from ser.runtime.contracts import LanguageHint
from ser.runtime.schema import UtteranceRecord

MEDIUM_LABELS: tuple[str, ...] = ("angry", "happy", "neutral", "sad")
TINY_HIDDEN_SIZE = 8


class _TinyConfig:
    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self._commit_hash = "tiny-stand-in-rev"
        self.conv_kernel = (400,)
        self.conv_stride = (320,)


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
        (frame_step,) = self._config.conv_stride
        (minimum,) = self._config.conv_kernel
        if raw.size < minimum:
            raise ValueError("The encoder input is shorter than its convolution kernel.")
        frame_count = 1 + (int(raw.size) - minimum) // frame_step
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


class _ConstantScorer:
    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full((len(features), len(MEDIUM_LABELS)), 1 / len(MEDIUM_LABELS))


def _stand_in_artifact(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_chunk_seconds: float = 1.0,
) -> tuple[Path, _TinyFeatureExtractor]:
    import ser._internal.analysis.medium as medium_module
    from ser._internal.analysis.medium_head import LoadedMediumHead

    extractor = _TinyFeatureExtractor()
    head = LoadedMediumHead(
        _ConstantScorer(),
        MEDIUM_LABELS,
        2 * TINY_HIDDEN_SIZE,
        f"{TINY_REPO}@{TINY_COMMIT}",
        1.0,
        1.0,
        max_chunk_seconds,
    )
    encoder = VerifiedEncoder(extractor, _TinyEncoderModel(), TINY_REPO, TINY_COMMIT, {})
    monkeypatch.setattr(artifact_module, "artifact_formats", lambda: (SyntheticSafeFormat(),))
    monkeypatch.setattr(medium_module, "_require_medium_dependencies", lambda: None)
    monkeypatch.setattr(medium_module, "load_medium_head", lambda _: head)
    monkeypatch.setattr(medium_module, "load_verified_encoder", lambda *_args, **_kwargs: encoder)
    return (
        write_artifact(
            path, script={}, labels=MEDIUM_LABELS, profile="medium", backend_id="hf_xlsr"
        ),
        extractor,
    )


@pytest.mark.parametrize("tail_samples", [1, 399])
def test_medium_pads_short_encoder_tail_without_extending_record(
    tail_samples: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path, extractor = _stand_in_artifact(tmp_path / "medium.ser", monkeypatch)
    duration_s = 1.0 + tail_samples / CANONICAL_RATE_HZ
    samples = tone(duration_s)
    assert len(samples) == CANONICAL_RATE_HZ + tail_samples
    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=INLINE) as analyzer:
        record = analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ)

    assert record["status"] == "ok"
    assert record["audio"]["duration_s"] == pytest.approx(duration_s, abs=1e-12)
    frames = record["frames"]
    assert frames is not None and len(frames) == 2
    assert frames[-1]["end_s"] == pytest.approx(duration_s, abs=1e-12)
    assert extractor.calls == [(CANONICAL_RATE_HZ, CANONICAL_RATE_HZ), (CANONICAL_RATE_HZ, 400)]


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
    manifest_labels: tuple[str, ...] | None = None,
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
        labels=labels if manifest_labels is None else manifest_labels,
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
    ) -> XLSRBackend:
        probe = os.environ.get("SER_TEST_MEDIUM_RUNTIME")
        if probe == "threads":
            from torch import get_num_threads

            assert get_num_threads() == request.max_threads == 2
        if probe == "offline":
            assert os.environ.get("HF_HUB_OFFLINE") == "1"
            assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        return XLSRBackend(
            model_id=model_id,
            max_chunk_seconds=max_chunk_seconds,
            device="cpu",
            dtype="float32",
            feature_extractor=_TinyFeatureExtractor(),
            model=_TinyEncoderModel(),
        )

    with patch.object(medium_module, "build_offline_xlsr_encoder", _stand_in_encoder):
        return medium_module.load_medium(request)


def test_medium_keeps_the_final_overlapping_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path, _ = _stand_in_artifact(tmp_path / "medium.ser", monkeypatch)
    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=INLINE) as analyzer:
        record = analyzer.analyze(tone(1.2), sample_rate_hz=CANONICAL_RATE_HZ)

    assert record["status"] == "ok"
    frames = record["frames"]
    assert frames is not None and len(frames) == 2
    assert (frames[0]["start_s"], frames[0]["end_s"]) == pytest.approx((0.0, 1.0))
    assert (frames[1]["start_s"], frames[1]["end_s"]) == pytest.approx((0.2, 1.2))


def test_medium_clamps_final_window_to_source_duration() -> None:
    from ser._internal.analysis.medium import _clamp_window_spans

    duration_s = 1.25001
    assert _clamp_window_spans([(0.0, 1.0), (0.25, 1.25)], duration_s) == (
        (0.0, 1.0),
        (0.25, duration_s),
    )


@pytest.mark.parametrize("probe", ["threads", "offline"])
def test_medium_worker_configures_encoder_runtime(
    probe: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(artifact_module, "artifact_formats", lambda: (SyntheticSafeFormat(),))
    monkeypatch.setattr(
        backend_module, "backend_loaders", lambda: {"medium": _load_stand_in_medium_worker}
    )
    monkeypatch.setenv("SER_TEST_MEDIUM_RUNTIME", probe)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    model_path = _write_medium_safe_artifact(tmp_path / "medium.ser")
    with UtteranceAnalyzer.load(
        profile="medium", model_path=model_path, config=replace(UNHURRIED, max_threads=2)
    ):
        pass


def test_medium_refuses_head_labels_that_differ_from_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(artifact_module, "artifact_formats", lambda: (SyntheticSafeFormat(),))
    monkeypatch.setattr(backend_module, "_load_medium", _load_stand_in_medium_worker)
    model_path = _write_medium_safe_artifact(
        tmp_path / "medium.ser", manifest_labels=(*MEDIUM_LABELS[:-1], "calm")
    )
    with pytest.raises(AnalysisModelLoadError, match=r"^The analysis backend could not start\.$"):
        UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=INLINE)


def test_medium_checks_deadline_after_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    from ser._internal.analysis import encoder_backend
    from ser._internal.analysis.medium import MediumBackend
    from ser._internal.analysis.medium_head import LoadedMediumHead
    from ser._internal.repr.backend import EncodedSequence
    from ser._internal.utils.audio_utils import to_canonical_audio

    model_id = f"{TINY_REPO}@{TINY_COMMIT}"
    head = LoadedMediumHead(_ConstantScorer(), MEDIUM_LABELS, None, model_id, 1.0, 1.0, 1.0)
    encoder = XLSRBackend(
        model_id=model_id,
        device="cpu",
        dtype="float32",
        feature_extractor=_TinyFeatureExtractor(),
        model=_TinyEncoderModel(),
    )
    encode = XLSRBackend.encode_sequence
    expired = False

    def slow_encode(
        encoder: XLSRBackend, audio: NDArray[np.float32], sample_rate: int
    ) -> EncodedSequence:
        nonlocal expired
        encoded = encode(encoder, audio, sample_rate)
        expired = True
        return encoded

    def unexpected_pooling(*args: object, **kwargs: object) -> None:
        pytest.fail("The medium backend pooled frames after the deadline.")

    monkeypatch.setattr(XLSRBackend, "encode_sequence", slow_encode)
    monkeypatch.setattr(
        encoder_backend, "time", SimpleNamespace(monotonic=lambda: 2.0 if expired else 0.0)
    )
    monkeypatch.setattr(encoder_backend, "temporal_pooling_windows", unexpected_pooling)
    backend = MediumBackend(encoder=encoder, head=head)
    audio = to_canonical_audio(tone(1.0), CANONICAL_RATE_HZ)
    with pytest.raises(TimeoutError):
        backend.extract(audio, deadline_monotonic_s=1.0)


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


@pytest.mark.parametrize(
    "cache_case", ["pickle-only", "flipped-byte", "pull-request-copy", "pinned"]
)
def test_medium_checks_the_cached_encoder_before_scoring(
    cache_case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard: IoGuard
) -> None:
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    files = tiny_encoder_files()
    monkeypatch.setitem(
        hf_xlsr.PINNED_FILE_SHA256,
        (TINY_REPO, TINY_COMMIT),
        {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    )

    hub = tmp_path / "hub"
    monkeypatch.delenv("SER_MODEL_CACHE_DIR", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    repo = hub / f"models--{TINY_REPO.replace('/', '--')}"
    requested_revision = TINY_COMMIT
    cached_commit = TINY_COMMIT
    if cache_case == "pull-request-copy":
        requested_revision, cached_commit = "refs/pr/36", "a" * 40
        ref = repo / "refs" / requested_revision
        ref.parent.mkdir(parents=True)
        ref.write_text(cached_commit, encoding="utf-8")
    snapshot = repo / "snapshots" / cached_commit
    snapshot.mkdir(parents=True)
    weights = files.pop("model.safetensors")
    if cache_case == "pickle-only":
        torch.save(safetensors.load(weights), snapshot / "pytorch_model.bin")
    else:
        if cache_case == "flipped-byte":
            weights = weights[:-1] + bytes([weights[-1] ^ 1])
        files["model.safetensors"] = weights
    for name, data in files.items():
        (snapshot / name).write_bytes(data)

    monkeypatch.setattr(artifact_module, "artifact_formats", lambda: (SyntheticSafeFormat(),))
    model_path = _write_medium_safe_artifact(
        tmp_path / "medium.ser", encoder_model_id=f"{TINY_REPO}@{requested_revision}"
    )
    config = replace(INLINE, timeout_floor_s=120.0)
    if cache_case == "pinned":
        with UtteranceAnalyzer.load(
            profile="medium", model_path=model_path, config=config
        ) as analyzer:
            record = analyzer.analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)
        assert record["status"] == "ok"
    else:
        with (
            guard.watching(),
            pytest.raises(
                AnalysisModelLoadError, match=r"^The analysis backend could not start\.$"
            ),
        ):
            UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=config)
        assert guard.network == []


@pytest.mark.parametrize("config", [INLINE, UNHURRIED], ids=["inline", "worker"])
def test_medium_loads_encoder_from_configured_model_cache(
    config: AnalysisConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = tiny_encoder_files()
    model_cache = tmp_path / "model-cache"
    repo = model_cache / "huggingface" / f"models--{TINY_REPO.replace('/', '--')}"
    snapshot = repo / "snapshots" / TINY_COMMIT
    snapshot.mkdir(parents=True)
    for name, data in files.items():
        (snapshot / name).write_bytes(data)
    empty_hub_cache = tmp_path / "empty-hub-cache"
    empty_hub_cache.mkdir()
    monkeypatch.setenv("SER_MODEL_CACHE_DIR", str(model_cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(empty_hub_cache))
    monkeypatch.setattr(artifact_module, "artifact_formats", lambda: (SyntheticSafeFormat(),))
    model_path = _write_medium_safe_artifact(
        tmp_path / "medium.ser", encoder_model_id=f"{TINY_REPO}@{TINY_COMMIT}"
    )

    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=config) as analyzer:
        record = analyzer.analyze(tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)

    assert record["status"] == "ok"
    assert_valid_record(record, analyzer.model_manifest)
    assert list(empty_hub_cache.iterdir()) == []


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

    def _build(model_id: str, *, max_chunk_seconds: float) -> XLSRBackend:
        nonlocal encoder_builds
        encoder_builds += 1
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

    def _build(model_id: str, *, max_chunk_seconds: float) -> XLSRBackend:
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

    def _build(model_id: str, *, max_chunk_seconds: float) -> XLSRBackend:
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
    hub = pytest.importorskip("huggingface_hub")
    attempts: list[object] = []
    cache_only_calls: list[bool] = []
    download = hub.hf_hub_download
    session = hub.get_session()
    adapters = session.adapters

    def watch_download(repo_id: str, filename: str, **kwargs: object) -> str:
        cache_only_calls.append(kwargs.get("local_files_only") is True)
        return cast(str, download(repo_id, filename, **kwargs))

    def refuse_send(request: object, **kwargs: object) -> None:
        attempts.append(request)
        raise OSError("Network access is forbidden in this test.")

    for adapter in adapters.values():
        monkeypatch.setattr(adapter, "send", refuse_send)
    monkeypatch.setattr(hub, "hf_hub_download", watch_download)

    empty_cache = tmp_path / "empty-hf-cache"
    empty_cache.mkdir()
    monkeypatch.delenv("SER_MODEL_CACHE_DIR", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(empty_cache))
    monkeypatch.setenv("HF_HOME", str(empty_cache))
    monkeypatch.setenv("XDG_CACHE_HOME", str(empty_cache))
    model_path = _write_medium_safe_artifact(
        tmp_path / "medium.ser",
        encoder_model_id=f"{TINY_REPO}@{TINY_COMMIT}",
    )

    with guard.watching(), pytest.raises(AnalysisModelLoadError):
        UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=INLINE)

    assert cache_only_calls == [True]
    assert attempts == []
    assert session.adapters is adapters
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

    def _build(model_id: str, *, max_chunk_seconds: float) -> XLSRBackend:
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
    config = replace(UNHURRIED, max_threads=2, timeout_floor_s=120.0)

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


def test_data_only_medium_scores_with_offline_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    from tests.suites.unit.models.test_safe_artifact import _fit

    import ser._internal.analysis.medium as medium
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.models.artifact_safe import encode_model
    from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

    encoder_id = default_profile_model_id("medium")
    path = tmp_path / "medium.ser"
    path.write_bytes(
        encode_model(
            _fit(2 * TINY_HIDDEN_SIZE),
            model_id="medium-head",
            encoder_model_id=encoder_id,
            pooling_strategy="mean_std",
            frame_size_seconds=1.0,
            feature_version=1,
            training_audio=TrainingAudioForm(16000, 1, True),
            datasets=(LicenceRecord("fixture", "test", "open", "fixture"),),
        )
    )
    extractor = _TinyFeatureExtractor()

    def offline(repo: str, revision: str, **kwargs: object) -> VerifiedEncoder:
        assert f"{repo}@{revision}" == encoder_id
        assert kwargs["local_files_only"] is True
        return VerifiedEncoder(extractor, _TinyEncoderModel(), repo, revision, {})

    monkeypatch.setattr(medium, "_require_medium_dependencies", lambda: None)
    monkeypatch.setattr(medium, "load_verified_encoder", offline)
    from contextlib import nullcontext

    monkeypatch.setattr(hf_xlsr, "maybe_resolve_torch_runtime", lambda **kwargs: None)
    monkeypatch.setattr(hf_xlsr, "inference_context", nullcontext)
    # Compiler initialization imports pickle internally, independently of model loading.
    __import__("numba.core.caching")

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected pickle deserialization")

    monkeypatch.setattr(pickle, "load", forbidden)
    monkeypatch.setattr(pickle, "loads", forbidden)
    original = builtins.__import__

    def guarded(name: str, *args: object) -> object:
        assert name not in ("pickle", "ser._internal.analysis.legacy")
        return original(name, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", guarded)
    manifest = UtteranceAnalyzer.inspect_model(profile="medium", model_path=path)
    assert not manifest.baseline
    with UtteranceAnalyzer.load(profile="medium", model_path=path, config=INLINE) as analyzer:
        record = analyzer.analyze(tone(1.2), sample_rate_hz=CANONICAL_RATE_HZ)
    assert record["status"] == "ok"
    assert extractor.calls


def test_medium_loader_does_not_import_pickle_for_model_io() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import builtins
original = builtins.__import__
def guard(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "pickle" and (globals or {}).get("__name__", "").startswith("ser."):
        raise AssertionError(globals["__name__"])
    return original(name, globals, locals, fromlist, level)
builtins.__import__ = guard
from ser._internal.analysis import analyzer, medium
assert "ser._internal.analysis.legacy" not in __import__("sys").modules
""",
        ],
        check=True,
    )


def test_medium_safe_calibration_matches_inline_and_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.suites.unit.models.test_safe_artifact import _fit

    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.models.artifact_safe import (
        Calibration,
        declare_calibration,
        encode_model,
        verify_artifact,
    )
    from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setattr(backend_module, "_load_medium", _load_stand_in_medium_worker)
    monkeypatch.setattr(
        backend_module, "backend_loaders", lambda: {"medium": _load_stand_in_medium_worker}
    )
    data = encode_model(
        _fit(2 * TINY_HIDDEN_SIZE),
        model_id="medium-calibration-fixture",
        encoder_model_id=default_profile_model_id("medium"),
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=0.5,
        feature_version=1,
        training_audio=TrainingAudioForm(CANONICAL_RATE_HZ, 1, True),
        datasets=(LicenceRecord("fixture", "test", "open", "fixture"),),
    )
    uncalibrated = tmp_path / "unscaled.ser"
    uncalibrated.write_bytes(data)
    calibrated = tmp_path / "calibrated.ser"
    calibrated.write_bytes(
        declare_calibration(verify_artifact(data), Calibration(2.0, 10, 0.3, 0.1))
    )
    samples = tone(1.7)

    def analyze(path: Path, config: AnalysisConfig) -> UtteranceRecord:
        with UtteranceAnalyzer.load(profile="medium", model_path=path, config=config) as analyzer:
            record = analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ)
            assert record["status"] == "ok"
            return record

    before = analyze(uncalibrated, INLINE)
    inline = analyze(calibrated, INLINE)
    worker = analyze(calibrated, replace(UNHURRIED, max_threads=2))
    assert without_timing(inline) == without_timing(worker)
    assert before["frames"] is not None and inline["frames"] is not None
    for raw, scaled in zip(before["frames"], inline["frames"], strict=True):
        root = {label: probability**0.5 for label, probability in raw["labels"].items()}
        total = sum(root.values())
        assert scaled["labels"] == pytest.approx(
            {label: value / total for label, value in root.items()}
        )
    assert inline["labels"] != before["labels"]


@pytest.mark.parametrize("config", [INLINE, UNHURRIED], ids=["inline", "worker"])
def test_medium_refuses_onnx_declared_head_before_torch_or_encoder_factory(
    config: AnalysisConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.suites.unit.models.test_safe_artifact import _ENCODER_RUNTIME_SOURCES, _fit

    import ser._internal.analysis.medium as medium_module
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.models.artifact_safe import EncoderRuntime, encode_model
    from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

    runtime = EncoderRuntime(
        onnx_sha256="b" * 64,
        onnx_size_bytes=354_942_976,
        source_sha256=dict(_ENCODER_RUNTIME_SOURCES),
    )
    data = encode_model(
        _fit(2 * TINY_HIDDEN_SIZE),
        model_id="medium-onnx-fixture",
        encoder_model_id=default_profile_model_id("medium"),
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=0.5,
        feature_version=1,
        training_audio=TrainingAudioForm(CANONICAL_RATE_HZ, 1, True),
        datasets=(LicenceRecord("fixture", "test", "open", "fixture"),),
        encoder_runtime=runtime,
    )
    model_path = tmp_path / "medium-onnx.ser"
    model_path.write_bytes(data)

    monkeypatch.setattr(
        medium_module,
        "_require_medium_dependencies",
        lambda: pytest.fail("Torch/Transformers dependency probe must not run for ONNX heads."),
    )
    monkeypatch.setattr(
        medium_module,
        "build_offline_xlsr_encoder",
        lambda *_args, **_kwargs: pytest.fail("FP32 encoder factory must not run for ONNX heads."),
    )

    manifest = UtteranceAnalyzer.inspect_model(profile="medium", model_path=model_path)
    assert manifest.identity.profile == "medium"
    assert manifest.identity.model_id == "medium-onnx-fixture"

    with pytest.raises(AnalysisModelLoadError, match=r"ONNX|encoder runtime"):
        UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=config)


def test_load_medium_refuses_onnx_runtime_request_before_dependency_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.suites.unit.models.test_safe_artifact import _ENCODER_RUNTIME_SOURCES

    import ser._internal.analysis.medium as medium_module
    from ser._internal.models.artifact_safe import EncoderRuntime
    from ser.runtime.contracts import ModelIdentity, ModelManifest

    runtime = EncoderRuntime(
        onnx_sha256="b" * 64,
        onnx_size_bytes=354_942_976,
        source_sha256=dict(_ENCODER_RUNTIME_SOURCES),
    )
    manifest = ModelManifest(
        identity=ModelIdentity("medium", "medium-onnx", "a" * 64, "labels:x", MEDIUM_LABELS),
        artifact_format="safe",
        training_audio=None,
        provenance=None,
        baseline=False,
    )
    request = BackendLoadRequest(
        artifact_format="safe",
        payload=b"{}",
        manifest=manifest,
        max_threads=None,
        encoder_runtime=runtime,
    )
    monkeypatch.setattr(
        medium_module,
        "_require_medium_dependencies",
        lambda: pytest.fail("Torch/Transformers dependency probe must not run for ONNX heads."),
    )
    monkeypatch.setattr(
        medium_module,
        "build_offline_xlsr_encoder",
        lambda *_args, **_kwargs: pytest.fail("FP32 encoder factory must not run for ONNX heads."),
    )

    with pytest.raises(AnalysisModelLoadError, match=r"ONNX|encoder runtime"):
        medium_module.load_medium(request)
