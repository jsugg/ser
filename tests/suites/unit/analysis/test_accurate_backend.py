"""Offline analyzer coverage for safe Whisper artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from importlib import util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn.neural_network import MLPClassifier
from tests.suites.unit.analysis._contract import INLINE, UNHURRIED, IoGuard, assert_valid_record
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone
from tests.suites.unit.analysis._synthetic_artifacts import TRAP, write_booby_trapped_pickle

from ser._internal.analysis import artifact, backend
from ser._internal.models.artifact_safe import (
    Calibration,
    ReadingPolicy,
    declare_calibration,
    encode_model,
    verify_artifact,
)
from ser._internal.repr import hf_whisper
from ser._internal.repr.backend import EncodedSequence
from ser.api import (
    AnalysisConfig,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    AnalysisModelUnavailableError,
    UtteranceAnalyzer,
)
from ser.config import ModelsConfig, reload_settings
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

_MODEL_ID = "fixture/tiny-whisper@" + "a" * 40
_REPO, _, _REVISION = _MODEL_ID.partition("@")
_DIMENSION = 8


def _artifact(
    path: Path, *, encoder_model_id: str = _MODEL_ID, width: int = 2 * _DIMENSION
) -> Path:
    classifier = MLPClassifier(hidden_layer_sizes=(2,), solver="lbfgs", random_state=1)
    classifier.fit(np.zeros((4, width)), ["happy", "sad"] * 2)
    classifier.coefs_[-1].fill(0)
    classifier.intercepts_[-1].fill(2)
    data = encode_model(
        classifier,
        model_id="tiny-accurate",
        encoder_model_id=encoder_model_id,
        profile="accurate",
        encoder_licence=LicenceRecord(encoder_model_id.partition("@")[0], "MIT", "open", "fixture"),
        training_audio=TrainingAudioForm(16000, 1, True),
        datasets=(LicenceRecord("fixture", "MIT", "open", "fixture"),),
        feature_version=1,
        frame_size_seconds=0.75,
        frame_stride_seconds=0.5,
        pooling_strategy="mean_std",
        reading_policy=ReadingPolicy(
            confidence_floor=0.7, proven_language_set_id="fixture-en", proven_languages=("en",)
        ),
    )
    path.write_bytes(
        declare_calibration(
            verify_artifact(data),
            Calibration(temperature=2.0, n_samples=4, pre_ece=0.2, post_ece=0.1),
        )
    )
    return path


@pytest.fixture
def tiny_whisper_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    whisper = pytest.importorskip("transformers.models.whisper.modeling_whisper")
    safetensors = pytest.importorskip("safetensors.torch")
    config = whisper.WhisperConfig(
        d_model=_DIMENSION,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        max_source_positions=100,
    )
    encoder = whisper.WhisperEncoder(config).eval()
    hub = tmp_path / "hub"
    snapshot = hub / "models--fixture--tiny-whisper" / "snapshots" / _REVISION
    snapshot.mkdir(parents=True)
    safetensors.save_file(
        {"model.encoder." + name: tensor for name, tensor in encoder.state_dict().items()},
        snapshot / "model.safetensors",
    )
    (snapshot / "config.json").write_text(config.to_json_string(use_diff=False))
    (snapshot / "preprocessor_config.json").write_text(
        json.dumps({"feature_extractor_type": "WhisperFeatureExtractor", "chunk_length": 2})
    )
    digests = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in snapshot.iterdir()
    }
    monkeypatch.setenv("SER_TEST_WHISPER_DIGESTS", json.dumps(digests))
    return hub


def _load_from_tiny_cache(request: backend.BackendLoadRequest) -> backend.AnalysisBackend:
    import huggingface_hub as hub

    download = hub.hf_hub_download

    def offline_download(
        repo_id: str,
        filename: str,
        *,
        revision: str,
        cache_dir: str | None,
        local_files_only: bool,
    ) -> str:
        assert local_files_only is True
        assert revision == _REVISION
        assert repo_id == _REPO
        private = Path(os.environ["NUMBA_CACHE_DIR"]) / "ser-compiled"
        assert Path(tempfile.gettempdir()).is_relative_to(private)
        assert Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).is_relative_to(private)
        if request.max_threads is not None:
            assert Path(os.environ["TMPDIR"]).is_relative_to(private)
            assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
        cached_path = download(
            repo_id, filename, revision=revision, cache_dir=cache_dir, local_files_only=True
        )
        return str(cached_path)

    with (
        patch.multiple(
            hf_whisper,
            _DEFAULT_MODEL=_MODEL_ID,
            _DEFAULT_DIGESTS=json.loads(os.environ["SER_TEST_WHISPER_DIGESTS"]),
        ),
        patch.object(hub, "hf_hub_download", offline_download),
        patch.object(hub, "get_hf_file_metadata", side_effect=AssertionError("network lookup")),
    ):
        return _REAL_LOADERS["accurate"](request)


def _load_without_torch(request: backend.BackendLoadRequest) -> backend.AnalysisBackend:
    find_spec = util.find_spec
    with patch.object(util, "find_spec", lambda name: None if name == "torch" else find_spec(name)):
        return _REAL_LOADERS["accurate"](request)


class _SlowWhisperBackend(hf_whisper.WhisperBackend):
    def encode_sequence(self, audio: NDArray[np.float32], sample_rate: int) -> EncodedSequence:
        time.sleep(3)
        return super().encode_sequence(audio, sample_rate)


def _load_slow_encoder(request: backend.BackendLoadRequest) -> backend.AnalysisBackend:
    from ser._internal.analysis import accurate

    with patch.object(accurate, "WhisperBackend", _SlowWhisperBackend):
        return _load_from_tiny_cache(request)


_REAL_LOADERS = backend.backend_loaders()


def _replace_loader(monkeypatch: pytest.MonkeyPatch, loader: backend.BackendLoader) -> None:
    if "accurate" in _REAL_LOADERS:
        monkeypatch.setattr(
            backend, "backend_loaders", lambda: {**_REAL_LOADERS, "accurate": loader}
        )


@pytest.mark.parametrize(
    ("config", "cache_variable"),
    [(INLINE, "HF_HUB_CACHE"), (UNHURRIED, "SER_MODEL_CACHE_DIR")],
    ids=["inline-hub-cache", "worker-ser-cache"],
)
def test_accurate_scores_calibrated_frames_and_preserves_caller_environment(
    config: AnalysisConfig,
    cache_variable: str,
    tiny_whisper_cache: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    guard: IoGuard,
) -> None:
    monkeypatch.delenv("SER_MODEL_CACHE_DIR", raising=False)
    if cache_variable == "SER_MODEL_CACHE_DIR":
        tiny_whisper_cache.rename(tmp_path / "huggingface")
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "unused"))
        monkeypatch.setenv("SER_MODEL_CACHE_DIR", str(tmp_path))
    else:
        monkeypatch.setenv("HF_HUB_CACHE", str(tiny_whisper_cache))
    _replace_loader(monkeypatch, _load_from_tiny_cache)
    caller_tmp = tmp_path / "caller"
    caller_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(caller_tmp))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(caller_tmp / "compiler"))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "private"))
    monkeypatch.setattr(tempfile, "tempdir", str(caller_tmp))
    environment = dict(os.environ)
    path = _artifact(tmp_path / "accurate.ser")
    samples = tone(1.25)

    with (
        guard.watching(),
        UtteranceAnalyzer.load(profile="accurate", model_path=path, config=config) as analyzer,
    ):
        record = analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ, language="en")
        unproven = analyzer.analyze(samples, sample_rate_hz=CANONICAL_RATE_HZ, language="es")
        silent = analyzer.analyze(np.zeros_like(samples), sample_rate_hz=CANONICAL_RATE_HZ)

    assert guard.network == []
    assert dict(os.environ) == environment
    assert tempfile.tempdir == str(caller_tmp)
    assert list(caller_tmp.iterdir()) == []
    assert_valid_record(record, analyzer.model_manifest)
    assert record["status"] == "ok" and record["top_label"] == "sad"
    assert record["confidence"] == pytest.approx(1 / (1 + np.exp(-1)))
    frames = record["frames"]
    assert frames is not None
    assert [(frame["start_s"], frame["end_s"]) for frame in frames] == [(0.0, 0.75), (0.5, 1.25)]
    assert record["labels"] is not None
    assert all(frame["labels"] == pytest.approx(record["labels"]) for frame in frames)
    assert unproven["status"] == "language_unproven" and unproven["labels"] is None
    assert silent["status"] == "silent"


@pytest.mark.parametrize("config", [INLINE, UNHURRIED], ids=["inline", "worker"])
def test_accurate_load_names_missing_extra(
    config: AnalysisConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _replace_loader(monkeypatch, _load_without_torch)
    path = _artifact(tmp_path / "accurate.ser")

    with pytest.raises(AnalysisModelLoadError, match=r"Install `ser\[accurate\]`"):
        UtteranceAnalyzer.load(profile="accurate", model_path=path, config=config)


@pytest.mark.parametrize("config", [INLINE, UNHURRIED], ids=["inline", "worker"])
def test_accurate_refuses_a_head_wider_than_the_encoder(
    config: AnalysisConfig,
    tiny_whisper_cache: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SER_MODEL_CACHE_DIR", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tiny_whisper_cache))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "private"))
    _replace_loader(monkeypatch, _load_from_tiny_cache)
    path = _artifact(tmp_path / "accurate.ser", width=2 * _DIMENSION + 2)

    with pytest.raises(AnalysisModelNotConformingError, match="input width does not match"):
        UtteranceAnalyzer.load(profile="accurate", model_path=path, config=config)


@pytest.mark.parametrize("cache_case", ["missing", "corrupt", "unknown-digest"])
def test_accurate_refuses_unverified_cache_without_network(
    cache_case: str,
    tiny_whisper_cache: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    guard: IoGuard,
) -> None:
    monkeypatch.delenv("SER_MODEL_CACHE_DIR", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tiny_whisper_cache))
    weights = next(tiny_whisper_cache.rglob("model.safetensors"))
    if cache_case == "missing":
        weights.unlink()
    elif cache_case == "corrupt":
        weights.write_bytes(b"corrupt")
    if cache_case != "unknown-digest":
        _replace_loader(monkeypatch, _load_from_tiny_cache)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "private"))
    path = _artifact(tmp_path / "accurate.ser")

    with (
        patch("huggingface_hub.get_hf_file_metadata") as metadata,
        guard.watching(),
        pytest.raises(AnalysisModelLoadError) as refused,
    ):
        UtteranceAnalyzer.load(profile="accurate", model_path=path, config=INLINE)

    metadata.assert_not_called()
    assert guard.network == []
    assert refused.value.__cause__ is None
    assert str(tmp_path) not in str(refused.value)


def test_accurate_worker_deadline_drops_slow_encoder_output(
    tiny_whisper_cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SER_MODEL_CACHE_DIR", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tiny_whisper_cache))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "private"))
    _replace_loader(monkeypatch, _load_slow_encoder)
    path = _artifact(tmp_path / "accurate.ser")
    config = replace(UNHURRIED, timeout_floor_s=0.5, timeout_per_audio_second=0.1)
    with UtteranceAnalyzer.load(profile="accurate", model_path=path, config=config) as analyzer:
        started = time.monotonic()
        record = analyzer.analyze(tone(1), sample_rate_hz=CANONICAL_RATE_HZ)
        elapsed = time.monotonic() - started

    assert elapsed < 2.0
    assert record["status"] == "timeout" and record["frames"] is None


def test_accurate_inspection_keeps_optional_imports_lazy(tmp_path: Path) -> None:
    path = _artifact(tmp_path / "accurate.ser")
    script = """
import sys
from ser.api import UtteranceAnalyzer
assert UtteranceAnalyzer.inspect_model(profile="accurate", model_path=sys.argv[1]).identity.profile == "accurate"
assert not {"torch", "transformers", "scipy", "ser._internal.repr.hf_whisper",
            "ser._internal.analysis.accurate"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", script, str(path)], check=True)


@pytest.mark.parametrize("operation", ["load", "inspect_model"])
def test_accurate_refuses_pickle_before_opening_it(
    operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_booby_trapped_pickle(tmp_path / "legacy.pkl")
    monkeypatch.setitem(TRAP, "fired", False)
    monkeypatch.setattr(artifact, "read_model_file", lambda _path: pytest.fail("opened"))

    try:
        with pytest.raises(AnalysisModelNotConformingError, match="safe"):
            getattr(UtteranceAnalyzer, operation)(
                profile="accurate", model_path=path, allow_legacy_baseline=True
            )
    finally:
        assert TRAP["fired"] is False


@pytest.mark.parametrize("operation", ["load", "inspect_model"])
def test_missing_default_accurate_artifact_does_not_fall_back_to_legacy(
    operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SER_MODEL_FILE_NAME", raising=False)
    models = ModelsConfig(folder=tmp_path)
    settings = replace(reload_settings(), models=models)
    write_booby_trapped_pickle(models.model_file)
    monkeypatch.setitem(TRAP, "fired", False)

    try:
        with pytest.raises(AnalysisModelUnavailableError):
            getattr(UtteranceAnalyzer, operation)(
                profile="accurate", allow_legacy_baseline=True, settings=settings
            )
    finally:
        assert TRAP["fired"] is False
