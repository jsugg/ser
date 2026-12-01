"""Opt-in offline integration test for the real XLS-R ``medium`` analysis backend."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import soundfile as sf
from tests.suites.unit.analysis._contract import assert_valid_record, without_timing
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone
from tests.suites.unit.analysis._synthetic_artifacts import SyntheticSafeFormat, write_artifact

import ser._internal.analysis.artifact as artifact_module
from ser._internal.config.schema import default_profile_model_id
from ser._internal.heads.torch_head import build_torch_mlp_head
from ser.api import AnalysisConfig, UtteranceAnalyzer

pytestmark = pytest.mark.integration

_XLSR_MODEL_ID = default_profile_model_id("medium")
_LABELS: tuple[str, ...] = ("angry", "happy", "neutral", "sad")


def _cached_xlsr_available() -> bool:
    from ser._internal.analysis.medium import _default_encoder_cache_dir

    hub = pytest.importorskip("huggingface_hub")
    repo_id, _, revision = _XLSR_MODEL_ID.rpartition("@")
    found = hub.try_to_load_from_cache(
        repo_id, "model.safetensors", revision=revision, cache_dir=str(_default_encoder_cache_dir())
    )
    return isinstance(found, str)


def _build_real_medium_artifact(
    path: Path, *, hidden_size: int = 1024, max_chunk_seconds: float = 30.0
) -> Path:
    import torch

    from ser._internal.analysis.medium_head import serialize_torch_mlp_head

    torch.manual_seed(42)
    input_dim = hidden_size * 2
    hidden_dims = (64,)
    head = build_torch_mlp_head(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        output_dim=len(_LABELS),
        dropout=0.0,
    )
    assert isinstance(head, torch.nn.Module)
    rng = np.random.default_rng(42)
    x_data = rng.normal(size=(32, input_dim)).astype(np.float32)
    y_data = np.arange(32, dtype=np.int64) % len(_LABELS)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.05)
    loss_fn = torch.nn.CrossEntropyLoss()
    head.train()
    x_tensor = torch.from_numpy(x_data)
    y_tensor = torch.from_numpy(y_data)
    for _ in range(10):
        optimizer.zero_grad()
        loss = loss_fn(head(x_tensor), y_tensor)
        loss.backward()
        optimizer.step()
    head.eval()

    payload_bytes = serialize_torch_mlp_head(
        head,
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        labels=_LABELS,
        dropout=0.0,
        encoder_model_id=_XLSR_MODEL_ID,
        max_chunk_seconds=max_chunk_seconds,
    )
    script = cast(dict[str, object], json.loads(payload_bytes.decode("utf-8")))
    return write_artifact(
        path,
        script=script,
        labels=_LABELS,
        profile="medium",
        backend_id="hf_xlsr",
        model_id="medium-xlsr-offline-integration-test",
        label_set_id="medium-integration-labels/v1",
    )


def test_real_xlsr_medium_backend_runs_offline_without_opening_sockets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loads the real cached XLS-R 300M encoder with sockets blocked and analyses 48 kHz audio."""
    if not _cached_xlsr_available():
        pytest.skip("The XLS-R encoder is missing from the local cache")
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    monkeypatch.setattr(
        artifact_module,
        "artifact_formats",
        lambda: (SyntheticSafeFormat(), artifact_module.LegacyPickleFormat()),
    )

    model_path = _build_real_medium_artifact(tmp_path / "medium_real.ser", max_chunk_seconds=2.0)
    wav_48k = tmp_path / "utterance_48k.wav"
    duration_s = 2.01
    samples_48k = tone(duration_s, sample_rate_hz=48_000)
    sf.write(wav_48k, samples_48k, 48_000, subtype="FLOAT")

    opened_sockets: list[tuple[str, tuple[object, ...]]] = []
    block_events = frozenset(
        {
            "socket.__new__",
            "socket.connect",
            "socket.bind",
            "socket.getaddrinfo",
            "socket.gethostbyname",
            "socket.sendto",
        }
    )
    active = False

    def _audit_hook(event: str, args: tuple[object, ...]) -> None:
        if active and event in block_events:
            opened_sockets.append((event, args))
            raise RuntimeError(f"Network socket operation attempted while offline: {event}")

    sys.addaudithook(_audit_hook)

    config = AnalysisConfig(
        isolation="inline",
        max_threads=2,
        timeout_floor_s=120.0,
        timeout_per_audio_second=60.0,
    )
    offline_flags = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    env_before = tuple(os.environ.get(flag) for flag in offline_flags)
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    active = True
    try:
        with UtteranceAnalyzer.load(
            profile="medium", model_path=model_path, config=config
        ) as analyzer:
            first = analyzer.analyze(wav_48k)
            second = analyzer.analyze(samples_48k, sample_rate_hz=48_000)
            rec_16k = analyzer.analyze(tone(duration_s), sample_rate_hz=CANONICAL_RATE_HZ)
    finally:
        active = False
        torch.set_num_threads(prior_threads)

    assert opened_sockets == []
    assert first["status"] == "ok"
    assert second["status"] == "ok"
    assert rec_16k["status"] == "ok"
    assert first["audio"]["input_sample_rate_hz"] == 48_000
    assert_valid_record(first, analyzer.model_manifest)
    assert_valid_record(second, analyzer.model_manifest)
    assert_valid_record(rec_16k, analyzer.model_manifest)
    assert without_timing(first) == without_timing(second)
    assert tuple(os.environ.get(flag) for flag in offline_flags) == env_before
