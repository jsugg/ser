"""The pinned medium encoder, loaded offline from the model cache, encodes a 48 kHz file."""

from __future__ import annotations

import socket
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import ser.config as config
from ser._internal.models.feature_runtime_encoding import read_canonical_audio
from ser._internal.repr import XLSRBackend
from ser._internal.repr.hf_xlsr import PINNED_WEIGHTS_SHA256, WEIGHTS_FILE

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("reset_ambient_settings")]

_REPOSITORY, _COMMIT = next(iter(PINNED_WEIGHTS_SHA256))


def _cached_weights(cache_root: Path) -> bool:
    if find_spec("torch") is None or find_spec("huggingface_hub") is None:
        return False
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(
        _REPOSITORY, WEIGHTS_FILE, revision=_COMMIT, cache_dir=str(cache_root)
    )
    return isinstance(found, str)


def test_pinned_medium_encoder_loads_offline_and_encodes_a_48khz_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = config.reload_settings().models.huggingface_cache_root
    if not _cached_weights(cache_root):
        pytest.skip(
            f"{_REPOSITORY}@{_COMMIT} {WEIGHTS_FILE} is not in the model cache; "
            "set SER_MODEL_CACHE_DIR to a cache that holds it."
        )
    from huggingface_hub import constants

    def refuse_connection(*args: object, **kwargs: object) -> None:
        raise OSError("network access is not allowed in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse_connection)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    path = tmp_path / "clip.wav"
    t = np.arange(48_000) / 48_000
    sf.write(path, np.column_stack((0.3 * np.sin(2 * np.pi * 220 * t), 0.1 * t)), 48_000)
    backend = XLSRBackend(
        model_id=config.reload_settings().models.medium_model_id,
        cache_dir=cache_root,
        device="cpu",
        dtype="float32",
    )

    audio, sample_rate = read_canonical_audio(str(path))
    encoded = backend.encode_sequence(audio, sample_rate)

    assert backend.model_revision == _COMMIT
    files = backend.encoder_provenance["files"]
    assert isinstance(files, dict)
    assert set(files) == {"config.json", "preprocessor_config.json", WEIGHTS_FILE}
    assert files[WEIGHTS_FILE] == PINNED_WEIGHTS_SHA256[(_REPOSITORY, _COMMIT)]
    assert encoded.embeddings.shape == (49, 1024)
    assert np.all(np.isfinite(encoded.embeddings))
    assert encoded.frame_end_seconds[-1] == pytest.approx(1.0)
