"""Medium audio input decodes compressed media through the fallback decoder."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ser._internal.models.feature_runtime_encoding import read_canonical_audio

pytestmark = pytest.mark.integration


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_read_canonical_audio_decodes_aac_in_m4a(tmp_path: Path) -> None:
    wav = tmp_path / "clip.wav"
    t = np.arange(48_000) / 48_000
    sf.write(wav, np.column_stack((0.3 * np.sin(2 * np.pi * 220 * t), 0.1 * t)), 48_000)
    m4a = tmp_path / "clip.m4a"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", str(m4a)],
        check=True,
    )

    samples, rate = read_canonical_audio(str(m4a))

    assert rate == 16_000
    assert samples.dtype == np.float32
    assert abs(samples.size - 16_000) <= 1_024
    assert np.max(np.abs(samples)) > 0.1
