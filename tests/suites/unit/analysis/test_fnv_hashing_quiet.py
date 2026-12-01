"""SER's entry paths stay quiet when the interpreter reports FNV hashing."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone, write_wav
from tests.suites.unit.analysis.test_analyzer_record import _contrast_model
from tests.suites.unit.analysis.test_compile_cache_import_order import _LOAD, _RUN_TIMEOUT_S, _argv

from ser._internal.models.artifact_safe import encode_model
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

_FNV = """\
import sys
from types import SimpleNamespace

hash_info = sys.hash_info
sys.hash_info = SimpleNamespace(
    **{
        name: getattr(hash_info, name) if name != "algorithm" else "fnv"
        for name, field in vars(type(hash_info)).items()
        if type(field).__name__ == "member_descriptor"
    }
)
"""

_DSP = """\
import numpy as np
from ser._internal.utils import dsp

t = np.arange(16_000) / 16_000
clip = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
assert dsp.extract_feature_from_signal(clip, 16_000).size > 0
"""

_HOST = (
    """\
import warnings
import sklearn.neural_network

before = len(warnings.filters)
"""
    + _LOAD
    + """
assert len(warnings.filters) == before, warnings.filters
warnings.warn("host warning", UserWarning)
"""
)


def _run(tmp_path: Path, argv: list[str], **settings: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "sitecustomize.py").write_text(_FNV)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COVERAGE_", "PYTHON", "EAGER_IMPORT", "LIBROSA_"))
    }
    completed = subprocess.run(
        argv,
        cwd=tmp_path,
        env=env | {"PYTHONPATH": str(tmp_path)} | settings,
        capture_output=True,
        text=True,
        timeout=_RUN_TIMEOUT_S,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return completed


@pytest.fixture
def safe_model(tmp_path: Path) -> Path:
    path = tmp_path / "model.ser"
    path.write_bytes(
        encode_model(
            _contrast_model(),
            model_id="contrast",
            feature_version=1,
            enabled_features=("contrast",),
            training_audio=TrainingAudioForm(CANONICAL_RATE_HZ, 1, True),
            datasets=(LicenceRecord("generated", "CC0-1.0", "open", "generated"),),
        )
    )
    return path


def _assert_quiet(result: subprocess.CompletedProcess[str]) -> None:
    assert "FNV hashing" not in result.stdout
    assert "FNV hashing" not in result.stderr


@pytest.mark.parametrize(
    "path",
    ["public-api", "inline", "worker", "batch", "single-file", "models-show", "dsp"],
)
def test_entry_path_suppresses_fnv_warning(
    tmp_path: Path, fast_model_path: Path, safe_model: Path, path: str
) -> None:
    if path == "single-file":
        audio = write_wav(tmp_path / "a.wav", tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)
        result = _run(
            tmp_path,
            [
                sys.executable,
                "-m",
                "ser",
                "--profile",
                "fast",
                "--file",
                str(audio),
                "--no-transcript",
            ],
            SER_MODELS_DIR=str(safe_model.parent),
            SER_MODEL_FILE_NAME=safe_model.name,
            SER_ENABLE_PROFILE_PIPELINE="true",
            SER_FAST_PROCESS_ISOLATION="true",
        )
    elif path == "models-show":
        result = _run(tmp_path, [sys.executable, "-m", "ser", "models", "show", str(safe_model)])
    elif path == "dsp":
        result = _run(tmp_path, [sys.executable, "-c", _DSP])
    else:
        (tmp_path / "out").mkdir()
        result = _run(tmp_path, _argv(path, tmp_path, fast_model_path))
    _assert_quiet(result)


def test_simulated_fnv_import_warns_without_ser(tmp_path: Path) -> None:
    result = _run(tmp_path, [sys.executable, "-c", "import numba.cpython.hashing"])
    assert "FNV hashing" in result.stderr


def test_inline_analysis_preserves_host_warnings(tmp_path: Path, fast_model_path: Path) -> None:
    result = _run(tmp_path, [sys.executable, "-c", _HOST, str(fast_model_path), "inline"])
    _assert_quiet(result)
    assert "UserWarning: host warning" in result.stderr
