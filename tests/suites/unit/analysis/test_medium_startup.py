"""Startup isolation tests for the medium analyser."""

from __future__ import annotations

import os
import tempfile
from importlib import util
from pathlib import Path
from unittest.mock import patch

import pytest
from tests.suites.unit.analysis._contract import INLINE, UNHURRIED, IoGuard
from tests.suites.unit.analysis._synthetic_artifacts import SyntheticSafeFormat, write_artifact
from tests.suites.unit.analysis.test_medium_backend import (
    _TinyEncoderModel,
    _TinyFeatureExtractor,
    _write_medium_safe_artifact,
)

import ser._internal.analysis.artifact as artifact_module
import ser._internal.analysis.backend as backend_module
from ser._internal.analysis.backend import AnalysisBackend, BackendLoadRequest
from ser._internal.repr.hf_xlsr import XLSRBackend
from ser.api import AnalysisConfig, AnalysisModelLoadError, UtteranceAnalyzer

_COMPILER_CACHE_VAR = "TORCHINDUCTOR_CACHE_DIR"


def _load_medium_with_compiler_probe(request: BackendLoadRequest) -> AnalysisBackend:
    import ser._internal.analysis.medium as medium_module

    private_cache = Path(os.environ["NUMBA_CACHE_DIR"]) / "ser-compiled"

    def probe(model_id: str, *, max_chunk_seconds: float) -> XLSRBackend:
        from torch._inductor.runtime.cache_dir_utils import cache_dir

        # The compiler's configuration gets the temporary directory at import.
        temporary = Path(tempfile.gettempdir())
        compiler = Path(cache_dir())
        assert temporary.is_relative_to(private_cache)
        assert compiler.is_relative_to(private_cache)
        if request.max_threads is not None:
            assert Path(os.environ["TMPDIR"]).is_relative_to(private_cache)
        return XLSRBackend(
            model_id=model_id,
            max_chunk_seconds=max_chunk_seconds,
            device="cpu",
            dtype="float32",
            feature_extractor=_TinyFeatureExtractor(),
            model=_TinyEncoderModel(),
        )

    with patch.object(medium_module, "build_offline_xlsr_encoder", probe):
        return medium_module.load_medium(request)


@pytest.mark.parametrize(
    ("config", "prior_cache", "read_only"),
    [
        (UNHURRIED, None, False),
        (INLINE, None, False),
        (INLINE, "previous", False),
        (INLINE, None, True),
    ],
    ids=["worker", "inline-unset", "inline-existing", "inline-read-only"],
)
def test_medium_startup_keeps_compiler_files_in_private_cache(
    config: AnalysisConfig,
    prior_cache: str | None,
    read_only: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    guard: IoGuard,
) -> None:
    if read_only and (not hasattr(os, "geteuid") or os.geteuid() == 0):
        pytest.skip("requires POSIX filesystem permissions")

    monkeypatch.setattr(artifact_module, "artifact_formats", lambda: (SyntheticSafeFormat(),))
    monkeypatch.setattr(
        backend_module, "backend_loaders", lambda: {"medium": _load_medium_with_compiler_probe}
    )
    model_path = _write_medium_safe_artifact(tmp_path / "medium.ser")
    caller_tmp = tmp_path / "caller-tmp"
    caller_tmp.mkdir()
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "private"))
    monkeypatch.setenv("TMPDIR", str(caller_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    if prior_cache is None:
        monkeypatch.delenv(_COMPILER_CACHE_VAR, raising=False)
    else:
        monkeypatch.setenv(_COMPILER_CACHE_VAR, str(tmp_path / prior_cache))

    environment_before = dict(os.environ)
    listing_before = list(caller_tmp.iterdir())
    if read_only:
        caller_tmp.chmod(0o500)
    try:
        with (
            guard.watching(),
            UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=config),
        ):
            assert dict(os.environ) == environment_before
            assert list(caller_tmp.iterdir()) == listing_before
    finally:
        if read_only:
            caller_tmp.chmod(0o700)
    assert dict(os.environ) == environment_before
    assert tempfile.tempdir is None
    assert list(caller_tmp.iterdir()) == listing_before == []
    assert all(str(caller_tmp) not in event for event in guard.writes)


def _load_medium_without_torch(request: BackendLoadRequest) -> AnalysisBackend:
    find_spec = util.find_spec
    with patch.object(util, "find_spec", lambda name: None if name == "torch" else find_spec(name)):
        return backend_module._load_medium(request)


@pytest.mark.parametrize("config", [INLINE, UNHURRIED], ids=["inline", "worker"])
def test_medium_startup_names_the_extra_when_dependencies_are_missing(
    config: AnalysisConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(artifact_module, "artifact_formats", lambda: (SyntheticSafeFormat(),))
    monkeypatch.setattr(
        backend_module, "backend_loaders", lambda: {"medium": _load_medium_without_torch}
    )
    model_path = write_artifact(tmp_path / "medium.ser", profile="medium", backend_id="hf_xlsr")
    with pytest.raises(AnalysisModelLoadError) as refused:
        UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=config)

    assert str(refused.value) == "Install `ser[medium]` to use medium analysis."
    assert refused.value.__cause__ is None
