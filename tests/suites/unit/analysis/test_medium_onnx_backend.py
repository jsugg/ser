"""ONNX Int8 medium heads through ``UtteranceAnalyzer`` (ADR 0009 part 2)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.suites.unit.analysis import _onnx_stand_in as stand_in
from tests.suites.unit.analysis._contract import INLINE, UNHURRIED, without_timing
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone
from tests.suites.unit.models.test_safe_artifact import _ENCODER_RUNTIME_SOURCES, _fit

import ser._internal.analysis.backend as backend_module
import ser._internal.analysis.medium as medium_module
from ser._internal.analysis.audio_input import DecodedAudio, canonicalize
from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.analysis.errors import _MediumOnnxRefused
from ser._internal.config.schema import default_profile_model_id
from ser._internal.models.artifact_safe import EncoderRuntime, encode_model
from ser.api import AnalysisConfig, AnalysisModelLoadError, UtteranceAnalyzer
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

GRAPH = b"stand-in onnx int8 xls-r graph bytes"
WORKER = replace(UNHURRIED, max_threads=2)


@pytest.fixture(autouse=True)
def _pin_the_stand_in_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in.pin_stand_in_graph(monkeypatch, GRAPH)


def _runtime(graph: bytes = GRAPH) -> EncoderRuntime:
    return EncoderRuntime(
        onnx_sha256=hashlib.sha256(graph).hexdigest(),
        onnx_size_bytes=len(graph),
        source_sha256=dict(_ENCODER_RUNTIME_SOURCES),
    )


def _head(tmp_path: Path, runtime: EncoderRuntime | None = None) -> Path:
    data = encode_model(
        _fit(2 * stand_in.HIDDEN_SIZE),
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
    path = tmp_path / "medium-onnx.ser"
    path.write_bytes(data)
    return path


@pytest.fixture
def onnx_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    graph = tmp_path / "graph" / "medium-xlsr-int8.onnx"
    graph.parent.mkdir()
    graph.write_bytes(GRAPH)
    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", str(graph))
    monkeypatch.setattr(
        medium_module,
        "_require_medium_dependencies",
        lambda: pytest.fail("An ONNX head must not probe the Torch extra."),
    )
    monkeypatch.setattr(
        medium_module,
        "build_offline_xlsr_encoder",
        lambda *_args, **_kwargs: pytest.fail("An ONNX head must not build the Torch encoder."),
    )
    return _head(tmp_path, _runtime())


@pytest.fixture
def fake_ort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(stand_in.TELEMETRY_ENV, "1")
    monkeypatch.setitem(sys.modules, "onnxruntime", stand_in.fake_onnxruntime())
    monkeypatch.setattr(stand_in.FakeInferenceSession, "created", [])


def _analyze(model_path: Path, config: AnalysisConfig, seconds: float = 12.5) -> dict[str, Any]:
    with UtteranceAnalyzer.load(profile="medium", model_path=model_path, config=config) as analyzer:
        return cast(dict[str, Any], analyzer.analyze(tone(seconds), sample_rate_hz=16_000))


def test_onnx_head_scores_inline_without_torch_or_caller_env_changes(
    onnx_head: Path, fake_ort: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    environ = dict(os.environ)
    temp_dir = tempfile.tempdir
    with monkeypatch.context() as patch:
        for name in stand_in.loaded_forbidden():
            patch.delitem(sys.modules, name)
        patch.setattr(sys, "meta_path", [stand_in.ImportBlocker(), *sys.meta_path])
        record = _analyze(onnx_head, replace(INLINE, max_threads=3))
        assert not stand_in.loaded_forbidden()

    assert record["status"] == "ok"
    assert record["model_id"] == "medium-onnx-fixture"
    assert set(record["labels"]) == {"calm", "happy", "sad"}
    frames = record["frames"]
    assert frames[0]["start_s"] == 0.0
    assert frames[-1]["end_s"] == pytest.approx(12.5)
    (session,) = stand_in.FakeInferenceSession.created
    assert session.loaded_bytes == GRAPH
    assert session.providers == ["CPUExecutionProvider"]
    assert session.sess_options.intra_op_num_threads == 3
    assert session.sess_options.inter_op_num_threads == 1
    assert session.sess_options.enable_cpu_mem_arena is False
    assert session.sess_options.enable_mem_pattern is False
    assert session.run_lengths == [160_000, 40_000]
    assert dict(os.environ) == environ
    assert tempfile.tempdir == temp_dir


def test_onnx_head_scores_identically_in_worker(
    onnx_head: Path, fake_ort: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    inline = _analyze(onnx_head, replace(INLINE, max_threads=2))
    monkeypatch.setattr(
        backend_module,
        "backend_loaders",
        lambda: {"medium": stand_in.load_with_fake_onnxruntime},
    )
    worker = _analyze(onnx_head, WORKER)
    assert worker["status"] == "ok"
    assert without_timing(cast(Any, worker)) == without_timing(cast(Any, inline))


@pytest.mark.parametrize("configured", [None, "0", ""])
def test_inline_onnx_import_sets_default_telemetry_flag(
    onnx_head: Path, monkeypatch: pytest.MonkeyPatch, configured: str | None
) -> None:
    stand_in.check_onnxruntime_import(monkeypatch, configured=configured)
    assert _analyze(onnx_head, INLINE, seconds=3)["status"] == "ok"


def test_worker_sets_telemetry_flag_with_scrubbed_environment(
    onnx_head: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(stand_in.TELEMETRY_ENV, "0")
    monkeypatch.setattr(
        backend_module,
        "backend_loaders",
        lambda: {"medium": stand_in.load_with_checked_onnxruntime},
    )
    assert _analyze(onnx_head, WORKER, seconds=3)["status"] == "ok"
    assert os.environ[stand_in.TELEMETRY_ENV] == "0"


@pytest.mark.parametrize(("preloaded", "warning_count"), [(True, 1), (False, 0)])
def test_host_import_warns_once_with_unset_telemetry_flag(
    onnx_head: Path, preloaded: bool, warning_count: int
) -> None:
    environment = dict(os.environ)
    environment.pop(stand_in.TELEMETRY_ENV, None)
    script = """
import os
import sys
from pathlib import Path

from tests.suites.unit.analysis._onnx_stand_in import TelemetryImportProbe, fake_onnxruntime

from ser._internal.repr.onnx_xlsr import _create_onnx_session

if sys.argv[2] == "True":
    sys.modules["onnxruntime"] = fake_onnxruntime()
else:
    sys.meta_path.insert(0, TelemetryImportProbe())
path = Path(sys.argv[1])
_create_onnx_session(path, max_threads=1)
os.environ.pop("ORT_DISABLE_TELEMETRY", None)
_create_onnx_session(path, max_threads=1)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(onnx_head), str(preloaded)],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert result.stderr.count("ORT_DISABLE_TELEMETRY=1") == warning_count, result.stderr


@pytest.mark.skipif(
    sys.platform != "linux" or platform.libc_ver()[0] != "glibc",
    reason="reads Linux RSS for the glibc allocator",
)
def test_onnx_worker_releases_native_scratch_between_chunks(
    onnx_head: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = tmp_path / "heap-kib"
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    monkeypatch.setenv("MALLOC_MMAP_MAX_", "65536")
    monkeypatch.setenv("MALLOC_MMAP_THRESHOLD_", str(32 * 1024**2))
    monkeypatch.setenv("MALLOC_TRIM_THRESHOLD_", str(128 * 1024**2))
    monkeypatch.setenv("SER_TEST_ONNX_HEAP_PROBE", str(probe))
    monkeypatch.setattr(
        backend_module, "backend_loaders", lambda: {"medium": stand_in.load_with_heap_probe}
    )

    assert _analyze(onnx_head, WORKER, 30.0)["status"] == "ok"
    touched_kib, retained_kib = map(int, probe.read_text().split())
    assert touched_kib >= 20 * 1024
    assert retained_kib <= 8 * 1024


@pytest.mark.process_isolation
def test_first_native_rate_call_is_warm_in_a_fresh_worker(
    onnx_head: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "empty-compile-cache"
    cache.mkdir(mode=0o700)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(cache))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setattr(
        backend_module,
        "backend_loaders",
        lambda: {"medium": stand_in.load_with_fake_onnxruntime},
    )
    rate = 48_000
    samples = tone(5.0, sample_rate_hz=rate)
    with UtteranceAnalyzer.load(profile="medium", model_path=onnx_head) as analyzer:
        first = analyzer.analyze(samples, sample_rate_hz=rate)
        assert first["status"] == "ok", first
        warm = [analyzer.analyze(samples, sample_rate_hz=rate) for _ in range(3)]
    assert all(record["status"] == "ok" for record in warm)
    first_ms = first["timing_ms"]["features"]
    warm_ms = [record["timing_ms"]["features"] for record in warm]
    # Five times the slowest warm call allows for scheduling and millisecond rounding.
    assert first_ms <= 5 * max(warm_ms), (first_ms, warm_ms)


def test_native_rate_warm_up_preserves_feature_bits(onnx_head: Path, fake_ort: None) -> None:
    rate = 48_000
    source = DecodedAudio(tone(1.5, sample_rate_hz=rate), rate)
    request = _request(onnx_head, _runtime())
    deadline = float("inf")
    baseline = medium_module.load_medium(request)
    try:
        audio = canonicalize(source)
        expected = baseline.extract(audio, deadline_monotonic_s=deadline)
    finally:
        baseline.close()

    warmed = medium_module.load_medium(replace(request, max_threads=request.onnx_threads))
    try:
        warmed.warm_up(deadline_monotonic_s=deadline)
        after = canonicalize(source)
        actual = warmed.extract(after, deadline_monotonic_s=deadline)
    finally:
        warmed.close()

    # The fake encoder depends on sample count. Check the waveform bits as well.
    assert after.samples.tobytes() == audio.samples.tobytes()
    assert actual.spans == expected.spans
    assert actual.duration_s == expected.duration_s
    assert actual.vectors.shape == expected.vectors.shape
    assert actual.vectors.dtype == expected.vectors.dtype
    assert actual.vectors.tobytes() == expected.vectors.tobytes()


def test_onnx_graph_defaults_to_the_model_cache(
    tmp_path: Path, fake_ort: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "model-cache"
    (cache / "onnx").mkdir(parents=True)
    (cache / "onnx" / "medium-xlsr-int8.onnx").write_bytes(GRAPH)
    monkeypatch.delenv("SER_MEDIUM_ONNX_PATH", raising=False)
    monkeypatch.setenv("SER_MODEL_CACHE_DIR", str(cache))
    assert _analyze(_head(tmp_path, _runtime()), INLINE, 2.0)["status"] == "ok"


@pytest.mark.parametrize("config", [INLINE, WORKER], ids=["inline", "worker"])
def test_onnx_head_without_onnxruntime_names_the_extra(
    onnx_head: Path, config: AnalysisConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setattr(
        backend_module, "backend_loaders", lambda: {"medium": stand_in.load_without_onnxruntime}
    )
    with pytest.raises(AnalysisModelLoadError, match=r"Install `ser\[medium-onnx\]`"):
        UtteranceAnalyzer.load(profile="medium", model_path=onnx_head, config=config)


@pytest.mark.parametrize(
    ("graph", "message"),
    [
        (None, "missing"),
        (b"X" + GRAPH[1:], "digest does not match"),
        (GRAPH + b"!", "size does not match"),
    ],
    ids=["missing", "tampered", "resized"],
)
def test_onnx_head_refuses_an_unverified_graph(
    onnx_head: Path, fake_ort: None, graph: bytes | None, message: str
) -> None:
    path = Path(os.environ["SER_MEDIUM_ONNX_PATH"])
    if graph is None:
        path.unlink()
    else:
        path.write_bytes(graph)
    with pytest.raises(AnalysisModelLoadError, match=message) as caught:
        UtteranceAnalyzer.load(profile="medium", model_path=onnx_head, config=INLINE)
    assert str(path) not in str(caught.value)
    assert not stand_in.FakeInferenceSession.created


def test_onnx_head_refuses_a_directory_graph(onnx_head: Path, fake_ort: None) -> None:
    path = Path(os.environ["SER_MEDIUM_ONNX_PATH"])
    path.unlink()
    path.mkdir()
    with pytest.raises(AnalysisModelLoadError, match="regular file"):
        UtteranceAnalyzer.load(profile="medium", model_path=onnx_head, config=INLINE)


def test_worker_refusal_carries_the_graph_message(
    onnx_head: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Path(os.environ["SER_MEDIUM_ONNX_PATH"]).write_bytes(b"X" + GRAPH[1:])
    monkeypatch.setattr(
        backend_module,
        "backend_loaders",
        lambda: {"medium": stand_in.load_with_fake_onnxruntime},
    )
    with pytest.raises(AnalysisModelLoadError, match="digest does not match"):
        UtteranceAnalyzer.load(profile="medium", model_path=onnx_head, config=WORKER)


def _request(onnx_head: Path, runtime: EncoderRuntime) -> BackendLoadRequest:
    from ser._internal.analysis import artifact

    manifest, opened = artifact.open_model(
        onnx_head.read_bytes(),
        profile="medium",
        expected_sha256=None,
        allow_legacy_baseline=False,
    )
    return BackendLoadRequest(
        manifest.artifact_format,
        opened.payload,
        manifest,
        None,
        encoder_spec=opened.metadata.encoder_spec,
        encoder_runtime=runtime,
        onnx_path=os.environ["SER_MEDIUM_ONNX_PATH"],
        onnx_threads=1,
    )


@pytest.mark.parametrize(
    "change",
    [{"kind": "onnx-fp16"}, {"max_chunk_seconds": 30}],
    ids=["kind", "chunk"],
)
def test_load_medium_refuses_an_unknown_encoder_runtime(
    onnx_head: Path, fake_ort: None, change: dict[str, object]
) -> None:
    request = _request(onnx_head, replace(_runtime(), **cast(Any, change)))
    with pytest.raises(_MediumOnnxRefused, match="unsupported encoder runtime"):
        medium_module.load_medium(request)
    assert not stand_in.FakeInferenceSession.created


def test_onnx_backend_honours_deadlines_and_releases_the_session(
    onnx_head: Path, fake_ort: None
) -> None:
    from ser._internal.utils.audio_utils import to_canonical_audio

    backend = medium_module.load_medium(_request(onnx_head, _runtime()))
    audio = to_canonical_audio(tone(1.5), 16_000)
    with pytest.raises(TimeoutError):
        backend.extract(audio, deadline_monotonic_s=time.monotonic() - 1.0)
    features = backend.extract(audio, deadline_monotonic_s=time.monotonic() + 60.0)
    with pytest.raises(TimeoutError):
        backend.score(features, language=None, deadline_monotonic_s=time.monotonic() - 1.0)
    encoder = backend._encoder
    assert isinstance(encoder, medium_module.OnnxXLSRBackend)
    backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        encoder.encode_sequence(tone(1.0), 16_000)


@pytest.mark.parametrize("worker", [True, False], ids=["worker", "inline"])
def test_onnx_heap_trim_precedes_worker_extraction(
    onnx_head: Path, fake_ort: None, monkeypatch: pytest.MonkeyPatch, worker: bool
) -> None:
    request = replace(_request(onnx_head, _runtime()), max_threads=2 if worker else None)
    backend = medium_module.load_medium(request)
    (session,) = stand_in.FakeInferenceSession.created
    run = session.run
    events: list[str] = []

    def trim(pad: int) -> int:
        assert pad == 0
        events.append("trim")
        return 0

    def extract(
        names: list[str] | None, inputs: dict[str, NDArray[np.float32]]
    ) -> list[NDArray[np.float32]]:
        events.append("extract")
        return run(names, inputs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(ctypes, "CDLL", lambda name: SimpleNamespace(malloc_trim=trim))
            patch.setattr(session, "run", extract)
            audio = canonicalize(DecodedAudio(tone(1.5), 16_000))
            backend.extract(audio, deadline_monotonic_s=float("inf"))
        assert events == (["trim", "extract"] if worker else ["extract"])
    finally:
        backend.close()


@pytest.mark.parametrize("failure", ["missing_library", "missing_symbol", "failed_call"])
def test_onnx_worker_extraction_survives_unavailable_heap_trim(
    onnx_head: Path, fake_ort: None, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    request = replace(_request(onnx_head, _runtime()), max_threads=2)
    backend = medium_module.load_medium(request)
    attempts: list[str | None] = []

    def trim(_pad: int) -> int:
        raise RuntimeError("trim failed")

    def load_library(name: str | None) -> SimpleNamespace:
        attempts.append(name)
        if failure == "missing_library":
            raise OSError("process library unavailable")
        if failure == "missing_symbol":
            return SimpleNamespace()
        return SimpleNamespace(malloc_trim=trim)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(ctypes, "CDLL", load_library)
            audio = canonicalize(DecodedAudio(tone(1.5), 16_000))
            features = backend.extract(audio, deadline_monotonic_s=float("inf"))
        assert attempts == [None]
        assert features.vectors.shape[0] > 0
    finally:
        backend.close()


def test_inspect_model_reads_an_onnx_head_without_runtime_or_graph(
    onnx_head: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    Path(os.environ["SER_MEDIUM_ONNX_PATH"]).unlink()
    manifest = UtteranceAnalyzer.inspect_model(profile="medium", model_path=onnx_head)
    assert manifest.identity.profile == "medium"
    assert manifest.identity.model_id == "medium-onnx-fixture"
    assert manifest.identity.model_sha256 == hashlib.sha256(onnx_head.read_bytes()).hexdigest()


def test_fp32_head_never_locates_or_loads_onnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[BackendLoadRequest] = []

    def capture(request: BackendLoadRequest) -> Any:
        requests.append(request)
        raise _MediumOnnxRefused("captured")

    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", str(tmp_path / "unused.onnx"))
    monkeypatch.setattr(backend_module, "backend_loaders", lambda: {"medium": capture})
    with pytest.raises(AnalysisModelLoadError, match="captured"):
        UtteranceAnalyzer.load(profile="medium", model_path=_head(tmp_path), config=INLINE)
    (request,) = requests
    assert request.encoder_runtime is None
    assert request.onnx_path is None
    assert request.onnx_threads is None


def test_cli_prediction_loader_refuses_an_onnx_head(onnx_head: Path) -> None:
    from ser._internal.models.training_support import ModelCandidate, load_pickle_model

    with pytest.raises(ValueError, match="UtteranceAnalyzer"):
        load_pickle_model(ModelCandidate(onnx_head, "pickle"))


def test_worker_start_timeout_removes_the_staged_graph(
    onnx_head: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    marker = tmp_path / "staged-path"
    monkeypatch.setattr(tempfile, "tempdir", str(staging))
    monkeypatch.setenv("SER_TEST_ONNX_MARKER", str(marker))
    monkeypatch.setattr(
        backend_module, "backend_loaders", lambda: {"medium": stand_in.load_with_stalled_session}
    )
    config = replace(WORKER, worker_start_timeout_s=15.0)
    with pytest.raises(AnalysisModelLoadError, match="did not become ready"):
        UtteranceAnalyzer.load(profile="medium", model_path=onnx_head, config=config)
    staged = Path(marker.read_text())
    assert staged.is_relative_to(staging)
    assert not staged.exists()
    assert list(staging.iterdir()) == []


def _record_staging_dirs(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    staged_in: list[object] = []
    temporary_directory = tempfile.TemporaryDirectory

    def recording(*args: Any, **kwargs: Any) -> Any:
        staged_in.append(kwargs.get("dir"))
        return temporary_directory(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", recording)
    return staged_in


def test_cold_inline_start_never_fills_the_tempdir_cache(
    onnx_head: Path, fake_ort: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller_tmp = tmp_path / "caller-tmp"
    caller_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(caller_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    # gettempdir() is the only tempfile call that writes the cache, even transiently.
    monkeypatch.setattr(
        tempfile, "gettempdir", lambda: pytest.fail("Staging must not call gettempdir().")
    )
    staged_in = _record_staging_dirs(monkeypatch)
    assert _analyze(onnx_head, INLINE, 2.0)["status"] == "ok"
    assert tempfile.tempdir is None
    assert staged_in == [str(caller_tmp)]
    assert list(caller_tmp.iterdir()) == []


def test_inline_start_accepts_a_bytes_tempdir_cache(
    onnx_head: Path, fake_ort: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller_tmp = tmp_path / "caller-tmp"
    caller_tmp.mkdir()
    cached = os.fsencode(caller_tmp)
    monkeypatch.setattr(tempfile, "tempdir", cached)
    staged_in = _record_staging_dirs(monkeypatch)
    assert _analyze(onnx_head, INLINE, 2.0)["status"] == "ok"
    assert cast(object, tempfile.tempdir) == cached
    assert staged_in == [str(caller_tmp)]
    assert list(caller_tmp.iterdir()) == []


def test_models_config_keeps_its_positional_arguments(tmp_path: Path) -> None:
    from ser._internal.config.schema import ModelsConfig, WhisperModelConfig

    whisper = WhisperModelConfig(name="tiny")
    models = ModelsConfig(tmp_path, tmp_path / "cache", whisper)
    assert models.whisper_model is whisper
    assert models.medium_onnx_path is None
    with pytest.raises(TypeError):
        ModelsConfig(*[getattr(models, name) for name in models.__dataclass_fields__])


INVALID_OVERRIDE = "~ser_no_such_user_c7_8/graph.onnx"


def test_invalid_onnx_override_does_not_affect_fp32_heads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[BackendLoadRequest] = []

    def capture(request: BackendLoadRequest) -> Any:
        requests.append(request)
        raise _MediumOnnxRefused("captured")

    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", INVALID_OVERRIDE)
    monkeypatch.setattr(backend_module, "backend_loaders", lambda: {"medium": capture})
    with pytest.raises(AnalysisModelLoadError, match="captured"):
        UtteranceAnalyzer.load(profile="medium", model_path=_head(tmp_path), config=INLINE)
    assert requests[0].onnx_path is None


def test_invalid_onnx_override_is_a_load_error(
    onnx_head: Path, fake_ort: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", INVALID_OVERRIDE)
    with pytest.raises(AnalysisModelLoadError, match="path is invalid"):
        UtteranceAnalyzer.load(profile="medium", model_path=onnx_head, config=INLINE)


def test_worker_glibc_allocator_pins_mmap_trim_and_arena_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ser._internal.analysis import worker as worker_module

    calls: list[tuple[int, int]] = []

    def fake_mallopt(param: int, value: int) -> int:
        calls.append((param, value))
        return 1

    monkeypatch.setattr(worker_module.sys, "platform", "linux")
    monkeypatch.setattr(worker_module.os, "confstr", lambda name: "glibc 2.39", raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: SimpleNamespace(mallopt=fake_mallopt))
    worker_module._configure_linux_glibc_allocator()
    assert calls == [(-3, 131_072), (-1, 131_072), (-8, 2)]

    calls.clear()
    monkeypatch.setattr(worker_module.sys, "platform", "darwin")
    worker_module._configure_linux_glibc_allocator()
    assert calls == []

    monkeypatch.setattr(worker_module.sys, "platform", "linux")
    monkeypatch.setattr(worker_module.os, "confstr", lambda name: "musl 1.2", raising=False)
    worker_module._configure_linux_glibc_allocator()
    assert calls == []

    monkeypatch.setattr(worker_module.os, "confstr", lambda name: "glibc 2.39", raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: SimpleNamespace())
    worker_module._configure_linux_glibc_allocator()


@pytest.mark.parametrize("worker", [True, False], ids=["worker", "inline"])
def test_load_medium_trims_heap_after_onnx_load_in_worker_only(
    onnx_head: Path, fake_ort: None, monkeypatch: pytest.MonkeyPatch, worker: bool
) -> None:
    events: list[str] = []
    real_load_encoder = medium_module._load_onnx_encoder

    def recording_load_encoder(request: BackendLoadRequest) -> Any:
        events.append("load_onnx")
        return real_load_encoder(request)

    def fake_trim() -> None:
        events.append("trim")

    monkeypatch.setattr(medium_module, "_load_onnx_encoder", recording_load_encoder)
    monkeypatch.setattr(medium_module, "_glibc_heap_trimmer", lambda: fake_trim)
    request = replace(_request(onnx_head, _runtime()), max_threads=2 if worker else None)
    backend = medium_module.load_medium(request)
    try:
        assert events == (["load_onnx", "trim"] if worker else ["load_onnx"])
    finally:
        backend.close()


def test_inline_load_never_configures_worker_glibc_allocator(
    onnx_head: Path, fake_ort: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.analysis import worker as worker_module

    called = False

    def fail_allocator() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(worker_module, "_configure_linux_glibc_allocator", fail_allocator)
    assert _analyze(onnx_head, INLINE, 2.0)["status"] == "ok"
    assert called is False


def test_medium_import_does_not_eagerly_import_sklearn() -> None:
    import subprocess

    script = (
        "import sys\n"
        "import ser._internal.analysis.medium\n"
        "import ser._internal.analysis.medium_head\n"
        "import ser._internal.heads as heads\n"
        "assert 'sklearn' not in sys.modules, sorted(m for m in sys.modules if m.startswith('sklearn'))\n"
        "from ser._internal.heads import build_torch_mlp_head\n"
        "assert callable(build_torch_mlp_head)\n"
        "assert 'sklearn' not in sys.modules\n"
        "try:\n"
        "    getattr(heads, 'nonexistent_export')\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected AttributeError')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
