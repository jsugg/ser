"""Fake ``onnxruntime`` and worker loaders for ONNX medium tests; imports nothing heavy."""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType, ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ser._internal.analysis.backend import AnalysisBackend, BackendLoadRequest

if TYPE_CHECKING:
    import pytest

HIDDEN_SIZE = 1024
FORBIDDEN = ("torch", "transformers")
PIN_ENV = "SER_TEST_ONNX_STAND_IN_PIN"
TELEMETRY_ENV = "ORT_DISABLE_TELEMETRY"


def pin_stand_in_graph(monkeypatch: pytest.MonkeyPatch, graph: bytes) -> None:
    """Approves a stand-in graph as the default pin here and, via the env, in spawned workers."""
    from dataclasses import replace

    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.repr import onnx_xlsr

    repo_id, _, revision = default_profile_model_id("medium").rpartition("@")
    digest = hashlib.sha256(graph).hexdigest()
    monkeypatch.setattr(
        onnx_xlsr,
        "PINNED_ONNX_GRAPHS",
        MappingProxyType(
            {
                **onnx_xlsr.PINNED_ONNX_GRAPHS,
                (repo_id, revision): replace(
                    onnx_xlsr.PINNED_ONNX_GRAPHS[(repo_id, revision)],
                    sha256=digest,
                    size_bytes=len(graph),
                ),
            }
        ),
    )
    monkeypatch.setenv(PIN_ENV, json.dumps([digest, len(graph)]))


def _approve_stand_in_graph() -> None:
    """Worker side of ``pin_stand_in_graph``; runs only in a throwaway spawned process."""
    from dataclasses import replace

    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.repr import onnx_xlsr

    approved = os.environ.get(PIN_ENV)
    if approved is None:
        return
    digest, size = json.loads(approved)
    repo_id, _, revision = default_profile_model_id("medium").rpartition("@")
    key = (repo_id, revision)
    pin = replace(onnx_xlsr.PINNED_ONNX_GRAPHS[key], sha256=digest, size_bytes=size)
    # Throwaway worker process: rebind the read-only table instead of mutating it.
    onnx_xlsr.PINNED_ONNX_GRAPHS = MappingProxyType(  # type: ignore[misc]
        {**onnx_xlsr.PINNED_ONNX_GRAPHS, key: pin}
    )


class FakeSessionOptions:
    def __init__(self) -> None:
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0
        self.enable_cpu_mem_arena = True
        self.enable_mem_pattern = True
        self.config_entries: dict[str, str] = {}

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.config_entries[key] = value


class FakeInferenceSession:
    created: list[FakeInferenceSession] = []

    def __init__(
        self,
        path_or_bytes: object,
        sess_options: FakeSessionOptions,
        providers: list[str],
    ) -> None:
        assert isinstance(path_or_bytes, str)
        self.loaded_bytes = Path(path_or_bytes).read_bytes()
        self.sess_options = sess_options
        self.providers = providers
        self.run_lengths: list[int] = []
        FakeInferenceSession.created.append(self)

    def get_inputs(self) -> Sequence[SimpleNamespace]:
        return [SimpleNamespace(name="input_values", shape=[1, "samples"], type="tensor(float)")]

    def get_outputs(self) -> Sequence[SimpleNamespace]:
        return [
            SimpleNamespace(
                name="last_hidden_state", shape=[1, "frames", HIDDEN_SIZE], type="tensor(float)"
            )
        ]

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, NDArray[np.float32]]
    ) -> list[NDArray[np.float32]]:
        assert output_names == ["last_hidden_state"]
        values = input_feed["input_values"]
        self.run_lengths.append(int(values.shape[1]))
        frames = max(1, int(values.shape[1]) // 320)
        steps = np.linspace(-1.0, 1.0, frames, dtype=np.float32)[:, np.newaxis]
        hidden = steps * np.linspace(0.5, 1.5, HIDDEN_SIZE, dtype=np.float32)[np.newaxis, :]
        return [hidden[np.newaxis, :, :]]


def fake_onnxruntime() -> ModuleType:
    module = ModuleType("onnxruntime")
    module.__spec__ = importlib.machinery.ModuleSpec("onnxruntime", None)
    module.SessionOptions = FakeSessionOptions  # type: ignore[attr-defined]
    module.InferenceSession = FakeInferenceSession  # type: ignore[attr-defined]
    return module


class TelemetryImportProbe(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, expected: str = "1") -> None:
        self.expected = expected

    def find_spec(
        self, fullname: str, path: object = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname == "onnxruntime":
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        return fake_onnxruntime()

    def exec_module(self, module: ModuleType) -> None:
        assert os.environ.get(TELEMETRY_ENV) == self.expected, "ONNX Runtime read the wrong flag"


def check_onnxruntime_import(patch: pytest.MonkeyPatch, *, configured: str | None = None) -> None:
    patch.setenv(TELEMETRY_ENV, "0" if configured is None else configured)
    if configured is None:
        patch.delenv(TELEMETRY_ENV)
    patch.setitem(sys.modules, "onnxruntime", fake_onnxruntime())
    patch.delitem(sys.modules, "onnxruntime")
    expected = "1" if configured is None else configured
    patch.setattr(sys, "meta_path", [TelemetryImportProbe(expected), *sys.meta_path])


def load_with_checked_onnxruntime(request: BackendLoadRequest) -> AnalysisBackend:
    os.environ.pop(TELEMETRY_ENV, None)
    assert "onnxruntime" not in sys.modules
    sys.meta_path.insert(0, TelemetryImportProbe())
    from ser._internal.analysis.medium import load_medium

    _approve_stand_in_graph()
    return load_medium(request)


class ImportBlocker(importlib.abc.MetaPathFinder):
    """Refuses ``torch`` and ``transformers`` however they are imported."""

    def find_spec(
        self, fullname: str, path: object = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname.split(".")[0] in FORBIDDEN:
            raise ImportError(f"{fullname} must not be imported on the ONNX medium path.")
        return None


def loaded_forbidden() -> list[str]:
    return [name for name in sys.modules if name.split(".")[0] in FORBIDDEN]


def load_with_fake_onnxruntime(request: BackendLoadRequest) -> AnalysisBackend:
    """Worker loader: a fresh process with a fake ORT and torch/transformers blocked."""
    assert not loaded_forbidden()
    sys.meta_path.insert(0, ImportBlocker())
    os.environ.setdefault(TELEMETRY_ENV, "1")
    sys.modules["onnxruntime"] = fake_onnxruntime()
    from ser._internal.analysis.medium import load_medium

    _approve_stand_in_graph()
    backend = load_medium(request)
    (session,) = FakeInferenceSession.created
    options = session.sess_options
    assert session.providers == ["CPUExecutionProvider"]
    assert options.intra_op_num_threads == request.onnx_threads == request.max_threads == 2
    assert options.inter_op_num_threads == 1
    assert options.enable_cpu_mem_arena is False
    assert options.enable_mem_pattern is False
    assert options.config_entries == {"session.disable_prepacking": "1"}
    return backend


def load_without_onnxruntime(request: BackendLoadRequest) -> AnalysisBackend:
    """Worker loader: ``onnxruntime`` cannot be imported."""
    sys.modules["onnxruntime"] = None  # type: ignore[assignment]
    from ser._internal.analysis.medium import load_medium

    _approve_stand_in_graph()
    return load_medium(request)


def load_with_heap_probe(request: BackendLoadRequest) -> AnalysisBackend:
    """Leave freed native scratch pages between two long encoder chunks."""
    import ctypes
    import os

    def anonymous_rss_kib() -> int:
        fields = Path("/proc/self/smaps_rollup").read_text().splitlines()
        return next(int(line.split()[1]) for line in fields if line.startswith("Anonymous:"))

    libc = ctypes.CDLL(None)
    libc.malloc.argtypes = (ctypes.c_size_t,)
    libc.malloc.restype = ctypes.c_void_p
    libc.free.argtypes = (ctypes.c_void_p,)
    libc.free.restype = None
    backend = load_with_fake_onnxruntime(request)
    (session,) = FakeInferenceSession.created
    original_run = session.run
    before: int | None = None
    touched = 0
    probe = Path(os.environ["SER_TEST_ONNX_HEAP_PROBE"])

    def run(
        output_names: list[str] | None, input_feed: dict[str, NDArray[np.float32]]
    ) -> list[NDArray[np.float32]]:
        nonlocal before, touched
        if input_feed["input_values"].size != 160_000 or probe.exists():
            return original_run(output_names, input_feed)
        if before is not None:
            probe.write_text(f"{touched} {anonymous_rss_kib() - before}")
            return original_run(output_names, input_feed)
        outputs = original_run(output_names, input_feed)
        size = 24 * 1024**2
        before = anonymous_rss_kib()
        buffer = libc.malloc(size)
        if not buffer:
            raise MemoryError("Could not allocate the test scratch buffer.")
        try:
            ctypes.memset(buffer, 1, size)
            touched = anonymous_rss_kib() - before
        finally:
            libc.free(buffer)
        return outputs

    session.run = run  # type: ignore[method-assign]
    return backend


def load_with_stalled_session(request: BackendLoadRequest) -> AnalysisBackend:
    """Worker loader: session creation records the staged graph, then outlives the deadline."""
    import os
    import time

    class StalledSession(FakeInferenceSession):
        def __init__(self, path_or_bytes: object, *_args: object, **_kwargs: object) -> None:
            assert isinstance(path_or_bytes, str) and Path(path_or_bytes).is_file()
            Path(os.environ["SER_TEST_ONNX_MARKER"]).write_text(path_or_bytes)
            time.sleep(120)

    module = fake_onnxruntime()
    module.InferenceSession = StalledSession  # type: ignore[attr-defined]
    os.environ.setdefault(TELEMETRY_ENV, "1")
    sys.modules["onnxruntime"] = module
    from ser._internal.analysis.medium import load_medium

    _approve_stand_in_graph()
    return load_medium(request)
