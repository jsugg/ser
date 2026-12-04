"""Fake ``onnxruntime`` and worker loaders for ONNX medium tests; imports nothing heavy."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
from numpy.typing import NDArray

from ser._internal.analysis.backend import AnalysisBackend, BackendLoadRequest

HIDDEN_SIZE = 1024
FORBIDDEN = ("torch", "transformers")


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
    sys.modules["onnxruntime"] = fake_onnxruntime()
    from ser._internal.analysis.medium import load_medium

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

    return load_medium(request)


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
    sys.modules["onnxruntime"] = module
    from ser._internal.analysis.medium import load_medium

    return load_medium(request)
