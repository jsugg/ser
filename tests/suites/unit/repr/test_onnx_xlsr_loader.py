"""Unit tests for the verified single-read ONNX Runtime XLS-R encoder loader."""

from __future__ import annotations

import ast
import builtins
import hashlib
import os
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from ser._internal.repr import onnx_xlsr
from ser._internal.repr.backend import PoolingWindow


@pytest.fixture(autouse=True)
def _configure_runtime_test_double(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "1")


def _make_fake_ort(
    *,
    hidden_size: int = 1024,
    input_name: str = "input_values",
    input_shape: list[object] | None = None,
    input_type: str = "tensor(float)",
    output_name: str = "last_hidden_state",
    output_shape: list[object] | None = None,
    output_type: str = "tensor(float)",
    on_session_create: object = None,
) -> tuple[ModuleType, dict[str, object]]:
    """Builds a lightweight mock ``onnxruntime`` module that records calls."""
    recorded: dict[str, object] = {
        "sessions": [],
        "run_inputs": [],
    }
    resolved_input_shape = [1, "samples"] if input_shape is None else input_shape
    resolved_output_shape = [1, "frames", hidden_size] if output_shape is None else output_shape

    class FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads: int = 0
            self.inter_op_num_threads: int = 0
            self.enable_cpu_mem_arena: bool = True
            self.enable_mem_pattern: bool = True
            self.config_entries: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str) -> None:
            self.config_entries[key] = value

    class FakeInferenceSession:
        def __init__(
            self,
            path_or_bytes: object,
            sess_options: FakeSessionOptions | None = None,
            providers: list[str] | None = None,
        ) -> None:
            if callable(on_session_create):
                on_session_create(path_or_bytes, sess_options, providers)
            self.path_or_bytes = path_or_bytes
            self.loaded_bytes = (
                Path(path_or_bytes).read_bytes()
                if isinstance(path_or_bytes, str)
                else path_or_bytes
            )
            self._model_bytes: object = None if isinstance(path_or_bytes, str) else path_or_bytes
            self.sess_options = sess_options
            self.providers = providers
            sessions = recorded["sessions"]
            assert isinstance(sessions, list)
            sessions.append(self)

        def get_inputs(self) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    name=input_name,
                    shape=resolved_input_shape,
                    type=input_type,
                )
            ]

        def get_outputs(self) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    name=output_name,
                    shape=resolved_output_shape,
                    type=output_type,
                )
            ]

        def run(
            self,
            output_names: list[str] | None,
            input_feed: dict[str, np.ndarray],
        ) -> list[np.ndarray]:
            assert output_names == [output_name]
            values = input_feed[input_name]
            run_inputs = recorded["run_inputs"]
            assert isinstance(run_inputs, list)
            run_inputs.append(values.copy())
            samples = int(values.shape[1])
            frames = max(1, samples // 320)
            out = np.full((1, frames, hidden_size), float(values.mean()), dtype=np.float32)
            return [out]

    module = ModuleType("onnxruntime")
    module.SessionOptions = FakeSessionOptions  # type: ignore[attr-defined]
    module.InferenceSession = FakeInferenceSession  # type: ignore[attr-defined]
    return module, recorded


def test_load_verified_onnx_encoder_passes_verified_bytes_and_session_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"verified-onnx-int8-graph-payload"
    target = tmp_path / "blob.onnx"
    target.write_bytes(payload)
    link = tmp_path / "medium-xlsr-int8.onnx"
    link.symlink_to(target)
    digest = hashlib.sha256(payload).hexdigest()

    fake_ort, recorded = _make_fake_ort(hidden_size=1024)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    encoder = onnx_xlsr.load_verified_onnx_encoder(
        link,
        expected_sha256=digest,
        expected_size_bytes=len(payload),
        max_threads=2,
    )

    sessions = recorded["sessions"]
    assert isinstance(sessions, list) and len(sessions) == 1
    session = sessions[0]
    assert isinstance(session.path_or_bytes, str)
    assert session.loaded_bytes == payload
    assert not Path(session.path_or_bytes).exists()
    assert not Path(session.path_or_bytes).parent.exists()
    assert session.providers == ["CPUExecutionProvider"]
    assert session.sess_options.intra_op_num_threads == 2
    assert session.sess_options.inter_op_num_threads == 1
    assert session.sess_options.enable_cpu_mem_arena is False
    assert session.sess_options.enable_mem_pattern is False
    assert session.sess_options.config_entries == {"session.disable_prepacking": "1"}
    assert encoder.backend_id == "hf_xlsr"
    assert encoder.feature_dim == 1024


def test_only_the_medium_onnx_loader_configures_runtime_sessions() -> None:
    package = Path(onnx_xlsr.__file__).parents[2]
    sites = set()
    for path in package.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for node in ast.walk(function):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr
                    in {"SessionOptions", "InferenceSession", "add_session_config_entry"}
                ):
                    sites.add((path.relative_to(package).as_posix(), function.name))

    assert sites == {("_internal/repr/onnx_xlsr.py", "_create_onnx_session")}


def test_load_verified_onnx_encoder_refuses_wrong_sha256_before_session_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"graph-bytes-with-mismatch"
    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(payload)

    fake_ort, recorded = _make_fake_ort()
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with pytest.raises(RuntimeError, match="SHA-256"):
        onnx_xlsr.load_verified_onnx_encoder(
            onnx_file,
            expected_sha256="0" * 64,
            expected_size_bytes=len(payload),
            max_threads=1,
        )

    assert recorded["sessions"] == []


def test_load_verified_onnx_encoder_refuses_wrong_size_before_session_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"short-graph"
    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    fake_ort, recorded = _make_fake_ort()
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with pytest.raises(ValueError, match="size"):
        onnx_xlsr.load_verified_onnx_encoder(
            onnx_file,
            expected_sha256=digest,
            expected_size_bytes=len(payload) + 1,
            max_threads=1,
        )

    assert recorded["sessions"] == []


def test_load_verified_onnx_encoder_refuses_fifo_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fifo_path = tmp_path / "graph.onnx"
    os.mkfifo(fifo_path)
    fake_ort, recorded = _make_fake_ort()
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    outcome: list[BaseException] = []

    def run_load() -> None:
        try:
            onnx_xlsr.load_verified_onnx_encoder(
                fifo_path,
                expected_sha256="a" * 64,
                expected_size_bytes=16,
                max_threads=1,
            )
        except BaseException as err:
            outcome.append(err)

    worker = threading.Thread(target=run_load, daemon=True)
    worker.start()
    worker.join(10)

    assert not worker.is_alive(), "loader blocked on FIFO"
    assert len(outcome) == 1
    assert isinstance(outcome[0], OSError)
    assert "regular file" in str(outcome[0])
    assert recorded["sessions"] == []


def test_load_verified_onnx_encoder_refuses_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_ort, recorded = _make_fake_ort()
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with pytest.raises(OSError, match="regular file"):
        onnx_xlsr.load_verified_onnx_encoder(
            tmp_path,
            expected_sha256="a" * 64,
            expected_size_bytes=16,
            max_threads=1,
        )

    assert recorded["sessions"] == []


@pytest.mark.parametrize(("delta", "message"), [(4, "became shorter"), (-4, "grew")])
def test_load_verified_onnx_encoder_refuses_size_change_during_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delta: int,
    message: str,
) -> None:
    onnx_file = tmp_path / "changing.onnx"
    onnx_file.write_bytes(b"x" * 64)
    inode = onnx_file.stat().st_ino
    original_fstat = os.fstat

    def fake_fstat(fd: int) -> os.stat_result:
        info = original_fstat(fd)
        if info.st_ino != inode:
            return info
        values = list(info)
        values[6] = info.st_size + delta
        return os.stat_result(values)

    fake_ort, recorded = _make_fake_ort()
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(os, "fstat", fake_fstat)

    with pytest.raises(OSError, match=message):
        onnx_xlsr.load_verified_onnx_encoder(
            onnx_file,
            expected_sha256="a" * 64,
            expected_size_bytes=64 + delta,
            max_threads=1,
        )

    assert recorded["sessions"] == []


def test_load_verified_onnx_encoder_file_swap_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_bytes = b"ORIGINAL-VERIFIED-GRAPH-BYTES-0001"
    swapped_bytes = b"ATTACKER-SWAPPED-GRAPH-BYTES-9999!"
    assert len(original_bytes) == len(swapped_bytes)

    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(original_bytes)
    expected_sha256 = hashlib.sha256(original_bytes).hexdigest()

    real_open = os.open
    open_count = 0

    def counting_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        nonlocal open_count
        if Path(str(path)) == onnx_file:
            open_count += 1
        return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

    def swap_before_session(
        path_or_bytes: object, _sess_options: object, _providers: object
    ) -> None:
        # Overwrite the source file on disk right before ORT opens the staged path.
        onnx_file.write_bytes(swapped_bytes)
        assert isinstance(path_or_bytes, str)
        staged = Path(path_or_bytes)
        assert staged != onnx_file
        assert staged.stat().st_mode & 0o777 == 0o600
        assert staged.parent.stat().st_mode & 0o777 == 0o700

    fake_ort, recorded = _make_fake_ort(on_session_create=swap_before_session)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(os, "open", counting_open)

    onnx_xlsr.load_verified_onnx_encoder(
        onnx_file,
        expected_sha256=expected_sha256,
        expected_size_bytes=len(original_bytes),
        max_threads=2,
    )

    assert open_count == 1
    assert onnx_file.read_bytes() == swapped_bytes
    sessions = recorded["sessions"]
    assert isinstance(sessions, list) and len(sessions) == 1
    assert sessions[0].loaded_bytes == original_bytes
    assert not Path(sessions[0].path_or_bytes).exists()


def test_load_verified_onnx_encoder_refuses_missing_onnxruntime_with_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"valid-bytes-for-missing-ort"
    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    real_import = builtins.__import__

    def block_ort(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        if name == "onnxruntime" or name.startswith("onnxruntime."):
            raise ModuleNotFoundError("No module named 'onnxruntime'", name="onnxruntime")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(builtins, "__import__", block_ort)

    with pytest.raises(RuntimeError, match=r"ser\[medium-onnx\]"):
        onnx_xlsr.load_verified_onnx_encoder(
            onnx_file,
            expected_sha256=digest,
            expected_size_bytes=len(payload),
            max_threads=1,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_name": "wrong_input"},
        {"input_shape": [1, 1, "samples"]},
        {"input_shape": [2, "samples"]},
        {"input_shape": [1, 160_000]},
        {"input_type": "tensor(float16)"},
        {"output_name": "wrong_output"},
        {"output_shape": [1, 1024]},
        {"output_shape": [2, "frames", 1024]},
        {"output_shape": [1, 499, 1024]},
        {"output_shape": [1, "frames", 8]},
        {"output_shape": [1, "frames", "hidden"]},
        {"output_type": "tensor(int8)"},
    ],
)
def test_load_verified_onnx_encoder_refuses_invalid_graph_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
) -> None:
    payload = b"graph-with-bad-io"
    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    fake_ort, _ = _make_fake_ort(**overrides)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    with pytest.raises(
        RuntimeError,
        match="input_values|last_hidden_state|tensor\\(float\\)|shape|hidden|batch|length|frame",
    ):
        onnx_xlsr.load_verified_onnx_encoder(
            onnx_file,
            expected_sha256=digest,
            expected_size_bytes=len(payload),
            max_threads=1,
        )


@pytest.mark.parametrize(
    ("input_shape", "output_shape"),
    [
        (["batch", "samples"], ["batch", "frames", 1024]),
        ([None, None], [None, None, 1024]),
    ],
)
def test_load_verified_onnx_encoder_accepts_dynamic_batch_and_length_with_1024_hidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_shape: list[object],
    output_shape: list[object],
) -> None:
    payload = b"graph-with-dynamic-batch"
    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    fake_ort, _ = _make_fake_ort(input_shape=input_shape, output_shape=output_shape)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    encoder = onnx_xlsr.load_verified_onnx_encoder(
        onnx_file,
        expected_sha256=digest,
        expected_size_bytes=len(payload),
        max_threads=1,
    )
    assert encoder.feature_dim == 1024


def test_load_verified_onnx_encoder_streams_without_full_graph_buffer_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tracemalloc

    size = 10 * 1024 * 1024
    payload = b"x" * size
    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    staged_seen: list[Path] = []
    tracemalloc.start()
    try:
        with onnx_xlsr._staged_verified_onnx_path(
            onnx_file,
            expected_sha256=digest,
            expected_size_bytes=size,
            staging_dir=str(tmp_path),
        ) as staged_path:
            staged_seen.append(staged_path)
            assert staged_path.is_file()
            assert staged_path.stat().st_size == size
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(staged_seen) == 1
    assert not staged_seen[0].exists()
    assert not staged_seen[0].parent.exists()
    assert peak < 6 * 1024 * 1024, f"expected chunked streaming peak < 6 MiB, got {peak}"

    fake_ort, recorded = _make_fake_ort()
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    onnx_xlsr.load_verified_onnx_encoder(
        onnx_file,
        expected_sha256=digest,
        expected_size_bytes=size,
        max_threads=2,
    )
    sessions = recorded["sessions"]
    assert isinstance(sessions, list) and len(sessions) == 1
    assert sessions[0]._model_bytes is None
    assert not Path(sessions[0].path_or_bytes).exists()
    assert not Path(sessions[0].path_or_bytes).parent.exists()


def test_staged_verified_onnx_path_closes_fds_on_buffer_allocation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"buffer-allocation-failure-payload"
    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    real_open = os.open
    real_close = os.close
    opened_fds: list[int] = []
    closed_fds: list[int] = []

    def tracking_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        fd = real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]
        opened_fds.append(fd)
        return fd

    def tracking_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    def fail_bytearray(*_args: object, **_kwargs: object) -> bytearray:
        raise MemoryError("simulated buffer allocation failure")

    monkeypatch.setattr(os, "open", tracking_open)
    monkeypatch.setattr(os, "close", tracking_close)
    monkeypatch.setattr(onnx_xlsr, "bytearray", fail_bytearray, raising=False)

    proc_fd = Path("/proc/self/fd")
    fds_before = set(os.listdir(proc_fd)) if proc_fd.is_dir() else None

    with pytest.raises(MemoryError, match="simulated buffer allocation failure"):
        with onnx_xlsr._staged_verified_onnx_path(
            onnx_file,
            expected_sha256=digest,
            expected_size_bytes=len(payload),
            staging_dir=str(tmp_path),
        ):
            pass

    assert len(opened_fds) >= 2
    if fds_before is not None:
        assert set(os.listdir(proc_fd)) == fds_before
    for fd in opened_fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_onnx_encoder_10s_chunking_short_tail_padding_and_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"valid-graph-for-chunking"
    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    fake_ort, recorded = _make_fake_ort(hidden_size=1024)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    encoder = onnx_xlsr.load_verified_onnx_encoder(
        onnx_file,
        expected_sha256=digest,
        expected_size_bytes=len(payload),
        max_threads=2,
    )

    # 1. Clip shorter than conv minimum (100 < 400 samples) -> padded to 400, unpadded timestamps.
    short_audio = np.linspace(-0.25, 0.75, 100, dtype=np.float32)
    short_encoded = encoder.encode_sequence(short_audio, 16_000)
    run_inputs = recorded["run_inputs"]
    assert isinstance(run_inputs, list) and len(run_inputs) == 1
    assert run_inputs[0].shape == (1, 400)
    assert run_inputs[0].dtype == np.float32
    expected_padded = np.pad(short_audio, (0, 300))
    expected_norm = (
        (expected_padded - expected_padded.mean()) / np.sqrt(expected_padded.var() + 1e-7)
    ).astype(np.float32)[np.newaxis, :]
    np.testing.assert_allclose(run_inputs[0], expected_norm, rtol=1e-6, atol=1e-6)
    assert short_encoded.embeddings.dtype == np.float32
    assert short_encoded.embeddings.shape[1] == 1024
    assert short_encoded.frame_start_seconds[0] == pytest.approx(0.0)
    assert short_encoded.frame_end_seconds[-1] == pytest.approx(100 / 16_000)

    # 2. Clip past 10 s cap with short tail (160_000 + 120 samples) -> 2 chunks, tail padded to 400.
    run_inputs.clear()
    rng = np.random.default_rng(7)
    long_audio = rng.standard_normal(160_000 + 120).astype(np.float32)
    long_encoded = encoder.encode_sequence(long_audio, 16_000)
    assert len(run_inputs) == 2
    assert run_inputs[0].shape == (1, 160_000)
    assert run_inputs[1].shape == (1, 400)
    assert long_encoded.backend_id == "hf_xlsr"
    assert long_encoded.embeddings.dtype == np.float32
    assert long_encoded.frame_start_seconds[0] == pytest.approx(0.0)
    assert long_encoded.frame_end_seconds[-1] == pytest.approx((160_000 + 120) / 16_000)
    assert np.all(np.diff(long_encoded.frame_start_seconds) >= 0.0)
    assert np.all(np.diff(long_encoded.frame_end_seconds) >= 0.0)

    pooled = encoder.pool(long_encoded, [PoolingWindow(0.0, 5.0), PoolingWindow(9.5, 10.0075)])
    assert pooled.shape == (2, 1024)
    assert pooled.dtype == np.float64

    encoder.close()
    with pytest.raises(RuntimeError, match="closed"):
        encoder.encode_sequence(short_audio, 16_000)


def test_onnx_encoder_imports_zero_torch_or_transformers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"zero-torch-onnx-graph"
    onnx_file = tmp_path / "medium.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    fake_ort, _ = _make_fake_ort(hidden_size=1024)
    real_import = builtins.__import__

    def forbid_torch_and_transformers(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        top = name.split(".")[0]
        if top in {"torch", "transformers"}:
            raise AssertionError(f"Unexpected import of {name!r} in ONNX XLS-R path")
        return real_import(name, globals, locals, fromlist, level)

    with monkeypatch.context() as patch:
        for mod_name in list(sys.modules):
            if mod_name == "torch" or mod_name.startswith("torch."):
                patch.delitem(sys.modules, mod_name, raising=False)
            if mod_name == "transformers" or mod_name.startswith("transformers."):
                patch.delitem(sys.modules, mod_name, raising=False)
        patch.setitem(sys.modules, "onnxruntime", fake_ort)
        patch.setattr(builtins, "__import__", forbid_torch_and_transformers)

        encoder = onnx_xlsr.load_verified_onnx_encoder(
            onnx_file,
            expected_sha256=digest,
            expected_size_bytes=len(payload),
            max_threads=1,
        )
        encoded = encoder.encode_sequence(np.ones(1600, dtype=np.float32), 16_000)
        assert encoded.embeddings.shape[1] == 1024
        encoder.close()
