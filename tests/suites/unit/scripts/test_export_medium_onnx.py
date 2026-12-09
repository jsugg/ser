"""Unit tests for the standalone medium ONNX Dynamic Int8 exporter script."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from ser._internal.repr import hf_xlsr
from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256, VerifiedEncoder
from ser._internal.repr.layer_selection import (
    extract_selected_hidden_state,
    parse_layer_selection_policy,
)
from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT_PATH = REPO_ROOT / "scripts" / "export_medium_onnx.py"
DEFAULT_REPO = "facebook/wav2vec2-xls-r-300m"
DEFAULT_REVISION = "13c621bf60edceade45b15915ef17bfbe73e4979"
DEFAULT_SOURCE_ID = f"{DEFAULT_REPO}@{DEFAULT_REVISION}"
PINNED_DIGESTS = dict(PINNED_FILE_SHA256[(DEFAULT_REPO, DEFAULT_REVISION)])


class _ExporterModule(Protocol):
    ONNX_FILENAME: str
    RECORD_FILENAME: str
    RECORD_SCHEMA: str
    OPSET_VERSION: int
    MAX_CHUNK_SECONDS: int
    QUANTIZE_OP_TYPES: tuple[str, ...]
    ExportError: type[Exception]

    def validate_no_external_data(self, model_proto: object) -> None: ...

    def validate_graph_policy(self, model_proto: object) -> None: ...

    def validate_export_record(self, record: Mapping[str, object]) -> None: ...

    def export_medium_onnx(
        self,
        cache_dir: Path,
        out_dir: Path,
        *,
        force: bool = False,
        layer_policy: str = "last",
        quantization_mode: str = "dynamic",
        calibration_manifest: Path | None = None,
        forbid_manifests: Sequence[Path] = (),
        calibration_max_clips: int = 320,
        calibration_seed: int = 20261209,
        calibration_method: str = "minmax",
    ) -> dict[str, object]: ...

    def load_calibration_set(
        self,
        manifest: Path,
        *,
        forbid_manifests: Sequence[Path] = (),
        max_clips: int = 320,
        seed: int = 20261209,
    ) -> Any: ...

    def main(self, argv: Sequence[str] | None = None) -> int: ...

    def _load_exporter_modules(self) -> object: ...


@dataclass
class _FakeExportHarness:
    loader_calls: list[dict[str, object]] = field(default_factory=list)
    export_calls: list[dict[str, object]] = field(default_factory=list)
    quantize_calls: list[dict[str, object]] = field(default_factory=list)
    static_quantize_calls: list[dict[str, object]] = field(default_factory=list)
    opset_conversions: list[tuple[str, int]] = field(default_factory=list)
    calibration_feeds: list[dict[str, NDArray[np.float32]]] = field(default_factory=list)
    session_bytes: list[bytes] = field(default_factory=list)
    session_options: list[SimpleNamespace] = field(default_factory=list)
    session_providers: list[list[str]] = field(default_factory=list)
    inference_shapes: list[tuple[int, ...]] = field(default_factory=list)
    staged_paths_seen: list[Path] = field(default_factory=list)
    encoder_alive_during_quantize: list[bool] = field(default_factory=list)
    out_existed_during_validation: list[bool] = field(default_factory=list)
    expected_out_dir: Path | None = None
    quantized_payload: bytes = b"fake-self-contained-int8-onnx-bytes"
    model_proto: object = field(default_factory=lambda: _clean_model_proto())
    emit_sidecar_data_file: bool = False
    file_digests: dict[str, str] = field(default_factory=lambda: dict(PINNED_DIGESTS))
    input_meta: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            name="input_values",
            shape=[1, "samples"],
            type="tensor(float)",
        )
    )
    output_meta: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            name="last_hidden_state",
            shape=[1, "frames", 1024],
            type="tensor(float)",
        )
    )
    output_override: Callable[[NDArray[np.float32]], NDArray[np.float32]] | None = None
    encoder_factory: Callable[[], object] | None = None
    traced_outputs: list[object] = field(default_factory=list)
    encoders: list[object] = field(default_factory=list)


class _IdentityLayerNorm:
    """Stands in for torch.nn.Identity in the fake torch stack."""

    def __call__(self, value: object) -> object:
        return value


class _SyntheticLayer:
    def __init__(self, index: int) -> None:
        self.index = index

    def __call__(self, value: NDArray[np.float32]) -> NDArray[np.float32]:
        return (value * 1.5 + float(self.index + 1)).astype(np.float32)


class _ScaleLayerNorm:
    def __call__(self, value: NDArray[np.float32]) -> NDArray[np.float32]:
        return (value * 0.5 - 7.0).astype(np.float32)


class _SyntheticStableLayerNormEncoder:
    """Tiny encoder mirroring HF stable-layer-norm hidden_states semantics."""

    def __init__(self, num_layers: int = 6) -> None:
        self.config = SimpleNamespace(
            hidden_size=4,
            conv_kernel=(10, 3, 3, 3, 3, 2, 2),
            conv_stride=(5, 2, 2, 2, 2, 2, 2),
            do_stable_layer_norm=True,
        )
        self.encoder = SimpleNamespace(
            layers=[_SyntheticLayer(i) for i in range(num_layers)],
            layer_norm=_ScaleLayerNorm(),
        )
        self.calls: list[dict[str, object]] = []

    def to(self, *args: object, **kwargs: object) -> _SyntheticStableLayerNormEncoder:
        del args, kwargs
        return self

    def eval(self) -> _SyntheticStableLayerNormEncoder:
        return self

    def __call__(
        self, *, input_values: NDArray[np.float32], output_hidden_states: bool = False
    ) -> SimpleNamespace:
        self.calls.append({"output_hidden_states": output_hidden_states})
        hidden = np.stack([input_values, input_values * -2.0], axis=-1)[:, :8, :]
        hidden = np.repeat(hidden, 2, axis=-1).astype(np.float32)
        states: list[NDArray[np.float32]] = []
        for layer in self.encoder.layers:
            states.append(hidden)
            hidden = layer(hidden)
        hidden = self.encoder.layer_norm(hidden)
        states.append(hidden)
        return SimpleNamespace(
            last_hidden_state=hidden,
            hidden_states=tuple(states) if output_hidden_states else None,
        )


def _clean_model_proto(*, domain: str = "") -> SimpleNamespace:
    weight_init = SimpleNamespace(name="encoder.weight", data_location=0, external_data=[])
    const_tensor = SimpleNamespace(name="const_0", data_location=0, external_data=[])
    const_attr = SimpleNamespace(name="value", t=const_tensor, tensors=[], g=None, graphs=[])
    node = SimpleNamespace(
        name="MatMul_0",
        op_type="MatMulInteger",
        domain=domain,
        attribute=[const_attr],
    )
    graph = SimpleNamespace(
        name="main_graph",
        initializer=[weight_init],
        sparse_initializer=[],
        node=[node],
    )
    return SimpleNamespace(
        opset_import=[SimpleNamespace(domain=domain, version=17)],
        graph=graph,
        functions=[],
    )


def _load_script_module(monkeypatch: pytest.MonkeyPatch, module_name: str) -> _ExporterModule:
    assert SCRIPT_PATH.is_file(), f"Missing exporter script: {SCRIPT_PATH}"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return cast(_ExporterModule, module)


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> _ExporterModule:
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "1")
    return _load_script_module(monkeypatch, "export_medium_onnx_under_test")


def _install_fake_stack(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    harness: _FakeExportHarness,
) -> None:
    class _FakeModuleBase:
        def __init__(self) -> None:
            self.training = True

        def eval(self) -> _FakeModuleBase:
            self.training = False
            return self

        def to(self, *args: object, **kwargs: object) -> _FakeModuleBase:
            del args, kwargs
            return self

        def __call__(self, *args: object, **kwargs: object) -> object:
            forward = getattr(self, "forward", None)
            assert callable(forward)
            return forward(*args, **kwargs)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> None:
            del exc

    def fake_linspace(
        start: float,
        end: float,
        steps: int,
        *,
        dtype: object = None,
    ) -> NDArray[np.float32]:
        del dtype
        return np.linspace(start, end, steps, dtype=np.float32)

    def fake_onnx_export(
        model: object,
        args: tuple[object, ...],
        f: str | Path,
        **kwargs: object,
    ) -> None:
        assert callable(model)
        (dummy_input,) = args
        harness.traced_outputs.append(model(dummy_input))
        target = Path(f)
        target.write_bytes(b"fake-fp32-onnx-bytes")
        harness.export_calls.append({"path": target, **kwargs})

    fake_torch = ModuleType("torch")
    fake_torch.__version__ = "2.10.0-fake"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.nn = SimpleNamespace(  # type: ignore[attr-defined]
        Module=_FakeModuleBase, Identity=_IdentityLayerNorm
    )
    fake_torch.no_grad = _NoGrad  # type: ignore[attr-defined]
    fake_torch.linspace = fake_linspace  # type: ignore[attr-defined]
    fake_torch.onnx = SimpleNamespace(export=fake_onnx_export)  # type: ignore[attr-defined]

    fake_transformers = ModuleType("transformers")
    fake_transformers.__version__ = "4.57.6-fake"  # type: ignore[attr-defined]

    fake_onnx = ModuleType("onnx")
    fake_onnx.__version__ = "1.23.2-fake"  # type: ignore[attr-defined]
    fake_onnx.TensorProto = SimpleNamespace(EXTERNAL=1, DEFAULT=0)  # type: ignore[attr-defined]
    fake_onnx.load_model_from_string = (  # type: ignore[attr-defined]
        lambda raw_bytes: harness.model_proto
    )
    fake_onnx.checker = SimpleNamespace(check_model=lambda proto: None)  # type: ignore[attr-defined]

    def fake_onnx_load(path: str) -> SimpleNamespace:
        return SimpleNamespace(path=path, opset_import=[SimpleNamespace(domain="", version=17)])

    def fake_convert_version(proto: SimpleNamespace, target: int) -> SimpleNamespace:
        harness.opset_conversions.append((str(proto.path), target))
        return SimpleNamespace(
            path=proto.path, opset_import=[SimpleNamespace(domain="", version=target)]
        )

    def fake_onnx_save(proto: SimpleNamespace, path: str) -> None:
        assert path == proto.path
        Path(path).write_bytes(b"fake-fp32-onnx-bytes-opset-21")

    fake_onnx.load = fake_onnx_load  # type: ignore[attr-defined]
    fake_onnx.save = fake_onnx_save  # type: ignore[attr-defined]
    fake_onnx.version_converter = SimpleNamespace(  # type: ignore[attr-defined]
        convert_version=fake_convert_version
    )

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.enable_cpu_mem_arena = True
            self.enable_mem_pattern = True

    class _FakeInferenceSession:
        def __init__(
            self,
            model_or_bytes: object,
            sess_options: _FakeSessionOptions,
            providers: Sequence[str],
        ) -> None:
            assert isinstance(model_or_bytes, bytes)
            if harness.expected_out_dir is not None:
                harness.out_existed_during_validation.append(harness.expected_out_dir.exists())
            harness.session_bytes.append(model_or_bytes)
            harness.session_options.append(
                SimpleNamespace(
                    intra_op_num_threads=sess_options.intra_op_num_threads,
                    inter_op_num_threads=sess_options.inter_op_num_threads,
                    enable_cpu_mem_arena=sess_options.enable_cpu_mem_arena,
                    enable_mem_pattern=sess_options.enable_mem_pattern,
                )
            )
            harness.session_providers.append(list(providers))

        def get_inputs(self) -> list[SimpleNamespace]:
            return [harness.input_meta]

        def get_outputs(self) -> list[SimpleNamespace]:
            return [harness.output_meta]

        def run(
            self,
            output_names: Sequence[str] | None,
            input_feed: Mapping[str, NDArray[np.float32]],
        ) -> list[NDArray[np.float32]]:
            assert list(output_names or ()) == ["last_hidden_state"]
            assert set(input_feed.keys()) == {"input_values"}
            arr = input_feed["input_values"]
            assert arr.dtype == np.float32
            harness.inference_shapes.append(tuple(int(dim) for dim in arr.shape))
            if harness.output_override is not None:
                return [harness.output_override(arr)]
            frames = max(1, int(arr.shape[1]) // 320)
            return [np.full((1, frames, 1024), 0.25, dtype=np.float32)]

    encoder_refs: list[weakref.ReferenceType[object]] = []

    def fake_quantize_dynamic(
        model_input: str | Path,
        model_output: str | Path,
        op_types_to_quantize: Sequence[str] | None = None,
        per_channel: bool = False,
        reduce_range: bool = False,
        weight_type: object = None,
        use_external_data_format: bool = False,
        **extra: object,
    ) -> None:
        in_path = Path(model_input)
        out_path = Path(model_output)
        assert in_path.is_file()
        harness.encoder_alive_during_quantize.append(any(ref() is not None for ref in encoder_refs))
        harness.staged_paths_seen.append(out_path.parent)
        out_path.write_bytes(harness.quantized_payload)
        if harness.emit_sidecar_data_file:
            Path(f"{out_path}.data").write_bytes(b"external-weights")
        harness.quantize_calls.append(
            {
                "model_input": in_path,
                "model_output": out_path,
                "op_types_to_quantize": list(op_types_to_quantize or ()),
                "per_channel": per_channel,
                "reduce_range": reduce_range,
                "weight_type": weight_type,
                "use_external_data_format": use_external_data_format,
                **extra,
            }
        )

    class _FakeCalibrationDataReader:
        def get_next(self) -> dict[str, NDArray[np.float32]] | None:
            raise NotImplementedError

    def fake_quantize_static(
        model_input: str | Path,
        model_output: str | Path,
        calibration_data_reader: _FakeCalibrationDataReader,
        **kwargs: object,
    ) -> None:
        in_path = Path(model_input)
        out_path = Path(model_output)
        assert in_path.is_file()
        assert isinstance(calibration_data_reader, _FakeCalibrationDataReader)
        harness.encoder_alive_during_quantize.append(any(ref() is not None for ref in encoder_refs))
        while (feed := calibration_data_reader.get_next()) is not None:
            harness.calibration_feeds.append(feed)
        out_path.write_bytes(harness.quantized_payload)
        harness.static_quantize_calls.append(
            {"model_input": in_path, "model_output": out_path, **kwargs}
        )

    fake_ort = ModuleType("onnxruntime")
    fake_ort.__version__ = "1.24.2-fake"  # type: ignore[attr-defined]
    fake_ort.SessionOptions = _FakeSessionOptions  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _FakeInferenceSession  # type: ignore[attr-defined]

    fake_ort_quant = ModuleType("onnxruntime.quantization")
    fake_ort_quant.QuantType = SimpleNamespace(  # type: ignore[attr-defined]
        QInt8="QInt8_ENUM", QUInt8="QUInt8_ENUM", QUInt16="QUInt16_ENUM"
    )
    fake_ort_quant.QuantFormat = SimpleNamespace(QDQ="QDQ_ENUM")  # type: ignore[attr-defined]
    fake_ort_quant.CalibrationMethod = SimpleNamespace(  # type: ignore[attr-defined]
        MinMax="MinMax_ENUM", Percentile="Percentile_ENUM", Entropy="Entropy_ENUM"
    )
    fake_ort_quant.CalibrationDataReader = _FakeCalibrationDataReader  # type: ignore[attr-defined]
    fake_ort_quant.quantize_dynamic = fake_quantize_dynamic  # type: ignore[attr-defined]
    fake_ort_quant.quantize_static = fake_quantize_static  # type: ignore[attr-defined]
    fake_ort.quantization = fake_ort_quant  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_ort_quant)

    class _FakeEncoder:
        def __init__(self) -> None:
            self.config = SimpleNamespace(
                hidden_size=1024,
                conv_kernel=(10, 3, 3, 3, 3, 2, 2),
                conv_stride=(5, 2, 2, 2, 2, 2, 2),
            )
            self.eval_called = False

        def to(self, *args: object, **kwargs: object) -> _FakeEncoder:
            del args, kwargs
            return self

        def eval(self) -> _FakeEncoder:
            self.eval_called = True
            return self

        def __call__(self, *, input_values: object) -> SimpleNamespace:
            return SimpleNamespace(last_hidden_state=input_values)

    def fake_load_verified_encoder(
        repo_id: str,
        revision: str | None,
        *,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
    ) -> VerifiedEncoder:
        harness.loader_calls.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "cache_dir": cache_dir,
                "local_files_only": local_files_only,
            }
        )
        if harness.encoder_factory is not None:
            encoder = harness.encoder_factory()
            harness.encoders.append(encoder)  # strong ref only for opt-in synthetic encoders
        else:
            encoder = _FakeEncoder()
        encoder_refs.append(weakref.ref(encoder))
        return VerifiedEncoder(
            feature_extractor=cast(Any, lambda *args, **kwargs: {}),
            model=cast(Any, encoder),
            model_id=repo_id,
            revision=revision or "",
            file_digests=dict(harness.file_digests),
        )

    monkeypatch.setattr(exporter, "load_verified_encoder", fake_load_verified_encoder)


def test_import_succeeds_without_heavy_exporter_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing the script must not eagerly import torch, transformers, onnx, or onnxruntime."""
    modules_map = cast(dict[str, object], sys.modules)
    for module_name in (
        "torch",
        "transformers",
        "onnx",
        "onnxruntime",
        "onnxruntime.quantization",
    ):
        monkeypatch.setitem(modules_map, module_name, None)

    loaded = _load_script_module(monkeypatch, "export_medium_onnx_no_deps")
    assert loaded.ONNX_FILENAME == "medium-xlsr-int8.onnx"
    assert loaded.RECORD_FILENAME == "export-record.json"


def test_export_validation_import_sets_telemetry_flag(
    exporter: _ExporterModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.suites.unit.analysis import _onnx_stand_in as stand_in

    stand_in.check_onnxruntime_import(monkeypatch)
    for name in ("torch", "transformers", "onnx", "onnxruntime.quantization"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))

    exporter._load_exporter_modules()


def test_missing_onnx_dependency_fails_cleanly_without_touching_out(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"
    modules_map = cast(dict[str, object], sys.modules)
    for present in ("torch", "transformers", "onnxruntime", "onnxruntime.quantization"):
        monkeypatch.setitem(modules_map, present, ModuleType(present))
    monkeypatch.setitem(modules_map, "onnx", None)

    code = exporter.main(["--cache-dir", str(cache_dir), "--out", str(out_dir)])
    captured = capsys.readouterr()

    assert code == 1
    assert "onnx" in captured.err
    assert not out_dir.exists()


@pytest.mark.parametrize("download", [False, True])
def test_cli_resolves_only_the_pinned_source_files(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    download: bool,
) -> None:
    cache_dir = tmp_path / "cache"
    if not download:
        cache_dir.mkdir()
    payloads = {
        "model.safetensors": b"test weights",
        "config.json": b"{}",
        "preprocessor_config.json": b"{}",
    }
    monkeypatch.setitem(
        PINNED_FILE_SHA256,
        (DEFAULT_REPO, DEFAULT_REVISION),
        {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()},
    )
    files = tmp_path / DEFAULT_REVISION
    files.mkdir()
    for name, data in payloads.items():
        (files / name).write_bytes(data)

    resolutions: list[tuple[str, str, str | None, Path | None, bool]] = []

    def resolve(
        repo_id: str,
        filename: str,
        *,
        revision: str | None,
        cache_dir: Path | None,
        local_files_only: bool,
    ) -> Path:
        resolutions.append((repo_id, filename, revision, cache_dir, local_files_only))
        return files / filename

    _install_fake_stack(monkeypatch, exporter, _FakeExportHarness())
    monkeypatch.setattr(exporter, "load_verified_encoder", hf_xlsr.load_verified_encoder)
    monkeypatch.setattr(hf_xlsr, "_resolve_hub_file", resolve)
    args = ["--cache-dir", str(cache_dir), "--out", str(tmp_path / "out")]
    if download:
        args.append("--download")

    assert exporter.main(args) == 1
    assert resolutions == [
        (DEFAULT_REPO, name, DEFAULT_REVISION, cache_dir.resolve(), not download)
        for name in payloads
    ]
    assert "config.json model_type is None" in capsys.readouterr().err


def test_export_publishes_verified_onnx_and_record_atomically(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "hf_cache_secret_marker"
    cache_dir.mkdir()
    out_dir = tmp_path / "published_out_secret_marker"
    harness = _FakeExportHarness(
        quantized_payload=b"int8-graph-payload-v1",
        expected_out_dir=out_dir,
    )
    _install_fake_stack(monkeypatch, exporter, harness)

    code = exporter.main(["--cache-dir", str(cache_dir), "--out", str(out_dir)])

    assert code == 0
    assert harness.out_existed_during_validation == [False]
    assert len(harness.loader_calls) == 1
    assert harness.loader_calls[0] == {
        "repo_id": DEFAULT_REPO,
        "revision": DEFAULT_REVISION,
        "cache_dir": cache_dir.resolve(),
        "local_files_only": True,
    }

    # Export recipe contract
    assert len(harness.export_calls) == 1
    export_call = harness.export_calls[0]
    assert export_call["input_names"] == ["input_values"]
    assert export_call["output_names"] == ["last_hidden_state"]
    assert export_call["dynamic_axes"] == {
        "input_values": {1: "samples"},
        "last_hidden_state": {1: "frames"},
    }
    assert export_call["opset_version"] == 17
    assert export_call["do_constant_folding"] is True
    assert export_call["dynamo"] is False

    # Dynamic int8 quantisation contract
    assert len(harness.quantize_calls) == 1
    quant_call = harness.quantize_calls[0]
    assert quant_call["op_types_to_quantize"] == ["MatMul", "Gemm"]
    assert quant_call["weight_type"] == "QInt8_ENUM"
    assert quant_call["per_channel"] is False
    assert quant_call["reduce_range"] is False
    assert quant_call["use_external_data_format"] is False

    # Staged in a sibling directory of out_dir, with no leftover temp directories
    assert len(harness.staged_paths_seen) == 1
    staged_dir = harness.staged_paths_seen[0]
    assert staged_dir != out_dir.resolve()
    assert staged_dir.parent == out_dir.resolve().parent
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "hf_cache_secret_marker",
        "published_out_secret_marker",
    ]

    # Published directory contains strictly the two expected artifacts
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "export-record.json",
        "medium-xlsr-int8.onnx",
    ]
    onnx_bytes = (out_dir / "medium-xlsr-int8.onnx").read_bytes()
    assert onnx_bytes == b"int8-graph-payload-v1"
    assert harness.session_bytes == [onnx_bytes]
    assert harness.session_providers == [["CPUExecutionProvider"]]
    assert harness.session_options == [
        SimpleNamespace(
            intra_op_num_threads=2,
            inter_op_num_threads=1,
            enable_cpu_mem_arena=False,
            enable_mem_pattern=False,
        )
    ]
    # Validates both short (conv min = 400) and chunk-length (10s @ 16kHz = 160000) inputs
    assert harness.inference_shapes == [(1, 400), (1, 160_000)]

    # Validate export-record.json schema and exact fields
    raw_record = (out_dir / "export-record.json").read_text(encoding="utf-8")
    assert raw_record.endswith("\n")
    assert "hf_cache_secret_marker" not in raw_record
    assert "published_out_secret_marker" not in raw_record

    record = json.loads(raw_record)
    exporter.validate_export_record(record)
    assert record["schema"] == "ser.medium.onnx-export-record/v1"
    assert record["kind"] == "onnx-int8"
    assert record["source_id"] == DEFAULT_SOURCE_ID
    assert record["source_sha256"] == PINNED_DIGESTS
    assert record["onnx_filename"] == "medium-xlsr-int8.onnx"
    assert record["onnx_sha256"] == hashlib.sha256(onnx_bytes).hexdigest()
    assert type(record["onnx_size_bytes"]) is int
    assert record["onnx_size_bytes"] == len(onnx_bytes)
    assert type(record["max_chunk_seconds"]) is int
    assert record["max_chunk_seconds"] == 10
    assert record["opset_version"] == 17
    assert harness.opset_conversions == []
    assert record["quantization_options"] == {
        "op_types_to_quantize": ["MatMul", "Gemm"],
        "per_channel": False,
        "reduce_range": False,
        "use_external_data_format": False,
        "weight_type": "QInt8",
    }
    assert record["export_options"] == {
        "do_constant_folding": True,
        "dynamic_axes": {
            "input_values": {"1": "samples"},
            "last_hidden_state": {"1": "frames"},
        },
        "dynamo": False,
        "input_names": ["input_values"],
        "output_names": ["last_hidden_state"],
    }
    versions = record["exporter_versions"]
    assert set(versions.keys()) == {
        "numpy",
        "onnx",
        "onnxruntime",
        "python",
        "torch",
        "transformers",
    }
    assert versions["torch"] == "2.10.0-fake"
    assert versions["transformers"] == "4.57.6-fake"
    assert versions["onnx"] == "1.23.2-fake"
    assert versions["onnxruntime"] == "1.24.2-fake"


@pytest.mark.parametrize(
    ("case_name", "builder"),
    [
        (
            "top_level_initializer_location",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(
                    name="main",
                    initializer=[SimpleNamespace(name="ext_w", data_location=1, external_data=[])],
                    sparse_initializer=[],
                    node=[],
                ),
                functions=[],
            ),
        ),
        (
            "top_level_initializer_entries",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(
                    name="main",
                    initializer=[
                        SimpleNamespace(
                            name="ext_entries",
                            data_location=0,
                            external_data=[SimpleNamespace(key="location", value="weights.bin")],
                        )
                    ],
                    sparse_initializer=[],
                    node=[],
                ),
                functions=[],
            ),
        ),
        (
            "sparse_initializer_values",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(
                    name="main",
                    initializer=[],
                    sparse_initializer=[
                        SimpleNamespace(
                            values=SimpleNamespace(
                                name="sp_val", data_location=1, external_data=[]
                            ),
                            indices=SimpleNamespace(
                                name="sp_idx", data_location=0, external_data=[]
                            ),
                        )
                    ],
                    node=[],
                ),
                functions=[],
            ),
        ),
        (
            "constant_node_tensor_attribute",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(
                    name="main",
                    initializer=[],
                    sparse_initializer=[],
                    node=[
                        SimpleNamespace(
                            name="Const_0",
                            op_type="Constant",
                            domain="",
                            attribute=[
                                SimpleNamespace(
                                    name="value",
                                    t=SimpleNamespace(
                                        name="const_ext", data_location=1, external_data=[]
                                    ),
                                )
                            ],
                        )
                    ],
                ),
                functions=[],
            ),
        ),
        (
            "subgraph_single_g",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(
                    name="main",
                    initializer=[],
                    sparse_initializer=[],
                    node=[
                        SimpleNamespace(
                            name="If_0",
                            op_type="If",
                            domain="",
                            attribute=[
                                SimpleNamespace(
                                    name="then_branch",
                                    g=SimpleNamespace(
                                        name="then_graph",
                                        initializer=[
                                            SimpleNamespace(
                                                name="sub_ext", data_location=1, external_data=[]
                                            )
                                        ],
                                        sparse_initializer=[],
                                        node=[],
                                    ),
                                )
                            ],
                        )
                    ],
                ),
                functions=[],
            ),
        ),
        (
            "nested_subgraph_graphs_list",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(
                    name="main",
                    initializer=[],
                    sparse_initializer=[],
                    node=[
                        SimpleNamespace(
                            name="Loop_0",
                            op_type="Loop",
                            domain="",
                            attribute=[
                                SimpleNamespace(
                                    name="body",
                                    g=SimpleNamespace(
                                        name="loop_body",
                                        initializer=[],
                                        sparse_initializer=[],
                                        node=[
                                            SimpleNamespace(
                                                name="NestedSwitch",
                                                op_type="If",
                                                domain="",
                                                attribute=[
                                                    SimpleNamespace(
                                                        name="branches",
                                                        graphs=[
                                                            SimpleNamespace(
                                                                name="deep_branch",
                                                                initializer=[],
                                                                sparse_initializer=[],
                                                                node=[
                                                                    SimpleNamespace(
                                                                        name="DeepConst",
                                                                        op_type="Constant",
                                                                        domain="",
                                                                        attribute=[
                                                                            SimpleNamespace(
                                                                                name="values",
                                                                                tensors=[
                                                                                    SimpleNamespace(
                                                                                        name="deep_t",
                                                                                        data_location=1,
                                                                                        external_data=[],
                                                                                    )
                                                                                ],
                                                                            )
                                                                        ],
                                                                    )
                                                                ],
                                                            )
                                                        ],
                                                    )
                                                ],
                                            )
                                        ],
                                    ),
                                )
                            ],
                        )
                    ],
                ),
                functions=[],
            ),
        ),
        (
            "model_function_node_external_tensor",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(name="main", initializer=[], sparse_initializer=[], node=[]),
                functions=[
                    SimpleNamespace(
                        name="fn_0",
                        node=[
                            SimpleNamespace(
                                name="FnConst",
                                op_type="Constant",
                                domain="",
                                attribute=[
                                    SimpleNamespace(
                                        name="value",
                                        t=SimpleNamespace(
                                            name="fn_ext", data_location=1, external_data=[]
                                        ),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
        ),
    ],
)
def test_refuses_external_tensor_references_including_subgraphs(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case_name: str,
    builder: Callable[[], object],
) -> None:
    del case_name
    proto = builder()
    with pytest.raises(exporter.ExportError, match="external"):
        exporter.validate_no_external_data(proto)

    harness = _FakeExportHarness(model_proto=proto)
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    code = exporter.main(["--cache-dir", str(cache_dir), "--out", str(out_dir)])
    captured = capsys.readouterr()

    assert code == 1
    assert "external" in captured.err.lower()
    assert not out_dir.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache"]


def test_refuses_protobuf_hasfield_false_only_when_true(exporter: _ExporterModule) -> None:
    """Attributes using protobuf HasField semantics must not trigger false positives on unset fields."""

    class _ProtoStyleAttr:
        name = "axis"

        def HasField(self, field_name: str) -> bool:
            assert field_name in {"t", "sparse_tensor", "g"}
            return False

        @property
        def t(self) -> SimpleNamespace:
            # Simulates protobuf default submessage; external_data=1 here proves HasField gated access
            return SimpleNamespace(name="phantom", data_location=1, external_data=[])

        @property
        def g(self) -> SimpleNamespace:
            return SimpleNamespace(
                name="phantom_g",
                initializer=[SimpleNamespace(name="bad", data_location=1, external_data=[])],
                sparse_initializer=[],
                node=[],
            )

    proto = SimpleNamespace(
        opset_import=[SimpleNamespace(domain="", version=17)],
        graph=SimpleNamespace(
            name="main",
            initializer=[],
            sparse_initializer=[],
            node=[
                SimpleNamespace(
                    name="Concat_0", op_type="Concat", domain="", attribute=[_ProtoStyleAttr()]
                )
            ],
        ),
        functions=[],
    )
    exporter.validate_no_external_data(proto)


def test_refuses_unexpected_sidecar_data_file_in_staging_directory(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    harness = _FakeExportHarness(emit_sidecar_data_file=True)
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    with pytest.raises(exporter.ExportError, match="external|unexpected"):
        exporter.export_medium_onnx(cache_dir, out_dir)

    assert not out_dir.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache"]


def test_non_empty_out_refused_without_force_before_loading_encoder(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness = _FakeExportHarness()
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    existing = out_dir / "keep.txt"
    existing.write_text("original-bytes", encoding="utf-8")

    code = exporter.main(["--cache-dir", str(cache_dir), "--out", str(out_dir)])
    captured = capsys.readouterr()

    assert code == 1
    assert "--force" in captured.err
    assert harness.loader_calls == []
    assert existing.read_text(encoding="utf-8") == "original-bytes"
    assert sorted(p.name for p in out_dir.iterdir()) == ["keep.txt"]


def test_empty_out_directory_succeeds_without_force(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    harness = _FakeExportHarness()
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    record = exporter.export_medium_onnx(cache_dir, out_dir, force=False)

    assert record["onnx_filename"] == "medium-xlsr-int8.onnx"
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "export-record.json",
        "medium-xlsr-int8.onnx",
    ]


def test_force_replaces_non_empty_out_and_preserves_existing_out_on_validation_failure(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stale_file = out_dir / "stale.bin"
    stale_file.write_bytes(b"keep-on-failure")

    # 1. Failed export with --force must leave existing out_dir completely untouched
    failing_harness = _FakeExportHarness(
        output_override=lambda arr: np.full((1, 2, 1024), np.nan, dtype=np.float32)
    )
    _install_fake_stack(monkeypatch, exporter, failing_harness)

    with pytest.raises(exporter.ExportError, match="finite"):
        exporter.export_medium_onnx(cache_dir, out_dir, force=True)

    assert sorted(p.name for p in out_dir.iterdir()) == ["stale.bin"]
    assert stale_file.read_bytes() == b"keep-on-failure"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "out"]

    # 2. Valid export with --force replaces out_dir atomically and removes stale files
    good_harness = _FakeExportHarness(quantized_payload=b"fresh-int8-onnx")
    _install_fake_stack(monkeypatch, exporter, good_harness)

    code = exporter.main(["--cache-dir", str(cache_dir), "--out", str(out_dir), "--force"])

    assert code == 0
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "export-record.json",
        "medium-xlsr-int8.onnx",
    ]
    assert (out_dir / "medium-xlsr-int8.onnx").read_bytes() == b"fresh-int8-onnx"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "out"]


def test_regular_file_at_out_path_is_refused_even_with_force(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    harness = _FakeExportHarness()
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_file = tmp_path / "out_file"
    out_file.write_text("do-not-clobber", encoding="utf-8")

    with pytest.raises(exporter.ExportError, match="directory"):
        exporter.export_medium_onnx(cache_dir, out_file, force=True)

    assert out_file.read_text(encoding="utf-8") == "do-not-clobber"
    assert harness.loader_calls == []


@pytest.mark.parametrize(
    ("mutator", "expected_match"),
    [
        (lambda r: r.update(schema="wrong/v1"), "schema"),
        (lambda r: r.update(kind="torch-fp32"), "kind"),
        (lambda r: r.update(max_chunk_seconds=30), "max_chunk_seconds"),
        (lambda r: r.update(max_chunk_seconds=True), "max_chunk_seconds"),
        (lambda r: r.update(onnx_size_bytes=True), "onnx_size_bytes"),
        (lambda r: r.update(onnx_size_bytes=0), "onnx_size_bytes"),
        (lambda r: r.update(onnx_sha256="not-a-sha256"), "onnx_sha256"),
        (lambda r: r.update(source_sha256={"config.json": "0" * 64}), "source_sha256"),
        (lambda r: r.update(opset_version=16), "opset_version"),
    ],
)
def test_validate_export_record_rejects_malformed_fields(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    mutator: Callable[[dict[str, Any]], None],
    expected_match: str,
) -> None:
    harness = _FakeExportHarness()
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    valid_record = exporter.export_medium_onnx(cache_dir, out_dir)
    broken = json.loads(json.dumps(valid_record))
    mutator(broken)

    with pytest.raises(exporter.ExportError, match=expected_match):
        exporter.validate_export_record(broken)


def _expected_layer_mean(policy_text: str, num_layers: int) -> NDArray[np.float32]:
    """Reference result: runtime-side selection over the untruncated synthetic encoder."""
    encoder = _SyntheticStableLayerNormEncoder(num_layers)
    dummy = np.linspace(-1.0, 1.0, 2 * CANONICAL_SAMPLE_RATE, dtype=np.float32).reshape(1, -1)
    outputs = encoder(input_values=dummy, output_hidden_states=True)
    return extract_selected_hidden_state(
        outputs=outputs,
        policy=parse_layer_selection_policy(policy_text),
        normalize=lambda tensor: np.asarray(tensor, dtype=np.float32),
    )


def _export_with_synthetic_encoder(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    *,
    layer_policy: str,
    num_layers: int = 6,
) -> tuple[_FakeExportHarness, dict[str, object], Path]:
    harness = _FakeExportHarness(
        encoder_factory=lambda: _SyntheticStableLayerNormEncoder(num_layers)
    )
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"
    record = exporter.export_medium_onnx(cache_dir, out_dir, layer_policy=layer_policy)
    return harness, record, out_dir


@pytest.mark.parametrize(
    ("policy_text", "expected_depth"),
    [
        ("1,3", 3),
        ("3", 3),
        ("1:4", 3),
        ("layers:2,5", 5),
        ("mean_all", None),
        ("-2,3", None),
        ("0,2", None),
        ("6", None),
        ("1,6", None),
    ],
)
def test_layer_policy_averages_selected_layers_and_truncates_unused_upper_layers(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    policy_text: str,
    expected_depth: int | None,
) -> None:
    harness, _, _ = _export_with_synthetic_encoder(
        monkeypatch, exporter, tmp_path, layer_policy=policy_text
    )

    (encoder,) = harness.encoders
    synthetic = cast(_SyntheticStableLayerNormEncoder, encoder)
    assert synthetic.calls == [{"output_hidden_states": True}]
    if expected_depth is None:
        assert len(synthetic.encoder.layers) == 6
        assert isinstance(synthetic.encoder.layer_norm, _ScaleLayerNorm)
    else:
        assert len(synthetic.encoder.layers) == expected_depth
        assert isinstance(synthetic.encoder.layer_norm, _IdentityLayerNorm)

    (traced,) = harness.traced_outputs
    np.testing.assert_allclose(
        np.asarray(traced, dtype=np.float32),
        _expected_layer_mean(policy_text, 6),
        rtol=1e-6,
        atol=1e-6,
    )


def test_default_layer_policy_keeps_last_hidden_state_path_and_record_byte_identical(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    records: list[bytes] = []
    for name, extra in (("default", []), ("explicit", ["--layer-policy", "last"])):
        harness = _FakeExportHarness(
            encoder_factory=lambda: _SyntheticStableLayerNormEncoder(6),
        )
        _install_fake_stack(monkeypatch, exporter, harness)
        cache_dir = tmp_path / f"cache-{name}"
        cache_dir.mkdir()
        out_dir = tmp_path / f"out-{name}"

        code = exporter.main(["--cache-dir", str(cache_dir), "--out", str(out_dir), *extra])

        assert code == 0
        (encoder,) = harness.encoders
        synthetic = cast(_SyntheticStableLayerNormEncoder, encoder)
        assert synthetic.calls == [{"output_hidden_states": False}]
        assert len(synthetic.encoder.layers) == 6
        assert isinstance(synthetic.encoder.layer_norm, _ScaleLayerNorm)
        (traced,) = harness.traced_outputs
        np.testing.assert_array_equal(
            np.asarray(traced, dtype=np.float32),
            _SyntheticStableLayerNormEncoder(6)(
                input_values=np.linspace(
                    -1.0, 1.0, 2 * CANONICAL_SAMPLE_RATE, dtype=np.float32
                ).reshape(1, -1)
            ).last_hidden_state,
        )
        records.append((out_dir / "export-record.json").read_bytes())

    assert records[0] == records[1]
    assert "layer_policy" not in json.loads(records[0])


def test_non_default_layer_policy_is_recorded_canonically_and_validates(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    _, record, out_dir = _export_with_synthetic_encoder(
        monkeypatch, exporter, tmp_path, layer_policy="1:4"
    )

    assert record["layer_policy"] == "layers:1,2,3"
    on_disk = json.loads((out_dir / "export-record.json").read_text(encoding="utf-8"))
    assert on_disk == record
    exporter.validate_export_record(on_disk)


@pytest.mark.parametrize(
    ("bad_value", "expected_match"),
    [
        ("last", "must be omitted"),
        ("", "must be omitted"),
        ("1,3", "canonical"),
        ("not-a-layer", "Invalid export record layer_policy"),
        (7, "expected string"),
    ],
)
def test_validate_export_record_rejects_invalid_layer_policy(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    bad_value: object,
    expected_match: str,
) -> None:
    _, record, _ = _export_with_synthetic_encoder(
        monkeypatch, exporter, tmp_path, layer_policy="1,3"
    )
    broken = json.loads(json.dumps(record))
    broken["layer_policy"] = bad_value

    with pytest.raises(exporter.ExportError, match=expected_match):
        exporter.validate_export_record(broken)


def test_invalid_layer_policy_fails_before_loading_encoder_or_touching_out(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness = _FakeExportHarness()
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    code = exporter.main(
        ["--cache-dir", str(cache_dir), "--out", str(out_dir), "--layer-policy", "5:2"]
    )

    assert code == 1
    assert "--layer-policy" in capsys.readouterr().err
    assert harness.loader_calls == []
    assert not out_dir.exists()


def test_cli_help_runs_via_subprocess_in_core_dev_env() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--cache-dir" in completed.stdout
    assert "--out" in completed.stdout
    assert "--force" in completed.stdout
    assert "--layer-policy" in completed.stdout


def test_refuses_custom_operator_domains_and_unpinned_source_digests(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    custom_domain_harness = _FakeExportHarness(
        model_proto=_clean_model_proto(domain="com.custom.ops")
    )
    _install_fake_stack(monkeypatch, exporter, custom_domain_harness)
    with pytest.raises(exporter.ExportError, match="domain"):
        exporter.export_medium_onnx(cache_dir, out_dir)
    assert not out_dir.exists()

    tampered_digests = dict(PINNED_DIGESTS)
    tampered_digests["model.safetensors"] = "f" * 64
    bad_source_harness = _FakeExportHarness(file_digests=tampered_digests)
    _install_fake_stack(monkeypatch, exporter, bad_source_harness)
    with pytest.raises(exporter.ExportError, match="provenance|digest"):
        exporter.export_medium_onnx(cache_dir, out_dir)
    assert not out_dir.exists()


def test_force_publication_uses_atomic_exchange_with_continuous_reader_visibility(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    v1_harness = _FakeExportHarness(quantized_payload=b"onnx-payload-v1")
    _install_fake_stack(monkeypatch, exporter, v1_harness)
    exporter.export_medium_onnx(cache_dir, out_dir, force=False)

    real_replace = os.replace
    replace_targets: list[tuple[Path, Path]] = []

    def spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        replace_targets.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)

    stop_reader = threading.Event()
    reader_errors: list[BaseException] = []
    seen_payloads: set[bytes] = set()

    def reader_loop() -> None:
        onnx_file = out_dir / "medium-xlsr-int8.onnx"
        record_file = out_dir / "export-record.json"
        while not stop_reader.is_set():
            try:
                payload = onnx_file.read_bytes()
                raw_rec = record_file.read_bytes()
                assert payload in {b"onnx-payload-v1", b"onnx-payload-v2", b"onnx-payload-v3"}
                assert raw_rec.endswith(b"\n")
                seen_payloads.add(payload)
            except BaseException as exc:  # pragma: no cover - failure collector
                reader_errors.append(exc)
                break

    reader = threading.Thread(target=reader_loop, daemon=True)
    reader.start()
    try:
        for payload in (b"onnx-payload-v2", b"onnx-payload-v3"):
            next_harness = _FakeExportHarness(quantized_payload=payload)
            _install_fake_stack(monkeypatch, exporter, next_harness)
            exporter.export_medium_onnx(cache_dir, out_dir, force=True)
    finally:
        stop_reader.set()
        reader.join(timeout=5.0)

    assert reader_errors == []
    assert seen_payloads
    # Forced replacement of a populated directory must use atomic exchange, never os.replace on out_dir
    assert all(src != out_dir and dst != out_dir for src, dst in replace_targets)
    assert (out_dir / "medium-xlsr-int8.onnx").read_bytes() == b"onnx-payload-v3"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "out"]


@pytest.mark.parametrize("simulated_errno", [22, 38, 95, 16])  # EINVAL, ENOSYS, EOPNOTSUPP, EBUSY
def test_force_publication_failure_preserves_previous_export_without_moving_it(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    simulated_errno: int,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    v1_harness = _FakeExportHarness(quantized_payload=b"precious-v1-onnx")
    _install_fake_stack(monkeypatch, exporter, v1_harness)
    exporter.export_medium_onnx(cache_dir, out_dir, force=False)
    v1_record_bytes = (out_dir / "export-record.json").read_bytes()

    def fail_exchange(dir_fd: int, src_name: str, dst_name: str) -> None:
        del dir_fd
        raise OSError(simulated_errno, os.strerror(simulated_errno), src_name, None, dst_name)

    monkeypatch.setattr(exporter, "_platform_exchange_entries", fail_exchange, raising=False)

    v2_harness = _FakeExportHarness(quantized_payload=b"unpublishable-v2-onnx")
    _install_fake_stack(monkeypatch, exporter, v2_harness)

    with pytest.raises(exporter.ExportError):
        exporter.export_medium_onnx(cache_dir, out_dir, force=True)

    assert out_dir.is_dir()
    assert not out_dir.is_symlink()
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "export-record.json",
        "medium-xlsr-int8.onnx",
    ]
    assert (out_dir / "medium-xlsr-int8.onnx").read_bytes() == b"precious-v1-onnx"
    assert (out_dir / "export-record.json").read_bytes() == v1_record_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "out"]


def test_symlink_out_paths_are_refused_without_touching_targets_while_parent_symlink_works(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    harness = _FakeExportHarness(quantized_payload=b"parent-symlink-onnx")
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    # 1. Symlink to populated directory (both plain and with trailing slash)
    populated_target = tmp_path / "populated_target"
    populated_target.mkdir()
    marker = populated_target / "do_not_delete.txt"
    marker.write_text("keep", encoding="utf-8")
    link_to_populated = tmp_path / "link_to_populated"
    link_to_populated.symlink_to(populated_target)

    for raw_arg in (str(link_to_populated), f"{link_to_populated}/"):
        for force_flag in (False, True):
            with pytest.raises(exporter.ExportError, match="symlink"):
                exporter.export_medium_onnx(cache_dir, Path(raw_arg), force=force_flag)

    assert link_to_populated.is_symlink()
    assert marker.read_text(encoding="utf-8") == "keep"
    assert harness.loader_calls == []

    # 2. Symlink to empty directory
    empty_target = tmp_path / "empty_target"
    empty_target.mkdir()
    link_to_empty = tmp_path / "link_to_empty"
    link_to_empty.symlink_to(empty_target)
    with pytest.raises(exporter.ExportError, match="symlink"):
        exporter.export_medium_onnx(cache_dir, link_to_empty, force=True)
    assert link_to_empty.is_symlink()
    assert list(empty_target.iterdir()) == []

    # 3. Dangling symlink
    missing_target = tmp_path / "missing_target"
    dangling_link = tmp_path / "dangling_link"
    dangling_link.symlink_to(missing_target)
    with pytest.raises(exporter.ExportError, match="symlink"):
        exporter.export_medium_onnx(cache_dir, dangling_link, force=True)
    assert dangling_link.is_symlink()
    assert not missing_target.exists()
    assert harness.loader_calls == []

    # 3b. POSIX literal trailing backslash in symlink name (`out\`) must not strip `\` onto sibling `out`
    if os.altsep is None:
        sibling_out = tmp_path / "out"
        sibling_out.mkdir()
        sibling_marker = sibling_out / "keep_sibling.txt"
        sibling_marker.write_text("precious-sibling", encoding="utf-8")
        backslash_link = tmp_path / "out\\"
        backslash_link.symlink_to(sibling_out)

        for raw_arg in (str(backslash_link), f"{backslash_link}/"):
            for force_flag in (False, True):
                with pytest.raises(exporter.ExportError, match="symlink"):
                    exporter.export_medium_onnx(cache_dir, Path(raw_arg), force=force_flag)

        assert backslash_link.is_symlink()
        assert sorted(p.name for p in sibling_out.iterdir()) == ["keep_sibling.txt"]
        assert sibling_marker.read_text(encoding="utf-8") == "precious-sibling"
        assert harness.loader_calls == []

        # Exporting to a real non-symlink directory ending with literal `\` preserves its exact name
        real_backslash_dir = tmp_path / "real_bs\\"
        exporter.export_medium_onnx(cache_dir, real_backslash_dir, force=False)
        assert real_backslash_dir.is_dir() and not real_backslash_dir.is_symlink()
        assert (real_backslash_dir / "medium-xlsr-int8.onnx").read_bytes() == (
            b"parent-symlink-onnx"
        )
        assert not (tmp_path / "real_bs").exists()

    # 4. Symlink in parent path with non-symlink leaf directory succeeds
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    parent_link = tmp_path / "parent_link"
    parent_link.symlink_to(real_parent)
    leaf_out = parent_link / "fresh_export"

    record = exporter.export_medium_onnx(cache_dir, leaf_out, force=False)
    assert record["onnx_filename"] == "medium-xlsr-int8.onnx"
    assert (real_parent / "fresh_export" / "medium-xlsr-int8.onnx").read_bytes() == (
        b"parent-symlink-onnx"
    )


@pytest.mark.parametrize(
    ("case_name", "builder", "expected_match"),
    [
        (
            "training_info_init_external_tensor",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(name="main", initializer=[], sparse_initializer=[], node=[]),
                functions=[],
                training_info=[
                    SimpleNamespace(
                        initialization=SimpleNamespace(
                            name="init_g",
                            initializer=[
                                SimpleNamespace(name="train_ext", data_location=1, external_data=[])
                            ],
                            sparse_initializer=[],
                            node=[],
                        ),
                        algorithm=None,
                    )
                ],
            ),
            "external",
        ),
        (
            "training_info_algo_external_tensor",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(name="main", initializer=[], sparse_initializer=[], node=[]),
                functions=[],
                training_info=[
                    SimpleNamespace(
                        initialization=None,
                        algorithm=SimpleNamespace(
                            name="algo_g",
                            initializer=[],
                            sparse_initializer=[],
                            node=[
                                SimpleNamespace(
                                    name="TrainConst",
                                    op_type="Constant",
                                    domain="",
                                    attribute=[
                                        SimpleNamespace(
                                            name="value",
                                            t=SimpleNamespace(
                                                name="algo_ext",
                                                data_location=1,
                                                external_data=[],
                                            ),
                                        )
                                    ],
                                )
                            ],
                        ),
                    )
                ],
            ),
            "external",
        ),
        (
            "training_info_present_for_inference_artifact",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(name="main", initializer=[], sparse_initializer=[], node=[]),
                functions=[],
                training_info=[
                    SimpleNamespace(
                        initialization=SimpleNamespace(
                            name="init_g", initializer=[], sparse_initializer=[], node=[]
                        ),
                        algorithm=SimpleNamespace(
                            name="algo_g", initializer=[], sparse_initializer=[], node=[]
                        ),
                    )
                ],
            ),
            "training_info",
        ),
        (
            "function_local_opset_import_custom_domain",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(name="main", initializer=[], sparse_initializer=[], node=[]),
                training_info=[],
                functions=[
                    SimpleNamespace(
                        name="fn_local_import",
                        domain="",
                        opset_import=[SimpleNamespace(domain="com.custom.local", version=1)],
                        attribute_proto=[],
                        node=[],
                    )
                ],
            ),
            "domain",
        ),
        (
            "function_body_node_custom_domain",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(name="main", initializer=[], sparse_initializer=[], node=[]),
                training_info=[],
                functions=[
                    SimpleNamespace(
                        name="fn_body",
                        domain="",
                        opset_import=[SimpleNamespace(domain="", version=17)],
                        attribute_proto=[],
                        node=[
                            SimpleNamespace(
                                name="CustomInFn",
                                op_type="CustomOp",
                                domain="com.custom.fnbody",
                                attribute=[],
                            )
                        ],
                    )
                ],
            ),
            "domain",
        ),
        (
            "function_body_subgraph_custom_domain",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(name="main", initializer=[], sparse_initializer=[], node=[]),
                training_info=[],
                functions=[
                    SimpleNamespace(
                        name="fn_sub",
                        domain="",
                        opset_import=[SimpleNamespace(domain="", version=17)],
                        attribute_proto=[],
                        node=[
                            SimpleNamespace(
                                name="FnIf",
                                op_type="If",
                                domain="",
                                attribute=[
                                    SimpleNamespace(
                                        name="then_branch",
                                        g=SimpleNamespace(
                                            name="sub",
                                            initializer=[],
                                            sparse_initializer=[],
                                            node=[
                                                SimpleNamespace(
                                                    name="SubCustom",
                                                    op_type="CustomOp",
                                                    domain="com.custom.fnsub",
                                                    attribute=[],
                                                )
                                            ],
                                        ),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
            "domain",
        ),
        (
            "function_default_attribute_subgraph_custom_domain",
            lambda: SimpleNamespace(
                opset_import=[SimpleNamespace(domain="", version=17)],
                graph=SimpleNamespace(name="main", initializer=[], sparse_initializer=[], node=[]),
                training_info=[],
                functions=[
                    SimpleNamespace(
                        name="fn_default_attr",
                        domain="",
                        opset_import=[SimpleNamespace(domain="", version=17)],
                        attribute_proto=[
                            SimpleNamespace(
                                name="default_body",
                                g=SimpleNamespace(
                                    name="default_g",
                                    initializer=[],
                                    sparse_initializer=[],
                                    node=[
                                        SimpleNamespace(
                                            name="DefaultCustom",
                                            op_type="CustomOp",
                                            domain="com.custom.defaultattr",
                                            attribute=[],
                                        )
                                    ],
                                ),
                            )
                        ],
                        node=[],
                    )
                ],
            ),
            "domain",
        ),
    ],
)
def test_graph_policy_rejects_training_info_and_function_domain_escapes(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    case_name: str,
    builder: Callable[[], object],
    expected_match: str,
) -> None:
    del case_name
    proto = builder()
    if expected_match == "external":
        with pytest.raises(exporter.ExportError, match="external"):
            exporter.validate_no_external_data(proto)

    with pytest.raises(exporter.ExportError, match=expected_match):
        exporter.validate_graph_policy(proto)

    harness = _FakeExportHarness(model_proto=proto)
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"
    with pytest.raises(exporter.ExportError, match=expected_match):
        exporter.export_medium_onnx(cache_dir, out_dir)
    assert not out_dir.exists()


def test_encoder_references_expire_before_quantization_and_mkdtemp_failure_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    harness = _FakeExportHarness()
    _install_fake_stack(monkeypatch, exporter, harness)
    exporter.export_medium_onnx(cache_dir, out_dir)
    assert harness.encoder_alive_during_quantize == [False]

    # Now verify second mkdtemp failure cleans up the first staging directory and exits 1 via CLI
    import tempfile as tempfile_mod

    real_mkdtemp = tempfile_mod.mkdtemp
    calls = 0

    def fail_second_mkdtemp(*args: Any, **kwargs: Any) -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise PermissionError("simulated disk/permission failure on work_dir")
        return str(real_mkdtemp(*args, **kwargs))

    monkeypatch.setattr(tempfile_mod, "mkdtemp", fail_second_mkdtemp)
    second_out = tmp_path / "second_out"
    rc = exporter.main(["--cache-dir", str(cache_dir), "--out", str(second_out)])
    captured = capsys.readouterr()

    assert rc == 1
    assert captured.err.startswith("error: ")
    assert "Traceback" not in captured.err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "out"]


def test_low_level_libc_exchange_unavailability_leaves_existing_out_intact(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    import ctypes as ctypes_mod
    import errno as errno_mod

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    v1_harness = _FakeExportHarness(quantized_payload=b"intact-v1-onnx")
    _install_fake_stack(monkeypatch, exporter, v1_harness)
    exporter.export_medium_onnx(cache_dir, out_dir, force=False)

    # Case 1: Unsupported platform (e.g. win32)
    monkeypatch.setattr(sys, "platform", "win32")
    v2_harness = _FakeExportHarness(quantized_payload=b"v2-win32")
    _install_fake_stack(monkeypatch, exporter, v2_harness)
    with pytest.raises(exporter.ExportError, match="not supported"):
        exporter.export_medium_onnx(cache_dir, out_dir, force=True)
    assert (out_dir / "medium-xlsr-int8.onnx").read_bytes() == b"intact-v1-onnx"

    # Case 2: Linux libc without renameat2 symbol
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(exporter, "_load_libc", lambda: SimpleNamespace(), raising=False)
    v3_harness = _FakeExportHarness(quantized_payload=b"v3-no-symbol")
    _install_fake_stack(monkeypatch, exporter, v3_harness)
    with pytest.raises(exporter.ExportError, match="not supported"):
        exporter.export_medium_onnx(cache_dir, out_dir, force=True)
    assert (out_dir / "medium-xlsr-int8.onnx").read_bytes() == b"intact-v1-onnx"

    # Case 3: Linux libc renameat2 returns -1 with EINVAL
    def failing_renameat2(*_args: object) -> int:
        ctypes_mod.set_errno(errno_mod.EINVAL)
        return -1

    fake_libc = SimpleNamespace(renameat2=failing_renameat2)
    monkeypatch.setattr(exporter, "_load_libc", lambda: fake_libc, raising=False)
    v4_harness = _FakeExportHarness(quantized_payload=b"v4-einval")
    _install_fake_stack(monkeypatch, exporter, v4_harness)
    with pytest.raises(exporter.ExportError, match="not supported"):
        exporter.export_medium_onnx(cache_dir, out_dir, force=True)
    assert (out_dir / "medium-xlsr-int8.onnx").read_bytes() == b"intact-v1-onnx"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "out"]


_PARITY_NUM_LAYERS = 4
_PARITY_HIDDEN_SIZE = 8
_PARITY_TRACE_SAMPLES = 1_600
_PARITY_RUN_SAMPLES = 2_400
_PARITY_TRUNCATING_POLICIES = frozenset({"2", "1,3", "1:3"})
_PARITY_POLICIES = ("last", "2", "4", "1,3", "1:3", "mean_all", "-2", "0")


def _build_tiny_wav2vec2_like_encoder(torch_mod: Any, *, stable_layer_norm: bool) -> Any:
    """Builds a deterministic stand-in for Hugging Face ``Wav2Vec2Encoder[StableLayerNorm]``."""
    nn = torch_mod.nn
    module_base = cast(type[object], nn.Module)

    class _Block(module_base):  # type: ignore[valid-type, misc]
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(_PARITY_HIDDEN_SIZE)
            self.proj = nn.Linear(_PARITY_HIDDEN_SIZE, _PARITY_HIDDEN_SIZE)

        def forward(self, hidden: Any) -> Any:
            return hidden + torch_mod.tanh(self.proj(self.norm(hidden)))

    class _Encoder(module_base):  # type: ignore[valid-type, misc]
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm = nn.LayerNorm(_PARITY_HIDDEN_SIZE)
            self.layers = nn.ModuleList(_Block() for _ in range(_PARITY_NUM_LAYERS))

    class _TinyWav2Vec2(module_base):  # type: ignore[valid-type, misc]
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                do_stable_layer_norm=stable_layer_norm, conv_kernel=(4,), conv_stride=(4,)
            )
            self.feature_extractor = nn.Conv1d(1, _PARITY_HIDDEN_SIZE, kernel_size=4, stride=4)
            self.encoder = _Encoder()

        def forward(self, input_values: Any, output_hidden_states: bool = False) -> Any:
            hidden = self.feature_extractor(input_values.unsqueeze(1)).transpose(1, 2)
            if not self.config.do_stable_layer_norm:
                hidden = self.encoder.layer_norm(hidden)
            states = []
            for layer in self.encoder.layers:
                states.append(hidden)
                hidden = layer(hidden)
            if self.config.do_stable_layer_norm:
                hidden = self.encoder.layer_norm(hidden)
            states.append(hidden)
            return SimpleNamespace(
                last_hidden_state=hidden,
                hidden_states=tuple(states) if output_hidden_states else None,
            )

    torch_mod.manual_seed(1234)
    model: Any = _TinyWav2Vec2()
    with torch_mod.no_grad():
        for param in model.parameters():
            param.copy_(param + 0.1 * torch_mod.randn_like(param))
    return model.eval()


def _patch_legacy_torch_onnx_export(monkeypatch: pytest.MonkeyPatch, torch_mod: Any) -> None:
    """Adapts PyTorch <2.5 ``torch.onnx.export`` while requiring explicit ``dynamo=False``."""
    if "dynamo" in inspect.signature(torch_mod.onnx.export).parameters:
        return
    real_onnx_export = torch_mod.onnx.export

    def _legacy_onnx_export(*args: Any, dynamo: bool, **kwargs: Any) -> Any:
        assert dynamo is False
        return real_onnx_export(*args, **kwargs)

    monkeypatch.setattr(torch_mod.onnx, "export", _legacy_onnx_export)


@pytest.mark.parametrize("stable_layer_norm", [True, False], ids=["stable-ln", "post-ln"])
@pytest.mark.parametrize("policy_text", _PARITY_POLICIES)
def test_real_torch_onnx_export_matches_untruncated_reference(
    exporter: _ExporterModule,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    policy_text: str,
    stable_layer_norm: bool,
) -> None:
    torch_mod = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    policy = parse_layer_selection_policy(policy_text)
    model = _build_tiny_wav2vec2_like_encoder(torch_mod, stable_layer_norm=stable_layer_norm)
    assert len(model.encoder.layers) == _PARITY_NUM_LAYERS

    generator = torch_mod.Generator().manual_seed(7)
    waveform = torch_mod.randn(1, _PARITY_RUN_SAMPLES, generator=generator)
    with torch_mod.no_grad():
        reference_outputs = model(input_values=waveform, output_hidden_states=True)
    reference = extract_selected_hidden_state(
        outputs=reference_outputs,
        policy=policy,
        normalize=lambda tensor: np.ascontiguousarray(
            cast(Any, tensor).detach().cpu().numpy()[0], dtype=np.float32
        ),
    )

    verified = SimpleNamespace(
        model=model,
        model_id=DEFAULT_REPO,
        revision=DEFAULT_REVISION,
        file_digests=PINNED_DIGESTS,
    )
    monkeypatch.setattr(
        exporter, "load_verified_encoder", lambda *_a, **_k: verified, raising=False
    )
    monkeypatch.setattr(exporter, "DUMMY_TRACE_SAMPLES", _PARITY_TRACE_SAMPLES, raising=False)
    _patch_legacy_torch_onnx_export(monkeypatch, torch_mod)

    fp32_path = tmp_path / "tiny-fp32.onnx"
    exporter._load_and_export_fp32_onnx(  # type: ignore[attr-defined]
        torch_mod=torch_mod,
        cache_dir=tmp_path / "cache",
        pinned_digests=PINNED_DIGESTS,
        fp32_path=fp32_path,
        local_files_only=True,
        layer_policy=policy,
    )

    expected_layers = (
        max(policy.indices) if policy_text in _PARITY_TRUNCATING_POLICIES else _PARITY_NUM_LAYERS
    )
    assert len(model.encoder.layers) == expected_layers

    session = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    (ort_out,) = session.run(None, {"input_values": waveform.numpy()})
    assert ort_out.shape == (1, *reference.shape)
    assert np.allclose(ort_out[0], reference, atol=1e-4, rtol=1e-4)


def test_real_torch_public_export_medium_onnx_quantizes_validates_and_publishes(
    exporter: _ExporterModule,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    torch_mod = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxruntime.quantization")
    pytest.importorskip("transformers")

    policy_text = "1:3"
    policy = parse_layer_selection_policy(policy_text)
    model = _build_tiny_wav2vec2_like_encoder(torch_mod, stable_layer_norm=True)
    assert len(model.encoder.layers) == _PARITY_NUM_LAYERS

    generator = torch_mod.Generator().manual_seed(7)
    waveform = torch_mod.randn(1, _PARITY_RUN_SAMPLES, generator=generator)
    with torch_mod.no_grad():
        reference_outputs = model(input_values=waveform, output_hidden_states=True)
    reference = extract_selected_hidden_state(
        outputs=reference_outputs,
        policy=policy,
        normalize=lambda tensor: np.ascontiguousarray(
            cast(Any, tensor).detach().cpu().numpy()[0], dtype=np.float32
        ),
    )

    verified = SimpleNamespace(
        model=model,
        model_id=DEFAULT_REPO,
        revision=DEFAULT_REVISION,
        file_digests=PINNED_DIGESTS,
    )
    monkeypatch.setattr(
        exporter, "load_verified_encoder", lambda *_a, **_k: verified, raising=False
    )
    monkeypatch.setattr(exporter, "DUMMY_TRACE_SAMPLES", _PARITY_TRACE_SAMPLES, raising=False)
    monkeypatch.setattr(exporter, "XLSR_HIDDEN_SIZE", _PARITY_HIDDEN_SIZE, raising=False)
    monkeypatch.setattr(exporter, "MAX_CHUNK_SAMPLES", _PARITY_RUN_SAMPLES, raising=False)
    _patch_legacy_torch_onnx_export(monkeypatch, torch_mod)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    record = exporter.export_medium_onnx(cache_dir, out_dir, layer_policy=policy_text)

    assert len(model.encoder.layers) == max(policy.indices)
    assert record["layer_policy"] == policy.policy_id

    published_onnx = out_dir / exporter.ONNX_FILENAME
    published_record = out_dir / exporter.RECORD_FILENAME
    assert sorted(p.name for p in out_dir.iterdir()) == [
        exporter.RECORD_FILENAME,
        exporter.ONNX_FILENAME,
    ]
    assert json.loads(published_record.read_text(encoding="utf-8")) == record
    assert record["onnx_sha256"] == hashlib.sha256(published_onnx.read_bytes()).hexdigest()

    session = ort.InferenceSession(str(published_onnx), providers=["CPUExecutionProvider"])
    (ort_out,) = session.run(None, {"input_values": waveform.numpy()})
    assert ort_out.dtype == np.float32
    assert ort_out.shape == (1, *reference.shape)
    assert np.all(np.isfinite(ort_out))
    mean_abs_err = float(np.mean(np.abs(ort_out[0] - reference)))
    assert mean_abs_err < 2e-2
    flat_ort = ort_out[0].reshape(-1)
    flat_ref = reference.reshape(-1)
    cosine_sim = float(
        np.dot(flat_ort, flat_ref) / (np.linalg.norm(flat_ort) * np.linalg.norm(flat_ref))
    )
    assert cosine_sim > 0.999
    last_reference = np.ascontiguousarray(
        cast(Any, reference_outputs.last_hidden_state).detach().cpu().numpy()[0], dtype=np.float32
    )
    assert mean_abs_err < float(np.mean(np.abs(ort_out[0] - last_reference))) / 5.0


def _write_wav(path: Path, samples: NDArray[np.float32]) -> Path:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, CANONICAL_SAMPLE_RATE, subtype="FLOAT")
    return path


def _noise(seed: int, seconds: float = 0.5) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    return rng.uniform(-0.5, 0.5, int(seconds * CANONICAL_SAMPLE_RATE)).astype(np.float32)


def _write_manifest(path: Path, rows: Sequence[Mapping[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _calibration_fixture(root: Path, *, count: int = 4) -> Path:
    rows: list[dict[str, object]] = []
    for idx in range(count):
        corpus = "alpha" if idx % 2 == 0 else "beta"
        _write_wav(root / "audio" / f"cal-{idx}.wav", _noise(100 + idx))
        rows.append(
            {"sample_id": f"cal-{idx}", "corpus": corpus, "audio_path": f"audio/cal-{idx}.wav"}
        )
    return _write_manifest(root / "calibration.jsonl", rows)


def _canonical_sha256(samples: NDArray[np.float32]) -> str:
    return hashlib.sha256(np.ascontiguousarray(samples, dtype="<f4").tobytes()).hexdigest()


def test_static_export_composes_with_layer_policy_and_records_calibration(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    harness = _FakeExportHarness(encoder_factory=lambda: _SyntheticStableLayerNormEncoder(24))
    _install_fake_stack(monkeypatch, exporter, harness)
    manifest = _calibration_fixture(tmp_path / "data")
    dev = _write_manifest(
        tmp_path / "data" / "dev.jsonl",
        [{"sample_id": "dev-0", "audio_path": str(_write_wav(tmp_path / "dev-0.wav", _noise(7)))}],
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    code = exporter.main(
        [
            "--cache-dir", str(cache_dir),
            "--out", str(out_dir),
            "--layer-policy", "12",
            "--quantization-mode", "static",
            "--calibration-manifest", str(manifest),
            "--forbid-manifests", str(dev),
            "--calibration-method", "percentile",
        ]
    )  # fmt: skip

    assert code == 0
    assert harness.quantize_calls == []
    (call,) = harness.static_quantize_calls
    assert harness.opset_conversions == [(str(call["model_input"]), 21)]
    assert call == {
        "model_input": call["model_input"],
        "model_output": call["model_output"],
        "quant_format": "QDQ_ENUM",
        "activation_type": "QUInt16_ENUM",
        "weight_type": "QInt8_ENUM",
        "per_channel": True,
        "reduce_range": False,
        "op_types_to_quantize": list(exporter.QUANTIZE_OP_TYPES),
        "calibrate_method": "Percentile_ENUM",
        "use_external_data_format": False,
    }

    (encoder,) = harness.encoders
    assert len(cast(_SyntheticStableLayerNormEncoder, encoder).encoder.layers) == 12

    assert len(harness.calibration_feeds) == 4
    expected_pairs = []
    for idx, feed in enumerate(harness.calibration_feeds):
        assert set(feed) == {"input_values"}
        arr = feed["input_values"]
        wav = _noise(100 + idx)
        assert arr.dtype == np.float32 and arr.shape == (1, wav.size)
        np.testing.assert_allclose(
            arr[0], (wav - wav.mean()) / (wav.std() + 1e-7), rtol=1e-5, atol=1e-5
        )
        expected_pairs.append([f"cal-{idx}", _canonical_sha256(wav)])
    expected_digest = hashlib.sha256(
        json.dumps(sorted(expected_pairs), separators=(",", ":")).encode()
    ).hexdigest()

    record = json.loads((out_dir / "export-record.json").read_text(encoding="utf-8"))
    assert record["opset_version"] == 21
    assert record["layer_policy"] == parse_layer_selection_policy("12").policy_id
    assert record["quantization_options"] == {
        "activation_type": "QUInt16",
        "calibration_clip_count": 4,
        "calibration_digest": expected_digest,
        "calibration_method": "percentile",
        "op_types_to_quantize": list(exporter.QUANTIZE_OP_TYPES),
        "per_channel": True,
        "quant_format": "QDQ",
        "quantization_mode": "static",
        "reduce_range": False,
        "use_external_data_format": False,
        "weight_type": "QInt8",
    }
    exporter.validate_export_record(record)


@pytest.mark.parametrize("overlap", ["sample_id", "audio"])
def test_static_export_refuses_calibration_leak_into_held_out_manifest(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    overlap: str,
) -> None:
    harness = _FakeExportHarness()
    _install_fake_stack(monkeypatch, exporter, harness)
    manifest = _calibration_fixture(tmp_path / "data")
    if overlap == "sample_id":
        held_out = {
            "sample_id": "cal-2",
            "audio_path": str(_write_wav(tmp_path / "t.wav", _noise(9))),
        }
    else:
        # Same audio content as cal-1 under a different id and file name.
        held_out = {
            "clip_id": "test-77",
            "audio_path": str(_write_wav(tmp_path / "t.wav", _noise(101))),
        }
    clean = _write_manifest(tmp_path / "dev.jsonl", [{"sample_id": "dev-0"}])
    leaky = _write_manifest(tmp_path / "test.jsonl", [held_out])
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    with pytest.raises(exporter.ExportError, match="Calibration leak"):
        exporter.export_medium_onnx(
            cache_dir,
            out_dir,
            quantization_mode="static",
            calibration_manifest=manifest,
            forbid_manifests=(clean, leaky),
        )

    assert harness.loader_calls == []
    assert not out_dir.exists()


def test_calibration_digest_tracks_single_sample_and_membership_changes(
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    manifest = _calibration_fixture(tmp_path / "data")
    baseline = exporter.load_calibration_set(manifest)
    assert baseline.digest == exporter.load_calibration_set(manifest).digest
    assert len(baseline.digest) == 64 and baseline.digest == baseline.digest.lower()

    tweaked = _noise(102)
    tweaked[100] += np.float32(0.125)
    _write_wav(tmp_path / "data" / "audio" / "cal-2.wav", tweaked)
    changed_audio = exporter.load_calibration_set(manifest)
    assert changed_audio.digest != baseline.digest

    fewer = exporter.load_calibration_set(manifest, max_clips=3)
    assert len(fewer.clips) == 3
    assert fewer.digest != changed_audio.digest


def test_calibration_sampling_is_stratified_and_deterministic(
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    rows = [
        {"sample_id": f"{corpus}-{idx:02d}", "corpus": corpus, "audio_path": "x.wav"}
        for corpus, size in (("alpha", 30), ("beta", 10))
        for idx in range(size)
    ]
    reader = cast(Any, exporter)
    parsed = reader._read_manifest_rows(
        _write_manifest(tmp_path / "m.jsonl", rows), require_audio_path=True
    )
    first = reader.select_calibration_rows(parsed, max_clips=8, seed=5)
    again = reader.select_calibration_rows(list(reversed(parsed)), max_clips=8, seed=5)
    assert [r.sample_id for r in first] == [r.sample_id for r in again]
    assert sum(r.corpus == "alpha" for r in first) == 6
    assert sum(r.corpus == "beta" for r in first) == 2
    assert len(reader.select_calibration_rows(parsed, max_clips=100, seed=5)) == 40


def test_static_mode_requires_calibration_manifest_and_dynamic_rejects_it(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    harness = _FakeExportHarness()
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    with pytest.raises(exporter.ExportError, match="--calibration-manifest is required"):
        exporter.export_medium_onnx(cache_dir, tmp_path / "out", quantization_mode="static")
    with pytest.raises(exporter.ExportError, match="apply only to --quantization-mode static"):
        exporter.export_medium_onnx(
            cache_dir, tmp_path / "out", calibration_manifest=tmp_path / "m.jsonl"
        )
    assert harness.loader_calls == []


def _static_record(
    exporter: _ExporterModule, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, object]:
    harness = _FakeExportHarness()
    _install_fake_stack(monkeypatch, exporter, harness)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    return exporter.export_medium_onnx(
        cache_dir,
        tmp_path / "out",
        quantization_mode="static",
        calibration_manifest=_calibration_fixture(tmp_path / "data"),
    )


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("calibration_digest", "ABC"),
        ("calibration_digest", "0" * 63),
        ("calibration_clip_count", 0),
        ("calibration_clip_count", True),
        ("calibration_method", "kl"),
        ("quant_format", "QOperator"),
        ("activation_type", "QInt8"),
        ("activation_type", "QUInt8"),
        ("per_channel", False),
        ("quantization_mode", "dynamic"),
        ("unexpected", 1),
    ],
)
def test_validate_export_record_rejects_malformed_static_quantization_options(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
    field_name: str,
    bad_value: object,
) -> None:
    record = _static_record(exporter, tmp_path, monkeypatch)
    exporter.validate_export_record(record)
    broken = json.loads(json.dumps(record))
    broken["quantization_options"][field_name] = bad_value

    with pytest.raises(exporter.ExportError, match="quantization_options"):
        exporter.validate_export_record(broken)


def test_validate_export_record_ties_opset_version_to_quantization_mode(
    monkeypatch: pytest.MonkeyPatch,
    exporter: _ExporterModule,
    tmp_path: Path,
) -> None:
    (tmp_path / "static").mkdir()
    static_record = _static_record(exporter, tmp_path / "static", monkeypatch)
    assert static_record["opset_version"] == 21
    with pytest.raises(exporter.ExportError, match="opset_version; expected 21"):
        exporter.validate_export_record({**static_record, "opset_version": 17})

    _install_fake_stack(monkeypatch, exporter, _FakeExportHarness())
    cache_dir = tmp_path / "dynamic" / "cache"
    cache_dir.mkdir(parents=True)
    dynamic_record = exporter.export_medium_onnx(cache_dir, tmp_path / "dynamic" / "out")
    assert dynamic_record["opset_version"] == 17
    with pytest.raises(exporter.ExportError, match="opset_version; expected 17"):
        exporter.validate_export_record({**dynamic_record, "opset_version": 21})


def test_real_torch_static_qdq_export_quantizes_validates_and_publishes(
    exporter: _ExporterModule,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    torch_mod = pytest.importorskip("torch")
    onnx_mod = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxruntime.quantization")
    pytest.importorskip("transformers")

    model = _build_tiny_wav2vec2_like_encoder(torch_mod, stable_layer_norm=True)
    verified = SimpleNamespace(
        model=model,
        model_id=DEFAULT_REPO,
        revision=DEFAULT_REVISION,
        file_digests=PINNED_DIGESTS,
    )
    monkeypatch.setattr(
        exporter, "load_verified_encoder", lambda *_a, **_k: verified, raising=False
    )
    monkeypatch.setattr(exporter, "DUMMY_TRACE_SAMPLES", _PARITY_TRACE_SAMPLES, raising=False)
    monkeypatch.setattr(exporter, "XLSR_HIDDEN_SIZE", _PARITY_HIDDEN_SIZE, raising=False)
    monkeypatch.setattr(exporter, "MAX_CHUNK_SAMPLES", _PARITY_RUN_SAMPLES, raising=False)
    _patch_legacy_torch_onnx_export(monkeypatch, torch_mod)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    out_dir = tmp_path / "out"

    record = exporter.export_medium_onnx(
        cache_dir,
        out_dir,
        layer_policy="1:3",
        quantization_mode="static",
        calibration_manifest=_calibration_fixture(tmp_path / "data"),
    )

    quant_opts = cast(Mapping[str, object], record["quantization_options"])
    assert quant_opts["quant_format"] == "QDQ"
    assert quant_opts["activation_type"] == "QUInt16"
    assert quant_opts["weight_type"] == "QInt8"
    assert quant_opts["calibration_clip_count"] == 4
    assert record["opset_version"] == 21

    published_onnx = out_dir / exporter.ONNX_FILENAME
    proto = onnx_mod.load(str(published_onnx))
    exporter.validate_graph_policy(proto)
    onnx_mod.checker.check_model(proto)
    assert {(o.domain, o.version) for o in proto.opset_import} == {("", 21)}
    assert all(node.domain == "" for node in proto.graph.node)
    initializers = {init.name: init for init in proto.graph.initializer}
    quantize_nodes = [n for n in proto.graph.node if n.op_type == "QuantizeLinear"]
    dequantize_nodes = [n for n in proto.graph.node if n.op_type == "DequantizeLinear"]
    assert quantize_nodes and dequantize_nodes
    uint16, int8 = onnx_mod.TensorProto.UINT16, onnx_mod.TensorProto.INT8
    assert {initializers[n.input[2]].data_type for n in quantize_nodes} == {uint16}
    weight_dq = [
        n
        for n in dequantize_nodes
        if n.input[0] in initializers and initializers[n.input[0]].data_type == int8
    ]
    assert weight_dq, "expected int8 weight DequantizeLinear nodes"
    assert all(len(initializers[n.input[1]].dims) == 1 for n in weight_dq)
    assert {
        initializers[n.input[0]].data_type for n in dequantize_nodes if n.input[0] in initializers
    } <= {uint16, int8}

    session = ort.InferenceSession(str(published_onnx), providers=["CPUExecutionProvider"])
    waveform = _noise(5).reshape(1, -1)
    (ort_out,) = session.run(None, {"input_values": waveform})
    assert ort_out.dtype == np.float32
    assert ort_out.shape[0] == 1 and ort_out.shape[2] == _PARITY_HIDDEN_SIZE
    assert np.all(np.isfinite(ort_out))
    assert sorted(p.name for p in out_dir.iterdir()) == [
        exporter.RECORD_FILENAME,
        exporter.ONNX_FILENAME,
    ]
    exporter.validate_export_record(
        json.loads((out_dir / exporter.RECORD_FILENAME).read_text(encoding="utf-8"))
    )
