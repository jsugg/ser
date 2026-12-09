#!/usr/bin/env python3
"""Exports the pinned XLS-R 300M encoder to a self-contained Int8 ONNX graph (ADR 0009).

Dynamic Int8 is the default; ``--quantization-mode static`` emits a calibrated Static QDQ graph
(A16W8: QUInt16 activations, per-channel QInt8 weights, ONNX opset 21).
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import errno
import gc
import hashlib
import importlib
import importlib.metadata as importlib_metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Final, Protocol, cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("ser") is None and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ser._internal.config.schema import default_profile_model_id  # noqa: E402
from ser._internal.repr.hf_xlsr import (  # noqa: E402
    PINNED_FILE_SHA256,
    load_verified_encoder,
)
from ser._internal.repr.layer_selection import (  # noqa: E402
    LayerSelectionPolicy,
    parse_layer_selection_policy,
)
from ser._internal.runtime.onnx_runtime import import_onnxruntime  # noqa: E402
from ser._internal.utils.audio_utils import (  # noqa: E402
    CANONICAL_SAMPLE_RATE,
    to_canonical_audio,
)

DEFAULT_SOURCE_REPO: Final[str] = "facebook/wav2vec2-xls-r-300m"
DEFAULT_SOURCE_REVISION: Final[str] = "13c621bf60edceade45b15915ef17bfbe73e4979"
DEFAULT_SOURCE_ID: Final[str] = f"{DEFAULT_SOURCE_REPO}@{DEFAULT_SOURCE_REVISION}"

ONNX_FILENAME: Final[str] = "medium-xlsr-int8.onnx"
RECORD_FILENAME: Final[str] = "export-record.json"
RECORD_SCHEMA: Final[str] = "ser.medium.onnx-export-record/v1"
RUNTIME_KIND: Final[str] = "onnx-int8"

ONNX_INPUT_NAME: Final[str] = "input_values"
ONNX_OUTPUT_NAME: Final[str] = "last_hidden_state"
XLSR_HIDDEN_SIZE: Final[int] = 1024
DEFAULT_CONV_MIN_SAMPLES: Final[int] = 400
MAX_CHUNK_SECONDS: Final[int] = 10
MAX_CHUNK_SAMPLES: Final[int] = MAX_CHUNK_SECONDS * CANONICAL_SAMPLE_RATE
DUMMY_TRACE_SAMPLES: Final[int] = 2 * CANONICAL_SAMPLE_RATE

OPSET_VERSION: Final[int] = 17
DO_CONSTANT_FOLDING: Final[bool] = True
DYNAMO_EXPORT: Final[bool] = False
QUANTIZE_OP_TYPES: Final[tuple[str, ...]] = ("MatMul", "Gemm")
QUANTIZE_WEIGHT_TYPE: Final[str] = "QInt8"
QUANTIZE_PER_CHANNEL: Final[bool] = False
QUANTIZE_REDUCE_RANGE: Final[bool] = False
QUANTIZE_EXTERNAL_DATA: Final[bool] = False

QUANTIZATION_MODES: Final[tuple[str, ...]] = ("dynamic", "static")
CALIBRATION_METHODS: Final[tuple[str, ...]] = ("minmax", "percentile", "entropy")
STATIC_QUANT_FORMAT: Final[str] = "QDQ"
STATIC_ACTIVATION_TYPE: Final[str] = "QUInt16"
# 16-bit QuantizeLinear/DequantizeLinear are standard-domain only from opset 21.
STATIC_OPSET_VERSION: Final[int] = 21
STATIC_PER_CHANNEL: Final[bool] = True
DEFAULT_CALIBRATION_MAX_CLIPS: Final[int] = 320
DEFAULT_CALIBRATION_SEED: Final[int] = 20261209
CALIBRATION_FEATURE_VERSION: Final[int] = 1
_CALIBRATE_METHOD_ATTRS: Final[Mapping[str, str]] = {
    "minmax": "MinMax",
    "percentile": "Percentile",
    "entropy": "Entropy",
}

VALIDATION_INTRA_THREADS: Final[int] = 2
VALIDATION_INTER_THREADS: Final[int] = 1

_EXTERNAL_DATA_LOCATION: Final[int] = 1
_LINUX_RENAME_EXCHANGE: Final[int] = 2
_DARWIN_RENAME_SWAP: Final[int] = 2
_READ_BUFFER_BYTES: Final[int] = 65_536
_STANDARD_ONNX_DOMAINS: Final[frozenset[str]] = frozenset({"", "ai.onnx"})
_UNSUPPORTED_EXCHANGE_ERRNOS: Final[frozenset[int]] = frozenset(
    {
        errno.EINVAL,
        errno.ENOSYS,
        errno.EOPNOTSUPP,
        errno.ENOTSUP,
        errno.EXDEV,
    }
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_SOURCE_FILES: Final[tuple[str, ...]] = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
)
_EXPORTER_VERSION_KEYS: Final[tuple[str, ...]] = (
    "numpy",
    "onnx",
    "onnxruntime",
    "python",
    "torch",
    "transformers",
)


class ExportError(RuntimeError):
    """Raised when the ONNX export, quantisation, validation, or publication fails."""


class _HiddenStateOutput(Protocol):
    @property
    def last_hidden_state(self) -> object: ...


class _EncoderCallable(Protocol):
    def __call__(self, *, input_values: object) -> _HiddenStateOutput: ...


class _AllHiddenStatesOutput(Protocol):
    @property
    def hidden_states(self) -> Sequence[object]: ...


class _AllHiddenStatesEncoderCallable(Protocol):
    def __call__(
        self, *, input_values: object, output_hidden_states: bool
    ) -> _AllHiddenStatesOutput: ...


@dataclass(frozen=True)
class _ExporterModules:
    torch: ModuleType
    transformers: ModuleType
    onnx: ModuleType
    onnxruntime: ModuleType
    ort_quantization: ModuleType


def _module_version(module: ModuleType, package_name: str) -> str:
    raw = getattr(module, "__version__", None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError as err:
        raise ExportError(f"Cannot determine installed version of {package_name!r}.") from err


def _load_exporter_modules() -> _ExporterModules:
    loaded: dict[str, ModuleType] = {}
    missing: list[str] = []
    for module_name in (
        "torch",
        "transformers",
        "onnx",
        "onnxruntime",
        "onnxruntime.quantization",
    ):
        try:
            if module_name.startswith("onnxruntime"):
                loaded[module_name] = import_onnxruntime(module_name)
            else:
                loaded[module_name] = importlib.import_module(module_name)
        except ModuleNotFoundError:
            missing.append(module_name)
    if missing:
        names = ", ".join(missing)
        raise ExportError(
            f"Missing exporter dependencies: {names}. "
            "Run in a dedicated export environment with torch, transformers, onnx, and onnxruntime."
        )
    return _ExporterModules(
        torch=loaded["torch"],
        transformers=loaded["transformers"],
        onnx=loaded["onnx"],
        onnxruntime=loaded["onnxruntime"],
        ort_quantization=loaded["onnxruntime.quantization"],
    )


def _optional_proto_field(obj: object, field: str) -> object | None:
    has_field = getattr(obj, "HasField", None)
    if callable(has_field):
        try:
            if not has_field(field):
                return None
        except ValueError:
            return None
    return getattr(obj, field, None)


def _tensor_has_external_data(tensor: object) -> bool:
    data_location = getattr(tensor, "data_location", 0)
    if data_location == _EXTERNAL_DATA_LOCATION or data_location == "EXTERNAL":
        return True
    external_data = getattr(tensor, "external_data", None)
    return external_data is not None and len(external_data) > 0


def _check_tensor_not_external(tensor: object, location: str) -> None:
    if _tensor_has_external_data(tensor):
        tensor_name = getattr(tensor, "name", "") or "<unnamed>"
        raise ExportError(
            f"ONNX graph contains disallowed external tensor reference at {location} ({tensor_name!r})."
        )


def _check_sparse_tensor_not_external(sparse_tensor: object, location: str) -> None:
    values = _optional_proto_field(sparse_tensor, "values")
    if values is not None:
        _check_tensor_not_external(values, f"{location}.values")
    indices = _optional_proto_field(sparse_tensor, "indices")
    if indices is not None:
        _check_tensor_not_external(indices, f"{location}.indices")


def _scan_attributes_for_external_data(attributes: Sequence[object], scope: str) -> None:
    for attr_idx, attr in enumerate(attributes):
        attr_name = getattr(attr, "name", "") or f"attr[{attr_idx}]"
        attr_scope = f"{scope}.{attr_name}"

        single_tensor = _optional_proto_field(attr, "t")
        if single_tensor is not None:
            _check_tensor_not_external(single_tensor, f"{attr_scope}.t")

        for tensor_idx, tensor in enumerate(getattr(attr, "tensors", ()) or ()):
            _check_tensor_not_external(tensor, f"{attr_scope}.tensors[{tensor_idx}]")

        single_sparse = _optional_proto_field(attr, "sparse_tensor")
        if single_sparse is not None:
            _check_sparse_tensor_not_external(single_sparse, f"{attr_scope}.sparse_tensor")

        for sparse_idx, sparse in enumerate(getattr(attr, "sparse_tensors", ()) or ()):
            _check_sparse_tensor_not_external(sparse, f"{attr_scope}.sparse_tensors[{sparse_idx}]")

        single_graph = _optional_proto_field(attr, "g")
        if single_graph is not None:
            _scan_graph_for_external_data(single_graph, f"{attr_scope}.g")

        for graph_idx, subgraph in enumerate(getattr(attr, "graphs", ()) or ()):
            _scan_graph_for_external_data(subgraph, f"{attr_scope}.graphs[{graph_idx}]")


def _scan_nodes_for_external_data(nodes: Sequence[object], scope: str) -> None:
    for node_idx, node in enumerate(nodes):
        op_type = getattr(node, "op_type", "") or "Node"
        node_name = getattr(node, "name", "") or str(node_idx)
        node_scope = f"{scope}.node[{node_name}:{op_type}]"
        attributes = getattr(node, "attribute", ()) or ()
        _scan_attributes_for_external_data(attributes, node_scope)


def _scan_graph_for_external_data(graph: object, scope: str) -> None:
    for init_idx, tensor in enumerate(getattr(graph, "initializer", ()) or ()):
        _check_tensor_not_external(tensor, f"{scope}.initializer[{init_idx}]")
    for sparse_idx, sparse in enumerate(getattr(graph, "sparse_initializer", ()) or ()):
        _check_sparse_tensor_not_external(sparse, f"{scope}.sparse_initializer[{sparse_idx}]")
    nodes = getattr(graph, "node", ()) or ()
    _scan_nodes_for_external_data(nodes, scope)


def validate_no_external_data(model_proto: object) -> None:
    """Refuses any external tensor reference across graphs, subgraphs, functions, and training_info."""
    graph = _optional_proto_field(model_proto, "graph")
    if graph is None:
        raise ExportError("ONNX model is missing its root graph.")
    _scan_graph_for_external_data(graph, "graph")

    for ti_idx, ti_proto in enumerate(getattr(model_proto, "training_info", ()) or ()):
        ti_scope = f"training_info[{ti_idx}]"
        init_graph = _optional_proto_field(ti_proto, "initialization")
        if init_graph is not None:
            _scan_graph_for_external_data(init_graph, f"{ti_scope}.initialization")
        algo_graph = _optional_proto_field(ti_proto, "algorithm")
        if algo_graph is not None:
            _scan_graph_for_external_data(algo_graph, f"{ti_scope}.algorithm")

    for fn_idx, fn_proto in enumerate(getattr(model_proto, "functions", ()) or ()):
        fn_name = getattr(fn_proto, "name", "") or str(fn_idx)
        fn_scope = f"functions[{fn_name}]"
        fn_attrs = getattr(fn_proto, "attribute_proto", ()) or ()
        _scan_attributes_for_external_data(fn_attrs, fn_scope)
        fn_nodes = getattr(fn_proto, "node", ()) or ()
        _scan_nodes_for_external_data(fn_nodes, fn_scope)


def _check_opset_imports(opsets: Sequence[object], scope: str) -> None:
    for opset in opsets:
        domain = getattr(opset, "domain", "") or ""
        if domain not in _STANDARD_ONNX_DOMAINS:
            raise ExportError(f"ONNX {scope} declares disallowed custom opset domain {domain!r}.")


def _scan_attributes_domains(attributes: Sequence[object], scope: str) -> None:
    for attr_idx, attr in enumerate(attributes):
        attr_name = getattr(attr, "name", "") or f"attr[{attr_idx}]"
        attr_scope = f"{scope}.{attr_name}"
        sub = _optional_proto_field(attr, "g")
        if sub is not None:
            _scan_graph_domains(sub, f"{attr_scope}.g")
        for graph_idx, subgraph in enumerate(getattr(attr, "graphs", ()) or ()):
            _scan_graph_domains(subgraph, f"{attr_scope}.graphs[{graph_idx}]")


def _scan_nodes_domains(nodes: Sequence[object], scope: str) -> None:
    for node_idx, node in enumerate(nodes):
        op_type = getattr(node, "op_type", "<unknown>") or "<unknown>"
        node_name = getattr(node, "name", "") or str(node_idx)
        domain = getattr(node, "domain", "") or ""
        if domain not in _STANDARD_ONNX_DOMAINS:
            raise ExportError(
                f"ONNX node {op_type!r} at {scope}.node[{node_name}] uses disallowed custom operator domain {domain!r}."
            )
        _scan_attributes_domains(
            getattr(node, "attribute", ()) or (),
            f"{scope}.node[{node_name}:{op_type}]",
        )


def _scan_graph_domains(graph: object, scope: str) -> None:
    _scan_nodes_domains(getattr(graph, "node", ()) or (), scope)


def _validate_standard_domains(model_proto: object) -> None:
    _check_opset_imports(getattr(model_proto, "opset_import", ()) or (), "model")

    root_graph = _optional_proto_field(model_proto, "graph")
    if root_graph is None:
        raise ExportError("ONNX model is missing its root graph.")
    _scan_graph_domains(root_graph, "graph")

    for ti_idx, ti_proto in enumerate(getattr(model_proto, "training_info", ()) or ()):
        ti_scope = f"training_info[{ti_idx}]"
        init_graph = _optional_proto_field(ti_proto, "initialization")
        if init_graph is not None:
            _scan_graph_domains(init_graph, f"{ti_scope}.initialization")
        algo_graph = _optional_proto_field(ti_proto, "algorithm")
        if algo_graph is not None:
            _scan_graph_domains(algo_graph, f"{ti_scope}.algorithm")

    for fn_idx, fn_proto in enumerate(getattr(model_proto, "functions", ()) or ()):
        fn_name = getattr(fn_proto, "name", "") or str(fn_idx)
        fn_scope = f"functions[{fn_name}]"
        domain = getattr(fn_proto, "domain", "") or ""
        if domain not in _STANDARD_ONNX_DOMAINS:
            raise ExportError(f"ONNX {fn_scope} declares disallowed custom domain {domain!r}.")
        _check_opset_imports(getattr(fn_proto, "opset_import", ()) or (), fn_scope)
        _scan_attributes_domains(
            getattr(fn_proto, "attribute_proto", ()) or (),
            f"{fn_scope}.attribute_proto",
        )
        _scan_nodes_domains(getattr(fn_proto, "node", ()) or (), fn_scope)


def validate_graph_policy(model_proto: object) -> None:
    """Enforces embedded tensors, standard ONNX domains, and inference-only graph structure."""
    validate_no_external_data(model_proto)
    _validate_standard_domains(model_proto)
    training_info = getattr(model_proto, "training_info", ()) or ()
    if len(training_info) > 0:
        raise ExportError(
            "ONNX graph contains disallowed training_info metadata for an inference-only artifact."
        )


def _read_regular_file_once(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as err:
        raise ExportError(f"Could not open exported ONNX file {path.name}: {err}") from err
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ExportError(f"{path.name} is not a regular file.")
        if info.st_size <= 0:
            raise ExportError(f"{path.name} is empty.")
    except BaseException:
        os.close(descriptor)
        raise

    with open(descriptor, "rb", buffering=_READ_BUFFER_BYTES) as stream:
        raw_bytes = stream.read(info.st_size)
        if len(raw_bytes) < info.st_size:
            raise ExportError(f"{path.name} became shorter while being read.")
        if stream.read(1):
            raise ExportError(f"{path.name} grew while being read.")
    return raw_bytes


def _conv_min_samples(config: object) -> int:
    kernels = getattr(config, "conv_kernel", None)
    strides = getattr(config, "conv_stride", None)
    if (
        isinstance(kernels, Sequence)
        and isinstance(strides, Sequence)
        and len(kernels) == len(strides)
        and len(kernels) > 0
        and all(type(k) is int and k > 0 for k in kernels)
        and all(type(s) is int and s > 0 for s in strides)
    ):
        minimum = 1
        for kernel, stride in reversed(tuple(zip(kernels, strides, strict=True))):
            minimum = (minimum - 1) * int(stride) + int(kernel)
        return minimum
    return DEFAULT_CONV_MIN_SAMPLES


def _normalized_probe_waveform(num_samples: int) -> NDArray[np.float32]:
    phase = np.linspace(0.0, 8.0 * np.pi, num_samples, dtype=np.float64)
    signal = np.sin(phase) + 0.5 * np.cos(2.0 * phase)
    mean = float(np.mean(signal))
    variance = float(np.var(signal))
    normalized = (signal - mean) / np.sqrt(variance + 1e-7)
    return np.ascontiguousarray(normalized.reshape(1, num_samples), dtype=np.float32)


def _is_dynamic_dim(dim: object) -> bool:
    return dim is None or (isinstance(dim, str) and bool(dim.strip()))


def _validate_cpu_inference(
    ort_module: ModuleType,
    onnx_bytes: bytes,
    *,
    short_samples: int,
    chunk_samples: int,
) -> None:
    sess_options = ort_module.SessionOptions()
    sess_options.intra_op_num_threads = VALIDATION_INTRA_THREADS
    sess_options.inter_op_num_threads = VALIDATION_INTER_THREADS
    sess_options.enable_cpu_mem_arena = False
    sess_options.enable_mem_pattern = False

    try:
        session = ort_module.InferenceSession(
            onnx_bytes,
            sess_options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as err:
        raise ExportError(f"ONNX Runtime failed to load quantized graph on CPU: {err}") from err

    inputs = list(session.get_inputs())
    if len(inputs) != 1 or getattr(inputs[0], "name", None) != ONNX_INPUT_NAME:
        raise ExportError(f"ONNX graph must declare a single input named {ONNX_INPUT_NAME!r}.")
    in_type = getattr(inputs[0], "type", None)
    if in_type != "tensor(float)":
        raise ExportError(
            f"ONNX input {ONNX_INPUT_NAME!r} must have type 'tensor(float)', got {in_type!r}."
        )
    in_shape = list(getattr(inputs[0], "shape", ()))
    if len(in_shape) != 2 or in_shape[0] != 1 or not _is_dynamic_dim(in_shape[1]):
        raise ExportError(
            f"ONNX input {ONNX_INPUT_NAME!r} must have dynamic shape [1, samples], got {in_shape!r}."
        )

    outputs = list(session.get_outputs())
    if len(outputs) != 1 or getattr(outputs[0], "name", None) != ONNX_OUTPUT_NAME:
        raise ExportError(f"ONNX graph must declare a single output named {ONNX_OUTPUT_NAME!r}.")
    out_type = getattr(outputs[0], "type", None)
    if out_type != "tensor(float)":
        raise ExportError(
            f"ONNX output {ONNX_OUTPUT_NAME!r} must have type 'tensor(float)', got {out_type!r}."
        )
    out_shape = list(getattr(outputs[0], "shape", ()))
    if (
        len(out_shape) != 3
        or (out_shape[0] != 1 and not _is_dynamic_dim(out_shape[0]))
        or not _is_dynamic_dim(out_shape[1])
        or out_shape[2] != XLSR_HIDDEN_SIZE
    ):
        raise ExportError(
            f"ONNX output {ONNX_OUTPUT_NAME!r} must have shape [1, frames, {XLSR_HIDDEN_SIZE}], "
            f"got {out_shape!r}."
        )

    frame_counts: list[int] = []
    for sample_count in (short_samples, chunk_samples):
        probe = _normalized_probe_waveform(sample_count)
        try:
            result = session.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME: probe})
        except Exception as err:
            raise ExportError(
                f"ONNX CPU inference failed for input shape (1, {sample_count}): {err}"
            ) from err
        if len(result) != 1 or not isinstance(result[0], np.ndarray):
            raise ExportError("ONNX CPU inference did not return a single NumPy ndarray.")
        hidden = result[0]
        if hidden.dtype != np.float32:
            raise ExportError(f"ONNX output dtype must be float32, got {hidden.dtype}.")
        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[2] != XLSR_HIDDEN_SIZE:
            raise ExportError(
                f"ONNX output shape must be (1, frames, {XLSR_HIDDEN_SIZE}), got {hidden.shape}."
            )
        if hidden.shape[1] < 1:
            raise ExportError("ONNX CPU inference produced zero frames.")
        if not np.all(np.isfinite(hidden)):
            raise ExportError(
                f"ONNX CPU inference produced non-finite values for {sample_count} samples."
            )
        frame_counts.append(int(hidden.shape[1]))

    if frame_counts[1] <= frame_counts[0]:
        raise ExportError(
            "ONNX graph output frame axis did not scale with input sample length: "
            f"{frame_counts[0]} -> {frame_counts[1]}."
        )


def validate_export_record(record: Mapping[str, object]) -> None:
    """Validates the schema, types, digests, and locked export options of export-record.json."""
    expected_keys = {
        "export_options",
        "exporter_versions",
        "kind",
        "max_chunk_seconds",
        "onnx_filename",
        "onnx_sha256",
        "onnx_size_bytes",
        "opset_version",
        "quantization_options",
        "schema",
        "source_id",
        "source_sha256",
    }
    if set(record.keys()) - {"layer_policy"} != expected_keys:
        raise ExportError(
            f"Export record keys {sorted(record.keys())} do not match expected {sorted(expected_keys)}."
        )
    if record["schema"] != RECORD_SCHEMA:
        raise ExportError(f"Invalid export record schema: {record['schema']!r}.")
    if record["kind"] != RUNTIME_KIND:
        raise ExportError(f"Invalid export record kind: {record['kind']!r}.")
    if record["source_id"] != DEFAULT_SOURCE_ID:
        raise ExportError(f"Invalid export record source_id: {record['source_id']!r}.")
    if record["onnx_filename"] != ONNX_FILENAME:
        raise ExportError(f"Invalid export record onnx_filename: {record['onnx_filename']!r}.")

    onnx_sha256 = record["onnx_sha256"]
    if not isinstance(onnx_sha256, str) or _SHA256_RE.fullmatch(onnx_sha256) is None:
        raise ExportError("Invalid export record onnx_sha256 digest.")

    onnx_size_bytes = record["onnx_size_bytes"]
    if type(onnx_size_bytes) is not int or onnx_size_bytes <= 0:
        raise ExportError("Invalid export record onnx_size_bytes; expected positive int.")

    max_chunk_seconds = record["max_chunk_seconds"]
    if type(max_chunk_seconds) is not int or max_chunk_seconds != MAX_CHUNK_SECONDS:
        raise ExportError(f"Invalid export record max_chunk_seconds; expected {MAX_CHUNK_SECONDS}.")

    quant_opts = record["quantization_options"]
    is_static = isinstance(quant_opts, Mapping) and "quantization_mode" in quant_opts
    expected_opset = STATIC_OPSET_VERSION if is_static else OPSET_VERSION
    opset_version = record["opset_version"]
    if type(opset_version) is not int or opset_version != expected_opset:
        raise ExportError(f"Invalid export record opset_version; expected {expected_opset}.")

    source_sha256 = record["source_sha256"]
    pinned = PINNED_FILE_SHA256[(DEFAULT_SOURCE_REPO, DEFAULT_SOURCE_REVISION)]
    if not isinstance(source_sha256, Mapping) or set(source_sha256.keys()) != set(_SOURCE_FILES):
        raise ExportError("Invalid export record source_sha256 keys.")
    for filename in _SOURCE_FILES:
        digest = source_sha256[filename]
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            raise ExportError(f"Invalid source_sha256 digest for {filename!r}.")
        if digest != pinned[filename]:
            raise ExportError(f"source_sha256 for {filename!r} does not match ADR 0008 pin.")

    versions = record["exporter_versions"]
    if not isinstance(versions, Mapping) or set(versions.keys()) != set(_EXPORTER_VERSION_KEYS):
        raise ExportError("Invalid export record exporter_versions keys.")
    for pkg, ver in versions.items():
        if not isinstance(ver, str) or not ver.strip():
            raise ExportError(f"Invalid exporter version string for {pkg!r}.")

    if "layer_policy" in record:
        _validate_recorded_layer_policy(record["layer_policy"])

    if is_static:
        _validate_static_quantization_options(cast(Mapping[str, object], quant_opts))
    elif quant_opts != _dynamic_quantization_options():
        raise ExportError("Invalid export record quantization_options.")

    export_opts = record["export_options"]
    expected_export: dict[str, object] = {
        "do_constant_folding": DO_CONSTANT_FOLDING,
        "dynamic_axes": {
            ONNX_INPUT_NAME: {"1": "samples"},
            ONNX_OUTPUT_NAME: {"1": "frames"},
        },
        "dynamo": DYNAMO_EXPORT,
        "input_names": [ONNX_INPUT_NAME],
        "output_names": [ONNX_OUTPUT_NAME],
    }
    if export_opts != expected_export:
        raise ExportError("Invalid export record export_options.")


def _dynamic_quantization_options() -> dict[str, object]:
    return {
        "op_types_to_quantize": list(QUANTIZE_OP_TYPES),
        "per_channel": QUANTIZE_PER_CHANNEL,
        "reduce_range": QUANTIZE_REDUCE_RANGE,
        "use_external_data_format": QUANTIZE_EXTERNAL_DATA,
        "weight_type": QUANTIZE_WEIGHT_TYPE,
    }


def _static_quantization_options(
    *, calibration_method: str, calibration_clip_count: int, calibration_digest: str
) -> dict[str, object]:
    return {
        "activation_type": STATIC_ACTIVATION_TYPE,
        "calibration_clip_count": calibration_clip_count,
        "calibration_digest": calibration_digest,
        "calibration_method": calibration_method,
        "op_types_to_quantize": list(QUANTIZE_OP_TYPES),
        "per_channel": STATIC_PER_CHANNEL,
        "quant_format": STATIC_QUANT_FORMAT,
        "quantization_mode": "static",
        "reduce_range": QUANTIZE_REDUCE_RANGE,
        "use_external_data_format": QUANTIZE_EXTERNAL_DATA,
        "weight_type": QUANTIZE_WEIGHT_TYPE,
    }


def _validate_static_quantization_options(quant_opts: Mapping[str, object]) -> None:
    """Checks a Static A16W8 QDQ record; calibration fields are typed, everything else is locked."""
    if quant_opts.get("quantization_mode") != "static":
        raise ExportError("Invalid export record quantization_options.quantization_mode.")
    method = quant_opts.get("calibration_method")
    if not isinstance(method, str) or method not in CALIBRATION_METHODS:
        raise ExportError("Invalid export record quantization_options.calibration_method.")
    clip_count = quant_opts.get("calibration_clip_count")
    if type(clip_count) is not int or clip_count <= 0:
        raise ExportError(
            "Invalid export record quantization_options.calibration_clip_count; "
            "expected positive int."
        )
    digest = quant_opts.get("calibration_digest")
    if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
        raise ExportError("Invalid export record quantization_options.calibration_digest.")
    expected = _static_quantization_options(
        calibration_method=method,
        calibration_clip_count=clip_count,
        calibration_digest=digest,
    )
    if dict(quant_opts) != expected:
        raise ExportError("Invalid export record quantization_options.")


def _validate_recorded_layer_policy(value: object) -> None:
    """Accepts only a canonical, non-default ``layer_policy`` (the default is recorded by omission)."""
    if not isinstance(value, str):
        raise ExportError("Invalid export record layer_policy; expected string.")
    try:
        parsed = parse_layer_selection_policy(value)
    except ValueError as err:
        raise ExportError(f"Invalid export record layer_policy {value!r}: {err}") from err
    if parsed.policy_id == "last":
        raise ExportError(
            "Export record layer_policy must be omitted for the default 'last' policy."
        )
    if parsed.policy_id != value:
        raise ExportError(
            f"Invalid export record layer_policy {value!r}; expected canonical {parsed.policy_id!r}."
        )


def _resolve_layer_policy(raw: str) -> LayerSelectionPolicy:
    try:
        return parse_layer_selection_policy(raw)
    except ValueError as err:
        raise ExportError(f"Invalid --layer-policy {raw!r}: {err}") from err


def _layer_truncation_depth(policy: LayerSelectionPolicy, num_layers: int) -> int | None:
    """Returns how many transformer layers to keep, or None when every layer is still needed."""
    if not policy.indices:
        return None
    if all(0 < idx < num_layers for idx in policy.indices):
        return max(policy.indices)
    return None


def _truncate_unused_encoder_layers(
    model: object, policy: LayerSelectionPolicy, torch_mod: ModuleType
) -> int | None:
    """Drops transformer layers above the deepest selected hidden state; returns the kept depth."""
    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "layers", None)
    if encoder is None or layers is None:
        return None
    depth = _layer_truncation_depth(policy, len(layers))
    if depth is None:
        return None
    encoder.layers = layers[:depth]
    # Stable-layer-norm encoders normalise only the final hidden state; once truncated, that slot
    # holds the raw output of layer ``depth``, so drop the norm to match the untruncated model.
    if getattr(getattr(model, "config", None), "do_stable_layer_norm", False) and hasattr(
        encoder, "layer_norm"
    ):
        encoder.layer_norm = torch_mod.nn.Identity()
    return depth


def _average_hidden_states(hidden_states: Sequence[object], policy: LayerSelectionPolicy) -> object:
    """Averages the selected hidden states using only Add/Div so the graph keeps standard ops."""
    total = len(hidden_states)
    indices = tuple(range(total)) if policy.mode == "mean_all" else policy.indices
    accumulated: Any = None
    for idx in indices:
        if idx < -total or idx >= total:
            raise ExportError(f"Encoder layer index {idx} out of range for {total} hidden states.")
        state: Any = hidden_states[idx]
        accumulated = state if accumulated is None else accumulated + state
    if accumulated is None:
        raise ExportError(f"Encoder layer policy {policy.policy_id!r} selected no hidden states.")
    if len(indices) == 1:
        return accumulated
    return accumulated / float(len(indices))


def _resolve_out_path_preserve_leaf(out_dir: Path) -> Path:
    """Resolves parent symlinks while preserving the platform's exact final path component."""
    raw = os.fspath(out_dir)
    if not raw or not raw.strip():
        raise ExportError("Output directory path must be non-empty.")
    expanded_raw = os.path.expanduser(raw)
    separators = os.sep + (os.altsep or "")
    stripped = expanded_raw.rstrip(separators)
    _, tail = os.path.splitdrive(stripped)
    if not tail:
        raise ExportError(f"Output directory cannot be filesystem root: {out_dir}")
    parent_raw, leaf_name = os.path.split(stripped)
    if leaf_name in {"", ".", ".."}:
        raise ExportError(f"Output path must name a concrete directory entry: {out_dir}")
    resolved_parent = Path(parent_raw or ".").resolve(strict=False)
    return resolved_parent / leaf_name


def _inspect_out_target(out_dir: Path, *, cache_dir: Path, force: bool) -> tuple[bool, bool]:
    """Validates `out_dir` without following a final symlink; returns `(exists, is_non_empty)`."""
    if out_dir == out_dir.parent:
        raise ExportError(f"Output directory cannot be filesystem root: {out_dir}")
    if out_dir == cache_dir or cache_dir.is_relative_to(out_dir):
        raise ExportError(
            f"Output directory {out_dir} must not contain cache directory {cache_dir}."
        )
    try:
        info = os.lstat(out_dir)
    except FileNotFoundError:
        return False, False
    except OSError as err:
        raise ExportError(f"Could not inspect output path {out_dir}: {err}") from err

    if stat.S_ISLNK(info.st_mode):
        raise ExportError(f"Output path must not be a symlink: {out_dir}")
    if not stat.S_ISDIR(info.st_mode):
        raise ExportError(f"Output path exists and is not a directory: {out_dir}")

    try:
        has_entries = any(out_dir.iterdir())
    except OSError as err:
        raise ExportError(f"Could not inspect output directory {out_dir}: {err}") from err

    if has_entries and not force:
        raise ExportError(
            f"Output directory is not empty: {out_dir}. Pass --force to replace an existing export."
        )
    return True, has_entries


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _load_libc() -> ctypes.CDLL:
    try:
        return ctypes.CDLL(None, use_errno=True)
    except OSError:
        libc_name = ctypes.util.find_library("c")
        if libc_name is None:
            raise OSError(
                errno.ENOSYS, "C runtime library is unavailable for atomic exchange"
            ) from None
        return ctypes.CDLL(libc_name, use_errno=True)


def _platform_exchange_entries(dir_fd: int, src_name: str, dst_name: str) -> None:
    """Atomically swaps two sibling directory entries inside `dir_fd` via OS rename exchange."""
    if sys.platform.startswith("linux"):
        libc = _load_libc()
        rename_fn = getattr(libc, "renameat2", None)
        if rename_fn is None:
            raise OSError(
                errno.ENOSYS,
                "renameat2 is unavailable in libc",
                src_name,
                None,
                dst_name,
            )
        flag = _LINUX_RENAME_EXCHANGE
    elif sys.platform == "darwin":
        libc = _load_libc()
        rename_fn = getattr(libc, "renameatx_np", None)
        if rename_fn is None:
            raise OSError(
                errno.ENOSYS,
                "renameatx_np is unavailable in libc",
                src_name,
                None,
                dst_name,
            )
        flag = _DARWIN_RENAME_SWAP
    else:
        raise OSError(
            errno.ENOSYS,
            f"atomic directory exchange is unsupported on {sys.platform}",
            src_name,
            None,
            dst_name,
        )

    rename_fn.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename_fn.restype = ctypes.c_int
    ctypes.set_errno(0)
    rc = int(
        rename_fn(
            dir_fd,
            os.fsencode(src_name),
            dir_fd,
            os.fsencode(dst_name),
            flag,
        )
    )
    if rc != 0:
        err_no = ctypes.get_errno() or errno.EIO
        raise OSError(err_no, os.strerror(err_no), src_name, None, dst_name)


def _atomic_exchange_directories(staging_dir: Path, out_dir: Path) -> None:
    """Swaps `staging_dir` and `out_dir` atomically without unlinking `out_dir`."""
    if staging_dir.parent != out_dir.parent:
        raise ExportError("Staging directory and output directory must share the same parent.")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        dir_fd = os.open(out_dir.parent, flags)
    except OSError as err:
        raise ExportError(f"Could not open parent directory {out_dir.parent}: {err}") from err
    try:
        _platform_exchange_entries(dir_fd, staging_dir.name, out_dir.name)
    except OSError as err:
        if err.errno in _UNSUPPORTED_EXCHANGE_ERRNOS:
            raise ExportError(
                f"Atomic --force directory exchange is not supported on {out_dir.parent} "
                f"({err.strerror or err}); existing output directory was left untouched."
            ) from err
        raise ExportError(
            f"Atomic directory replacement failed for {out_dir} ({err.strerror or err}); "
            "existing output directory was left untouched."
        ) from err
    finally:
        os.close(dir_fd)


def _publish_staged_directory(
    staging_dir: Path,
    out_dir: Path,
    *,
    cache_dir: Path,
    force: bool,
) -> None:
    exists, is_non_empty = _inspect_out_target(out_dir, cache_dir=cache_dir, force=force)
    _fsync_directory(staging_dir)

    if exists and (is_non_empty or force):
        _atomic_exchange_directories(staging_dir, out_dir)
        _fsync_directory(out_dir.parent)
        shutil.rmtree(staging_dir, ignore_errors=True)
        return

    try:
        os.replace(staging_dir, out_dir)
    except OSError as err:
        if force and err.errno in {errno.ENOTEMPTY, errno.EEXIST}:
            _inspect_out_target(out_dir, cache_dir=cache_dir, force=True)
            _atomic_exchange_directories(staging_dir, out_dir)
            _fsync_directory(out_dir.parent)
            shutil.rmtree(staging_dir, ignore_errors=True)
            return
        raise ExportError(f"Failed to publish output directory {out_dir}: {err}") from err

    _fsync_directory(out_dir.parent)


@dataclass(frozen=True)
class _ManifestRow:
    sample_id: str
    corpus: str | None
    audio_path: Path | None


@dataclass(frozen=True)
class CalibrationClip:
    """One calibration clip: identity, source path, and digest of its canonical samples."""

    sample_id: str
    corpus: str | None
    audio_path: Path
    audio_sha256: str


@dataclass(frozen=True)
class CalibrationSet:
    clips: tuple[CalibrationClip, ...]
    digest: str


def _optional_text(row: Mapping[str, object], key: str, *, location: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ExportError(f"{location}: field {key!r} must be a non-empty string.")
    return value.strip()


def _read_manifest_rows(path: Path, *, require_audio_path: bool) -> list[_ManifestRow]:
    """Parses a JSONL manifest; ``sample_id`` falls back to ``clip_id``, paths resolve beside it."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as err:
        raise ExportError(f"Could not read manifest {path}: {err}") from err
    base_dir = path.expanduser().resolve(strict=False).parent
    rows: list[_ManifestRow] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        location = f"{path}:{line_no}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as err:
            raise ExportError(f"{location}: invalid JSON: {err}") from err
        if not isinstance(raw, Mapping):
            raise ExportError(f"{location}: manifest row must be a JSON object.")
        row = cast(Mapping[str, object], raw)
        sample_id = _optional_text(row, "sample_id", location=location)
        if sample_id is None:
            sample_id = _optional_text(row, "clip_id", location=location)
        if sample_id is None:
            raise ExportError(f"{location}: manifest row needs 'sample_id' or 'clip_id'.")
        audio_text = _optional_text(row, "audio_path", location=location)
        if audio_text is None and require_audio_path:
            raise ExportError(f"{location}: manifest row needs 'audio_path'.")
        audio_path: Path | None = None
        if audio_text is not None:
            candidate = Path(audio_text).expanduser()
            audio_path = candidate if candidate.is_absolute() else base_dir / candidate
        rows.append(
            _ManifestRow(
                sample_id=sample_id,
                corpus=_optional_text(row, "corpus", location=location),
                audio_path=audio_path,
            )
        )
    return rows


def _stratum_quotas(sizes: Mapping[str, int], max_clips: int) -> dict[str, int]:
    """Splits ``max_clips`` across strata proportionally (largest remainder, ties by name)."""
    total = sum(sizes.values())
    if total <= max_clips:
        return dict(sizes)
    quotas = {name: (size * max_clips) // total for name, size in sizes.items()}
    leftover = max_clips - sum(quotas.values())
    by_remainder = sorted(sizes, key=lambda name: (-((sizes[name] * max_clips) % total), name))
    for name in by_remainder[:leftover]:
        quotas[name] += 1
    return quotas


def select_calibration_rows(
    rows: Sequence[_ManifestRow], *, max_clips: int, seed: int
) -> list[_ManifestRow]:
    """Deterministic stratified fixed-stride sample over rows sorted by ``sample_id`` per corpus."""
    groups: dict[str, list[_ManifestRow]] = {}
    for row in rows:
        groups.setdefault(row.corpus or "", []).append(row)
    quotas = _stratum_quotas({name: len(group) for name, group in groups.items()}, max_clips)
    selected: list[_ManifestRow] = []
    for name in sorted(groups):
        quota = quotas[name]
        if quota <= 0:
            continue
        ordered = sorted(groups[name], key=lambda row: row.sample_id)
        stride = len(ordered) // quota
        offset = seed % stride
        selected.extend(ordered[offset + i * stride] for i in range(quota))
    return sorted(selected, key=lambda row: row.sample_id)


def _canonical_clip_samples(audio_path: Path) -> NDArray[np.float32]:
    """Decodes a clip to 16 kHz mono float32, capped to one encoder chunk."""
    try:
        raw, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    except Exception as err:
        raise ExportError(f"Could not decode calibration audio {audio_path}: {err}") from err
    try:
        canonical = to_canonical_audio(
            raw, int(sample_rate), feature_version=CALIBRATION_FEATURE_VERSION
        ).samples
    except ValueError as err:
        raise ExportError(f"Could not canonicalise audio {audio_path}: {err}") from err
    return np.ascontiguousarray(canonical[:MAX_CHUNK_SAMPLES], dtype="<f4")


def _samples_sha256(samples: NDArray[np.float32]) -> str:
    return hashlib.sha256(np.ascontiguousarray(samples, dtype="<f4").tobytes()).hexdigest()


def calibration_digest(clips: Sequence[CalibrationClip]) -> str:
    """SHA-256 over canonical JSON of sorted ``[sample_id, audio_sha256]`` pairs."""
    pairs = sorted([clip.sample_id, clip.audio_sha256] for clip in clips)
    canonical = json.dumps(pairs, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_calibration_leakage(
    clips: Sequence[CalibrationClip], forbid_manifests: Sequence[Path]
) -> None:
    """Fails when any calibration clip shares a ``sample_id`` or canonical audio with a held-out row."""
    by_id = {clip.sample_id: clip for clip in clips}
    by_audio = {clip.audio_sha256: clip for clip in clips}
    for manifest in forbid_manifests:
        for row in _read_manifest_rows(manifest, require_audio_path=False):
            hit = by_id.get(row.sample_id)
            if hit is not None:
                raise ExportError(
                    f"Calibration leak: sample_id {row.sample_id!r} also appears in {manifest}."
                )
            if row.audio_path is None:
                continue
            audio_hit = by_audio.get(_samples_sha256(_canonical_clip_samples(row.audio_path)))
            if audio_hit is not None:
                raise ExportError(
                    f"Calibration leak: audio of calibration clip {audio_hit.sample_id!r} matches "
                    f"{row.sample_id!r} in {manifest}."
                )


def load_calibration_set(
    manifest: Path,
    *,
    forbid_manifests: Sequence[Path] = (),
    max_clips: int = DEFAULT_CALIBRATION_MAX_CLIPS,
    seed: int = DEFAULT_CALIBRATION_SEED,
) -> CalibrationSet:
    """Selects, hashes, and leak-checks the calibration clips, returning them with their digest."""
    if type(max_clips) is not int or max_clips <= 0:
        raise ExportError("--calibration-max-clips must be a positive integer.")
    rows = _read_manifest_rows(manifest, require_audio_path=True)
    if not rows:
        raise ExportError(f"Calibration manifest {manifest} has no rows.")
    seen: set[str] = set()
    for row in rows:
        if row.sample_id in seen:
            raise ExportError(
                f"Calibration manifest {manifest} repeats sample_id {row.sample_id!r}."
            )
        seen.add(row.sample_id)

    clips: list[CalibrationClip] = []
    for row in select_calibration_rows(rows, max_clips=max_clips, seed=seed):
        audio_path = cast(Path, row.audio_path)
        clips.append(
            CalibrationClip(
                sample_id=row.sample_id,
                corpus=row.corpus,
                audio_path=audio_path,
                audio_sha256=_samples_sha256(_canonical_clip_samples(audio_path)),
            )
        )
    _check_calibration_leakage(clips, forbid_manifests)
    return CalibrationSet(clips=tuple(clips), digest=calibration_digest(clips))


def _build_calibration_reader(
    reader_base: type[object], clips: Sequence[CalibrationClip]
) -> object:
    """Builds an ORT ``CalibrationDataReader`` that re-decodes each clip and checks its digest."""

    class _ClipCalibrationReader(reader_base):  # type: ignore[valid-type, misc]
        def __init__(self) -> None:
            super().__init__()
            self._clips = tuple(clips)
            self._position = 0

        def get_next(self) -> dict[str, NDArray[np.float32]] | None:
            if self._position >= len(self._clips):
                return None
            clip = self._clips[self._position]
            self._position += 1
            wav = _canonical_clip_samples(clip.audio_path)
            if _samples_sha256(wav) != clip.audio_sha256:
                raise ExportError(
                    f"Calibration audio {clip.audio_path} changed after it was hashed."
                )
            normalized_wav = ((wav - wav.mean()) / (wav.std() + 1e-7)).astype(np.float32)
            return {ONNX_INPUT_NAME: normalized_wav[None, :]}

        def rewind(self) -> None:
            self._position = 0

    return _ClipCalibrationReader()


def _load_and_export_fp32_onnx(
    *,
    torch_mod: ModuleType,
    cache_dir: Path,
    pinned_digests: Mapping[str, str],
    fp32_path: Path,
    local_files_only: bool,
    layer_policy: LayerSelectionPolicy,
) -> tuple[dict[str, str], int]:
    """Loads the verified PyTorch encoder and exports FP32 ONNX inside an isolated frame."""
    try:
        verified = load_verified_encoder(
            DEFAULT_SOURCE_REPO,
            DEFAULT_SOURCE_REVISION,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    except Exception as err:
        raise ExportError(f"Verified XLS-R encoder load failed: {err}") from err

    source_sha256 = {str(k): str(v) for k, v in sorted(verified.file_digests.items())}
    if (
        verified.model_id != DEFAULT_SOURCE_REPO
        or verified.revision != DEFAULT_SOURCE_REVISION
        or source_sha256 != dict(pinned_digests)
    ):
        raise ExportError("Loaded encoder provenance does not match the pinned XLS-R 300M digests.")

    short_samples = _conv_min_samples(verified.model.config)
    encoder_model: object = verified.model
    to_fn = getattr(encoder_model, "to", None)
    if callable(to_fn):
        moved = to_fn(device="cpu", dtype=torch_mod.float32)
        if moved is not None:
            encoder_model = moved
        del moved
    del to_fn

    eval_fn = getattr(encoder_model, "eval", None)
    if callable(eval_fn):
        eval_fn()
    del eval_fn

    if layer_policy.needs_hidden_states:
        _truncate_unused_encoder_layers(encoder_model, layer_policy, torch_mod)

    module_base = cast(type[object], torch_mod.nn.Module)

    class _LastHiddenStateWrapper(module_base):  # type: ignore[valid-type, misc]
        def __init__(self, inner: object) -> None:
            super().__init__()
            self.model = inner

        def forward(self, input_values: object) -> object:
            if not callable(self.model):
                raise ExportError("Verified encoder model is not callable.")
            if layer_policy.needs_hidden_states:
                hidden_fn = cast(_AllHiddenStatesEncoderCallable, self.model)
                outputs = hidden_fn(input_values=input_values, output_hidden_states=True)
                return _average_hidden_states(outputs.hidden_states, layer_policy)
            inner_fn = cast(_EncoderCallable, self.model)
            return inner_fn(input_values=input_values).last_hidden_state

    wrapper = _LastHiddenStateWrapper(encoder_model)
    wrapper_eval = getattr(wrapper, "eval", None)
    if callable(wrapper_eval):
        wrapper_eval()
    del wrapper_eval

    dummy_1d = torch_mod.linspace(-1.0, 1.0, DUMMY_TRACE_SAMPLES, dtype=torch_mod.float32)
    dummy_input = dummy_1d.reshape(1, DUMMY_TRACE_SAMPLES)

    try:
        with torch_mod.no_grad():
            torch_mod.onnx.export(
                wrapper,
                (dummy_input,),
                str(fp32_path),
                input_names=[ONNX_INPUT_NAME],
                output_names=[ONNX_OUTPUT_NAME],
                dynamic_axes={
                    ONNX_INPUT_NAME: {1: "samples"},
                    ONNX_OUTPUT_NAME: {1: "frames"},
                },
                opset_version=OPSET_VERSION,
                do_constant_folding=DO_CONSTANT_FOLDING,
                dynamo=DYNAMO_EXPORT,
            )
    except Exception as err:
        raise ExportError(f"PyTorch ONNX export failed: {err}") from err

    return source_sha256, short_samples


def _upgrade_fp32_opset(onnx_mod: ModuleType, fp32_path: Path) -> None:
    """Rewrites the FP32 graph at STATIC_OPSET_VERSION so 16-bit Q/DQ nodes stay in ``ai.onnx``."""
    try:
        converted = onnx_mod.version_converter.convert_version(
            onnx_mod.load(str(fp32_path)), STATIC_OPSET_VERSION
        )
    except Exception as err:
        raise ExportError(f"ONNX opset {STATIC_OPSET_VERSION} conversion failed: {err}") from err
    default_versions = [
        getattr(opset, "version", None)
        for opset in getattr(converted, "opset_import", ()) or ()
        if (getattr(opset, "domain", "") or "") in ("", "ai.onnx")
    ]
    if default_versions != [STATIC_OPSET_VERSION]:
        raise ExportError(
            f"ONNX opset conversion produced default-domain versions {default_versions}; "
            f"expected [{STATIC_OPSET_VERSION}]."
        )
    try:
        onnx_mod.save(converted, str(fp32_path))
    except Exception as err:
        raise ExportError(f"Failed to save opset {STATIC_OPSET_VERSION} FP32 graph: {err}") from err


def _quantize_static(
    ort_quantization: ModuleType,
    *,
    fp32_path: Path,
    staged_onnx_path: Path,
    clips: Sequence[CalibrationClip],
    calibration_method: str,
) -> None:
    reader = _build_calibration_reader(
        cast(type[object], ort_quantization.CalibrationDataReader), clips
    )
    calibrate_method = getattr(
        ort_quantization.CalibrationMethod, _CALIBRATE_METHOD_ATTRS[calibration_method]
    )
    try:
        ort_quantization.quantize_static(
            model_input=str(fp32_path),
            model_output=str(staged_onnx_path),
            calibration_data_reader=reader,
            quant_format=ort_quantization.QuantFormat.QDQ,
            activation_type=ort_quantization.QuantType.QUInt16,
            weight_type=ort_quantization.QuantType.QInt8,
            per_channel=STATIC_PER_CHANNEL,
            reduce_range=QUANTIZE_REDUCE_RANGE,
            op_types_to_quantize=list(QUANTIZE_OP_TYPES),
            calibrate_method=calibrate_method,
            use_external_data_format=QUANTIZE_EXTERNAL_DATA,
        )
    except ExportError:
        raise
    except Exception as err:
        raise ExportError(f"Static A16W8 QDQ quantisation failed: {err}") from err


def export_medium_onnx(
    cache_dir: Path,
    out_dir: Path,
    *,
    force: bool = False,
    download: bool = False,
    layer_policy: str = "last",
    quantization_mode: str = "dynamic",
    calibration_manifest: Path | None = None,
    forbid_manifests: Sequence[Path] = (),
    calibration_max_clips: int = DEFAULT_CALIBRATION_MAX_CLIPS,
    calibration_seed: int = DEFAULT_CALIBRATION_SEED,
    calibration_method: str = "minmax",
) -> dict[str, object]:
    """Exports, quantises, validates, and atomically publishes the medium Int8 ONNX encoder."""
    policy = _resolve_layer_policy(layer_policy)
    if quantization_mode not in QUANTIZATION_MODES:
        raise ExportError(f"Unsupported --quantization-mode {quantization_mode!r}.")
    if calibration_method not in CALIBRATION_METHODS:
        raise ExportError(f"Unsupported --calibration-method {calibration_method!r}.")
    if quantization_mode == "static" and calibration_manifest is None:
        raise ExportError("--calibration-manifest is required with --quantization-mode static.")
    if quantization_mode == "dynamic" and (calibration_manifest is not None or forbid_manifests):
        raise ExportError(
            "--calibration-manifest and --forbid-manifests apply only to --quantization-mode static."
        )
    resolved_cache = cache_dir.expanduser().resolve(strict=False)
    normalized_out = _resolve_out_path_preserve_leaf(out_dir)

    if not resolved_cache.is_dir() and (not download or resolved_cache.exists()):
        raise ExportError(f"Cache directory does not exist or is not a directory: {resolved_cache}")

    _inspect_out_target(normalized_out, cache_dir=resolved_cache, force=force)

    configured_default = default_profile_model_id("medium")
    if configured_default != DEFAULT_SOURCE_ID:
        raise ExportError(
            f"Default medium profile encoder is {configured_default!r}, expected {DEFAULT_SOURCE_ID!r}."
        )
    pinned_digests = PINNED_FILE_SHA256.get((DEFAULT_SOURCE_REPO, DEFAULT_SOURCE_REVISION))
    if pinned_digests is None:
        raise ExportError(f"Missing ADR 0008 file digests for {DEFAULT_SOURCE_ID}.")

    calibration: CalibrationSet | None = None
    if calibration_manifest is not None:
        calibration = load_calibration_set(
            calibration_manifest,
            forbid_manifests=forbid_manifests,
            max_clips=calibration_max_clips,
            seed=calibration_seed,
        )

    modules = _load_exporter_modules()
    exporter_versions: dict[str, str] = {
        "numpy": str(np.__version__),
        "onnx": _module_version(modules.onnx, "onnx"),
        "onnxruntime": _module_version(modules.onnxruntime, "onnxruntime"),
        "python": platform.python_version(),
        "torch": _module_version(modules.torch, "torch"),
        "transformers": _module_version(modules.transformers, "transformers"),
    }

    staging_dir: Path | None = None
    work_dir: Path | None = None
    try:
        try:
            normalized_out.parent.mkdir(parents=True, exist_ok=True)
            staging_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{normalized_out.name}.staging-",
                    dir=normalized_out.parent,
                )
            )
            work_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{normalized_out.name}.work-",
                    dir=normalized_out.parent,
                )
            )
        except OSError as err:
            raise ExportError(
                f"Could not allocate staging directories in {normalized_out.parent}: {err}"
            ) from err

        fp32_path = work_dir / "medium-xlsr-fp32.onnx"
        source_sha256, short_samples = _load_and_export_fp32_onnx(
            torch_mod=modules.torch,
            cache_dir=resolved_cache,
            pinned_digests=pinned_digests,
            fp32_path=fp32_path,
            local_files_only=not download,
            layer_policy=policy,
        )
        gc.collect()

        staged_onnx_path = staging_dir / ONNX_FILENAME
        if calibration is None:
            try:
                modules.ort_quantization.quantize_dynamic(
                    model_input=str(fp32_path),
                    model_output=str(staged_onnx_path),
                    op_types_to_quantize=list(QUANTIZE_OP_TYPES),
                    per_channel=QUANTIZE_PER_CHANNEL,
                    reduce_range=QUANTIZE_REDUCE_RANGE,
                    weight_type=modules.ort_quantization.QuantType.QInt8,
                    use_external_data_format=QUANTIZE_EXTERNAL_DATA,
                )
            except Exception as err:
                raise ExportError(f"Dynamic Int8 quantisation failed: {err}") from err
        else:
            _upgrade_fp32_opset(modules.onnx, fp32_path)
            gc.collect()
            _quantize_static(
                modules.ort_quantization,
                fp32_path=fp32_path,
                staged_onnx_path=staged_onnx_path,
                clips=calibration.clips,
                calibration_method=calibration_method,
            )

        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir = None

        staged_entries = sorted(p.name for p in staging_dir.iterdir())
        if staged_entries != [ONNX_FILENAME]:
            raise ExportError(
                "Quantiser produced unexpected files or external tensor data in staging directory: "
                f"{staged_entries}."
            )

        onnx_bytes = _read_regular_file_once(staged_onnx_path)
        onnx_size_bytes = len(onnx_bytes)
        onnx_sha256 = hashlib.sha256(onnx_bytes).hexdigest()

        try:
            model_proto = modules.onnx.load_model_from_string(onnx_bytes)
        except Exception as err:
            raise ExportError(f"Failed to parse quantized ONNX protobuf bytes: {err}") from err

        validate_graph_policy(model_proto)
        try:
            modules.onnx.checker.check_model(model_proto)
        except Exception as err:
            raise ExportError(f"ONNX model checker rejected quantized graph: {err}") from err

        del model_proto
        gc.collect()

        _validate_cpu_inference(
            modules.onnxruntime,
            onnx_bytes,
            short_samples=short_samples,
            chunk_samples=MAX_CHUNK_SAMPLES,
        )
        del onnx_bytes
        gc.collect()

        record: dict[str, object] = {
            "export_options": {
                "do_constant_folding": DO_CONSTANT_FOLDING,
                "dynamic_axes": {
                    ONNX_INPUT_NAME: {"1": "samples"},
                    ONNX_OUTPUT_NAME: {"1": "frames"},
                },
                "dynamo": DYNAMO_EXPORT,
                "input_names": [ONNX_INPUT_NAME],
                "output_names": [ONNX_OUTPUT_NAME],
            },
            "exporter_versions": dict(sorted(exporter_versions.items())),
            "kind": RUNTIME_KIND,
            "max_chunk_seconds": MAX_CHUNK_SECONDS,
            "onnx_filename": ONNX_FILENAME,
            "onnx_sha256": onnx_sha256,
            "onnx_size_bytes": onnx_size_bytes,
            "opset_version": OPSET_VERSION if calibration is None else STATIC_OPSET_VERSION,
            "quantization_options": (
                _dynamic_quantization_options()
                if calibration is None
                else _static_quantization_options(
                    calibration_method=calibration_method,
                    calibration_clip_count=len(calibration.clips),
                    calibration_digest=calibration.digest,
                )
            ),
            "schema": RECORD_SCHEMA,
            "source_id": DEFAULT_SOURCE_ID,
            "source_sha256": source_sha256,
        }
        if policy.policy_id != "last":
            record["layer_policy"] = policy.policy_id
        validate_export_record(record)

        staged_record_path = staging_dir / RECORD_FILENAME
        serialized_record = (
            json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
        with staged_record_path.open("xb") as handle:
            handle.write(serialized_record)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_file(staged_onnx_path)

        final_staged = sorted(p.name for p in staging_dir.iterdir())
        if final_staged != [RECORD_FILENAME, ONNX_FILENAME]:
            raise ExportError(
                f"Unexpected files in staging directory before publish: {final_staged}"
            )

        _publish_staged_directory(
            staging_dir,
            normalized_out,
            cache_dir=resolved_cache,
            force=force,
        )
        return record
    finally:
        if work_dir is not None and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
        help="Hugging Face cache directory containing the pinned XLS-R 300M files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination directory for medium-xlsr-int8.onnx and export-record.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing non-empty --out directory atomically after validation.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing pinned XLS-R files into --cache-dir. The default is offline.",
    )
    parser.add_argument(
        "--layer-policy",
        default="last",
        help=(
            "Encoder hidden-layer policy: 'last' (default, final layer), 'mean_all', a single "
            "index, or an averaged set such as '8,12,16' or '12:19'. Non-default policies "
            "truncate transformer layers above the deepest selected one."
        ),
    )
    parser.add_argument(
        "--quantization-mode",
        choices=QUANTIZATION_MODES,
        default="dynamic",
        help="'dynamic' (default) Dynamic Int8, or 'static' calibrated Static A16W8 QDQ at opset 21.",
    )
    parser.add_argument(
        "--calibration-manifest",
        type=Path,
        default=None,
        help="JSONL calibration manifest (sample_id|clip_id, audio_path, optional corpus). "
        "Required with --quantization-mode static.",
    )
    parser.add_argument(
        "--forbid-manifests",
        type=Path,
        nargs="+",
        default=[],
        help="Held-out dev/test JSONL manifests; any sample_id or canonical-audio overlap "
        "with the calibration clips fails the export.",
    )
    parser.add_argument(
        "--calibration-max-clips",
        type=int,
        default=DEFAULT_CALIBRATION_MAX_CLIPS,
        help=f"Maximum calibration clips, stratified by corpus (default {DEFAULT_CALIBRATION_MAX_CLIPS}).",
    )
    parser.add_argument(
        "--calibration-seed",
        type=int,
        default=DEFAULT_CALIBRATION_SEED,
        help=f"Seed for the fixed-stride sampling offset (default {DEFAULT_CALIBRATION_SEED}).",
    )
    parser.add_argument(
        "--calibration-method",
        choices=CALIBRATION_METHODS,
        default="minmax",
        help="Static calibration method (default 'minmax').",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        record = export_medium_onnx(
            args.cache_dir,
            args.out,
            force=args.force,
            download=args.download,
            layer_policy=args.layer_policy,
            quantization_mode=args.quantization_mode,
            calibration_manifest=args.calibration_manifest,
            forbid_manifests=tuple(args.forbid_manifests),
            calibration_max_clips=args.calibration_max_clips,
            calibration_seed=args.calibration_seed,
            calibration_method=args.calibration_method,
        )
    except (ExportError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"source_id={record['source_id']}")
    print(f"onnx_sha256={record['onnx_sha256']}")
    print(f"onnx_size_bytes={record['onnx_size_bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
