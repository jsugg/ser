"""Versioned, data-only model files and dense inference."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import struct
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ser._internal.utils.feature_version import PORTABLE_FEATURE_VERSION, require_feature_version
from ser.runtime.contracts import LanguageHint, LicenceClass, LicenceRecord, TrainingAudioForm

MAGIC = b"SER-MODEL\0"
VERSION = 1
_HEADER = struct.Struct(">10sII")
_DIGEST_SIZE = hashlib.sha256().digest_size
MAX_FILE_SIZE = 24 * 1024 * 1024
_MAX_MANIFEST = 256 * 1024
MODEL_CREATED_AT_ENV = "SER_MODEL_CREATED_AT"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_UTC_TIMESTAMP = re.compile(
    r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|\+00:00)\Z"
)
_ENCODER_BACKENDS = {"medium": "hf_xlsr", "accurate": "hf_whisper"}
_ALLOWED_ENCODER_BACKENDS: dict[str, frozenset[str]] = {
    "medium": frozenset({"hf_xlsr", "onnx_fastconformer"}),
    "accurate": frozenset({"hf_whisper"}),
}
_POOLING_FEATURE_MULTIPLIERS: dict[str, int] = {
    "mean_std": 2,
    "mean_std_q10_q90": 4,
}
_ACTIVATIONS = {"identity", "logistic", "tanh", "relu"}
_HEAD_ARCHITECTURE_RES_LN_GELU = "res_ln_gelu"
_VAD_TRUNK_LN_GELU_TANH = "ln_gelu_tanh"
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_LICENCES = {"open", "non-commercial", "research-only", "academic-only", "share-alike"}
_FEATURES = {"mfcc": 40, "chroma": 12, "mel": 128, "contrast": 7, "tonnetz": 6, "mfcc_stats": 30}
_READING_EXTENSIONS = ("confidence_floor", "proven_language_set")
_REQUIRED_EXTENSIONS = (
    *_READING_EXTENSIONS,
    "calibration",
    "encoder_runtime",
    "encoder_layer_policy",
    "head_architecture",
    "vad_trunk",
)
_ENCODER_RUNTIME_SOURCE_FILES = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
)
_FASTCONFORMER_RUNTIME_SOURCE_FILES = (
    "config.json",
    "model.safetensors",
    "processor_config.json",
)
_FASTCONFORMER_RUNTIME_KINDS = frozenset(
    {"onnx-fastconformer-int8", "onnx-stream-fastconformer-int8"}
)

type _Float = np.float32 | np.float64
type _Array = NDArray[_Float]
type _Layer = tuple[_Array, _Array]


class InvalidModelDataError(ValueError):
    """The supplied data cannot be represented by the safe model format."""


def _invalid(part: str) -> InvalidModelDataError:
    return InvalidModelDataError(f"Invalid safe model {part}.")


def _obj(value: object, part: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise _invalid(part)
    return cast(dict[str, object], value)


def _items(value: object, part: str) -> list[object]:
    if not isinstance(value, list):
        raise _invalid(part)
    return cast(list[object], value)


def _text(value: object, part: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(part)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise _invalid(part) from None
    return value


def _positive(value: object, part: str) -> int:
    if type(value) is not int or value < 1:
        raise _invalid(part)
    return value


def _valid_utc_timestamp(value: str) -> bool:
    if "\n" in value or "\r" in value or _UTC_TIMESTAMP.fullmatch(value) is None:
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.utcoffset() == UTC.utcoffset(None)


def model_created_at() -> str | None:
    """The UTC timestamp ``SER_MODEL_CREATED_AT`` names, or ``None`` when unset or blank.

    Raises:
        ValueError: ``SER_MODEL_CREATED_AT`` is not an RFC 3339 / ISO-8601 UTC timestamp.
    """
    raw = os.environ.get(MODEL_CREATED_AT_ENV, "")
    if not raw.strip():
        return None
    if raw != raw.strip() or not _valid_utc_timestamp(raw):
        raise ValueError(
            f"{MODEL_CREATED_AT_ENV} must be a valid RFC 3339 / ISO-8601 UTC timestamp "
            "(for example 2026-01-01T00:00:00Z)."
        )
    return raw


def _encode_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _decode_json(data: bytes, part: str) -> dict[str, object]:
    def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise _invalid(part)
        return fields

    def reject_constant(_value: str) -> None:
        raise _invalid(part)

    try:
        return _obj(
            json.loads(
                data.decode(), object_pairs_hook=unique_fields, parse_constant=reject_constant
            ),
            part,
        )
    except (ValueError, RecursionError):
        raise _invalid(part) from None


def _array_json(array: object) -> dict[str, object]:
    if not isinstance(array, np.ndarray) or array.dtype.name not in {"float32", "float64"}:
        raise _invalid("array dtype")
    order: Literal["C", "F"] = (
        "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"
    )
    return {
        "dtype": array.dtype.name,
        "shape": list(array.shape),
        "order": order,
        "data": base64.b64encode(
            array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes(order=order)
        ).decode("ascii"),
    }


def _array(value: object, rank: int) -> _Array:
    entry = _obj(value, "array")
    dtype_name = entry.get("dtype")
    shape = tuple(_positive(n, "array shape") for n in _items(entry.get("shape"), "array shape"))
    order = entry.get("order")
    if dtype_name not in ("float32", "float64") or len(shape) != rank or order not in ("C", "F"):
        raise _invalid("array dtype, shape or order")
    try:
        raw = base64.b64decode(_text(entry.get("data"), "array bytes"), validate=True)
    except ValueError:
        raise _invalid("array bytes") from None
    dtype = np.dtype("<f4" if dtype_name == "float32" else "<f8")
    count = shape[0] if rank == 1 else shape[0] * shape[1]
    if len(raw) != count * dtype.itemsize:
        raise _invalid("array byte length")
    array = np.frombuffer(raw, dtype=dtype).reshape(shape, order=order)
    if not np.all(np.isfinite(array)):
        raise _invalid("array values")
    return array


@dataclass(frozen=True)
class LayerNormParams:
    """Data-only affine LayerNorm parameters."""

    weight: _Array
    bias: _Array
    eps: float = 1e-5


@dataclass(frozen=True)
class NormLinearLayer:
    """Data-only Linear(in_dim, out_dim) followed by LayerNorm(out_dim)."""

    coefs: _Array
    bias: _Array
    norm: LayerNormParams


@dataclass(frozen=True)
class ResidualBlockWeights:
    """Two-layer LN+GELU residual block: ``GELU(h + LN(W2 GELU(LN(W1 h))))``."""

    first: NormLinearLayer
    second: NormLinearLayer


@dataclass(frozen=True)
class ResidualHeadWeights:
    """Data-only weights for a ResNet-style LN+GELU categorical head."""

    projection: NormLinearLayer
    blocks: tuple[ResidualBlockWeights, ...]
    output: _Layer
    input_norm: LayerNormParams | None = None


@dataclass(frozen=True)
class DecoupledVadTrunkWeights:
    """Data-only weights for a standalone LN+GELU -> tanh continuous VAD trunk."""

    layers: tuple[NormLinearLayer, ...]
    output: _Layer
    input_norm: LayerNormParams | None = None


@dataclass(frozen=True)
class ScaledResidualHead:
    """Fitted residual categorical head with optional StandardScaler statistics."""

    classes: tuple[str, ...]
    residual_head: ResidualHeadWeights
    mean: _Array | None = None
    scale: _Array | None = None


@dataclass(frozen=True)
class _Weights:
    layers: tuple[_Layer, ...]
    activation: str
    mean: _Array | None
    scale: _Array | None
    vad_head: _Layer | None = None
    residual_head: ResidualHeadWeights | None = None
    vad_trunk: DecoupledVadTrunkWeights | None = None


def _validate_positive_eps(value: object, part: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid(part)
    eps = float(value)
    if not math.isfinite(eps) or eps <= 0.0:
        raise _invalid(part)
    return eps


def _validate_array_pair(
    coefs: object,
    bias: object,
    *,
    expected_in: int,
    expected_out: int | None,
    part: str,
) -> _Layer:
    if (
        not isinstance(coefs, np.ndarray)
        or not isinstance(bias, np.ndarray)
        or coefs.dtype.name not in {"float32", "float64"}
        or bias.dtype.name not in {"float32", "float64"}
        or coefs.dtype != bias.dtype
    ):
        raise _invalid(f"{part} dtype")
    if coefs.ndim != 2 or bias.ndim != 1 or coefs.shape[0] != expected_in:
        raise _invalid(f"{part} dimensions")
    out_dim = int(coefs.shape[1])
    if out_dim < 1 or bias.shape != (out_dim,):
        raise _invalid(f"{part} dimensions")
    if expected_out is not None and out_dim != expected_out:
        raise _invalid(f"{part} dimensions")
    if not (np.all(np.isfinite(coefs)) and np.all(np.isfinite(bias))):
        raise _invalid(f"{part} values")
    return cast(_Array, coefs), cast(_Array, bias)


def _encode_norm_linear(
    layer: NormLinearLayer,
    *,
    expected_in: int,
    expected_out: int | None,
    part: str,
) -> tuple[dict[str, object], int]:
    if not isinstance(layer, NormLinearLayer) or not isinstance(layer.norm, LayerNormParams):
        raise _invalid(part)
    coefs, bias = _validate_array_pair(
        layer.coefs,
        layer.bias,
        expected_in=expected_in,
        expected_out=expected_out,
        part=part,
    )
    out_dim = int(coefs.shape[1])
    eps = _validate_positive_eps(layer.norm.eps, f"{part} norm eps")
    ln_w, ln_b = layer.norm.weight, layer.norm.bias
    if (
        not isinstance(ln_w, np.ndarray)
        or not isinstance(ln_b, np.ndarray)
        or ln_w.dtype != coefs.dtype
        or ln_b.dtype != coefs.dtype
        or ln_w.shape != (out_dim,)
        or ln_b.shape != (out_dim,)
        or not (np.all(np.isfinite(ln_w)) and np.all(np.isfinite(ln_b)))
    ):
        raise _invalid(f"{part} norm parameters")
    return (
        {
            "coefs": _array_json(coefs),
            "bias": _array_json(bias),
            "norm": {
                "weight": _array_json(ln_w),
                "bias": _array_json(ln_b),
                "eps": eps,
            },
        },
        out_dim,
    )


def _read_norm_linear(
    raw: object,
    *,
    expected_in: int,
    expected_out: int | None,
    part: str,
) -> NormLinearLayer:
    entry = _obj(raw, part)
    if entry.keys() != {"coefs", "bias", "norm"}:
        raise _invalid(part)
    coefs = _array(entry.get("coefs"), 2)
    bias = _array(entry.get("bias"), 1)
    if coefs.shape[0] != expected_in or coefs.shape[1] != bias.size or coefs.dtype != bias.dtype:
        raise _invalid(f"{part} dimensions or dtypes")
    out_dim = int(bias.size)
    if expected_out is not None and out_dim != expected_out:
        raise _invalid(f"{part} dimensions")
    raw_norm = _obj(entry.get("norm"), f"{part} norm")
    if raw_norm.keys() != {"weight", "bias", "eps"}:
        raise _invalid(f"{part} norm")
    ln_w = _array(raw_norm.get("weight"), 1)
    ln_b = _array(raw_norm.get("bias"), 1)
    eps = _validate_positive_eps(raw_norm.get("eps"), f"{part} norm eps")
    if (
        ln_w.shape != (out_dim,)
        or ln_b.shape != (out_dim,)
        or ln_w.dtype != coefs.dtype
        or ln_b.dtype != coefs.dtype
    ):
        raise _invalid(f"{part} norm dimensions or dtypes")
    return NormLinearLayer(coefs=coefs, bias=bias, norm=LayerNormParams(ln_w, ln_b, eps))


def _encode_layer_norm(
    norm: LayerNormParams,
    *,
    expected_dim: int,
    part: str,
) -> dict[str, object]:
    if not isinstance(norm, LayerNormParams):
        raise _invalid(part)
    eps = _validate_positive_eps(norm.eps, f"{part} eps")
    ln_w, ln_b = norm.weight, norm.bias
    if (
        not isinstance(ln_w, np.ndarray)
        or not isinstance(ln_b, np.ndarray)
        or ln_w.dtype.name not in {"float32", "float64"}
        or ln_b.dtype != ln_w.dtype
        or ln_w.shape != (expected_dim,)
        or ln_b.shape != (expected_dim,)
        or not (np.all(np.isfinite(ln_w)) and np.all(np.isfinite(ln_b)))
    ):
        raise _invalid(f"{part} parameters")
    return {
        "weight": _array_json(ln_w),
        "bias": _array_json(ln_b),
        "eps": eps,
    }


def _read_layer_norm(
    raw: object,
    *,
    expected_dim: int,
    part: str,
) -> LayerNormParams:
    raw_norm = _obj(raw, part)
    if raw_norm.keys() != {"weight", "bias", "eps"}:
        raise _invalid(part)
    ln_w = _array(raw_norm.get("weight"), 1)
    ln_b = _array(raw_norm.get("bias"), 1)
    eps = _validate_positive_eps(raw_norm.get("eps"), f"{part} eps")
    if ln_w.shape != (expected_dim,) or ln_b.shape != (expected_dim,) or ln_w.dtype != ln_b.dtype:
        raise _invalid(f"{part} dimensions or dtypes")
    return LayerNormParams(ln_w, ln_b, eps)


def _encode_residual_head(
    head: ResidualHeadWeights,
    *,
    expected_out: int,
) -> tuple[dict[str, object], int]:
    if not isinstance(head, ResidualHeadWeights):
        raise _invalid("residual head")
    if not isinstance(head.projection, NormLinearLayer) or not isinstance(
        head.projection.coefs, np.ndarray
    ):
        raise _invalid("residual head projection")
    if head.projection.coefs.ndim != 2 or head.projection.coefs.shape[0] < 1:
        raise _invalid("residual head projection")
    dimension = int(head.projection.coefs.shape[0])
    proj_json, hidden = _encode_norm_linear(
        head.projection,
        expected_in=dimension,
        expected_out=None,
        part="residual head projection",
    )
    if not head.blocks:
        raise _invalid("residual head blocks")
    blocks_json: list[dict[str, object]] = []
    for block in head.blocks:
        if not isinstance(block, ResidualBlockWeights):
            raise _invalid("residual block")
        first_json, _ = _encode_norm_linear(
            block.first,
            expected_in=hidden,
            expected_out=hidden,
            part="residual block first layer",
        )
        second_json, _ = _encode_norm_linear(
            block.second,
            expected_in=hidden,
            expected_out=hidden,
            part="residual block second layer",
        )
        blocks_json.append({"first": first_json, "second": second_json})
    if not isinstance(head.output, tuple) or len(head.output) != 2:
        raise _invalid("residual head output")
    out_coefs, out_bias = _validate_array_pair(
        head.output[0],
        head.output[1],
        expected_in=hidden,
        expected_out=expected_out,
        part="residual head output",
    )
    encoded: dict[str, object] = {
        "projection": proj_json,
        "blocks": blocks_json,
        "output": {
            "coefs": _array_json(out_coefs),
            "bias": _array_json(out_bias),
        },
    }
    if head.input_norm is not None:
        encoded["input_norm"] = _encode_layer_norm(
            head.input_norm,
            expected_dim=dimension,
            part="residual head input_norm",
        )
    return encoded, dimension


def _read_residual_head(
    raw: object,
    *,
    dimension: int,
    expected_out: int,
) -> ResidualHeadWeights:
    entry = _obj(raw, "residual head")
    if entry.keys() not in (
        {"projection", "blocks", "output"},
        {"projection", "blocks", "output", "input_norm"},
    ):
        raise _invalid("residual head")
    input_norm = (
        _read_layer_norm(
            entry["input_norm"],
            expected_dim=dimension,
            part="residual head input_norm",
        )
        if "input_norm" in entry
        else None
    )
    projection = _read_norm_linear(
        entry.get("projection"),
        expected_in=dimension,
        expected_out=None,
        part="residual head projection",
    )
    hidden = int(projection.bias.size)
    raw_blocks = _items(entry.get("blocks"), "residual head blocks")
    if not raw_blocks:
        raise _invalid("residual head blocks")
    blocks: list[ResidualBlockWeights] = []
    for raw_block in raw_blocks:
        block_obj = _obj(raw_block, "residual block")
        if block_obj.keys() != {"first", "second"}:
            raise _invalid("residual block")
        first = _read_norm_linear(
            block_obj.get("first"),
            expected_in=hidden,
            expected_out=hidden,
            part="residual block first layer",
        )
        second = _read_norm_linear(
            block_obj.get("second"),
            expected_in=hidden,
            expected_out=hidden,
            part="residual block second layer",
        )
        blocks.append(ResidualBlockWeights(first=first, second=second))
    raw_out = _obj(entry.get("output"), "residual head output")
    if raw_out.keys() != {"coefs", "bias"}:
        raise _invalid("residual head output")
    out_coefs = _array(raw_out.get("coefs"), 2)
    out_bias = _array(raw_out.get("bias"), 1)
    if (
        out_coefs.shape != (hidden, expected_out)
        or out_bias.shape != (expected_out,)
        or out_coefs.dtype != out_bias.dtype
    ):
        raise _invalid("residual head output dimensions or dtypes")
    return ResidualHeadWeights(
        projection=projection,
        blocks=tuple(blocks),
        output=(out_coefs, out_bias),
        input_norm=input_norm,
    )


def _encode_vad_trunk(
    trunk: DecoupledVadTrunkWeights,
    *,
    dimension: int,
) -> dict[str, object]:
    if not isinstance(trunk, DecoupledVadTrunkWeights) or not trunk.layers:
        raise _invalid("vad trunk")
    layers_json: list[dict[str, object]] = []
    width = dimension
    for layer in trunk.layers:
        layer_json, width = _encode_norm_linear(
            layer,
            expected_in=width,
            expected_out=None,
            part="vad trunk layer",
        )
        layers_json.append(layer_json)
    if not isinstance(trunk.output, tuple) or len(trunk.output) != 2:
        raise _invalid("vad trunk output")
    out_coefs, out_bias = _validate_array_pair(
        trunk.output[0],
        trunk.output[1],
        expected_in=width,
        expected_out=3,
        part="vad trunk output",
    )
    encoded: dict[str, object] = {
        "layers": layers_json,
        "output": {
            "coefs": _array_json(out_coefs),
            "bias": _array_json(out_bias),
        },
    }
    if trunk.input_norm is not None:
        encoded["input_norm"] = _encode_layer_norm(
            trunk.input_norm,
            expected_dim=dimension,
            part="vad trunk input_norm",
        )
    return encoded


def _read_vad_trunk(raw: object, *, dimension: int) -> DecoupledVadTrunkWeights:
    entry = _obj(raw, "vad trunk")
    if entry.keys() not in ({"layers", "output"}, {"layers", "output", "input_norm"}):
        raise _invalid("vad trunk")
    input_norm = (
        _read_layer_norm(
            entry["input_norm"],
            expected_dim=dimension,
            part="vad trunk input_norm",
        )
        if "input_norm" in entry
        else None
    )
    raw_layers = _items(entry.get("layers"), "vad trunk layers")
    if not raw_layers:
        raise _invalid("vad trunk layers")
    layers: list[NormLinearLayer] = []
    width = dimension
    for raw_layer in raw_layers:
        layer = _read_norm_linear(
            raw_layer,
            expected_in=width,
            expected_out=None,
            part="vad trunk layer",
        )
        layers.append(layer)
        width = int(layer.bias.size)
    raw_out = _obj(entry.get("output"), "vad trunk output")
    if raw_out.keys() != {"coefs", "bias"}:
        raise _invalid("vad trunk output")
    out_coefs = _array(raw_out.get("coefs"), 2)
    out_bias = _array(raw_out.get("bias"), 1)
    if out_coefs.shape != (width, 3) or out_bias.shape != (3,) or out_coefs.dtype != out_bias.dtype:
        raise _invalid("vad trunk output dimensions or dtypes")
    return DecoupledVadTrunkWeights(
        layers=tuple(layers),
        output=(out_coefs, out_bias),
        input_norm=input_norm,
    )


def _read_weights(data: bytes, *, dimension: int, labels: tuple[str, ...]) -> _Weights:
    payload = _decode_json(data, "weights")
    expected_output = "logistic" if len(labels) == 2 else "softmax"
    if payload.get("output") != expected_output:
        raise _invalid("output activation")
    expected_out_dim = 1 if len(labels) == 2 else len(labels)

    has_residual = "residual_head" in payload
    has_layers = "layers" in payload
    if has_residual == has_layers:
        raise _invalid("classifier head layout")

    layers: list[_Layer] = []
    activation = "gelu"
    residual_head: ResidualHeadWeights | None = None
    if has_residual:
        if payload.get("activation") != "gelu":
            raise _invalid("hidden activation")
        residual_head = _read_residual_head(
            payload["residual_head"],
            dimension=dimension,
            expected_out=expected_out_dim,
        )
    else:
        activation = _text(payload.get("activation"), "hidden activation")
        if activation not in _ACTIVATIONS:
            raise _invalid("hidden activation")
        width = dimension
        for raw_layer in _items(payload.get("layers"), "layers"):
            layer = _obj(raw_layer, "layer")
            coefs = _array(layer.get("coefs"), 2)
            bias = _array(layer.get("bias"), 1)
            if coefs.shape != (width, bias.size) or coefs.dtype != bias.dtype:
                raise _invalid("layer dimensions or dtypes")
            layers.append((coefs, bias))
            width = bias.size
        if not layers or width != expected_out_dim:
            raise _invalid("output dimensions")

    mean = None if payload.get("mean") is None else _array(payload["mean"], 1)
    scale = None if payload.get("scale") is None else _array(payload["scale"], 1)
    if (mean is not None and mean.size != dimension) or (
        scale is not None and (scale.size != dimension or np.any(scale <= 0))
    ):
        raise _invalid("scaler state")

    if "vad_head" in payload and "vad_trunk" in payload:
        raise _invalid("vad head and vad trunk are mutually exclusive")

    vad_head: _Layer | None = None
    if "vad_head" in payload:
        if residual_head is not None:
            raise _invalid("shared vad head requires mlp layers")
        raw_vad = _obj(payload["vad_head"], "vad head")
        if raw_vad.keys() != {"coefs", "bias"}:
            raise _invalid("vad head")
        vad_coefs = _array(raw_vad.get("coefs"), 2)
        vad_bias = _array(raw_vad.get("bias"), 1)
        penultimate_width = layers[-1][0].shape[0]
        if (
            vad_coefs.shape != (penultimate_width, 3)
            or vad_bias.shape != (3,)
            or vad_coefs.dtype != vad_bias.dtype
        ):
            raise _invalid("vad head dimensions or dtypes")
        vad_head = (vad_coefs, vad_bias)

    vad_trunk: DecoupledVadTrunkWeights | None = None
    if "vad_trunk" in payload:
        vad_trunk = _read_vad_trunk(payload["vad_trunk"], dimension=dimension)

    return _Weights(
        tuple(layers),
        activation,
        mean,
        scale,
        vad_head=vad_head,
        residual_head=residual_head,
        vad_trunk=vad_trunk,
    )


def scaled_probabilities(logits: _Array, temperature: float) -> NDArray[np.float64]:
    """Scale binary logistic or multiclass softmax logits in float64."""
    from scipy.special import expit

    values = np.asarray(logits, dtype=np.float64)
    with np.errstate(over="ignore"):
        if values.shape[1] == 1:
            positive = expit(values[:, 0] / temperature)
            return np.column_stack((1 - positive, positive))
        shifted = np.asarray(
            (values - values.max(axis=1, keepdims=True)) / temperature, dtype=np.float64
        )
    np.exp(shifted, out=shifted)
    shifted /= shifted.sum(axis=1, keepdims=True)
    return shifted


def _gelu(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact Gaussian Error Linear Unit matching ``torch.nn.functional.gelu``."""
    from scipy.special import erf

    return np.asarray(0.5 * values * (1.0 + erf(values * _INV_SQRT2)), dtype=np.float64)


def _layer_norm(values: NDArray[np.float64], norm: LayerNormParams) -> NDArray[np.float64]:
    """Per-row affine LayerNorm matching ``torch.nn.LayerNorm``."""
    mean = values.mean(axis=-1, keepdims=True)
    var = np.mean((values - mean) ** 2, axis=-1, keepdims=True)
    normalized = (values - mean) / np.sqrt(var + norm.eps)
    return np.asarray(
        normalized * np.asarray(norm.weight, dtype=np.float64)
        + np.asarray(norm.bias, dtype=np.float64),
        dtype=np.float64,
    )


def _apply_norm_linear(values: NDArray[np.float64], layer: NormLinearLayer) -> NDArray[np.float64]:
    affine = np.asarray(
        values.astype(layer.coefs.dtype, copy=False) @ layer.coefs + layer.bias,
        dtype=np.float64,
    )
    return _layer_norm(affine, layer.norm)


class SafeClassifier:
    """Inference-only classifier for dense floating-point feature matrices."""

    def __init__(
        self,
        weights: _Weights,
        labels: tuple[str, ...],
        dimension: int,
        *,
        encoder_spec: EncoderSpec | None = None,
        temperature: float | None = None,
    ) -> None:
        self.encoder_spec = encoder_spec
        self._weights = weights
        self._temperature = temperature
        self.classes_: NDArray[np.str_] = np.asarray(labels, dtype=np.str_)
        self.n_features_in_: int = dimension

    def _scale_features(self, features: ArrayLike) -> NDArray[Any]:
        """Validate and apply optional StandardScaler statistics, preserving input float dtype."""
        values = np.asarray(features)
        if values.dtype not in (np.float16, np.float32, np.float64):
            values = np.asarray(features, dtype=np.float64)
        if (
            values.ndim != 2
            or values.shape[0] == 0
            or values.shape[1] != self.n_features_in_
            or not np.all(np.isfinite(values))
        ):
            raise ValueError("Invalid model feature matrix.")
        if self._weights.mean is not None or self._weights.scale is not None:
            values = values.copy(order="K")
            if self._weights.mean is not None:
                values -= self._weights.mean.astype(values.dtype, copy=False)
            if self._weights.scale is not None:
                values /= self._weights.scale.astype(values.dtype, copy=False)
        return values

    def _penultimate_hidden(self, features: ArrayLike) -> NDArray[Any]:
        """Validate, scale, and propagate features through all hidden layers."""
        from scipy.special import expit

        values = self._scale_features(features)
        for coefs, bias in self._weights.layers[:-1]:
            values = values @ coefs + bias
            match self._weights.activation:
                case "relu":
                    np.maximum(values, 0, out=values)
                case "tanh":
                    np.tanh(values, out=values)
                case "logistic":
                    expit(values, out=values)
        return values

    def _residual_logits(self, features: ArrayLike) -> NDArray[np.float64]:
        assert self._weights.residual_head is not None
        head = self._weights.residual_head
        values = np.asarray(self._scale_features(features), dtype=np.float64)
        if head.input_norm is not None:
            values = _layer_norm(values, head.input_norm)
        hidden = _gelu(_apply_norm_linear(values, head.projection))
        for block in head.blocks:
            res = _gelu(_apply_norm_linear(hidden, block.first))
            res = _apply_norm_linear(res, block.second)
            hidden = _gelu(hidden + res)
        out_coefs, out_bias = head.output
        return np.asarray(
            hidden.astype(out_coefs.dtype, copy=False) @ out_coefs + out_bias,
            dtype=np.float64,
        )

    def logits(self, features: ArrayLike) -> _Array:
        """Return the affine outputs before logistic or softmax activation."""
        if self._weights.residual_head is not None:
            return cast(_Array, self._residual_logits(features))
        values = self._penultimate_hidden(features)
        coefs, bias = self._weights.layers[-1]
        values = values @ coefs
        values += bias
        return cast(_Array, values)

    def predict_vad(self, features: ArrayLike) -> NDArray[np.float64] | None:
        """Predict continuous (valence, arousal, dominance) if a VAD head or trunk is retained.

        Standalone ``vad_trunk`` (``ln_gelu_tanh``) applies a final ``tanh`` activation and returns
        values bounded in ``[-1, 1]``. Legacy shared-trunk ``vad_head`` returns unbounded linear
        outputs.
        """
        if self._weights.vad_trunk is not None:
            trunk = self._weights.vad_trunk
            hidden = np.asarray(self._scale_features(features), dtype=np.float64)
            if trunk.input_norm is not None:
                hidden = _layer_norm(hidden, trunk.input_norm)
            for layer in trunk.layers:
                hidden = _gelu(_apply_norm_linear(hidden, layer))
            out_coefs, out_bias = trunk.output
            raw_vad = np.asarray(
                hidden.astype(out_coefs.dtype, copy=False) @ out_coefs + out_bias,
                dtype=np.float64,
            )
            return np.asarray(np.tanh(raw_vad), dtype=np.float64)
        if self._weights.vad_head is None:
            return None
        vad_coefs, vad_bias = self._weights.vad_head
        hidden = self._penultimate_hidden(features)
        return np.asarray(hidden @ vad_coefs + vad_bias, dtype=np.float64)

    def predict_bounded_vad(self, features: ArrayLike) -> NDArray[np.float64] | None:
        """Predict bounded ``[-1, 1]`` VAD strictly from ``vad_trunk``; ``None`` otherwise."""
        if self._weights.vad_trunk is None:
            return None
        return self.predict_vad(features)

    def _scores(self, features: ArrayLike) -> _Array:
        from scipy.special import expit

        values = self.logits(features)
        if self.classes_.size == 2:
            expit(values, out=values)
        else:
            shifted = values - values.max(axis=1, keepdims=True)
            np.exp(shifted, out=values)
            np.divide(values, values.sum(axis=1, keepdims=True), out=values)
        return values

    def predict_proba(self, features: ArrayLike) -> _Array:
        if self._temperature is not None:
            return scaled_probabilities(self.logits(features), self._temperature)
        values = self._scores(features)
        if self.classes_.size == 2:
            positive = values.ravel()
            return np.vstack((1 - positive, positive)).T
        return values

    def predict(self, features: ArrayLike) -> NDArray[np.str_]:
        if self._temperature is not None:
            return np.asarray(
                self.classes_[self.predict_proba(features).argmax(axis=1)], dtype=np.str_
            )
        values = self._scores(features)
        indices = (
            (values.ravel() > 0.5).astype(np.intp)
            if self.classes_.size == 2
            else values.argmax(axis=1)
        )
        return np.asarray(self.classes_[indices], dtype=np.str_)


@dataclass(frozen=True)
class ReadingPolicy:
    confidence_floor: float | None = None
    proven_language_set_id: str | None = None
    proven_languages: tuple[LanguageHint, ...] | None = None


_NO_READING_POLICY = ReadingPolicy()


@dataclass(frozen=True)
class Calibration:
    temperature: float
    n_samples: int
    pre_ece: float
    post_ece: float
    method: Literal["temperature_scaling"] = "temperature_scaling"
    fitted_on: Literal["dev"] = "dev"


@dataclass(frozen=True)
class ConversionProvenance:
    training_audio: TrainingAudioForm | None = None
    datasets: tuple[LicenceRecord, ...] = ()
    reading_policy: ReadingPolicy = _NO_READING_POLICY
    encoder: LicenceRecord | None = None


@dataclass(frozen=True)
class EncoderRuntime:
    onnx_sha256: str
    onnx_size_bytes: int
    source_sha256: dict[str, str]
    kind: Literal["onnx-int8", "onnx-fastconformer-int8"] = "onnx-int8"
    max_chunk_seconds: Literal[10] = 10


@dataclass(frozen=True)
class StreamEncoderRuntime:
    """Digest-pinned stateful streaming ONNX runtime (frontend + step graph)."""

    frontend_onnx_sha256: str
    frontend_onnx_size_bytes: int
    step_onnx_sha256: str
    step_onnx_size_bytes: int
    source_sha256: dict[str, str]
    layer: int = 18
    chunk_frames: int = 16
    left_frames: int = 100
    kind: Literal["onnx-stream-int8", "onnx-stream-fastconformer-int8"] = "onnx-stream-int8"
    conv_left_frames: int | None = None


@dataclass(frozen=True)
class EncoderSpec:
    model_id: str
    expected_feature_dim: int
    frame_size_seconds: float
    frame_stride_seconds: float
    layer_policy: str = "last"
    pooling_strategy: str = "mean_std"
    silence_gate_dbfs: float | None = None
    backend_id: str = "hf_xlsr"


@dataclass(frozen=True)
class VerifiedArtifact:
    manifest: dict[str, object]
    payload: bytes
    model_id: str
    label_set_id: str
    labels: tuple[str, ...]
    dimension: int
    training_audio: TrainingAudioForm | None
    datasets: tuple[LicenceRecord, ...]
    enabled_features: tuple[str, ...] | None
    feature_version: int
    reading_policy: ReadingPolicy
    _weights: _Weights
    profile: Literal["fast", "medium", "accurate"]
    training_rows_sha256: str | None = None
    calibration: Calibration | None = None
    encoder_spec: EncoderSpec | None = None
    encoder: LicenceRecord | Literal["none"] = "none"
    encoder_runtime: EncoderRuntime | None = None
    stream_encoder_runtime: StreamEncoderRuntime | None = None

    @property
    def classifier(self) -> SafeClassifier:
        return SafeClassifier(
            self._weights,
            self.labels,
            self.dimension,
            encoder_spec=self.encoder_spec,
            temperature=self.calibration.temperature if self.calibration is not None else None,
        )


def _licence(value: object) -> LicenceRecord:
    record = _obj(value, "dataset licence record")
    licence_class = _text(record.get("licence_class"), "dataset licence class")
    if licence_class not in _LICENCES:
        raise _invalid("dataset licence class")
    return LicenceRecord(
        _text(record.get("name"), "dataset name"),
        _text(record.get("licence"), "dataset licence id"),
        cast(LicenceClass, licence_class),
        _text(record.get("source"), "dataset licence source"),
    )


def _audio(value: object) -> TrainingAudioForm | None:
    if value is None:
        return None
    obj = _obj(value, "training audio")
    canonical = obj.get("canonical_conversion")
    if not isinstance(canonical, bool):
        raise _invalid("training audio canonical_conversion")
    return TrainingAudioForm(
        _positive(obj.get("sample_rate_hz"), "sample rate"),
        _positive(obj.get("channels"), "channel count"),
        canonical,
    )


def _reading_policy(fields: dict[str, object]) -> ReadingPolicy:
    floor: float | None = None
    if "confidence_floor" in fields:
        value = fields["confidence_floor"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise _invalid("confidence floor")
        floor = float(value)
    if "proven_language_set" not in fields:
        return ReadingPolicy(floor)
    block = _obj(fields["proven_language_set"], "proven language set")
    if block.keys() != {"id", "languages"}:
        raise _invalid("proven language set")
    identifier = _text(block["id"], "proven language set id")
    if any(map(str.isspace, identifier)):
        raise _invalid("proven language set id")
    languages: list[LanguageHint] = []
    for item in _items(block["languages"], "proven languages"):
        if item not in ("en", "es", "pt") or item in languages:
            raise _invalid("proven languages")
        languages.append(item)
    if not languages:
        raise _invalid("proven languages")
    return ReadingPolicy(floor, identifier, tuple(languages))


def _calibration(value: object) -> Calibration:
    block = _obj(value, "calibration")
    if (
        block.keys() != {"method", "temperature", "fitted_on", "n_samples", "pre_ece", "post_ece"}
        or block["method"] != "temperature_scaling"
        or block["fitted_on"] != "dev"
    ):
        raise _invalid("calibration")

    def number(key: str) -> float:
        value = block[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _invalid("calibration")
        try:
            result = float(value)
        except OverflowError:
            raise _invalid("calibration") from None
        if not math.isfinite(result):
            raise _invalid("calibration")
        return result

    temperature, pre_ece, post_ece = map(number, ("temperature", "pre_ece", "post_ece"))
    if temperature <= 0 or not (0 <= pre_ece <= 1 and 0 <= post_ece <= 1):
        raise _invalid("calibration")
    return Calibration(
        temperature, _positive(block["n_samples"], "calibration sample count"), pre_ece, post_ece
    )


def _encoder_runtime(
    value: object, *, encoder_model_id: str
) -> EncoderRuntime | StreamEncoderRuntime:
    block = _obj(value, "encoder runtime")
    kind = block.get("kind")
    is_fastconformer = isinstance(kind, str) and kind in _FASTCONFORMER_RUNTIME_KINDS

    def _validate_sources(raw_sources: object) -> dict[str, str]:
        sources = _obj(raw_sources, "encoder runtime source_sha256")
        expected_files = (
            _FASTCONFORMER_RUNTIME_SOURCE_FILES
            if is_fastconformer
            else _ENCODER_RUNTIME_SOURCE_FILES
        )
        if sources.keys() != set(expected_files):
            raise _invalid("encoder runtime source_sha256")
        validated_sources: dict[str, str] = {}
        for filename in expected_files:
            digest = sources[filename]
            if not isinstance(digest, str) or _DIGEST.fullmatch(digest) is None:
                raise _invalid("encoder runtime source_sha256")
            validated_sources[filename] = digest
        repo_id, _, revision = encoder_model_id.rpartition("@")
        if is_fastconformer:
            from ser._internal.repr.onnx_fastconformer import PINNED_FASTCONFORMER_SOURCE_SHA256

            pinned = PINNED_FASTCONFORMER_SOURCE_SHA256.get((repo_id, revision))
        else:
            from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256

            pinned = PINNED_FILE_SHA256.get((repo_id, revision))
        if pinned is not None and validated_sources != dict(pinned):
            raise _invalid("encoder runtime source_sha256")
        return validated_sources

    if kind in ("onnx-stream-int8", "onnx-stream-fastconformer-int8"):
        expected_stream_keys = {
            "kind",
            "frontend_onnx_sha256",
            "frontend_onnx_size_bytes",
            "step_onnx_sha256",
            "step_onnx_size_bytes",
            "source_sha256",
            "layer",
            "chunk_frames",
            "left_frames",
        }
        if kind == "onnx-stream-fastconformer-int8":
            expected_stream_keys.add("conv_left_frames")
        if block.keys() != expected_stream_keys:
            raise _invalid("stream encoder runtime")
        fe_sha = block["frontend_onnx_sha256"]
        st_sha = block["step_onnx_sha256"]
        if (
            not isinstance(fe_sha, str)
            or _DIGEST.fullmatch(fe_sha) is None
            or not isinstance(st_sha, str)
            or _DIGEST.fullmatch(st_sha) is None
        ):
            raise _invalid("stream encoder runtime sha256")
        conv_left = (
            _positive(block["conv_left_frames"], "stream encoder runtime conv_left_frames")
            if kind == "onnx-stream-fastconformer-int8"
            else None
        )
        stream_kind: Literal["onnx-stream-int8", "onnx-stream-fastconformer-int8"] = (
            "onnx-stream-fastconformer-int8"
            if kind == "onnx-stream-fastconformer-int8"
            else "onnx-stream-int8"
        )
        return StreamEncoderRuntime(
            frontend_onnx_sha256=fe_sha,
            frontend_onnx_size_bytes=_positive(
                block["frontend_onnx_size_bytes"], "stream encoder runtime frontend_onnx_size_bytes"
            ),
            step_onnx_sha256=st_sha,
            step_onnx_size_bytes=_positive(
                block["step_onnx_size_bytes"], "stream encoder runtime step_onnx_size_bytes"
            ),
            source_sha256=_validate_sources(block["source_sha256"]),
            layer=_positive(block["layer"], "stream encoder runtime layer"),
            chunk_frames=_positive(block["chunk_frames"], "stream encoder runtime chunk_frames"),
            left_frames=_positive(block["left_frames"], "stream encoder runtime left_frames"),
            kind=stream_kind,
            conv_left_frames=conv_left,
        )

    if block.keys() != {
        "kind",
        "onnx_sha256",
        "onnx_size_bytes",
        "source_sha256",
        "max_chunk_seconds",
    } or kind not in ("onnx-int8", "onnx-fastconformer-int8"):
        raise _invalid("encoder runtime")
    onnx_sha256 = block["onnx_sha256"]
    if not isinstance(onnx_sha256, str) or _DIGEST.fullmatch(onnx_sha256) is None:
        raise _invalid("encoder runtime onnx_sha256")
    onnx_size_bytes = _positive(block["onnx_size_bytes"], "encoder runtime onnx_size_bytes")
    max_chunk_seconds = block["max_chunk_seconds"]
    if type(max_chunk_seconds) is not int or max_chunk_seconds != 10:
        raise _invalid("encoder runtime max_chunk_seconds")
    offline_kind: Literal["onnx-int8", "onnx-fastconformer-int8"] = (
        "onnx-fastconformer-int8" if kind == "onnx-fastconformer-int8" else "onnx-int8"
    )
    return EncoderRuntime(
        onnx_sha256=onnx_sha256,
        onnx_size_bytes=onnx_size_bytes,
        source_sha256=_validate_sources(block["source_sha256"]),
        kind=offline_kind,
    )


def read_conversion_provenance(data: bytes) -> ConversionProvenance:
    metadata = _decode_json(data, "conversion provenance")
    audio = _audio(metadata.get("training_audio"))
    datasets = tuple(
        _licence(item) for item in _items(metadata.get("datasets"), "dataset licences")
    )
    if audio is None or not datasets:
        raise _invalid("conversion provenance")
    return ConversionProvenance(
        audio,
        datasets,
        _reading_policy(metadata),
        _licence(metadata["encoder"]) if metadata.get("encoder") not in (None, "none") else None,
    )


def read_reading_policy(data: bytes) -> ReadingPolicy:
    fields = _decode_json(data, "reading policy")
    if not fields or fields.keys() - set(_READING_EXTENSIONS):
        raise ValueError(
            "A policy file declares confidence_floor, proven_language_set or both, and no other key."
        )
    return _reading_policy(fields)


def training_inventory_bytes(sample_ids: Iterable[str]) -> bytes:
    """The training inventory whose SHA-256 ``provenance.training_rows_sha256`` records.

    One ``ser.bench.training-inventory/v1`` line per distinct ``sample_id``, stage
    ``fit``, in code-point order: ``json.dumps`` with ``ensure_ascii=False``, sorted keys
    and no spaces, UTF-8, then LF.
    """
    return b"".join(
        json.dumps(
            {"audio_sha256": None, "sample_id": sample_id, "stage": "fit"},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
        for sample_id in sorted(set(sample_ids))
    )


def _label_set_id(labels: tuple[str, ...] | list[str]) -> str:
    return "labels:" + hashlib.sha256(_encode_json(sorted(labels))).hexdigest()


def _fast_features(features: dict[str, object]) -> tuple[int, object, int]:
    if features.get("set") != "handcrafted":
        raise _invalid("feature set")
    feature_version = require_feature_version(features.get("version"))
    dimension = _positive(features.get("dimension"), "feature dimension")
    flags = features.get("enabled")
    if flags is not None:
        enabled = _items(flags, "enabled features")
        if not enabled or enabled != [flag for flag in _FEATURES if flag in enabled]:
            raise _invalid("enabled features")
        if "mfcc_stats" in enabled and (
            feature_version != PORTABLE_FEATURE_VERSION or "mfcc" not in enabled
        ):
            raise _invalid("enabled features")
        if dimension != sum(width for name, width in _FEATURES.items() if name in enabled):
            raise _invalid("feature dimension")
    if (
        features.get("frame_size_seconds"),
        features.get("frame_stride_seconds"),
        features.get("pooling_strategy"),
    ) != (3.0, 1.0, "mean") or isinstance(features.get("frame_stride_seconds"), bool):
        raise _invalid("fast frame layout")
    return dimension, flags, feature_version


def _frame_seconds(value: object, profile: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 1 / 16000 <= value <= sys.float_info.max
    ):
        raise _invalid(f"{profile} frame layout")
    return float(value)


def _silence_gate_dbfs(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not -120.0 <= value <= 0.0
        or not math.isfinite(value)
    ):
        raise _invalid("silence_gate_dbfs")
    return float(value)


def _encoder_spec(features: dict[str, object], profile: str) -> EncoderSpec:
    identifier = _text(features.get("model_id"), "encoder model id")
    if not re.fullmatch(r"[\w-][\w.-]*(?:/[\w-][\w.-]*)?@[0-9a-f]{40}", identifier, re.ASCII):
        raise _invalid("pinned encoder model id")
    pooling_strategy = features.get("pooling_strategy")
    backend_id = features.get("backend_id")
    if (
        not isinstance(backend_id, str)
        or backend_id not in _ALLOWED_ENCODER_BACKENDS[profile]
        or not isinstance(pooling_strategy, str)
        or pooling_strategy not in _POOLING_FEATURE_MULTIPLIERS
    ):
        raise _invalid(f"{profile} encoder or pooling strategy")
    dimension = _positive(features.get("expected_feature_dim"), "feature dimension")
    multiplier = _POOLING_FEATURE_MULTIPLIERS[pooling_strategy]
    if dimension % multiplier:
        raise _invalid(
            "mean/std pooled dimension"
            if pooling_strategy == "mean_std"
            else f"{pooling_strategy} pooled dimension"
        )
    size = _frame_seconds(features.get("frame_size_seconds"), profile)
    stride = _frame_seconds(features.get("frame_stride_seconds"), profile)
    if stride > size:
        raise _invalid(f"{profile} frame layout")
    raw_layer_policy = features.get("encoder_layer_policy")
    if raw_layer_policy is None:
        layer_policy = "last"
    else:
        layer_policy = _text(raw_layer_policy, "encoder layer policy")
    return EncoderSpec(
        identifier,
        dimension,
        size,
        stride,
        layer_policy=layer_policy,
        pooling_strategy=pooling_strategy,
        silence_gate_dbfs=(
            _silence_gate_dbfs(features["silence_gate_dbfs"])
            if "silence_gate_dbfs" in features
            else None
        ),
        backend_id=backend_id,
    )


def verify_artifact(data: bytes) -> VerifiedArtifact:
    """Checks the envelope, provenance and weights before constructing a classifier."""
    if len(data) < len(MAGIC) + 4 or len(data) > MAX_FILE_SIZE:
        raise _invalid("format size")
    magic, version = struct.unpack_from(">10sI", data)
    if magic != MAGIC:
        raise _invalid("format magic")
    if version > VERSION:
        raise ValueError(
            f"The safe model uses newer format version {version}; supported: {VERSION}."
        )
    if version != VERSION:
        raise ValueError(f"Unsupported safe model format version {version}.")
    if len(data) < _HEADER.size + _DIGEST_SIZE:
        raise _invalid("format size")
    body, trailer = memoryview(data)[:-_DIGEST_SIZE], data[-_DIGEST_SIZE:]
    if hashlib.sha256(body).digest() != trailer:
        raise ValueError("The safe model digest does not match.")
    _, _, manifest_size = _HEADER.unpack_from(body)
    start = _HEADER.size + manifest_size
    if not 0 < manifest_size <= _MAX_MANIFEST or start >= len(body):
        raise _invalid("manifest length")
    manifest = _decode_json(data[_HEADER.size : start], "manifest")
    payload = bytes(body[start:])
    if manifest.get("payload_sha256") != hashlib.sha256(payload).hexdigest():
        raise ValueError("The safe model payload digest does not match.")
    if type(manifest.get("format_version")) is not int or manifest["format_version"] != version:
        raise _invalid("manifest version")

    extensions = [key for key in _REQUIRED_EXTENSIONS if key in manifest]
    required = _items(manifest.get("required"), "required extensions")
    if len(required) != len(extensions) or any(key not in required for key in extensions):
        raise _invalid("required extensions")
    reading_policy = _reading_policy(manifest)
    calibration = _calibration(manifest["calibration"]) if "calibration" in manifest else None
    model_id = _text(manifest.get("model_id"), "model id")
    label_set_id = _text(manifest.get("label_set_id"), "label set id")
    if any(c.isspace() for c in model_id + label_set_id):
        raise _invalid("model or label set id")
    labels = tuple(_text(label, "label") for label in _items(manifest.get("labels"), "labels"))
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise _invalid("labels")
    if label_set_id != _label_set_id(labels):
        raise _invalid("label set id")
    features = _obj(manifest.get("features"), "feature contract")
    encoder_spec = None
    profile = manifest.get("profile")
    if isinstance(profile, str) and profile in _ENCODER_BACKENDS:
        encoder_spec = _encoder_spec(features, profile)
        dimension = encoder_spec.expected_feature_dim
        flags = None
        feature_version = 1
    elif profile == "fast":
        dimension, flags, feature_version = _fast_features(features)
    else:
        raise _invalid("profile")
    encoder_runtime: EncoderRuntime | None = None
    stream_encoder_runtime: StreamEncoderRuntime | None = None
    if "encoder_runtime" in manifest:
        if profile != "medium" or encoder_spec is None:
            raise _invalid("encoder runtime profile")
        parsed_runtime = _encoder_runtime(
            manifest["encoder_runtime"],
            encoder_model_id=encoder_spec.model_id,
        )
        runtime_is_fc = parsed_runtime.kind in _FASTCONFORMER_RUNTIME_KINDS
        spec_is_fc = encoder_spec.backend_id == "onnx_fastconformer"
        if runtime_is_fc != spec_is_fc:
            raise _invalid("encoder runtime backend mismatch")
        if isinstance(parsed_runtime, StreamEncoderRuntime):
            stream_encoder_runtime = parsed_runtime
        else:
            encoder_runtime = parsed_runtime
    elif encoder_spec is not None and encoder_spec.backend_id == "onnx_fastconformer":
        raise _invalid("fastconformer encoder runtime required")
    if "encoder_layer_policy" in manifest:
        if encoder_spec is None:
            raise _invalid("encoder layer policy profile")
        top_layer_policy = _text(manifest["encoder_layer_policy"], "encoder layer policy")
        if top_layer_policy == "last" or top_layer_policy != encoder_spec.layer_policy:
            raise _invalid("encoder layer policy")
    elif encoder_spec is not None and encoder_spec.layer_policy != "last":
        raise _invalid("encoder layer policy")
    training_audio = _audio(features.get("training_audio"))
    if profile == "accurate" and training_audio != TrainingAudioForm(16000, 1, True):
        raise _invalid("accurate training audio")

    provenance = _obj(manifest.get("provenance"), "provenance")
    encoder = _licence(provenance.get("encoder")) if encoder_spec is not None else None
    if encoder_spec is None and provenance.get("encoder") != "none":
        raise _invalid("encoder licence")
    datasets = tuple(
        _licence(record) for record in _items(provenance.get("datasets"), "dataset licences")
    )
    split = provenance.get("split_ledger_digest")
    if split is not None and _DIGEST.fullmatch(_text(split, "split digest")) is None:
        raise _invalid("split digest")
    rows = provenance.get("training_rows_sha256")
    if "training_rows_sha256" in provenance and (
        not isinstance(rows, str) or _DIGEST.fullmatch(rows) is None
    ):
        raise _invalid("training rows digest")
    ser_version = provenance.get("ser_version")
    if ser_version is not None:
        _text(ser_version, "SER version")
    try:
        created = datetime.fromisoformat(_text(provenance.get("created_at"), "creation time"))
        if created.utcoffset() != UTC.utcoffset(None):
            raise _invalid("creation time")
    except ValueError:
        raise _invalid("creation time") from None
    if "head_architecture" in manifest:
        if manifest["head_architecture"] != _HEAD_ARCHITECTURE_RES_LN_GELU:
            raise _invalid("head architecture")
    if "vad_trunk" in manifest:
        if manifest["vad_trunk"] != _VAD_TRUNK_LN_GELU_TANH:
            raise _invalid("vad trunk declaration")
    weights = _read_weights(payload, dimension=dimension, labels=labels)
    if ("head_architecture" in manifest) != (weights.residual_head is not None):
        raise _invalid("head architecture mismatch")
    if ("vad_trunk" in manifest) != (weights.vad_trunk is not None):
        raise _invalid("vad trunk mismatch")
    return VerifiedArtifact(
        manifest,
        payload,
        model_id,
        label_set_id,
        labels,
        dimension,
        training_audio,
        datasets,
        tuple(cast(list[str], flags)) if flags is not None else None,
        feature_version,
        reading_policy,
        weights,
        cast(Literal["fast", "medium", "accurate"], profile),
        cast(str | None, rows),
        calibration=calibration,
        encoder_spec=encoder_spec,
        encoder=encoder or "none",
        encoder_runtime=encoder_runtime,
        stream_encoder_runtime=stream_encoder_runtime,
    )


def load_classifier_payload(
    payload: bytes,
    *,
    labels: tuple[str, ...],
    dimension: int,
    encoder_spec: EncoderSpec | None = None,
    temperature: float | None = None,
) -> SafeClassifier:
    """Rebuilds a classifier from the analyser's previously verified payload."""
    return SafeClassifier(
        _read_weights(payload, dimension=dimension, labels=labels),
        labels,
        dimension,
        encoder_spec=encoder_spec,
        temperature=temperature,
    )


def _policy_extensions(reading_policy: ReadingPolicy) -> dict[str, object]:
    extensions: dict[str, object] = {}
    if reading_policy.confidence_floor is not None:
        extensions["confidence_floor"] = reading_policy.confidence_floor
    if (
        reading_policy.proven_language_set_id is not None
        or reading_policy.proven_languages is not None
    ):
        extensions["proven_language_set"] = {
            "id": reading_policy.proven_language_set_id,
            "languages": reading_policy.proven_languages,
        }
    return extensions


def _frame(manifest: dict[str, object], payload: bytes) -> bytes:
    header = _encode_json(manifest)
    body = _HEADER.pack(MAGIC, VERSION, len(header)) + header + payload
    artifact = body + hashlib.sha256(body).digest()
    verify_artifact(artifact)
    return artifact


def manifest_is_canonical(data: bytes, verified: VerifiedArtifact) -> bool:
    """Whether ``data`` holds ``verified``'s manifest in this writer's encoding."""
    _, _, size = _HEADER.unpack_from(data)
    return data[_HEADER.size : _HEADER.size + size] == _encode_json(verified.manifest)


def declare_reading_policy(verified: VerifiedArtifact, reading_policy: ReadingPolicy) -> bytes:
    """The verified model with only its reading policy replaced by ``reading_policy``."""
    extensions = _policy_extensions(reading_policy)
    if not extensions:
        raise ValueError("A reading policy declares a confidence floor or a proven-language set.")
    kept = {
        key: value
        for key, value in verified.manifest.items()
        if key != "required" and key not in _READING_EXTENSIONS
    }
    manifest = {**kept, **extensions}
    manifest["required"] = [key for key in _REQUIRED_EXTENSIONS if key in manifest]
    return _frame(manifest, verified.payload)


def declare_calibration(verified: VerifiedArtifact, calibration: Calibration) -> bytes:
    """Attach calibration to verified weights."""
    manifest = {**verified.manifest, "calibration": asdict(calibration)}
    manifest["required"] = [key for key in _REQUIRED_EXTENSIONS if key in manifest]
    return _frame(manifest, verified.payload)


def encode_model(
    model: object,
    *,
    model_id: str,
    encoder_model_id: str | None = None,
    profile: Literal["fast", "medium", "accurate"] | None = None,
    encoder_licence: LicenceRecord | None = None,
    training_audio: TrainingAudioForm | None = None,
    enabled_features: tuple[str, ...] | None = None,
    feature_version: int,
    frame_size_seconds: float = 3.0,
    frame_stride_seconds: float = 1.0,
    pooling_strategy: str = "mean",
    silence_gate_dbfs: float | None = None,
    datasets: tuple[LicenceRecord, ...] = (),
    split_ledger_digest: str | None = None,
    ser_version: str | None = None,
    created_at: str | None = None,
    reading_policy: ReadingPolicy = _NO_READING_POLICY,
    training_rows_sha256: str | None = None,
    encoder_runtime: EncoderRuntime | StreamEncoderRuntime | None = None,
    encoder_layer_policy: str | None = None,
    torch_head_training: dict[str, object] | None = None,
    vad_head: tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]] | None = None,
    vad_trunk: DecoupledVadTrunkWeights | None = None,
) -> bytes:
    """Converts a fitted estimator's numeric prediction state to safe bytes."""
    if vad_head is not None and vad_trunk is not None:
        raise _invalid("vad head and vad trunk are mutually exclusive")

    if profile is None:
        profile = "fast" if encoder_model_id is None else "medium"
    extensions = _policy_extensions(reading_policy)

    if isinstance(model, ScaledResidualHead):
        if vad_head is not None:
            raise _invalid("shared vad head requires mlp layers")
        if (
            not isinstance(model.classes, tuple)
            or len(model.classes) < 2
            or len(set(model.classes)) != len(model.classes)
            or not all(isinstance(label, str) and label.strip() for label in model.classes)
        ):
            raise _invalid("classifier classes")
        labels = list(model.classes)
        expected_out = 1 if len(labels) == 2 else len(labels)
        residual_json, dimension = _encode_residual_head(
            model.residual_head, expected_out=expected_out
        )
        if model.mean is not None and (
            not isinstance(model.mean, np.ndarray)
            or model.mean.ndim != 1
            or model.mean.size != dimension
            or not np.all(np.isfinite(model.mean))
        ):
            raise _invalid("scaler state")
        if model.scale is not None and (
            not isinstance(model.scale, np.ndarray)
            or model.scale.ndim != 1
            or model.scale.size != dimension
            or not np.all(np.isfinite(model.scale))
            or np.any(model.scale <= 0)
        ):
            raise _invalid("scaler state")
        payload_obj: dict[str, object] = {
            "activation": "gelu",
            "output": "logistic" if len(labels) == 2 else "softmax",
            "residual_head": residual_json,
            "mean": _array_json(model.mean) if model.mean is not None else None,
            "scale": _array_json(model.scale) if model.scale is not None else None,
        }
        extensions["head_architecture"] = _HEAD_ARCHITECTURE_RES_LN_GELU
    else:
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        scaler: StandardScaler | None = None
        if isinstance(model, Pipeline) and type(model) is Pipeline:
            if len(model.steps) != 2 or type(model.steps[0][1]) is not StandardScaler:
                raise InvalidModelDataError(
                    "The safe artifact requires a StandardScaler and MLPClassifier."
                )
            scaler, model = model.steps[0][1], model.steps[1][1]
        if (
            not isinstance(model, MLPClassifier)
            or type(model) is not MLPClassifier
            or not hasattr(model, "coefs_")
        ):
            raise InvalidModelDataError("The safe artifact requires a fitted MLPClassifier.")
        classes = np.asarray(model.classes_)
        if (
            classes.ndim != 1
            or classes.dtype.kind not in {"U", "O"}
            or not all(isinstance(label, str) for label in classes)
        ):
            raise _invalid("classifier classes")
        labels = list(map(str, classes))
        use_float32_weights = profile in _ENCODER_BACKENDS and pooling_strategy != "mean_std"

        def _layer_array(array: object) -> object:
            if use_float32_weights and isinstance(array, np.ndarray) and array.dtype == np.float64:
                return array.astype(np.float32, copy=False)
            return array

        payload_obj = {
            "activation": model.activation,
            "output": model.out_activation_,
            "layers": [
                {
                    "coefs": _array_json(_layer_array(coefs)),
                    "bias": _array_json(_layer_array(bias)),
                }
                for coefs, bias in zip(model.coefs_, model.intercepts_, strict=True)
            ],
            "mean": _array_json(scaler.mean_) if scaler is not None and scaler.with_mean else None,
            "scale": _array_json(scaler.scale_) if scaler is not None and scaler.with_std else None,
        }
        dimension = int(model.coefs_[0].shape[0])
        if vad_head is not None:
            if not isinstance(vad_head, tuple) or len(vad_head) != 2:
                raise _invalid("vad head")
            raw_vad_coefs, raw_vad_bias = vad_head
            vad_coefs = _layer_array(raw_vad_coefs)
            vad_bias = _layer_array(raw_vad_bias)
            if (
                not isinstance(vad_coefs, np.ndarray)
                or not isinstance(vad_bias, np.ndarray)
                or vad_coefs.dtype.name not in {"float32", "float64"}
                or vad_bias.dtype.name not in {"float32", "float64"}
                or vad_coefs.dtype != vad_bias.dtype
            ):
                raise _invalid("vad head dtype")
            penultimate_width = int(model.coefs_[-1].shape[0])
            if (
                vad_coefs.shape != (penultimate_width, 3)
                or vad_bias.shape != (3,)
                or not (np.all(np.isfinite(vad_coefs)) and np.all(np.isfinite(vad_bias)))
            ):
                raise _invalid("vad head dimensions or values")
            payload_obj["vad_head"] = {
                "coefs": _array_json(vad_coefs),
                "bias": _array_json(vad_bias),
            }

    if vad_trunk is not None:
        payload_obj["vad_trunk"] = _encode_vad_trunk(vad_trunk, dimension=dimension)
        extensions["vad_trunk"] = _VAD_TRUNK_LN_GELU_TANH

    payload = _encode_json(payload_obj)
    features: dict[str, object] = {
        "frame_size_seconds": frame_size_seconds,
        "frame_stride_seconds": frame_stride_seconds,
        "pooling_strategy": pooling_strategy,
        "training_audio": asdict(training_audio) if training_audio is not None else None,
    }
    if silence_gate_dbfs is not None:
        features["silence_gate_dbfs"] = _silence_gate_dbfs(silence_gate_dbfs)
    if encoder_runtime is not None:
        if profile != "medium":
            raise _invalid("encoder runtime profile")
        extensions["encoder_runtime"] = {
            k: v for k, v in asdict(encoder_runtime).items() if v is not None
        }
    if encoder_layer_policy is not None and encoder_layer_policy != "last":
        if profile == "fast":
            raise _invalid("fast encoder layer policy")
        features["encoder_layer_policy"] = encoder_layer_policy
        extensions["encoder_layer_policy"] = encoder_layer_policy
    if profile == "fast":
        if encoder_model_id is not None:
            raise _invalid("fast encoder model id")
        features.update(
            set="handcrafted",
            version=feature_version,
            dimension=dimension,
            enabled=enabled_features,
        )
    else:
        if encoder_model_id is None:
            raise _invalid("pinned encoder model id")
        resolved_backend_id = (
            "onnx_fastconformer"
            if (
                profile == "medium"
                and encoder_runtime is not None
                and encoder_runtime.kind in _FASTCONFORMER_RUNTIME_KINDS
            )
            else _ENCODER_BACKENDS[profile]
        )
        features.update(
            backend_id=resolved_backend_id,
            model_id=encoder_model_id,
            expected_feature_dim=dimension,
        )
        _encoder_spec(features, profile)
        if encoder_licence is None:
            from ser._internal.config.schema import default_profile_model_id
            from ser._internal.license_check import get_backend_policy

            repo = encoder_model_id.split("@")[0]
            if resolved_backend_id == "onnx_fastconformer":
                from ser._internal.repr.onnx_fastconformer import PINNED_FASTCONFORMER_LICENCES

                resolved_licence = PINNED_FASTCONFORMER_LICENCES.get(repo)
                if resolved_licence is None:
                    raise _invalid("encoder licence")
                encoder_licence = resolved_licence
            else:
                policy = get_backend_policy(resolved_backend_id)
                if policy is None or repo != default_profile_model_id(profile).partition("@")[0]:
                    raise _invalid("encoder licence")
                encoder_licence = LicenceRecord(repo, policy.license_id, "open", policy.source_url)
    resolved_created_at = (
        created_at
        if created_at is not None
        else model_created_at() or datetime.now(UTC).isoformat()
    )
    return _frame(
        {
            "format_version": VERSION,
            "required": [key for key in _REQUIRED_EXTENSIONS if key in extensions],
            **extensions,
            "profile": profile,
            "model_id": model_id,
            "label_set_id": _label_set_id(labels),
            "labels": labels,
            "features": features,
            "provenance": {
                "encoder": asdict(encoder_licence) if encoder_licence is not None else "none",
                "datasets": [asdict(dataset) for dataset in datasets],
                "split_ledger_digest": split_ledger_digest,
                **(
                    {"training_rows_sha256": training_rows_sha256}
                    if training_rows_sha256 is not None
                    else {}
                ),
                **(
                    {"torch_head_training": dict(torch_head_training)}
                    if torch_head_training is not None
                    else {}
                ),
                "ser_version": ser_version,
                "created_at": resolved_created_at,
            },
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        },
        payload,
    )
