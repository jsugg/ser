"""Medium training on embeddings from the verified ONNX Int8 XLS-R graph (ADR 0009)."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ser._internal.config.schema import MediumOnnxEncoder
from ser._internal.models.artifact_safe import EncoderRuntime
from ser._internal.repr.backend import EncodedSequence, FeatureMatrix, PoolingWindow
from ser._internal.repr.onnx_xlsr import (
    ONNX_MAX_CHUNK_SECONDS,
    OnnxGraphNotPinned,
    OnnxXLSRBackend,
    PinnedOnnxGraph,
    load_verified_onnx_encoder,
    require_pinned_onnx_graph,
)
from ser.config import AppConfig

EXPORT_RECORD_FILENAME: Final[str] = "export-record.json"
ONNX_RUNTIME_DEVICE: Final[str] = "cpu"
ONNX_RUNTIME_DTYPE: Final[str] = "onnx-int8"
_RECORD_SCHEMA: Final[str] = "ser.medium.onnx-export-record/v1"
_RECORD_MAX_BYTES: Final[int] = 64 * 1024


def selected_onnx_encoder(settings: AppConfig) -> MediumOnnxEncoder | None:
    """Returns the Int8 graph record medium training encodes with, if one was selected."""
    return getattr(getattr(settings, "medium_training", None), "onnx_encoder", None)


def encoder_runtime_for(encoder: MediumOnnxEncoder) -> EncoderRuntime:
    """Returns the `.ser` ``encoder_runtime`` block for a head fitted on this graph."""
    return EncoderRuntime(
        onnx_sha256=encoder.onnx_sha256,
        onnx_size_bytes=encoder.onnx_size_bytes,
        source_sha256=dict(encoder.source_sha256),
    )


def encoder_runtime_report(encoder: MediumOnnxEncoder) -> dict[str, object]:
    """Returns the training-report record of the Int8 encoder, without local paths."""
    report: dict[str, object] = {
        "kind": "onnx-int8",
        "onnx_sha256": encoder.onnx_sha256,
        "onnx_size_bytes": encoder.onnx_size_bytes,
        "source_sha256": dict(encoder.source_sha256),
        "max_chunk_seconds": ONNX_MAX_CHUNK_SECONDS,
        "opset_version": encoder.opset_version,
        "quantization_options": _options_json(encoder.quantization_options),
    }
    if encoder.layer_policy != "last":
        report["layer_policy"] = encoder.layer_policy
    return report


def onnx_graph_path(settings: AppConfig, explicit: str | None = None) -> Path:
    """Resolves the Int8 graph location only once ONNX training is selected."""
    try:
        if explicit is not None:
            path = Path(explicit).expanduser()
        elif settings.models.medium_onnx_path is not None:
            path = settings.models.medium_onnx_path
        elif override := os.environ.get("SER_MEDIUM_ONNX_PATH", "").strip():
            path = Path(override).expanduser()
        else:
            path = settings.models.model_cache_dir / "onnx" / "medium-xlsr-int8.onnx"
        return Path(os.path.abspath(path))
    except (OSError, RuntimeError, TypeError, ValueError):
        raise ValueError("The medium ONNX encoder graph path is invalid.") from None


def read_export_record(
    onnx_path: Path, *, model_id: str, layer_policy: str | None = None
) -> MediumOnnxEncoder:
    """Checks the graph's export record against the project's pin for ``model_id``.

    The digest, size, opset and quantisation come from the pinned graph for the active encoder
    layer policy (``SER_ENCODER_LAYER_POLICY`` unless ``layer_policy`` is given), never from the
    record, which only has to agree with them. The default ``last`` record carries no
    ``layer_policy`` key; any other policy must record exactly the pinned one. The graph bytes
    are verified against the pin when the encoder loads.
    """
    from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256
    from ser._internal.repr.layer_selection import resolve_layer_selection_policy

    active_layer_policy = (
        resolve_layer_selection_policy().policy_id if layer_policy is None else layer_policy
    )
    repo_id, _, revision = model_id.rpartition("@")
    sources = PINNED_FILE_SHA256.get((repo_id, revision))
    try:
        graph: PinnedOnnxGraph | None = require_pinned_onnx_graph(
            model_id, layer_policy=active_layer_policy
        )
    except OnnxGraphNotPinned:
        graph = None
    if sources is None or graph is None:
        if active_layer_policy != "last":
            raise ValueError(
                f"Int8 medium training with encoder layer policy {active_layer_policy!r} "
                f"requires a pinned Int8 graph exported with that policy for {model_id}."
            )
        raise ValueError(f"Int8 medium training requires a pinned Int8 graph, not {model_id}.")
    if not onnx_path.is_file():
        raise ValueError(f"The medium ONNX encoder graph {onnx_path.name} is missing.")
    record_path = onnx_path.with_name(EXPORT_RECORD_FILENAME)
    try:
        with record_path.open("rb") as handle:
            raw = handle.read(_RECORD_MAX_BYTES + 1)
    except FileNotFoundError:
        raise ValueError(
            f"{EXPORT_RECORD_FILENAME} is missing beside {onnx_path.name}; "
            "provision the graph with its export record."
        ) from None
    except OSError:
        raise ValueError(f"{EXPORT_RECORD_FILENAME} cannot be read.") from None
    if len(raw) > _RECORD_MAX_BYTES:
        raise ValueError(f"{EXPORT_RECORD_FILENAME} is too large.")
    try:
        record = json.loads(raw)
    except ValueError:
        raise ValueError(f"{EXPORT_RECORD_FILENAME} is not a JSON object.") from None
    if not isinstance(record, dict):
        raise ValueError(f"{EXPORT_RECORD_FILENAME} is not a JSON object.")
    expected: dict[str, object] = {
        "schema": _RECORD_SCHEMA,
        "kind": "onnx-int8",
        "source_id": model_id,
        "source_sha256": dict(sources),
        "onnx_sha256": graph.sha256,
        "onnx_size_bytes": graph.size_bytes,
        "max_chunk_seconds": ONNX_MAX_CHUNK_SECONDS,
        "opset_version": graph.opset_version,
        "quantization_options": _options_json(graph.quantization_options),
    }
    if active_layer_policy == "last":
        if "layer_policy" in record:
            raise ValueError(
                f"{EXPORT_RECORD_FILENAME} layer_policy does not match the pinned Int8 graph "
                f"for {model_id}."
            )
    else:
        expected["layer_policy"] = graph.layer_policy
    for key, value in expected.items():
        if key not in record or not _same_json(record[key], value):
            raise ValueError(
                f"{EXPORT_RECORD_FILENAME} {key} does not match the pinned Int8 graph for "
                f"{model_id}."
            )
    return MediumOnnxEncoder(
        onnx_sha256=graph.sha256,
        onnx_size_bytes=graph.size_bytes,
        source_sha256=tuple(sorted(sources.items())),
        opset_version=graph.opset_version,
        quantization_options=graph.quantization_options,
        layer_policy=graph.layer_policy,
    )


def _options_json(options: tuple[tuple[str, object], ...]) -> dict[str, object]:
    return {key: list(value) if isinstance(value, tuple) else value for key, value in options}


def _same_json(actual: object, expected: object) -> bool:
    """Equality that also tells ``True`` from ``1`` and ``10.0`` from ``10``."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        return actual.keys() == expected.keys() and all(
            _same_json(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        assert isinstance(actual, list)
        return len(actual) == len(expected) and all(
            _same_json(item, value) for item, value in zip(actual, expected, strict=True)
        )
    return actual == expected


class OnnxTrainingEncoder:
    """Training feature backend over the verified Int8 graph, without Torch."""

    def __init__(self, encoder: OnnxXLSRBackend, *, model_id: str) -> None:
        self._encoder = encoder
        self._model_id, _, self._revision = model_id.rpartition("@")
        from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256

        self._source_sha256 = dict(PINNED_FILE_SHA256[(self._model_id, self._revision)])

    @property
    def backend_id(self) -> str:
        return self._encoder.backend_id

    @property
    def feature_dim(self) -> int:
        return self._encoder.feature_dim

    @property
    def model_revision(self) -> str:
        """Source commit and graph digest; prepared plans for other graphs do not match."""
        return f"{self._revision}+onnx-int8.{self._encoder.onnx_sha256}"

    @property
    def encoder_provenance(self) -> dict[str, object]:
        return {
            "model_id": self._model_id,
            "revision": self._revision,
            "files": dict(sorted(self._source_sha256.items())),
        }

    def encode_sequence(self, audio: NDArray[np.float32], sample_rate: int) -> EncodedSequence:
        return self._encoder.encode_sequence(audio, sample_rate)

    def pool(self, encoded: EncodedSequence, windows: Sequence[PoolingWindow]) -> FeatureMatrix:
        return self._encoder.pool(encoded, windows)

    def close(self) -> None:
        self._encoder.close()


def build_onnx_training_encoder(
    model_id: str, encoder: MediumOnnxEncoder, settings: AppConfig
) -> OnnxTrainingEncoder:
    """Loads the Int8 graph the source pins for ``model_id`` and the active layer policy.

    ``encoder`` is a caller-supplied record (``ser.api.train`` accepts one), so it is only checked
    against the pin; the digest and size the graph is verified against come from the pin.
    """
    from ser._internal.repr.layer_selection import resolve_layer_selection_policy

    active_policy = resolve_layer_selection_policy().policy_id
    if active_policy != encoder.layer_policy:
        raise ValueError(
            f"SER_ENCODER_LAYER_POLICY={active_policy!r} does not match the pinned "
            f"Int8 ONNX graph's layer policy {encoder.layer_policy!r}."
        )
    pin = require_pinned_onnx_graph(model_id, layer_policy=active_policy)
    if (encoder.onnx_sha256, encoder.onnx_size_bytes) != (pin.sha256, pin.size_bytes):
        raise ValueError(
            f"The Int8 ONNX graph record does not match the pinned Int8 graph for encoder layer "
            f"policy {active_policy!r} and {model_id}."
        )
    loaded = load_verified_onnx_encoder(
        onnx_graph_path(settings),
        expected_sha256=pin.sha256,
        expected_size_bytes=pin.size_bytes,
        max_threads=max(1, os.cpu_count() or 1),
    )
    return OnnxTrainingEncoder(loaded, model_id=model_id)


__all__ = [
    "EXPORT_RECORD_FILENAME",
    "ONNX_RUNTIME_DEVICE",
    "ONNX_RUNTIME_DTYPE",
    "OnnxTrainingEncoder",
    "build_onnx_training_encoder",
    "encoder_runtime_for",
    "encoder_runtime_report",
    "onnx_graph_path",
    "read_export_record",
    "selected_onnx_encoder",
]
