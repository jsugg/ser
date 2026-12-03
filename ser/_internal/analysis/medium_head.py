"""Head loading and serialization seam for the ``medium`` analysis backend.

This module isolates medium head persistence from ``ser/_internal/analysis/artifact.py``
and ``ser/_internal/models/artifact_*.py`` so the safe artifact format work can join
here without editing those files.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.config.schema import default_profile_model_id
from ser._internal.heads.torch_head import build_torch_mlp_head, forward_torch_head
from ser._internal.models.artifact_safe import load_classifier_payload
from ser._internal.utils.numerical import import_numerical

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
else:
    np = import_numerical("numpy")

MEDIUM_BACKEND_ID = "hf_xlsr"
DEFAULT_MEDIUM_ENCODER_MODEL_ID = default_profile_model_id("medium")
DEFAULT_MEDIUM_WINDOW_SIZE_S = 1.0
DEFAULT_MEDIUM_WINDOW_STRIDE_S = 1.0
DEFAULT_MEDIUM_MAX_CHUNK_S = 30.0
TORCH_MLP_HEAD_FORMAT = "medium-torch-mlp/v1"


class MediumHeadScorer(Protocol):
    """Scores pooled embedding rows into class probabilities."""

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float32 | np.float64]:
        """Returns a 2D probability matrix aligned with the head's labels."""
        ...


@dataclass(frozen=True)
class LoadedMediumHead:
    """Deserialized medium classifier head plus its runtime metadata."""

    scorer: MediumHeadScorer
    labels: tuple[str, ...]
    expected_feature_size: int | None
    encoder_model_id: str
    window_size_seconds: float
    window_stride_seconds: float
    max_chunk_seconds: float


class _TorchMlpScorer:
    """Wraps a ``torch.nn.Module`` from ``ser._internal.heads`` for probability scoring."""

    def __init__(self, head: object) -> None:
        eval_fn = getattr(head, "eval", None)
        if callable(eval_fn):
            eval_fn()
        self._head = head

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        logits = forward_torch_head(self._head, features)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        totals = np.sum(exponentials, axis=1, keepdims=True)
        return np.asarray(exponentials / totals, dtype=np.float64)


class _SklearnMediumScorer:
    """Wraps a legacy scikit-learn classifier head."""

    def __init__(self, model: object) -> None:
        self._model = model

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        predict_proba = getattr(self._model, "predict_proba", None)
        if not callable(predict_proba):
            raise ValueError("Medium classifier does not expose predict_proba.")
        from ser._internal.analysis.legacy import capture_legacy_warnings

        with capture_legacy_warnings():
            return np.asarray(predict_proba(features), dtype=np.float64)


def serialize_torch_mlp_head(
    head: object,
    *,
    input_dim: int,
    hidden_dims: tuple[int, ...],
    labels: tuple[str, ...],
    dropout: float = 0.0,
    encoder_model_id: str = DEFAULT_MEDIUM_ENCODER_MODEL_ID,
    window_size_seconds: float = DEFAULT_MEDIUM_WINDOW_SIZE_S,
    window_stride_seconds: float = DEFAULT_MEDIUM_WINDOW_STRIDE_S,
    max_chunk_seconds: float = DEFAULT_MEDIUM_MAX_CHUNK_S,
) -> bytes:
    """Serializes a torch MLP head to a pickle-free JSON payload."""
    torch_module = import_numerical("torch")
    state_dict_fn = getattr(head, "state_dict", None)
    if not callable(state_dict_fn):
        raise ValueError("Head must expose state_dict().")
    raw_state = cast(dict[str, Any], state_dict_fn())
    encoded_tensors: dict[str, dict[str, object]] = {}
    for key, tensor in raw_state.items():
        array = np.ascontiguousarray(
            tensor.detach().cpu().to(torch_module.float32).numpy(), dtype=np.float32
        )
        encoded_tensors[key] = {
            "shape": list(array.shape),
            "data_b64": base64.b64encode(array.tobytes()).decode("ascii"),
        }
    payload = {
        "format": TORCH_MLP_HEAD_FORMAT,
        "input_dim": input_dim,
        "hidden_dims": list(hidden_dims),
        "dropout": float(dropout),
        "labels": list(labels),
        "encoder_model_id": encoder_model_id,
        "window_size_seconds": float(window_size_seconds),
        "window_stride_seconds": float(window_stride_seconds),
        "max_chunk_seconds": float(max_chunk_seconds),
        "state_dict": encoded_tensors,
    }
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def _positive_float(raw: object, default: float) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("Expected a positive finite float.")
    value = float(raw)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("Expected a positive finite float.")
    return value


def _load_torch_mlp_payload(payload: bytes) -> LoadedMediumHead:
    raw = json.loads(payload.decode("utf-8"))
    if not isinstance(raw, dict) or raw.get("format") != TORCH_MLP_HEAD_FORMAT:
        raise ValueError("Unsupported medium head payload format.")
    input_dim = raw.get("input_dim")
    raw_hidden_dims = raw.get("hidden_dims")
    raw_dropout = raw.get("dropout", 0.0)
    raw_labels = raw.get("labels")
    raw_state = raw.get("state_dict")
    if (
        isinstance(input_dim, bool)
        or not isinstance(input_dim, int)
        or input_dim <= 0
        or not isinstance(raw_hidden_dims, list)
        or not all(
            isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in raw_hidden_dims
        )
        or isinstance(raw_dropout, bool)
        or not isinstance(raw_dropout, (int, float))
        or not isinstance(raw_labels, list)
        or not raw_labels
        or not all(isinstance(label, str) and label for label in raw_labels)
        or not isinstance(raw_state, dict)
    ):
        raise ValueError("Invalid medium torch head payload.")

    labels = tuple(raw_labels)
    hidden_dims = tuple(raw_hidden_dims)
    torch_module = import_numerical("torch")
    head = build_torch_mlp_head(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        output_dim=len(labels),
        dropout=float(raw_dropout),
    )
    restored_state: dict[str, object] = {}
    for key, entry in raw_state.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            raise ValueError("Invalid tensor entry in medium head state_dict.")
        shape = entry.get("shape")
        data_b64 = entry.get("data_b64")
        if (
            not isinstance(shape, list)
            or not all(
                isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
            )
            or not isinstance(data_b64, str)
        ):
            raise ValueError("Invalid tensor shape or encoding in medium head state_dict.")
        raw_bytes = base64.b64decode(data_b64.encode("ascii"))
        array = np.frombuffer(raw_bytes, dtype=np.float32).reshape(tuple(shape)).copy()
        restored_state[key] = torch_module.from_numpy(array)

    load_state_dict = getattr(head, "load_state_dict", None)
    if not callable(load_state_dict):
        raise ValueError("Torch head does not expose load_state_dict().")
    load_state_dict(restored_state, strict=True)

    raw_encoder_id = raw.get("encoder_model_id", DEFAULT_MEDIUM_ENCODER_MODEL_ID)
    if not isinstance(raw_encoder_id, str) or not raw_encoder_id.strip():
        raise ValueError("Medium head encoder_model_id must be a non-empty string.")
    return LoadedMediumHead(
        scorer=_TorchMlpScorer(head),
        labels=labels,
        expected_feature_size=input_dim,
        encoder_model_id=raw_encoder_id.strip(),
        window_size_seconds=_positive_float(
            raw.get("window_size_seconds"), DEFAULT_MEDIUM_WINDOW_SIZE_S
        ),
        window_stride_seconds=_positive_float(
            raw.get("window_stride_seconds"), DEFAULT_MEDIUM_WINDOW_STRIDE_S
        ),
        max_chunk_seconds=_positive_float(raw.get("max_chunk_seconds"), DEFAULT_MEDIUM_MAX_CHUNK_S),
    )


def _load_legacy_medium_head(payload: bytes) -> LoadedMediumHead:
    from ser._internal.analysis.legacy import load_legacy

    loaded, _ = load_legacy(payload)
    metadata = loaded.artifact_metadata
    if metadata is None or metadata.get("backend_id") != MEDIUM_BACKEND_ID:
        raise ValueError("The legacy model is incompatible with medium analysis.")
    labels = tuple(map(str, loaded.model.classes_))
    raw_encoder_id = metadata.get("backend_model_id")
    encoder_model_id = (
        raw_encoder_id.strip()
        if isinstance(raw_encoder_id, str) and raw_encoder_id.strip()
        else DEFAULT_MEDIUM_ENCODER_MODEL_ID
    )
    return LoadedMediumHead(
        scorer=_SklearnMediumScorer(loaded.model),
        labels=labels,
        expected_feature_size=loaded.expected_feature_size,
        encoder_model_id=encoder_model_id,
        window_size_seconds=_positive_float(
            metadata.get("frame_size_seconds"), DEFAULT_MEDIUM_WINDOW_SIZE_S
        ),
        window_stride_seconds=_positive_float(
            metadata.get("frame_stride_seconds"), DEFAULT_MEDIUM_WINDOW_STRIDE_S
        ),
        max_chunk_seconds=DEFAULT_MEDIUM_MAX_CHUNK_S,
    )


def load_medium_head(request: BackendLoadRequest) -> LoadedMediumHead:
    """Deserializes the medium classifier head and validates it against the manifest."""
    if request.artifact_format == "legacy-pickle":
        if not request.manifest.baseline:
            raise ValueError("Legacy medium pickle requires baseline opt-in.")
        loaded = _load_legacy_medium_head(request.payload)
    elif request.encoder_spec is not None:
        spec = request.encoder_spec
        labels = request.manifest.identity.labels
        classifier = load_classifier_payload(
            request.payload,
            labels=labels,
            dimension=spec.expected_feature_dim,
            temperature=request.temperature,
        )
        loaded = LoadedMediumHead(
            classifier,
            labels,
            spec.expected_feature_dim,
            spec.model_id,
            spec.frame_size_seconds,
            spec.frame_stride_seconds,
            DEFAULT_MEDIUM_MAX_CHUNK_S,
        )
    else:
        loaded = _load_torch_mlp_payload(request.payload)

    manifest_labels = request.manifest.identity.labels
    if len(loaded.labels) != len(manifest_labels) or set(loaded.labels) != set(manifest_labels):
        raise ValueError("The medium head labels do not match its manifest.")
    return loaded


__all__ = [
    "DEFAULT_MEDIUM_ENCODER_MODEL_ID",
    "DEFAULT_MEDIUM_MAX_CHUNK_S",
    "DEFAULT_MEDIUM_WINDOW_SIZE_S",
    "DEFAULT_MEDIUM_WINDOW_STRIDE_S",
    "LoadedMediumHead",
    "MEDIUM_BACKEND_ID",
    "MediumHeadScorer",
    "TORCH_MLP_HEAD_FORMAT",
    "load_medium_head",
    "serialize_torch_mlp_head",
]
