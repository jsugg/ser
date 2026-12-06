"""Accurate-profile execution helpers for the encode/pool/predict pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ser._internal.models.artifact_loading import ModelFeatureMismatchError
from ser._internal.models.artifact_safe import SafeClassifier
from ser._internal.pool import pool_encoded_sequence, temporal_pooling_windows
from ser._internal.repr import EncodedSequence, PoolingWindow
from ser._internal.runtime.postprocessing import (
    build_segment_postprocessing_config,
    postprocess_frame_predictions,
)
from ser.config import ProfileRuntimeConfig
from ser.runtime.schema import (
    OUTPUT_SCHEMA_VERSION,
    FramePrediction,
    InferenceResult,
)

type FeatureMatrix = NDArray[np.float64]
type ConfidenceResult = tuple[list[float], list[dict[str, float] | None]]


class LoadedModelLike(Protocol):
    """Loaded-model contract required for accurate execution."""

    @property
    def model(self) -> object: ...

    @property
    def expected_feature_size(self) -> int | None: ...


def pooling_windows_from_encoded_frames(
    encoded: EncodedSequence,
    *,
    runtime_config: ProfileRuntimeConfig,
) -> list[PoolingWindow]:
    """Create temporal pooling windows from the runtime policy."""

    return temporal_pooling_windows(
        encoded,
        window_size_seconds=runtime_config.pool_window_size_seconds,
        window_stride_seconds=runtime_config.pool_window_stride_seconds,
    )


def run_accurate_inference_once(
    *,
    loaded_model: LoadedModelLike,
    encoded: EncodedSequence,
    runtime_config: ProfileRuntimeConfig,
    predict_labels: Callable[[object, FeatureMatrix], list[str]],
    confidence_and_probabilities: Callable[[object, FeatureMatrix, int], ConfidenceResult],
) -> InferenceResult:
    """Run the pure accurate execution pipeline once for an encoded sequence."""

    model = loaded_model.model
    pooling_strategy = "mean_std"
    if isinstance(model, SafeClassifier) and model.encoder_spec is not None:
        runtime_config = replace(
            runtime_config,
            pool_window_size_seconds=model.encoder_spec.frame_size_seconds,
            pool_window_stride_seconds=model.encoder_spec.frame_stride_seconds,
        )
        pooling_strategy = model.encoder_spec.pooling_strategy
    windows = pooling_windows_from_encoded_frames(
        encoded,
        runtime_config=runtime_config,
    )
    feature_matrix = pool_encoded_sequence(encoded, windows, strategy=pooling_strategy)

    expected_size = loaded_model.expected_feature_size
    if expected_size is not None and int(feature_matrix.shape[1]) != expected_size:
        source = getattr(loaded_model, "source_name", None)
        raise ModelFeatureMismatchError(
            (f"{source}: " if source else "")
            + "Feature vector size mismatch for accurate-profile model. "
            f"Expected {expected_size}, got {int(feature_matrix.shape[1])}."
        )

    predictions = predict_labels(loaded_model.model, feature_matrix)
    confidences, probabilities = confidence_and_probabilities(
        loaded_model.model,
        feature_matrix,
        len(windows),
    )
    frame_predictions = [
        FramePrediction(
            start_seconds=window.start_seconds,
            end_seconds=window.end_seconds,
            emotion=predictions[index],
            confidence=confidences[index],
            probabilities=probabilities[index],
        )
        for index, window in enumerate(windows)
    ]
    return InferenceResult(
        schema_version=OUTPUT_SCHEMA_VERSION,
        segments=postprocess_frame_predictions(
            frame_predictions,
            config=build_segment_postprocessing_config(runtime_config),
        ),
        frames=frame_predictions,
    )


__all__ = [
    "ConfidenceResult",
    "FeatureMatrix",
    "LoadedModelLike",
    "pooling_windows_from_encoded_frames",
    "run_accurate_inference_once",
]
