"""Analysis adapter for safe and legacy fast models."""

from __future__ import annotations

import time
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ser._internal.analysis.backend import (
    VAD_DIMENSION_KEYS,
    BackendFrame,
    BackendLoadRequest,
    BackendScores,
    coverage_weighted_dimensions,
    coverage_weighted_mean,
    frame_layout,
)
from ser._internal.features.feature_extractor import fast_feature_flags_for_revision
from ser._internal.models.artifact_safe import SafeClassifier, load_classifier_payload
from ser._internal.repr.handcrafted import HandcraftedBackend
from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE, CanonicalAudio
from ser._internal.utils.feature_version import LEGACY_FEATURE_VERSION, PORTABLE_FEATURE_VERSION
from ser.config import FeatureFlags
from ser.runtime.contracts import LanguageHint

if TYPE_CHECKING:
    from ser._internal.models.artifact_envelope import EmotionClassifier


@dataclass(frozen=True)
class _FastFeatures:
    spans: tuple[tuple[float, float], ...]
    vectors: NDArray[np.float64]


def fast_window_spans(duration_s: float) -> tuple[tuple[float, float], ...]:
    """Return the frame layout fixed by the fast model format."""
    return frame_layout(duration_s, frame_size_s=3.0, stride_s=1.0)


def extract_fast_windows(
    audio: CanonicalAudio,
    extractor: HandcraftedBackend,
    *,
    deadline_monotonic_s: float,
) -> _FastFeatures:
    """Return the handcrafted feature vector for each fast analysis window."""
    spans = fast_window_spans(audio.duration_seconds)
    vectors: list[NDArray[np.float64]] = []
    for start, end in spans:
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        first = round(start * audio.sample_rate)
        last = (
            audio.samples.size if end == audio.duration_seconds else round(end * audio.sample_rate)
        )
        vectors.append(extractor.extract_vector(audio.samples[first:last], audio.sample_rate))
    return _FastFeatures(spans, np.stack(vectors))


def pool_fast_scores(
    spans: tuple[tuple[float, float], ...],
    labels: tuple[str, ...],
    values: NDArray[np.float64],
    *,
    vad_values: NDArray[np.float64] | None = None,
) -> BackendScores:
    """Build frame scores and pool them with the fast utterance rule."""
    if values.shape != (len(spans), len(labels)):
        raise ValueError("Invalid fast probability shape.")
    if vad_values is not None and vad_values.shape != (len(spans), len(VAD_DIMENSION_KEYS)):
        raise ValueError("Invalid fast VAD dimension shape.")
    frames = tuple(
        BackendFrame(
            start,
            end,
            dict(zip(labels, map(float, row), strict=True)),
            dimensions=(
                dict(zip(VAD_DIMENSION_KEYS, map(float, vad_values[idx]), strict=True))
                if vad_values is not None
                else None
            ),
        )
        for idx, ((start, end), row) in enumerate(zip(spans, values, strict=True))
    )
    duration_s = spans[-1][1]
    return BackendScores(
        coverage_weighted_mean(frames, duration_s),
        frames,
        dimensions=coverage_weighted_dimensions(frames, duration_s),
    )


class FastBackend:
    def __init__(
        self,
        model: SafeClassifier | EmotionClassifier,
        labels: tuple[str, ...],
        extractor: HandcraftedBackend,
    ) -> None:
        self._model: SafeClassifier | EmotionClassifier | None = model
        self._labels = labels
        self._extractor = extractor

    @property
    def feature_version(self) -> int:
        return self._extractor.feature_version

    def warm_up(self, *, deadline_monotonic_s: float) -> None:
        rate = CANONICAL_SAMPLE_RATE
        duration = 3.0
        t = np.arange(round(duration * rate), dtype=np.float64) / rate
        tone = 0.25 * np.sin(2 * np.pi * 440 * t)
        samples = (
            tone if self.feature_version == PORTABLE_FEATURE_VERSION else tone.astype(np.float32)
        )
        audio = CanonicalAudio(samples, rate, rate, duration)
        features = self.extract(audio, deadline_monotonic_s=deadline_monotonic_s)
        if time.monotonic() >= deadline_monotonic_s:
            raise TimeoutError
        self.score(features, language=None, deadline_monotonic_s=deadline_monotonic_s)

    def extract(self, audio: CanonicalAudio, *, deadline_monotonic_s: float) -> _FastFeatures:
        return extract_fast_windows(
            audio, self._extractor, deadline_monotonic_s=deadline_monotonic_s
        )

    def score(
        self,
        features: object,
        *,
        language: LanguageHint | None,
        deadline_monotonic_s: float,
        include_dimensions: bool = True,
    ) -> BackendScores:
        if not isinstance(features, _FastFeatures) or self._model is None:
            raise ValueError("Invalid fast analysis state.")
        vad_values: NDArray[np.float64] | None = None
        if isinstance(self._model, SafeClassifier):
            values = np.asarray(self._model.predict_proba(features.vectors), dtype=np.float64)
            if include_dimensions:
                raw_vad = self._model.predict_bounded_vad(features.vectors)
                if raw_vad is not None:
                    vad_values = np.asarray(raw_vad, dtype=np.float64)
        else:
            from ser._internal.analysis.legacy import capture_legacy_warnings

            with capture_legacy_warnings():
                values = np.asarray(self._model.predict_proba(features.vectors), dtype=np.float64)
        return pool_fast_scores(features.spans, self._labels, values, vad_values=vad_values)

    def score_without_dimensions(
        self,
        features: object,
        *,
        language: LanguageHint | None,
        deadline_monotonic_s: float,
    ) -> BackendScores:
        return self.score(
            features,
            language=language,
            deadline_monotonic_s=deadline_monotonic_s,
            include_dimensions=False,
        )

    def close(self) -> None:
        self._model = None


def load_fast(request: BackendLoadRequest) -> FastBackend:
    if request.artifact_format == "safe":
        enabled = request.enabled_features
        if enabled is None:
            raise ValueError("The fast model must specify enabled features.")
        flags = FeatureFlags(
            **{field.name: field.name in enabled for field in fields(FeatureFlags)}
        )
        extractor = HandcraftedBackend(feature_flags=flags, feature_version=request.feature_version)
        labels = request.manifest.identity.labels
        classifier = load_classifier_payload(
            request.payload,
            labels=labels,
            dimension=extractor.feature_dim,
            temperature=request.temperature,
        )
        return FastBackend(classifier, labels, extractor)
    if request.artifact_format != "legacy-pickle" or not request.manifest.baseline:
        raise ValueError("No compatible fast payload format is registered.")
    from ser._internal.analysis.legacy import load_legacy
    from ser._internal.models.artifact_envelope import DEFAULT_BACKEND_ID

    loaded, _ = load_legacy(request.payload)
    metadata = loaded.artifact_metadata
    if metadata is None or metadata["backend_id"] != DEFAULT_BACKEND_ID:
        raise ValueError("The model is incompatible with fast analysis features.")
    flags = request.feature_flags
    if request.feature_version != LEGACY_FEATURE_VERSION:
        flags = fast_feature_flags_for_revision(
            metadata.get("model_revision"), feature_version=request.feature_version
        )
    extractor = HandcraftedBackend(feature_flags=flags, feature_version=request.feature_version)
    if (
        extractor.feature_dim != loaded.expected_feature_size
        or getattr(loaded.model, "n_features_in_", None) != extractor.feature_dim
    ):
        raise ValueError("The model is incompatible with fast analysis features.")
    labels = tuple(map(str, loaded.model.classes_))
    if len(labels) != len(request.manifest.identity.labels) or set(labels) != set(
        request.manifest.identity.labels
    ):
        raise ValueError("The model labels do not match its manifest.")
    return FastBackend(loaded.model, labels, extractor)
