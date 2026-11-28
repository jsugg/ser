"""A stand-in model for exercising the harness. Its predictions carry no meaning."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
from perf.clips import SAMPLE_RATE_HZ, make_clip
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from ser._internal.features.feature_extractor import extract_feature_from_signal  # noqa: TID251
from ser._internal.models.artifact_envelope import build_model_artifact  # noqa: TID251

LABELS = ("angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised")


def write_stand_in(path: Path, *, seed: int = 0) -> Path:
    """Writes a small legacy-format ``fast`` model fitted on random vectors."""
    size = int(extract_feature_from_signal(make_clip(3.0), SAMPLE_RATE_HZ).shape[0])
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(4 * len(LABELS), size))
    targets = [LABELS[i % len(LABELS)] for i in range(features.shape[0])]
    classifier = MLPClassifier(hidden_layer_sizes=(8,), max_iter=50, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        classifier.fit(features, targets)
    artifact = build_model_artifact(
        classifier,
        feature_vector_size=size,
        training_samples=features.shape[0],
        labels=list(LABELS),
        backend_id="handcrafted",
        profile="fast",
        model_revision=None,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(artifact, protocol=pickle.HIGHEST_PROTOCOL))
    return path
