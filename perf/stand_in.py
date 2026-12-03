"""A stand-in model for exercising the harness. Its predictions carry no meaning."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, LABELS, tone, write_model

from ser._internal.config.schema import default_profile_model_id  # noqa: TID251
from ser._internal.features.feature_extractor import extract_feature_from_signal  # noqa: TID251
from ser._internal.models.artifact_safe import encode_model  # noqa: TID251
from ser.api import LicenceRecord, TrainingAudioForm

type StandInProfile = Literal["fast", "medium", "accurate"]

# Pooled mean+std embedding widths of the catalog's default encoders:
# - medium: facebook/wav2vec2-xls-r-300m (hidden_size=1024 -> 2048)
# - accurate: openai/whisper-large-v3 (d_model=1280 -> 2560)
_ENCODER_POOLED_DIMS: dict[Literal["medium", "accurate"], int] = {
    "medium": 2048,
    "accurate": 2560,
}


def write_stand_in(path: Path, *, seed: int = 0, profile: StandInProfile = "fast") -> Path:
    """Writes a small stand-in model compatible with the requested profile's feature width."""
    if profile == "fast":
        size = int(extract_feature_from_signal(tone(3.0), CANONICAL_RATE_HZ).shape[0])
        return write_model(path, feature_size=size, seed=seed, model_revision="perf-stand-in")

    dimension = _ENCODER_POOLED_DIMS[profile]
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(4 * len(LABELS), dimension))
    targets = [LABELS[index % len(LABELS)] for index in range(vectors.shape[0])]
    classifier = MLPClassifier(hidden_layer_sizes=(8,), max_iter=15, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        classifier.fit(vectors, targets)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        encode_model(
            classifier,
            model_id="perf-stand-in",
            profile=profile,
            encoder_model_id=default_profile_model_id(profile),
            feature_version=1,
            frame_size_seconds=1.0,
            frame_stride_seconds=1.0,
            pooling_strategy="mean_std",
            training_audio=TrainingAudioForm(CANONICAL_RATE_HZ, 1, True),
            datasets=(LicenceRecord("stand-in-generated", "CC0-1.0", "open", "generated"),),
        )
    )
    return path
