"""A stand-in model for exercising the harness. Its predictions carry no meaning."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone, write_model

from ser._internal.features.feature_extractor import extract_feature_from_signal  # noqa: TID251

type StandInProfile = Literal["fast", "medium", "accurate"]
_STAND_IN_BACKENDS: dict[StandInProfile, str] = {
    "fast": "handcrafted",
    "medium": "hf_xlsr",
    "accurate": "hf_whisper",
}
_ENCODER_STAND_IN_FEATURES = 16


def write_stand_in(path: Path, *, seed: int = 0, profile: StandInProfile = "fast") -> Path:
    """Writes a small legacy-format stand-in model fitted on random vectors."""
    size = (
        int(extract_feature_from_signal(tone(3.0), CANONICAL_RATE_HZ).shape[0])
        if profile == "fast"
        else _ENCODER_STAND_IN_FEATURES
    )
    return write_model(
        path,
        feature_size=size,
        seed=seed,
        profile=profile,
        backend_id=_STAND_IN_BACKENDS[profile],
        model_revision="perf-stand-in",
    )
