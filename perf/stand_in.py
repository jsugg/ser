"""A stand-in model for exercising the harness. Its predictions carry no meaning."""

from __future__ import annotations

from pathlib import Path

from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone, write_model

from ser._internal.features.feature_extractor import extract_feature_from_signal  # noqa: TID251


def write_stand_in(path: Path, *, seed: int = 0) -> Path:
    """Writes a small legacy-format ``fast`` model fitted on random vectors."""
    size = int(extract_feature_from_signal(tone(3.0), CANONICAL_RATE_HZ).shape[0])
    return write_model(path, feature_size=size, seed=seed, model_revision="perf-stand-in")
