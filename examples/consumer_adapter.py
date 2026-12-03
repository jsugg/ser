"""Reference adapter for storing and re-evaluating utterance readings."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from ser.api import (
    AnalysisConfig,
    AnalysisIsolation,
    LanguageHint,
    LicenceClass,
    UtteranceAnalyzer,
    UtteranceRecord,
)

ALLOWED_LICENCE_CLASSES: frozenset[LicenceClass] = frozenset({"open"})


class AdapterRecord(TypedDict):
    status: str
    verdict: str | None
    confidence: float | None
    distribution: dict[str, float] | None
    reason: str | None
    raw_prediction: dict[str, object] | None
    reading_policy: dict[str, object]
    record: dict[str, object]


def pcm_int16_to_float32(pcm: bytes | NDArray[np.int16]) -> NDArray[np.float32]:
    """Convert mono signed little-endian PCM to float32 in [-1, 1)."""
    if isinstance(pcm, bytes):
        if len(pcm) % 2:
            raise ValueError("PCM byte length must be even.")
        samples = np.frombuffer(pcm, dtype="<i2")
    elif isinstance(pcm, np.ndarray) and pcm.dtype == np.int16 and pcm.ndim == 1:
        samples = pcm
    else:
        raise ValueError("PCM must be bytes or a one-dimensional int16 array.")
    return samples.astype(np.float32) / np.float32(32768.0)


def load_analyzer(
    model_path: str | Path,
    expected_sha256: str,
    *,
    allowed_licence_classes: frozenset[LicenceClass] = ALLOWED_LICENCE_CLASSES,
    isolation: AnalysisIsolation = "worker",
    config: AnalysisConfig | None = None,
) -> UtteranceAnalyzer:
    """Verify digest and licence metadata, then load one long-lived analyser."""
    manifest = UtteranceAnalyzer.inspect_model(
        profile="fast", model_path=model_path, expected_sha256=expected_sha256
    )
    if manifest.provenance is None:
        raise ValueError("Model has no licence record.")
    refused = [
        item.name
        for item in manifest.provenance.datasets
        if item.licence_class not in allowed_licence_classes
    ]
    if refused:
        raise ValueError(f"Model licence class is not allowed: {refused}")
    settings = replace(
        config or AnalysisConfig(), worker_nice=19, max_threads=2, isolation=isolation
    )
    return UtteranceAnalyzer.load(
        profile="fast",
        model_path=model_path,
        expected_sha256=expected_sha256,
        config=settings,
    )


def map_record(record: UtteranceRecord) -> AdapterRecord:
    """Map an immutable SER record to a consumer verdict while retaining the source."""
    status = record["status"]
    policy: dict[str, object] = {
        "confidence_floor": record["confidence_floor"],
        "proven_language_set_id": record["proven_language_set_id"],
    }
    raw_prediction = record.get("unaccepted_model_output")
    if status == "ok":
        return {
            "status": status,
            "verdict": record["top_label"],
            "confidence": record["confidence"],
            "distribution": record["labels"],
            "reason": None,
            "raw_prediction": None,
            "reading_policy": policy,
            "record": dict(record),
        }
    return {
        "status": status,
        "verdict": None,
        "confidence": None,
        "distribution": None,
        "reason": status,
        "raw_prediction": None if raw_prediction is None else dict(raw_prediction),
        "reading_policy": policy,
        "record": dict(record),
    }


def analyze_and_store(
    analyzer: UtteranceAnalyzer,
    audio: NDArray[np.float32],
    *,
    sample_rate_hz: int,
    language: LanguageHint | None = None,
) -> dict[str, list[AdapterRecord]]:
    """Create a stored reading envelope for one retained audio source."""
    return {
        "readings": [
            map_record(analyzer.analyze(audio, sample_rate_hz=sample_rate_hz, language=language))
        ]
    }


def reanalyze(
    stored: dict[str, list[AdapterRecord]],
    analyzer: UtteranceAnalyzer,
    audio: NDArray[np.float32],
    *,
    sample_rate_hz: int,
    language: LanguageHint | None = None,
) -> dict[str, list[AdapterRecord]]:
    """Append another model's reading without replacing earlier model results."""
    return {
        **stored,
        "readings": [
            *stored["readings"],
            map_record(analyzer.analyze(audio, sample_rate_hz=sample_rate_hz, language=language)),
        ],
    }
