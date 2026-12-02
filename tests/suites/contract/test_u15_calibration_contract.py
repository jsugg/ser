"""Contracts for calibrated safe model artifacts."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from tests.suites.contract._safe_model import (
    LABELS,
    known_scores,
    read_safe_model,
    write_safe_model,
)
from tests.suites.contract._support import samples_of

from ser.api import AnalysisConfig, AnalysisModelLoadError, UtteranceAnalyzer

_HEADER = struct.Struct(">10sII")


def calibrated_model(
    path: Path, *, floor: float | None = None, languages: tuple[str, ...] | None = None
) -> Path:
    source = write_safe_model(path, known=True, confidence_floor=floor, proven_languages=languages)
    manifest, payload = read_safe_model(source.path.read_bytes())
    manifest["calibration"] = {
        "method": "temperature_scaling",
        "temperature": 2.0,
        "fitted_on": "dev",
        "n_samples": 32,
        "pre_ece": 0.25,
        "post_ece": 0.12,
    }
    required = list(cast(list[str], manifest["required"]))
    required.append("calibration")
    manifest["required"] = required
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    body = _HEADER.pack(b"SER-MODEL\0", 1, len(encoded)) + encoded + payload
    path.write_bytes(body + hashlib.sha256(body).digest())
    return path


def test_calibration_scores_match_between_inline_and_worker(tmp_path: Path) -> None:
    path = calibrated_model(tmp_path / "calibrated.ser")
    config = AnalysisConfig(timeout_floor_s=600.0)
    records = []
    for isolation in ("inline", "worker"):
        with UtteranceAnalyzer.load(
            profile="fast",
            model_path=path,
            config=AnalysisConfig(isolation=isolation, timeout_floor_s=600.0),
        ) as analyzer:
            records.append(analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000))
    first, second = records
    assert first["labels"] == pytest.approx(second["labels"], abs=1e-6)
    assert first["labels"] is not None
    labels = first["labels"]
    assert sum(labels.values()) == pytest.approx(1.0)
    expected = np.sqrt([known_scores()[label] for label in LABELS])
    expected /= expected.sum()
    assert [labels[label] for label in LABELS] == pytest.approx(expected, abs=1e-12)
    assert first["top_label"] == max(labels, key=lambda label: labels[label])
    assert first["confidence"] == max(labels.values())
    assert config.timeout_floor_s == 600.0


def test_calibration_and_policy_are_preserved_when_reading_is_withheld(tmp_path: Path) -> None:
    path = calibrated_model(tmp_path / "policy.ser", floor=0.20, languages=("en",))
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=path,
        config=AnalysisConfig(isolation="inline", timeout_floor_s=600.0),
    ) as analyzer:
        low = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000, language="en")
        unproven = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000, language="es")
    assert low["status"] == "low_confidence"
    assert unproven["status"] == "language_unproven"
    for record in (low, unproven):
        withheld = record.get("unaccepted_model_output")
        assert withheld is not None
        floor = record["confidence_floor"]
        assert floor is not None
        assert withheld["confidence"] < floor == 0.20
        assert record["confidence_floor"] == 0.20
        assert record["proven_language_set_id"] == "contract-set/v1"


def test_tampered_or_unrequired_calibration_is_refused(tmp_path: Path) -> None:
    valid = calibrated_model(tmp_path / "valid.ser")
    data = bytearray(valid.read_bytes())
    data[-1] ^= 1
    tampered = tmp_path / "tampered.ser"
    tampered.write_bytes(data)
    with pytest.raises(AnalysisModelLoadError):
        UtteranceAnalyzer.load(profile="fast", model_path=tampered)

    manifest, payload = read_safe_model(valid.read_bytes())
    required = cast(list[str], manifest["required"])
    required.remove("calibration")
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    body = _HEADER.pack(b"SER-MODEL\0", 1, len(encoded)) + encoded + payload
    missing = tmp_path / "missing-required.ser"
    missing.write_bytes(body + hashlib.sha256(body).digest())
    with pytest.raises(AnalysisModelLoadError):
        UtteranceAnalyzer.load(profile="fast", model_path=missing)
