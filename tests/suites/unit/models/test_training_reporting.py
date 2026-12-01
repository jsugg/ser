"""Tests for settings-aware training-report helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from ser._internal.models import training_reporting


class _Artifacts:
    """Minimal persisted-artifact stub for report assembly tests."""

    pickle_path = Path("models/ser_model.pkl")
    secure_path = None


@dataclass(frozen=True)
class _DatasetConfig:
    glob_pattern: str


@dataclass(frozen=True)
class _Settings:
    dataset: _DatasetConfig


@pytest.mark.parametrize("profile", ["medium", "accurate"])
def test_training_report_omits_host_paths(profile: str, tmp_path: Path) -> None:
    """Settings-aware report helper should read the dataset glob from current settings."""
    pattern = str(tmp_path / "*.wav")
    artifacts = _Artifacts()
    artifacts.pickle_path = tmp_path / "model.pkl"
    report = training_reporting.build_training_report_for_settings(
        read_settings=lambda: _Settings(dataset=_DatasetConfig(glob_pattern=pattern)),
        artifact_version=2,
        artifact_schema_version="v2",
        accuracy=1.0,
        macro_f1=1.0,
        ser_metrics={"uar": 1.0},
        train_samples=3,
        test_samples=1,
        feature_vector_size=4,
        labels=["happy", "sad", "happy"],
        artifacts=artifacts,
        artifact_metadata={"profile": profile, "provenance": {"dataset_glob_pattern": pattern}},
        provenance={
            "dataset_glob_pattern": pattern,
            "training_robustness": {
                "quarantine": [
                    {
                        "reason_code": "decode",
                        "diagnostic": f"cannot decode {tmp_path / 'clip.wav'}",
                    }
                ],
            },
        },
        data_controls={"dataset": {"manifest_paths": [str(tmp_path / "clips.jsonl")]}},
        globber=lambda pattern: [pattern, pattern],
    )

    assert report["model_artifacts"] == {"pickle": "model.pkl"}
    assert str(tmp_path) not in json.dumps(report)
    assert "*.wav" not in json.dumps(report)
    assert report["dataset_corpus_samples"] == 2
    assert report["dataset_effective_samples"] == 4
