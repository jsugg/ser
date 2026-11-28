"""The stored core-install reference files must be regenerated together."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ser.api import AnalysisConfig, UtteranceAnalyzer

_REGENERATE = "regenerate all three files with scripts/workflows/generate_core_install_reference.py"


def _reference(repo_root: Path) -> tuple[Path, dict[str, object]]:
    reference = repo_root / "scripts" / "workflows" / "core_install_reference"
    return reference, json.loads((reference / "expected.json").read_text(encoding="utf-8"))


def test_expected_scores_belong_to_the_stored_clip_and_model(repo_root: Path) -> None:
    reference, expected = _reference(repo_root)
    for key, name in (("clip_sha256", "clip.npy"), ("model_sha256", "model.ser")):
        digest = hashlib.sha256((reference / name).read_bytes()).hexdigest()
        assert expected.get(key) == digest, f"{name} does not match expected.json; {_REGENERATE}"


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="the reference is the locked 3.12 run")
def test_expected_scores_are_what_the_locked_environment_gives(repo_root: Path) -> None:
    reference, expected = _reference(repo_root)
    clip = np.load(reference / "clip.npy", allow_pickle=False).astype(np.float32) / 32768
    config = AnalysisConfig(isolation="inline", timeout_floor_s=120)
    with UtteranceAnalyzer.load(
        profile="fast", model_path=reference / "model.ser", config=config
    ) as analyzer:
        record = analyzer.analyze(clip, sample_rate_hz=int(str(expected["sample_rate_hz"])))
    assert (record["status"], record["top_label"]) == (
        expected["status"],
        expected["top_label"],
    ), _REGENERATE
    assert record["labels"] == pytest.approx(expected["labels"], abs=1e-6, rel=0), _REGENERATE
