"""The stored core-install reference files must be regenerated together."""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from ser.api import AnalysisConfig, UtteranceAnalyzer

_REGENERATE = "regenerate the reference with scripts/workflows/generate_core_install_reference.py"
_FILES = ("clip.npy", "model.ser", "expected.json")


def _reference(repo_root: Path) -> Path:
    return repo_root / "scripts" / "workflows" / "core_install_reference"


def test_each_reference_file_matches_its_digest_in_the_check(repo_root: Path) -> None:
    script = (repo_root / "scripts" / "workflows" / "check_core_install.sh").read_text(
        encoding="utf-8"
    )
    blocks = re.findall(r"(?ms)^reference_sha256=\(\n(.*?)^\)\n", script)
    assert len(blocks) == 1
    digests = dict(line.strip().split("=", 1) for line in blocks[0].splitlines())
    assert tuple(digests) == _FILES
    for name in _FILES:
        digest = hashlib.sha256((_reference(repo_root) / name).read_bytes()).hexdigest()
        assert digests[name] == digest, f"{name} does not match its digest; {_REGENERATE}"


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="the reference is the locked 3.12 run")
def test_expected_scores_are_what_the_locked_environment_gives(repo_root: Path) -> None:
    reference = _reference(repo_root)
    expected = json.loads((reference / "expected.json").read_text(encoding="utf-8"))
    clip = np.load(reference / "clip.npy", allow_pickle=False).astype(np.float32) / 32768
    config = AnalysisConfig(isolation="inline", timeout_floor_s=120)
    with UtteranceAnalyzer.load(
        profile="fast", model_path=reference / "model.ser", config=config
    ) as analyzer:
        record = analyzer.analyze(clip, sample_rate_hz=int(expected["sample_rate_hz"]))
    assert (record["status"], record["top_label"]) == (
        expected["status"],
        expected["top_label"],
    ), _REGENERATE
    assert record["labels"] == pytest.approx(expected["labels"], abs=1e-6, rel=0), _REGENERATE
