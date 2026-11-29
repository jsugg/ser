"""The stored core-install reference files must be regenerated together."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ser._internal.config.schema import FeatureFlags
from ser._internal.features.feature_extractor import fast_feature_contract
from ser._internal.models.artifact_safe import encode_model, verify_artifact
from ser._internal.utils.feature_version import CURRENT_FEATURE_VERSION
from ser.api import AnalysisConfig, UtteranceAnalyzer
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

_REGENERATE = "regenerate the reference with scripts/workflows/generate_core_install_reference.py"
_FILES = ("clip.npy", "model.ser", "expected.json")


def _reference(repo_root: Path) -> Path:
    return repo_root / "scripts" / "workflows" / "core_install_reference"


def _check_script(repo_root: Path) -> str:
    return (repo_root / "scripts" / "workflows" / "check_core_install.sh").read_text(
        encoding="utf-8"
    )


def _compare(repo_root: Path, reference: Path) -> subprocess.CompletedProcess[str]:
    """Run the comparison that `check_core_install.sh --reference` runs, in this environment."""
    found = re.search(
        r"(?ms)^  cat > \"\$work_dir/reference.py\" <<'PY'\n(.*?)^PY\n", _check_script(repo_root)
    )
    assert found is not None
    program = reference.parent / "reference.py"
    program.write_text(found.group(1), encoding="utf-8")
    digests = [
        f"{name}={hashlib.sha256((reference / name).read_bytes()).hexdigest()}" for name in _FILES
    ]
    return subprocess.run(
        [sys.executable, "-I", str(program), str(reference), *digests],
        cwd=reference.parent,
        capture_output=True,
        text=True,
    )


def test_the_reference_model_uses_the_feature_version_training_writes(repo_root: Path) -> None:
    manifest = verify_artifact((_reference(repo_root) / "model.ser").read_bytes()).manifest
    features = manifest["features"]
    assert isinstance(features, dict)
    assert features["version"] == CURRENT_FEATURE_VERSION, _REGENERATE
    assert manifest["model_id"] == fast_feature_contract(
        FeatureFlags(), feature_version=CURRENT_FEATURE_VERSION
    )


def test_the_comparison_refuses_a_version_1_model(repo_root: Path, tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    shutil.copytree(_reference(repo_root), reference)
    classifier = make_pipeline(
        StandardScaler(), MLPClassifier(hidden_layer_sizes=(3,), max_iter=20, random_state=0)
    )
    labels = ["angry", "calm", "happy", "sad"]
    with pytest.warns(Warning):
        classifier.fit(np.random.default_rng(0).normal(size=(8, 193)), labels * 2)
    (reference / "model.ser").write_bytes(
        encode_model(
            classifier,
            model_id="core-install-reference",
            feature_version=1,
            enabled_features=("mfcc", "chroma", "mel", "contrast", "tonnetz"),
            training_audio=TrainingAudioForm(16_000, 1, True),
            datasets=(LicenceRecord("generated", "MIT", "open", "generated"),),
        )
    )
    compared = _compare(repo_root, reference)
    assert compared.returncode != 0
    assert "feature version 1" in compared.stderr, compared.stderr
    assert "generate_core_install_reference.py" in compared.stderr, compared.stderr


def test_the_comparison_fails_on_a_small_score_change(repo_root: Path, tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    shutil.copytree(_reference(repo_root), reference)
    expected = json.loads((reference / "expected.json").read_text(encoding="utf-8"))
    label = next(iter(expected["labels"]))
    expected["labels"][label] += 1e-8
    (reference / "expected.json").write_text(
        json.dumps(expected, indent=2) + "\n", encoding="utf-8"
    )
    compared = _compare(repo_root, reference)
    assert compared.returncode != 0
    assert "Scores differ from the locked environment" in compared.stderr, compared.stderr
    assert "generate_core_install_reference.py" in compared.stderr, compared.stderr


def test_each_reference_file_matches_its_digest_in_the_check(repo_root: Path) -> None:
    script = _check_script(repo_root)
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
    assert record["labels"] == pytest.approx(expected["labels"], abs=1e-9, rel=0), _REGENERATE
