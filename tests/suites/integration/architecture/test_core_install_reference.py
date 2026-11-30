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
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

_REGENERATE = "regenerate the reference with scripts/workflows/generate_core_install_reference.py"
_FILES = ("clip_8k.npy", "clip_16k.npy", "model.ser", "expected.json")
_PLATFORM_LINE = "PLATFORM = (platform.system(), platform.machine())\n"
_LINUX = ("Linux", "x86_64")
_INTEL_MAC = ("Darwin", "x86_64")


def _reference(repo_root: Path) -> Path:
    return repo_root / "scripts" / "workflows" / "core_install_reference"


def _check_script(repo_root: Path) -> str:
    return (repo_root / "scripts" / "workflows" / "check_core_install.sh").read_text(
        encoding="utf-8"
    )


def _compare(
    repo_root: Path, reference: Path, platform: tuple[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the comparison that `check_core_install.sh --reference` runs, in this environment,
    as if on `platform` when given."""
    found = re.search(
        r"(?ms)^  cat > \"\$work_dir/reference.py\" <<'PY'\n(.*?)^PY\n", _check_script(repo_root)
    )
    assert found is not None
    source = found.group(1)
    assert source.count(_PLATFORM_LINE) == 1
    if platform is not None:
        source = source.replace(_PLATFORM_LINE, f"PLATFORM = {platform!r}\n")
    program = reference.parent / "reference.py"
    program.write_text(source, encoding="utf-8")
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


def _edited(repo_root: Path, tmp_path: Path, clip: str, field: str, change: object) -> Path:
    reference = tmp_path / "reference"
    shutil.copytree(_reference(repo_root), reference)
    expected = json.loads((reference / "expected.json").read_text(encoding="utf-8"))
    record = expected["clips"][clip]
    if field == "labels":
        label = next(iter(record["labels"]))
        record["labels"][label] += change
    else:
        record[field] = change
    (reference / "expected.json").write_text(
        json.dumps(expected, indent=2) + "\n", encoding="utf-8"
    )
    return reference


@pytest.mark.parametrize(
    "platform",
    [_LINUX, _INTEL_MAC, ("Darwin", "arm64"), ("Linux", "aarch64"), ("Windows", "AMD64")],
)
def test_the_16k_clip_is_compared_exactly_on_every_platform(
    repo_root: Path, tmp_path: Path, platform: tuple[str, str]
) -> None:
    reference = _edited(repo_root, tmp_path, "clip_16k.npy", "labels", 1e-8)
    compared = _compare(repo_root, reference, platform)
    assert compared.returncode != 0
    assert "Scores differ from the locked environment" in compared.stderr, compared.stderr
    assert "clip_16k.npy" in compared.stderr, compared.stderr
    assert _REGENERATE in compared.stderr, compared.stderr


def test_on_linux_x86_64_the_8k_clip_is_compared_exactly(repo_root: Path, tmp_path: Path) -> None:
    reference = _edited(repo_root, tmp_path, "clip_8k.npy", "labels", 1e-8)
    compared = _compare(repo_root, reference, _LINUX)
    assert compared.returncode != 0
    assert "Scores differ from the locked environment" in compared.stderr, compared.stderr
    assert "clip_8k.npy" in compared.stderr, compared.stderr
    assert _REGENERATE in compared.stderr, compared.stderr


def test_elsewhere_the_8k_clip_passes_within_the_resampling_bound(
    repo_root: Path, tmp_path: Path
) -> None:
    reference = _edited(repo_root, tmp_path, "clip_8k.npy", "labels", 9.4e-3)
    compared = _compare(repo_root, reference, _INTEL_MAC)
    assert compared.returncode == 0, compared.stderr
    # On a real non-Linux machine the platform's own rounding adds to the edit, so the
    # printed figure is not exactly the edit: it must exceed the exact tolerance and pass.
    reported = re.search(
        r"clip_8k\.npy: largest per-label difference (\S+) \(bound for resampled input",
        compared.stdout,
    )
    assert reported is not None, compared.stdout
    assert 1e-9 < float(reported.group(1)) < 0.1, compared.stdout


@pytest.mark.parametrize(("field", "change"), [("labels", 0.2), ("top_label", "calm")])
def test_elsewhere_the_8k_clip_fails_beyond_the_bound_without_blaming_the_reference(
    repo_root: Path, tmp_path: Path, field: str, change: object
) -> None:
    reference = _edited(repo_root, tmp_path, "clip_8k.npy", field, change)
    compared = _compare(repo_root, reference, _INTEL_MAC)
    assert compared.returncode != 0
    assert "clip_8k.npy" in compared.stderr, compared.stderr
    assert "resampl" in compared.stderr, compared.stderr
    assert "regenerate" not in compared.stderr, compared.stderr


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
def test_expected_scores_are_what_the_locked_environment_gives(
    repo_root: Path, tmp_path: Path
) -> None:
    reference = tmp_path / "reference"
    shutil.copytree(_reference(repo_root), reference)
    compared = _compare(repo_root, reference)
    assert compared.returncode == 0, compared.stderr


def test_the_v3_reference_builder_uses_double_audio_and_records_v3(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import runpy
    from typing import Any

    from ser._internal.analysis import fast
    from ser._internal.repr import HandcraftedBackend
    from ser._internal.utils.audio_utils import CanonicalAudio

    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        monkeypatch.setenv(variable, os.environ.get(variable, "1"))
    generator = runpy.run_path(
        str(repo_root / "scripts/workflows/generate_core_install_reference.py")
    )
    observations = []
    original = fast.extract_fast_windows

    def observe(
        audio: CanonicalAudio,
        extractor: HandcraftedBackend,
        *,
        deadline_monotonic_s: float,
    ) -> Any:
        observations.append((audio.samples.dtype, extractor.feature_version))
        return original(audio, extractor, deadline_monotonic_s=deadline_monotonic_s)

    monkeypatch.setattr(fast, "extract_fast_windows", observe)
    generator["build"](tmp_path, feature_version=3)
    assert observations[:64] == [(np.dtype(np.float64), 3)] * 64
    assert set(observations) == {(np.dtype(np.float64), 3)}
    artifact = verify_artifact((tmp_path / "model.ser").read_bytes())
    assert artifact.feature_version == 3
    assert artifact.model_id == fast_feature_contract(FeatureFlags(), feature_version=3)


@pytest.fixture(scope="module")
def v3_reference(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.suites.unit.analysis._stand_ins import tone
    from tests.suites.unit.analysis.test_analyzer_inputs import contrast_model

    from ser.api import AnalysisConfig, UtteranceAnalyzer

    reference: Path = tmp_path_factory.mktemp("portable-reference")
    model = contrast_model(reference / "model.ser", 3)
    clips: dict[str, dict[str, object]] = {}
    with UtteranceAnalyzer.load(
        profile="fast", model_path=model, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        for rate in (8000, 16000):
            pcm = (tone(0.3, sample_rate_hz=rate) * 32768).astype(np.int16)
            name = f"clip_{rate // 1000}k.npy"
            np.save(reference / name, pcm, allow_pickle=False)
            result = analyzer.analyze(pcm.astype(np.float32) / 32768, sample_rate_hz=rate)
            assert result["status"] == "ok" and result["labels"]
            clips[name] = {
                "sample_rate_hz": rate,
                "status": result["status"],
                "top_label": result["top_label"],
                "labels": result["labels"],
            }
    (reference / "expected.json").write_text(
        json.dumps({"source": "generated", "clips": clips}), encoding="utf-8"
    )
    return reference


@pytest.mark.parametrize(
    "platform",
    [_LINUX, _INTEL_MAC, ("Darwin", "arm64"), ("Linux", "aarch64"), ("Windows", "AMD64")],
)
def test_v3_resampled_scores_use_the_strict_tolerance_everywhere(
    repo_root: Path,
    tmp_path: Path,
    v3_reference: Path,
    platform: tuple[str, str],
) -> None:
    reference = tmp_path / "reference"
    shutil.copytree(v3_reference, reference)
    control = _compare(repo_root, reference, platform)
    assert control.returncode == 0, control.stderr

    path = reference / "expected.json"
    expected = json.loads(path.read_text(encoding="utf-8"))
    labels = expected["clips"]["clip_8k.npy"]["labels"]
    labels[next(iter(labels))] += 1e-8
    path.write_text(json.dumps(expected), encoding="utf-8")
    changed = _compare(repo_root, reference, platform)
    assert changed.returncode != 0
    assert "Scores differ from the locked environment" in changed.stderr, changed.stderr
    assert "clip_8k.npy" in changed.stderr and "tolerance 1e-09" in changed.stderr
