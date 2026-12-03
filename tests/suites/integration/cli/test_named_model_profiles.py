"""A named medium or accurate model is used or refused, never replaced by another file.

Accurate refuses every pickle unopened, so only medium loads the legacy pickles below.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tests.suites.integration.cli.test_safe_fast_workflow import (
    _CANONICAL,
    _ENCODER_STAND_INS,
    _cli,
    _discovery,
    _generated_corpus,
    _legacy_one_hot_bytes,
    _one_hot_bytes,
    _tone,
)

from ser._internal.config.schema import (
    ArtifactProfileName,
    default_profile_model_id,
    profile_artifact_file_names,
)
from ser._internal.features.feature_extractor import fast_feature_contract
from ser._internal.models.artifact_envelope import build_model_artifact
from ser.config import reload_settings

_OFFLINE: dict[str, str] = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
_PROFILES = ("medium", "accurate")
_PICKLE_PROFILES = ("medium",)
_LABELS = ("Happy", "Sad")


def _legacy_encoder_bytes(profile: ArtifactProfileName, backend: str) -> bytes:
    encoder = default_profile_model_id(profile)
    labels = ["happy", "sad"] * 4
    model = make_pipeline(
        StandardScaler(), MLPClassifier(hidden_layer_sizes=(4,), solver="lbfgs", random_state=2)
    )
    model.fit(np.random.default_rng(2).normal(size=(len(labels), 16)), labels)
    envelope = build_model_artifact(
        model,
        16,
        len(labels),
        labels,
        backend,
        profile,
        backend_model_id=encoder,
        frame_size_seconds=1.0,
        pooling_strategy="mean_std",
        provenance={
            "encoder": {
                "model_id": encoder.split("@")[0],
                "revision": encoder.split("@")[1],
                "files": {},
            }
        },
    )
    return pickle.dumps(envelope)


@pytest.fixture(scope="module")
def trained() -> dict[str, bytes]:
    return {
        "medium": _legacy_encoder_bytes("medium", "hf_xlsr"),
        "accurate": _legacy_encoder_bytes("accurate", "hf_whisper"),
    }


def _default_name(profile: str) -> str:
    return profile_artifact_file_names(profile=cast(ArtifactProfileName, profile))[0]


def _setup(tmp_path: Path, models: dict[str, bytes], hook: str = "") -> Path:
    sample = _generated_corpus(tmp_path)
    (tmp_path / "sitecustomize.py").write_text(_ENCODER_STAND_INS + hook)
    folder = tmp_path / "models"
    folder.mkdir()
    for name, content in models.items():
        (folder / name).write_bytes(content)
    return sample


def _predict(
    tmp_path: Path, sample: Path, profile: str, worker: bool, *flags: str, **options: str
) -> subprocess.CompletedProcess[str]:
    isolation = f"SER_{profile.upper()}_PROCESS_ISOLATION"
    return _cli(
        tmp_path,
        "--file",
        str(sample),
        "--profile",
        profile,
        "--no-transcript",
        "--preflight",
        "off",
        *flags,
        use_worker=worker,
        **{isolation: str(worker).lower(), **_OFFLINE, **options},
    )


def _edited(content: bytes, **metadata: object) -> bytes:
    envelope = pickle.loads(content)
    envelope["metadata"].update(metadata)
    return pickle.dumps(envelope)


def _constraints(profile: str, content: bytes) -> str:
    metadata = pickle.loads(content)["metadata"]
    return (
        "No compatible model artifact is available for "
        f"backend_id={metadata['backend_id']!r}, profile={profile!r}, "
        f"backend_model_id={metadata['backend_model_id']!r}."
    )


def _failure(way: str, profile: str, content: bytes) -> tuple[str, bytes | None, str]:
    """The named file, its content and the reason it is refused."""
    if way == "missing":
        return "mine.pkl", None, "The model file does not exist."
    if way == "unreadable":
        return "mine.pkl", content, "The model file could not be read."
    if way == "safe-format":
        return (
            "mine.ser",
            _one_hot_bytes(1, _CANONICAL),
            (
                "The model does not match the requested profile."
                if profile in {"medium", "accurate"}
                else f"The {profile} profile has no safe model format yet; name a pickle trained for it."
            ),
        )
    if profile == "accurate" and way not in ("missing", "unreadable"):
        named_content = _failure(way, "medium", content)[1]
        return "mine.pkl", named_content, "The accurate profile requires a safe model."
    if way == "will-not-unpickle":
        return "mine.pkl", b"sentinel content", "The pickle could not be unpickled."
    if way == "truncated":
        return "mine.pkl", content[:-40], "The pickle could not be unpickled."
    not_artifact = f"The pickle does not hold a model artifact for the {profile} profile."
    if way == "fails-verification":
        return "mine.pkl", _edited(content, artifact_version=99), not_artifact
    if way == "older-pickle":
        return "mine.pkl", pickle.dumps(pickle.loads(content)["model"]), not_artifact
    if way == "fast-pickle":
        return "mine.pkl", _legacy_one_hot_bytes(1), _constraints(profile, content)
    if way == "other-encoder":
        edited = _edited(content, backend_model_id="other/encoder")
        return "mine.pkl", edited, _constraints(profile, content)
    assert way == "feature-contract"
    return (
        "mine.pkl",
        _edited(content, feature_vector_size=20, feature_dim=20),
        f"Feature vector size mismatch for {profile}-profile model. Expected 20, got 16.",
    )


_WAYS = (
    "missing",
    "unreadable",
    "safe-format",
    "will-not-unpickle",
    "truncated",
    "fails-verification",
    "older-pickle",
    "fast-pickle",
    "other-encoder",
    "feature-contract",
)


@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
@pytest.mark.parametrize("way", _WAYS)
@pytest.mark.parametrize("profile", _PROFILES)
def test_a_named_model_is_used_or_refused_never_replaced(
    tmp_path: Path, trained: dict[str, bytes], profile: str, way: str, worker: bool
) -> None:
    content = trained[profile]
    name, named_content, reason = _failure(way, profile, content)
    if way == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads any file")
    sample = _setup(tmp_path, {_default_name(profile): content, "ser_model_backup.pkl": content})
    named = tmp_path / "models" / name
    if named_content is not None:
        named.write_bytes(named_content)
    if way == "unreadable":
        named.chmod(0)
    try:
        refused = _predict(tmp_path, sample, profile, worker, SER_MODEL_FILE_NAME=name)
    finally:
        if named.exists():
            named.chmod(0o644)
    assert refused.returncode == 2
    assert refused.stdout == ""
    stderr = refused.stderr
    assert f"{name}: {reason}" in stderr
    assert str(tmp_path) not in stderr
    assert "sentinel" not in stderr
    for other in (*_LABELS, "ser_model_backup.pkl", _default_name(profile)):
        assert other not in stderr


@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
@pytest.mark.parametrize("profile", _PICKLE_PROFILES)
def test_a_named_model_that_loads_is_used(
    tmp_path: Path, trained: dict[str, bytes], profile: str, worker: bool
) -> None:
    sample = _setup(tmp_path, {"mine.pkl": trained[profile], "ser_model_backup.pkl": b"x"})
    used = _predict(tmp_path, sample, profile, worker, SER_MODEL_FILE_NAME="mine.pkl")
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[:2] == ["Time", "EmotionSpeech"]
    assert "discovered" not in used.stderr


def _discovered(profile: str, name: str) -> str:
    return (
        f"Using the discovered {profile} model {name}; set SER_MODEL_FILE_NAME to choose another."
    )


@pytest.mark.parametrize(
    ("worker", "flags"),
    [(False, ()), (True, ()), (False, ("--log-level", "WARNING"))],
    ids=["inline", "worker", "warning-level"],
)
@pytest.mark.parametrize("profile", _PICKLE_PROFILES)
def test_a_discovered_model_is_announced_in_every_mode(
    tmp_path: Path, trained: dict[str, bytes], profile: str, worker: bool, flags: tuple[str, ...]
) -> None:
    sample = _setup(tmp_path, {"ser_model_backup.pkl": trained[profile]})
    used = _predict(tmp_path, sample, profile, worker, *flags)
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[:2] == ["Time", "EmotionSpeech"]
    stderr = used.stderr
    assert stderr.count(_discovered(profile, "ser_model_backup.pkl")) == 1
    assert str(tmp_path) not in stderr


@pytest.mark.parametrize("value", ["", "   "], ids=["empty", "whitespace"])
@pytest.mark.parametrize("profile", _PICKLE_PROFILES)
def test_the_default_is_used_unannounced_and_an_empty_name_is_not_a_name(
    tmp_path: Path, trained: dict[str, bytes], profile: str, value: str
) -> None:
    sample = _setup(
        tmp_path,
        {_default_name(profile): trained[profile], "ser_model_backup.pkl": trained[profile]},
    )
    for worker in (False, True):
        used = _predict(tmp_path, sample, profile, worker, SER_MODEL_FILE_NAME=value)
        assert used.returncode == 0, used.stderr
        assert "discovered" not in used.stderr


_HANDOFF_HOOK = """
from pathlib import Path
from ser._internal.runtime import {module} as boundary

original = boundary.choose_isolated_profile_model


def choose_then_change(*args, **kwargs):
    chosen = original(*args, **kwargs)
    target = Path({target!r})
    replacement = Path({replacement!r})
    if replacement.is_file():
        target.write_bytes(replacement.read_bytes())
    else:
        target.unlink()
    return chosen


boundary.choose_isolated_profile_model = choose_then_change
"""


@pytest.mark.parametrize("change", ["removed", "replaced"])
@pytest.mark.parametrize("profile", _PICKLE_PROFILES)
def test_the_worker_loads_exactly_the_named_file_chosen_before_it_starts(
    tmp_path: Path, trained: dict[str, bytes], profile: str, change: str
) -> None:
    content = trained[profile]
    chosen = named = "mine.pkl"
    replacement = tmp_path / "replacement.pkl"
    if change == "replaced":
        replacement.write_bytes(_edited(content, training_samples=5))
    hook = _HANDOFF_HOOK.format(
        module=f"{profile}_public_boundary",
        target=str(tmp_path / "models" / chosen),
        replacement=str(replacement),
    )
    sample = _setup(tmp_path, {chosen: content, "ser_model_backup.pkl": content}, hook)
    refused = _predict(tmp_path, sample, profile, True, SER_MODEL_FILE_NAME=named)
    reason = {
        "removed": "The model file does not exist.",
        "replaced": "The model file changed after it was selected.",
    }[change]
    assert refused.returncode == 2
    assert refused.stdout == ""
    stderr = refused.stderr
    assert f"{chosen}: {reason}" in stderr
    assert str(tmp_path) not in stderr
    assert "ser_model_backup.pkl" not in stderr


_AUDIT_HOOK = """
import os
import sys

os.environ.setdefault("SER_TEST_PARENT_PID", str(os.getpid()))


def _record(kind, detail=""):
    role = "parent" if os.getpid() == int(os.environ["SER_TEST_PARENT_PID"]) else "worker"
    with open({events!r}, "a") as stream:
        print(kind, role, detail, file=stream)


def _audit(event, args):
    if event == "pickle.find_class":
        _record("unpickle", args[0])


sys.addaudithook(_audit)

from ser._internal.models import artifact_loading

_discover = artifact_loading.discover_model_candidates


def _counted(*args, **kwargs):
    _record("discover")
    return _discover(*args, **kwargs)


artifact_loading.discover_model_candidates = _counted
"""


@pytest.mark.parametrize("named", [False, True], ids=["unnamed", "named"])
@pytest.mark.parametrize("profile", _PICKLE_PROFILES)
def test_with_isolation_only_the_worker_unpickles_and_it_discovers_once(
    tmp_path: Path, trained: dict[str, bytes], profile: str, named: bool
) -> None:
    events = tmp_path / "events"
    hook = _AUDIT_HOOK.format(events=str(events))
    sample = _setup(tmp_path, {"ser_model_backup.pkl": trained[profile]}, hook)
    options = {"SER_MODEL_FILE_NAME": "ser_model_backup.pkl"} if named else {}
    used = _predict(tmp_path, sample, profile, True, **options)
    assert used.returncode == 0, used.stderr
    recorded = [(line.split() + [""])[:3] for line in events.read_text().splitlines()]
    unpickled = {(role, module) for kind, role, module in recorded if kind == "unpickle"}
    assert ("worker", "sklearn.neural_network._multilayer_perceptron") in unpickled
    assert {module for role, module in unpickled if role == "parent"} <= {"ser.runtime.schema"}
    discoveries = [role for kind, role, _ in recorded if kind == "discover"]
    assert discoveries == ([] if named else ["worker"])
    notice = _discovered(profile, "ser_model_backup.pkl")
    assert used.stderr.count(notice) == (0 if named else 1)


_SWAP_AFTER_FIRST_READ = """
import builtins
import io
import os

os.environ.setdefault("SER_TEST_PARENT_PID", str(os.getpid()))
_target = os.path.realpath({target!r})
_replacement = {replacement!r}
_open = io.open
_swapped = []


def _swapping_open(file, mode="r", *args, **kwargs):
    worker = os.getpid() != int(os.environ["SER_TEST_PARENT_PID"])
    if (
        worker
        and not _swapped
        and "r" in mode
        and "b" in mode
        and isinstance(file, (str, os.PathLike))
        and os.path.realpath(file) == _target
    ):
        first_read = _target + ".first-read"
        os.replace(_target, first_read)
        with _open(_replacement, "rb") as stream:
            replacement = stream.read()
        with _open(_target, "wb") as stream:
            stream.write(replacement)
        _swapped.append(True)
        return _open(first_read, mode, *args, **kwargs)
    return _open(file, mode, *args, **kwargs)


io.open = _swapping_open
builtins.open = _swapping_open
"""


def _forced(content: bytes, label: str) -> bytes:
    envelope = pickle.loads(content)
    classifier = envelope["model"].steps[-1][1]
    assert list(classifier.classes_) == ["happy", "sad"]
    classifier.coefs_[-1][:] = 0.0
    classifier.intercepts_[-1][:] = 1000.0 if label == "sad" else -1000.0
    return pickle.dumps(envelope)


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
@pytest.mark.parametrize("profile", _PICKLE_PROFILES)
def test_the_isolated_worker_scores_the_bytes_it_verified(
    tmp_path: Path, trained: dict[str, bytes], profile: str, named: bool
) -> None:
    happy = _forced(trained[profile], "happy")
    name = "mine.pkl" if named else "ser_model_backup.pkl"
    replacement = tmp_path / "replacement.pkl"
    replacement.write_bytes(_forced(trained[profile], "sad"))
    hook = _SWAP_AFTER_FIRST_READ.format(
        target=str(tmp_path / "models" / name), replacement=str(replacement)
    )
    sample = _setup(tmp_path, {name: happy}, hook)
    options = {"SER_MODEL_FILE_NAME": name} if named else {}
    used = _predict(tmp_path, sample, profile, True, **options)
    assert (tmp_path / "models" / name).read_bytes() == replacement.read_bytes()
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[2:] == ["0.00s", "Happy", "0.65s", "Happy"]
    if not named:
        digest = hashlib.sha256(happy).hexdigest()
        assert f"Worker loaded model {name} (sha256 {digest})." in used.stderr


def test_the_isolated_fast_worker_scores_the_named_pickle_it_verified(tmp_path: Path) -> None:
    folder, sample = _discovery(tmp_path)
    named = folder / "mine.pkl"
    named.write_bytes(_legacy_one_hot_bytes(1))
    replacement = tmp_path / "replacement.pkl"
    replacement.write_bytes(_legacy_one_hot_bytes(2))
    (tmp_path / "sitecustomize.py").write_text(
        _SWAP_AFTER_FIRST_READ.format(target=str(named), replacement=str(replacement))
    )
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    used = _cli(
        tmp_path,
        *args,
        "--allow-legacy-baseline",
        use_worker=True,
        SER_MODEL_FILE_NAME="mine.pkl",
    )
    assert named.read_bytes() == replacement.read_bytes()
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]


def test_the_release_gate_refuses_its_named_medium_model_with_exit_2(
    tmp_path: Path, trained: dict[str, bytes]
) -> None:
    _setup(tmp_path, {"ser_model_backup.pkl": trained["medium"]})
    (tmp_path / "models" / "ser_model.ser").write_bytes(_one_hot_bytes(1, _CANONICAL))
    (tmp_path / "models" / "mine.pkl").write_bytes(b"sentinel content")
    audio = tmp_path / "gate"
    audio.mkdir()
    for actor in (1, 2):
        _tone(audio / f"03-01-03-01-01-01-{actor:02d}.wav", rate=16_000, seconds=3.0)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SER_")}
    env.update(SER_DATA_DIR=str(tmp_path), PYTHONPATH=str(tmp_path), **_OFFLINE)
    refused = subprocess.run(
        [
            sys.executable,
            "-m",
            "ser._internal.runtime.profile_quality_gate",
            "--dataset-glob",
            str(audio / "*.wav"),
            "--medium-model-file-name",
            "mine.pkl",
            "--out",
            str(tmp_path / "report.json"),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert refused.returncode == 2, refused.stderr
    assert refused.stdout == ""
    assert refused.stderr.strip() == "mine.pkl: The pickle could not be unpickled."
    assert not (tmp_path / "report.json").exists()


def test_a_swapped_pickle_of_another_feature_version_does_not_change_extraction(
    tmp_path: Path,
) -> None:
    folder, sample = _discovery(tmp_path)
    named = folder / "mine.pkl"
    named.write_bytes(_legacy_one_hot_bytes(1))
    envelope = pickle.loads(_legacy_one_hot_bytes(2))
    envelope["metadata"]["model_revision"] = fast_feature_contract(
        reload_settings().feature_flags, feature_version=2
    )
    replacement = tmp_path / "replacement.pkl"
    replacement.write_bytes(pickle.dumps(envelope))
    (tmp_path / "sitecustomize.py").write_text(
        _SWAP_AFTER_FIRST_READ.format(target=str(named), replacement=str(replacement))
    )
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    used = _cli(
        tmp_path,
        *args,
        "--allow-legacy-baseline",
        use_worker=True,
        SER_MODEL_FILE_NAME="mine.pkl",
    )
    assert named.read_bytes() == replacement.read_bytes()
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]
    assert "feature contract" not in used.stderr
