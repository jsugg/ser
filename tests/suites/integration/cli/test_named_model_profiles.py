"""A named medium or accurate model is used or refused, never replaced by another file."""

from __future__ import annotations

import os
import pickle
import subprocess
from pathlib import Path
from typing import cast

import pytest
from tests.suites.integration.cli.test_safe_fast_workflow import (
    _CANONICAL,
    _ENCODER_STAND_INS,
    _cli,
    _generated_corpus,
    _legacy_one_hot_bytes,
    _one_hot_bytes,
)

from ser._internal.config.schema import ArtifactProfileName, profile_artifact_file_names

_OFFLINE: dict[str, str] = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
_PROFILES = ("medium", "accurate")
_LABELS = ("Happy", "Sad")


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bytes]:
    models: dict[str, bytes] = {}
    for profile in _PROFILES:
        root = tmp_path_factory.mktemp(f"train-{profile}")
        _generated_corpus(root)
        (root / "sitecustomize.py").write_text(_ENCODER_STAND_INS)
        result = _cli(
            root,
            "--train",
            "--profile",
            profile,
            "--preflight",
            "off",
            use_worker=False,
            **_OFFLINE,
        )
        assert result.returncode == 0, result.stderr
        models[profile] = (root / "models" / _default_name(profile)).read_bytes()
    return models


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
            f"The {profile} profile has no safe model format yet; name a pickle trained for it.",
        )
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
@pytest.mark.parametrize("profile", _PROFILES)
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
@pytest.mark.parametrize("profile", _PROFILES)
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
@pytest.mark.parametrize("profile", _PROFILES)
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
@pytest.mark.parametrize("profile", _PROFILES)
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
@pytest.mark.parametrize("profile", _PROFILES)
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
