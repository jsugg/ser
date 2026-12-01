"""``run.code_version``, ``run.default_comparator`` and ``run.probe_native_rates``."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import platform
import subprocess
import tracemalloc
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.suites.unit.analysis._stand_ins import write_model as write_legacy_model
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

import ser
import ser._internal.analysis.legacy as legacy_module
import ser.api
from ser._internal.bench import run
from ser._internal.bench.contracts import PredictionRow
from ser._internal.bench.designation import PlanRef, read_designated_plan, source_repository
from ser._internal.bench.errors import BenchError, ModelCardError, PlanError
from ser._internal.bench.provenance import load_model_card
from ser._internal.bench.run import code_version, default_comparator, probe_native_rates
from ser._internal.bench.schemas import validate
from ser.config import AppConfig, reload_settings
from ser.runtime.contracts import ModelIdentity, ModelManifest

PINNED = "90f925f16d33e6d6187de42ca3a00b296fac57089b6d74a845fe7a3fea2268a0"
OTHER_LEGACY = "b7fb0787de3a6e67181991b163f3c9e9f983809a5e0c44c099b72d674fd66f23"
LABELS = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
LABEL_SET = "labels:" + synth.sha256_hex(json.dumps(sorted(LABELS), separators=(",", ":")).encode())


def _git(root: Path, *args: str) -> str:
    return _runs.git(root, *args)


def _fake_package(monkeypatch: pytest.MonkeyPatch, root: Path) -> Path:
    package = root / "ser"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    monkeypatch.setattr(ser, "__file__", str(package / "__init__.py"))
    return package


def test_the_versions_are_the_running_ones() -> None:
    code = code_version()
    assert (code["ser_version"], code["numpy_version"], code["python_version"]) == (
        ser.__version__,
        np.__version__,
        platform.python_version(),
    )


def test_a_committed_checkout_is_clean_until_a_file_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _git(tmp_path, "init", "-q")
    package = _fake_package(monkeypatch, tmp_path)
    (tmp_path / ".gitignore").write_text("ignored/\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "source")
    head = _git(tmp_path, "rev-parse", "HEAD").strip()
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored" / "cache").write_text("x")
    assert (code_version()["commit"], code_version()["clean_tree"]) == (head, True)
    (tmp_path / "notes.txt").write_text("untracked")
    assert (code_version()["commit"], code_version()["clean_tree"]) == (head, False)
    (tmp_path / "notes.txt").unlink()
    (package / "__init__.py").write_text("changed = True\n")
    assert (code_version()["commit"], code_version()["clean_tree"]) == (head, False)


def _committed(monkeypatch: pytest.MonkeyPatch, root: Path) -> Path:
    _git(root, "init", "-q")
    package = _fake_package(monkeypatch, root)
    (package / "tracked.py").write_text("x = 1\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "source")
    assert code_version()["clean_tree"] is True
    return package


@pytest.mark.parametrize(
    "hide",
    [
        "status.showUntrackedFiles=no",
        "core.untrackedCache=true",
        "core.excludesFile",
        "info/exclude",
    ],
)
def test_no_local_git_setting_hides_an_untracked_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hide: str
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    package = _committed(monkeypatch, root)
    if hide == "core.excludesFile":
        (tmp_path / "excludes").write_text("*.py\n")
        _git(root, "config", "core.excludesFile", str(tmp_path / "excludes"))
    elif hide == "info/exclude":
        (root / ".git" / "info" / "exclude").write_text("*.py\n")
    else:
        key, _, value = hide.partition("=")
        _git(root, "config", key, value)
    (package / "extra.py").write_text("y = 2\n")
    assert code_version()["clean_tree"] is False


@pytest.mark.parametrize("where", ["ser/.gitignore", "ser/added/.gitignore"])
def test_an_uncommitted_ignore_file_does_not_hide_untracked_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, where: str
) -> None:
    _committed(monkeypatch, tmp_path)
    rules = tmp_path / where
    rules.parent.mkdir(exist_ok=True)
    rules.write_text("*\n")
    (rules.parent / "local_settings.json").write_text("{}\n")
    assert _git(tmp_path, "status", "--porcelain") == ""
    assert code_version()["clean_tree"] is False


@pytest.mark.parametrize("rule", ["other/.gitignore", ".gitignore", "!other/\nother/.gitignore"])
def test_a_committed_rule_that_ignores_only_an_ignore_file_lets_it_hide_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rule: str
) -> None:
    _git(tmp_path, "init", "-q")
    _fake_package(monkeypatch, tmp_path)
    (tmp_path / ".gitignore").write_text(f"{rule}\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "add", "--force", ".gitignore")
    _git(tmp_path, "commit", "-qm", "source")
    assert code_version()["clean_tree"] is True
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / ".gitignore").write_text("payload\n")
    (tmp_path / "other" / "payload").write_text("")
    assert _git(tmp_path, "status", "--porcelain") == ""
    assert code_version()["clean_tree"] is False


def test_a_directory_only_a_local_exclude_ignores_does_not_shelter_an_ignore_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _committed(monkeypatch, tmp_path)
    (tmp_path / ".git" / "info" / "exclude").write_text("other\n")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / ".gitignore").write_text("*\n")
    (tmp_path / "other" / "payload").write_text("")
    assert _git(tmp_path, "status", "--porcelain") == ""
    assert code_version()["clean_tree"] is False


def test_an_ignore_file_under_a_directory_a_committed_rule_ignores_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _git(tmp_path, "init", "-q")
    _fake_package(monkeypatch, tmp_path)
    (tmp_path / ".gitignore").write_text(".venv\nbuild/\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "source")
    environment = tmp_path / ".venv" / "lib"
    environment.mkdir(parents=True)
    (tmp_path / ".venv" / ".gitignore").write_text("*\n")
    (environment / ".gitignore").write_text("build/\n")
    (environment / "module.py").write_text("")
    (tmp_path / "build" / "sub dir").mkdir(parents=True)
    (tmp_path / "build" / "sub dir" / ".gitignore").write_text("!kept\n")
    (tmp_path / "build" / "sub dir" / "kept").write_text("")
    assert code_version()["clean_tree"] is True


def _ignoring(monkeypatch: pytest.MonkeyPatch, root: Path, rules: str) -> None:
    _git(root, "init", "-q")
    _fake_package(monkeypatch, root)
    (root / ".gitignore").write_text(rules)
    _git(root, "add", "-A")
    _git(root, "add", "--force", ".gitignore")
    _git(root, "commit", "-qm", "source")
    assert code_version()["clean_tree"] is True


def _shelter(directory: Path) -> None:
    """An untracked ignore file in ``directory`` and a file only its rule hides."""
    directory.mkdir(parents=True)
    (directory / ".gitignore").write_text("payload\n")
    (directory / "payload").write_text("")


@pytest.mark.parametrize("name", [":alias", ":(top)alias", ":/alias"])
def test_a_directory_named_like_a_pathspec_is_not_taken_for_the_one_it_spells(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    _ignoring(monkeypatch, tmp_path, "/alias\n**/.gitignore\n")
    _shelter(tmp_path / name)
    assert _git(tmp_path, "status", "--porcelain") == ""
    assert code_version()["clean_tree"] is False


@pytest.mark.parametrize("name", [":cache", ":(literal)cache", "-cache"])
def test_an_ignored_directory_with_an_awkward_name_shelters_like_any_other(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    _ignoring(monkeypatch, tmp_path, f"{name}/\n")
    _shelter(tmp_path / name)
    assert code_version()["clean_tree"] is True


def test_an_ignored_directory_with_a_tracked_file_still_shelters_an_ignore_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _git(tmp_path, "init", "-q")
    _fake_package(monkeypatch, tmp_path)
    (tmp_path / ".gitignore").write_text("other/\n")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "tracked").write_text("")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "add", "--force", "other/tracked")
    _git(tmp_path, "commit", "-qm", "source")
    (tmp_path / "other" / ".gitignore").write_text("payload\n")
    (tmp_path / "other" / "payload").write_text("")
    assert _git(tmp_path, "status", "--porcelain") == ""
    assert code_version()["clean_tree"] is True


def test_a_clean_filter_does_not_hide_an_edited_ignore_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _git(tmp_path, "init", "-q")
    package = _fake_package(monkeypatch, tmp_path)
    (tmp_path / ".gitignore").write_text(".venv\n*.yaml\n")
    (tmp_path / ".gitattributes").write_text(".gitignore filter=fixture\n")
    _git(tmp_path, "config", "filter.fixture.clean", "sed s/json/yaml/")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "source")
    assert code_version()["clean_tree"] is True
    # Same length as the committed file: Git takes a changed size as a change unread.
    (tmp_path / ".gitignore").write_text(".venv\n*.json\n")
    os.utime(tmp_path / ".gitignore", (1, 1))
    (package / "local_settings.json").write_text("{}\n")
    assert _git(tmp_path, "status", "--porcelain") == ""
    assert code_version()["clean_tree"] is False


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_an_index_flag_does_not_hide_a_changed_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: str
) -> None:
    package = _committed(monkeypatch, tmp_path)
    _git(tmp_path, "update-index", flag, "ser/tracked.py")
    (package / "tracked.py").write_text("x = 2\n")
    assert code_version()["clean_tree"] is False


def test_a_submodule_setting_does_not_hide_a_dirty_submodule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    inner = tmp_path / "inner"
    inner.mkdir()
    _git(inner, "init", "-q")
    (inner / "a.txt").write_text("a")
    _git(inner, "add", "-A")
    _git(inner, "commit", "-qm", "inner")
    root = tmp_path / "repo"
    root.mkdir()
    _committed(monkeypatch, root)
    _git(root, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(inner), "sub")
    _git(root, "commit", "-qm", "submodule")
    assert code_version()["clean_tree"] is True
    _git(root, "config", "status.ignoreSubmodules", "all")
    _git(root, "config", "diff.ignoreSubmodules", "all")
    (root / "sub" / "a.txt").write_text("changed")
    assert code_version()["clean_tree"] is False


def test_a_clean_filter_does_not_hide_an_edited_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _git(tmp_path, "init", "-q")
    package = _fake_package(monkeypatch, tmp_path)
    (package / "foo.py").write_text("flag = 1\n")
    (tmp_path / ".gitattributes").write_text("ser/foo.py filter=fixture\n")
    _git(tmp_path, "config", "filter.fixture.clean", "sed s/2/1/")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "source")
    assert code_version()["clean_tree"] is True
    (package / "foo.py").write_text("flag = 2\n")
    os.utime(package / "foo.py", (1, 1))
    assert _git(tmp_path, "status", "--porcelain") == ""
    assert code_version()["clean_tree"] is False


@pytest.mark.parametrize("change", ["symbolic-link", "directory", "staged", "executable-bit"])
def test_a_tracked_module_changed_in_type_index_or_mode_reads_unclean(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: str
) -> None:
    package = _committed(monkeypatch, tmp_path)
    module = package / "tracked.py"
    if change == "symbolic-link":
        (tmp_path / "elsewhere.py").write_text("x = 1\n")
        _git(tmp_path, "add", "elsewhere.py")
        _git(tmp_path, "commit", "-qm", "elsewhere")
        module.unlink()
        module.symlink_to(tmp_path / "elsewhere.py")
    elif change == "directory":
        module.unlink()
        module.mkdir()
        (module / "__init__.py").write_text("x = 1\n")
    elif change == "staged":
        module.write_text("x = 2\n")
        _git(tmp_path, "add", "ser/tracked.py")
    else:
        _git(tmp_path, "config", "core.fileMode", "false")
        module.chmod(0o755)
        assert _git(tmp_path, "status", "--porcelain") == ""
    assert code_version()["clean_tree"] is False


def test_an_initialiser_linked_into_another_checkout_names_the_imported_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "-q")
    (other / "ser").mkdir()
    (other / "ser" / "__init__.py").write_text("")
    _git(other, "add", "-A")
    _git(other, "commit", "-qm", "other")
    source = _git(other, "rev-parse", "HEAD")
    (other / "plan.json").write_text("{}\n")
    _git(other, "add", "-A")
    _git(other, "commit", "-qm", "plan")
    designation = _git(other, "rev-parse", "HEAD")
    _git(other, "checkout", "-q", "--detach", source)
    imported = tmp_path / "imported"
    imported.mkdir()
    package = _committed(monkeypatch, imported)
    (package / "__init__.py").unlink()
    (package / "__init__.py").symlink_to(other / "ser" / "__init__.py")
    code = code_version()
    assert code["commit"] == _git(imported, "rev-parse", "HEAD")
    assert code["clean_tree"] is False
    repository = source_repository()
    assert repository.root.resolve() == imported.resolve()
    with pytest.raises(PlanError):
        read_designated_plan(
            repository, PlanRef(designation, "plan.json"), code["commit"], code["clean_tree"]
        )


def test_outside_a_git_checkout_there_is_no_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_package(monkeypatch, tmp_path)
    assert (code_version()["commit"], code_version()["clean_tree"]) == (None, False)


def test_without_a_git_executable_there_is_no_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _committed(monkeypatch, tmp_path)
    monkeypatch.setenv("PATH", "")
    code = code_version()
    assert (code["commit"], code["clean_tree"]) == (None, False)
    assert code["ser_version"] == ser.__version__


def test_a_git_that_answers_nothing_gives_no_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "repo").mkdir()
    _committed(monkeypatch, tmp_path / "repo")
    stand_in = tmp_path / "bin" / "git"
    stand_in.parent.mkdir()
    stand_in.write_text("#!/bin/sh\nexit 0\n")
    stand_in.chmod(0o755)
    monkeypatch.setenv("PATH", str(stand_in.parent))
    assert (code_version()["commit"], code_version()["clean_tree"]) == (None, False)


def test_a_copy_the_enclosing_repository_does_not_track_has_no_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "README").write_text("x")
    (tmp_path / ".gitignore").write_text("venv/\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "unrelated")
    _fake_package(monkeypatch, tmp_path / "venv" / "site-packages")
    assert (code_version()["commit"], code_version()["clean_tree"]) == (None, False)


def test_a_repository_without_commits_has_no_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _git(tmp_path, "init", "-q")
    _fake_package(monkeypatch, tmp_path)
    _git(tmp_path, "add", "-A")
    assert (code_version()["commit"], code_version()["clean_tree"]) == (None, False)


def test_this_checkout_reports_its_head() -> None:
    root = Path(ser.__file__).resolve().parent.parent
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    )
    if head.returncode != 0:
        pytest.skip("SER is not running from a Git checkout")
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
    )
    code = code_version()
    assert code["commit"] == head.stdout.strip()
    assert code["clean_tree"] is (status.stdout == "")


def _legacy(sha256: str = PINNED, **changes: Any) -> ModelManifest:
    manifest = ModelManifest(
        identity=ModelIdentity(
            "fast", f"baseline:fast-handcrafted@{sha256}", sha256, LABEL_SET, LABELS
        ),
        artifact_format="legacy-pickle",
        training_audio=None,
        provenance=None,
        baseline=True,
    )
    return dataclasses.replace(manifest, **changes)


def _installed(monkeypatch: pytest.MonkeyPatch, manifest: ModelManifest) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    class Inspecting:
        @staticmethod
        def inspect_model(**kwargs: Any) -> ModelManifest:
            seen.append(kwargs)
            return manifest

    monkeypatch.setattr(ser.api, "UtteranceAnalyzer", Inspecting)
    return seen


def _settings(tmp_path: Path) -> AppConfig:
    settings = reload_settings()
    models = dataclasses.replace(settings.models, folder=tmp_path, model_file_name="fast.pkl")
    return dataclasses.replace(settings, models=models)


def test_the_installed_legacy_artifact_becomes_the_comparator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _installed(monkeypatch, _legacy())
    settings = _settings(tmp_path)
    loaded = default_comparator(settings)
    assert [s["model_path"] for s in seen] == [tmp_path / "fast.pkl"]
    assert seen[0]["settings"] is settings
    assert seen[0]["expected_sha256"] == PINNED
    card = loaded.card
    validate("ser.bench.model-card/v1", card)
    assert card["artifact"] == {
        "allow_legacy_baseline": True,
        "path": "fast.pkl",
        "profile": "fast",
        "sha256": PINNED,
    }
    assert card["label_set"] == {"id": "ser-8-v1", "labels": list(LABELS), "public_id": LABEL_SET}
    assert card["provenance"]["named"] == ["ravdess"]
    assert loaded.card_bytes == synth.dumps_document(card)
    assert loaded.card_sha256 == synth.sha256_hex(loaded.card_bytes)
    assert loaded.artifact_path == tmp_path / "fast.pkl"
    assert (loaded.inventory, loaded.inventory_bytes, loaded.inventory_sha256) == (None, None, None)
    copy = tmp_path / "inputs" / "comparator-card.json"
    copy.parent.mkdir()
    copy.write_bytes(loaded.card_bytes)
    assert load_model_card(copy).card == card


@pytest.mark.parametrize(
    "manifest",
    [
        _legacy(OTHER_LEGACY),
        _legacy(artifact_format="safe", baseline=False),
        _legacy(baseline=False),
        _legacy(
            identity=ModelIdentity(
                "medium", f"baseline:medium-handcrafted@{PINNED}", PINNED, LABEL_SET, LABELS
            )
        ),
    ],
    ids=["another-legacy-artifact", "safe", "not-baseline", "wrong-profile"],
)
def test_an_installed_model_other_than_the_pinned_legacy_artifact_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, manifest: ModelManifest
) -> None:
    _installed(monkeypatch, manifest)
    with pytest.raises(ModelCardError) as caught:
        default_comparator(_settings(tmp_path))
    assert caught.value.code == "comparator_invalid"


def test_no_installed_fast_model_is_an_invalid_comparator(tmp_path: Path) -> None:
    with pytest.raises(ModelCardError) as caught:
        default_comparator(_settings(tmp_path))
    assert caught.value.code == "comparator_invalid"


def test_another_valid_legacy_artifact_is_refused_before_it_is_unpickled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_legacy_model(tmp_path / "fast.pkl", feature_size=8)
    with pytest.warns(FutureWarning):
        manifest = ser.api.UtteranceAnalyzer.inspect_model(
            profile="fast", model_path=tmp_path / "fast.pkl", allow_legacy_baseline=True
        )
    assert manifest.artifact_format == "legacy-pickle"
    assert manifest.identity.model_sha256 != PINNED
    opened: list[bytes] = []
    monkeypatch.setattr(legacy_module, "load_legacy", lambda data: opened.append(data))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ModelCardError) as caught:
            default_comparator(_settings(tmp_path))
    assert caught.value.code == "comparator_invalid"
    assert opened == []


def test_a_symbolic_link_to_the_pinned_artifact_is_read_through_and_named_by_the_link(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = write_legacy_model(tmp_path / "fast.pkl", feature_size=8)
    monkeypatch.setattr(run, "LEGACY_FAST_ARTIFACT_SHA256", synth.sha256_hex(target.read_bytes()))
    (tmp_path / "linked.pkl").symlink_to(target)
    settings = _settings(tmp_path)
    linked = dataclasses.replace(
        settings, models=dataclasses.replace(settings.models, model_file_name="linked.pkl")
    )
    with pytest.warns(FutureWarning):
        direct = default_comparator(settings)
    with pytest.warns(FutureWarning):
        through_link = default_comparator(linked)
    assert through_link.artifact_path == tmp_path / "linked.pkl"
    assert through_link.card["artifact"]["path"] == "linked.pkl"
    assert through_link.card["artifact"]["sha256"] == direct.card["artifact"]["sha256"]
    assert through_link.card_sha256 != direct.card_sha256
    (tmp_path / "dangling.pkl").symlink_to(tmp_path / "absent.pkl")
    dangling = dataclasses.replace(
        settings, models=dataclasses.replace(settings.models, model_file_name="dangling.pkl")
    )
    with pytest.raises(ModelCardError) as caught:
        default_comparator(dangling)
    assert caught.value.code == "comparator_invalid"


def test_the_pin_is_the_artifact_protocol_6_1_describes() -> None:
    assert run.LEGACY_FAST_ARTIFACT_SHA256 == PINNED


type Reply = tuple[str, str | None, str | None, list[str] | None]
"""``(outcome, status, error, probability keys)``."""

OK: Reply = ("returned", "ok", None, list(synth.SYNTH_LABELS))


class Probed:
    """Answers ``replies[rate]`` (``OK`` by default) and records every call."""

    def __init__(self, replies: dict[int, Reply] | None = None) -> None:
        self.replies = replies or {}
        self.calls: list[tuple[str, str, NDArray[np.float32], int]] = []

    def observe(
        self, dataset: str, sample_id: str, samples: NDArray[np.float32], sample_rate_hz: int
    ) -> PredictionRow:
        self.calls.append((dataset, sample_id, samples, sample_rate_hz))
        outcome, status, error, keys = self.replies.get(sample_rate_hz, OK)
        return {
            "dataset": dataset,
            "sample_id": sample_id,
            "outcome": outcome,  # type: ignore[typeddict-item]
            "status": status,  # type: ignore[typeddict-item]
            "error": error,
            "probabilities": None if keys is None else {k: "0.25" for k in keys},
        }

    @property
    def ids(self) -> list[str]:
        return [c[1] for c in self.calls]


def _probe(rates: tuple[int, ...], observer: Probed) -> tuple[int, ...]:
    return probe_native_rates(observer, rates, synth.SYNTH_LABELS)


def test_no_native_rate_observes_nothing() -> None:
    observer = Probed({16_000: ("returned", "unreadable", None, None)})
    assert _probe((), observer) == ()
    assert observer.calls == []


def test_the_control_comes_first_then_each_rate_ascending() -> None:
    observer = Probed()
    assert _probe((8_000, 22_050, 48_000), observer) == ()
    assert observer.ids == ["probe!16000", "probe!8000", "probe!22050", "probe!48000"]
    for dataset, sample_id, samples, rate in observer.calls:
        assert (dataset, sample_id) == ("probe", f"probe!{rate}")
        assert samples.dtype == np.float32
        expected = [0.5 * math.sin(2 * math.pi * 440 * n / rate) for n in range(rate)]
        assert np.array_equal(samples, np.array(expected, dtype=np.float32))


def test_keys_in_another_order_are_accepted() -> None:
    keys = list(reversed(synth.SYNTH_LABELS))
    assert _probe((48_000,), Probed({48_000: ("returned", "ok", None, keys)})) == ()


@pytest.mark.parametrize(
    "refusal",
    [("returned", "unreadable", None, None), ("raised", None, "AnalysisUsageError", None)],
    ids=["unreadable", "usage-error"],
)
def test_a_rate_failure_under_a_passing_control_is_a_refused_rate(refusal: Reply) -> None:
    observer = Probed({22_050: refusal, 48_000: refusal})
    assert _probe((8_000, 22_050, 44_100, 48_000), observer) == (22_050, 48_000)
    assert observer.ids == [
        "probe!16000",
        "probe!8000",
        "probe!22050",
        "probe!44100",
        "probe!48000",
    ]


INCONCLUSIVE: list[Reply] = [
    ("returned", "model_error", None, None),
    ("raised", None, "AnalysisModelError", None),
    ("raised", None, "AnalysisClosedError", None),
    ("returned", "timeout", None, None),
    ("returned", "too_short", None, None),
    ("returned", "too_long", None, None),
    ("returned", "silent", None, None),
    ("returned", "low_confidence", None, None),
    ("returned", "language_unproven", None, None),
    ("non_finite", "ok", None, None),
    ("returned", "ok", None, list(synth.SYNTH_LABELS[:3])),
    ("returned", "ok", None, [*synth.SYNTH_LABELS, "calm"]),
    ("returned", "ok", None, None),
]
INCONCLUSIVE_IDS = [
    "model_error",
    "raised-model-error",
    "raised-closed",
    "timeout",
    "too_short",
    "too_long",
    "silent",
    "low_confidence",
    "language_unproven",
    "non_finite",
    "missing-key",
    "extra-key",
    "ok-without-vector",
]


@pytest.mark.parametrize("answer", INCONCLUSIVE, ids=INCONCLUSIVE_IDS)
def test_an_answer_that_says_nothing_about_the_rate_stops_at_that_rate(answer: Reply) -> None:
    observer = Probed({22_050: answer})
    with pytest.raises(BenchError) as caught:
        _probe((8_000, 22_050, 48_000), observer)
    assert caught.value.code == "native_probe_inconclusive"
    assert observer.ids == ["probe!16000", "probe!8000", "probe!22050"]


@pytest.mark.parametrize(
    "answer",
    [
        ("returned", "unreadable", None, None),
        ("raised", None, "AnalysisUsageError", None),
        *INCONCLUSIVE,
    ],
    ids=["unreadable", "usage-error", *INCONCLUSIVE_IDS],
)
def test_a_control_that_is_not_accepted_stops_before_any_native_rate(answer: Reply) -> None:
    observer = Probed({16_000: answer})
    with pytest.raises(BenchError) as caught:
        _probe((22_050, 48_000), observer)
    assert caught.value.code == "native_probe_inconclusive"
    assert observer.ids == ["probe!16000"]


def test_a_rate_beyond_the_probe_bound_is_inconclusive_without_building_its_tone() -> None:
    observer = Probed()
    tracemalloc.start()
    try:
        with pytest.raises(BenchError) as caught:
            _probe((48_000, 200_000_000), observer)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert caught.value.code == "native_probe_inconclusive"
    assert observer.ids == ["probe!16000", "probe!48000"]
    assert peak < 16 * 1024 * 1024
    assert run.NATIVE_PROBE_MAX_RATE_HZ == 384_000
    assert _probe((384_000,), Probed()) == ()
