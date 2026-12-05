"""Release identity and verdict checks with real artifacts and simulated timings."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from perf import run
from perf.stats import NOISY_LOAD_BEFORE, NOISY_OTHER_BUSY_CORES
from sklearn.neural_network import MLPClassifier
from tests.suites.unit.analysis._json_schema_subset import unsupported_keywords, validate
from tests.suites.unit.analysis._stand_ins import write_model

from ser._internal.config.schema import default_profile_model_id  # noqa: TID251
from ser._internal.models.artifact_safe import ReadingPolicy, encode_model  # noqa: TID251
from ser.api import (
    AnalysisModelLoadError,
    LicenceRecord,
    ModelManifest,
    TrainingAudioForm,
    UtteranceAnalyzer,
)

if sys.platform != "linux":
    pytest.skip("the performance harness runs on Linux only", allow_module_level=True)

type SafeProfile = Literal["fast", "medium", "accurate"]


def safe_model(
    path: Path,
    *,
    profile: SafeProfile = "fast",
    source: str = "https://example.org",
    reading_policy: ReadingPolicy | None = None,
) -> Path:
    dimension = 7 if profile == "fast" else (2048 if profile == "medium" else 2560)
    classifier = MLPClassifier(hidden_layer_sizes=(4,), solver="lbfgs", random_state=1)
    samples = np.random.default_rng(1).normal(size=(18, dimension))
    classifier.fit(samples, ["happy", "sad"] * 9)
    path.write_bytes(
        encode_model(
            classifier,
            model_id=f"small-{profile}",
            profile=profile,
            encoder_model_id=None if profile == "fast" else default_profile_model_id(profile),
            feature_version=1,
            enabled_features=("contrast",) if profile == "fast" else None,
            pooling_strategy="mean" if profile == "fast" else "mean_std",
            training_audio=TrainingAudioForm(16_000, 1, True),
            datasets=(LicenceRecord("example-corpus", "MIT", "open", source),),
            reading_policy=reading_policy or ReadingPolicy(),
        )
    )
    return path


def release_args(path: Path) -> list[str]:
    return [
        "--model-path",
        str(path),
        "--model-sha256",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    ]


def _unexpected_run(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
    raise AssertionError("refused artifact reached measurement")


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("renamed", "legacy_model"),
        ("digest", "model_digest_mismatch"),
        ("legacy", "legacy_model"),
        ("safe-stand-in", "stand_in_model"),
    ],
)
def test_release_rejects_artifact_before_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
    error: str,
) -> None:
    if kind in ("renamed", "legacy"):
        path = write_model(
            tmp_path / "stand-in.pkl", feature_size=5, model_revision="perf-stand-in"
        )
        if kind == "renamed":
            renamed = tmp_path / "release-candidate.ser"
            renamed.write_bytes(path.read_bytes())
            path = renamed
    else:
        path = safe_model(
            tmp_path / "candidate.ser",
            source="generated" if kind == "safe-stand-in" else "https://example.org",
        )
    opts = release_args(path)
    if kind == "digest":
        opts[-1] = "0" * 64
    inspect_model = UtteranceAnalyzer.inspect_model

    def inspect_without_opt_in(**kwargs: Any) -> Any:
        assert kwargs["allow_legacy_baseline"] is False
        return inspect_model(**kwargs)

    monkeypatch.setattr(UtteranceAnalyzer, "inspect_model", inspect_without_opt_in)
    monkeypatch.setattr(run, "run_cell", _unexpected_run)
    assert run.main(["--release-check", "u8", "--allow-legacy", *opts]) == 1
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["error"] == error and not verdict["passed"] and verdict["runs"] == 0


def test_release_requires_explicit_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "run_cell", _unexpected_run)
    with pytest.raises(SystemExit) as exc:
        run.main(["--release-check", "u8", "--model-path", "model.ser"])
    assert exc.value.code == 2


def measure(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
    assert pin and cfg["threads"] == 2 and cfg["allow_legacy"] is False
    return {
        "cold_start_s": 1.0,
        "first_status": "ok",
        "peak_rss_bytes": 100,
        "peak_rss_per_address_space_bytes": 100,
        "address_space_dedup_samples": 0,
        "address_space_checks_unavailable": 0,
        "pinned_cpus": "4,5",
        "host_load": {
            "before": {"load_1m": 2.0, "busiest": ["private-process"]},
            "after": {"load_1m": 1.0},
        },
        "other_busy_cores": 0.0,
        "settle": {"load_before_wait": 3.5, "settle_wait_s": 40.0},
        "cells": [
            {
                "duration_s": d,
                "times_s": [0.1] * cfg["repeats"],
                "statuses": {"ok": cfg["repeats"]},
                "warmup_status_counts": {"ok": cfg["warmup"]},
            }
            for d in cfg["durations_s"]
        ],
    }


def test_release_safe_identity_and_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = safe_model(tmp_path / "candidate.ser")
    opts = release_args(path)

    def measured(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        assert cfg["model_sha256"] == opts[-1]
        return measure(cfg, pin)

    monkeypatch.setattr(run, "run_cell", measured)
    assert run.main(["--release-check", "u8", *opts]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["model"]["model_id"] == "small-fast"
    assert result["model"]["model_sha256"] == opts[-1]
    assert result["model"]["artifact_format"] == "safe"
    assert result["model"]["provenance"]["datasets"][0]["licence_class"] == "open"
    assert result["analyser"]["record_version"] == "ser.utterance/v2"
    assert result["max_load_before"] == NOISY_LOAD_BEFORE
    assert result["max_other_busy_cores"] == NOISY_OTHER_BUSY_CORES
    assert result["clean_host"] is False and result["passed"] is True
    assert result["measurements"][0]["cells"][0]["calls"] == 30
    assert result["measurements"][0]["peak_rss_bytes"] == 100
    assert result["measurements"][0]["load_before_wait"] == 3.5
    assert result["measurements"][0]["settle_wait_s"] == 40.0
    assert result["measurements"][0]["load_before"] == 2.0
    assert "private-process" not in json.dumps(result)
    schema = json.loads(Path(run.__file__).with_name("release.schema.json").read_text())
    assert not unsupported_keywords(schema)
    assert not validate(result, schema)


def test_release_refuses_missing_provenance_field_before_printing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    opts = release_args(safe_model(tmp_path / "candidate.ser"))
    monkeypatch.setattr(run, "run_cell", measure)
    original = run._release_model

    def incomplete(manifest: Any) -> dict[str, Any]:
        model = original(manifest)
        del model["provenance"]["payload_sha256"]
        return model

    monkeypatch.setattr(run, "_release_model", incomplete)
    with pytest.raises(ValueError, match="payload_sha256"):
        run.main(["--release-check", "u8", *opts])
    assert not capsys.readouterr().out


@pytest.mark.parametrize("check", ["u7", "u8"])
def test_release_cannot_pass_with_a_missing_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    check: str,
) -> None:
    opts = release_args(safe_model(tmp_path / "candidate.ser"))
    attempts = 0

    def partial(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 3:
            raise RuntimeError("lost cell")
        return measure(cfg, pin)

    monkeypatch.setattr(run, "run_cell", partial)
    assert run.main(["--release-check", check, *opts]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["runs"] == 2 and result["requested_runs"] == 3
    assert result["error"] == "measurement_failed" and not result["passed"]
    assert result["failures"] == [{"run": 3, "phase": "measurement", "status": "error"}]


@pytest.mark.parametrize(("elapsed", "status"), [(1.0, "error"), (5.0, "timeout")])
def test_start_distinguishes_early_error_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    elapsed: float,
    status: str,
) -> None:
    times = iter([0.0, elapsed])

    def failed(cfg: dict[str, Any], threads: int) -> Any:
        raise AnalysisModelLoadError("The analysis worker did not become ready.")

    monkeypatch.setattr(run.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(run, "_load", failed)
    assert run._load_attempt({"threads": 1}, "cold", 5.0) is None
    assert json.loads(capsys.readouterr().out.removeprefix(run.MARKER))["status"] == status


def test_release_private_metadata_is_not_printed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = safe_model(tmp_path / "candidate.ser", source=str(Path.home() / "private"))
    monkeypatch.setattr(run, "run_cell", measure)
    with pytest.raises(ValueError, match="private"):
        run.main(["--release-check", "u8", *release_args(path)])
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    ("field", "mark"),
    [
        ("baseline", "true"),
        ("id", "baseline:small-fast"),
        ("id", "perf-stand-in"),
        ("id", "PERF_STAND_IN"),
        *[
            (field, mark)
            for field in ("dataset-source", "dataset-name", "encoder-source", "encoder-name")
            for mark in ("generated", "fixture", "synthetic", "stand-in")
        ],
    ],
)
def test_release_refuses_each_stand_in_mark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    field: str,
    mark: str,
) -> None:
    path = safe_model(tmp_path / "candidate.ser")
    inspected = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)
    if field == "baseline":
        manifest = replace(inspected, baseline=True)
    elif field == "id":
        manifest = replace(inspected, identity=replace(inspected.identity, model_id=mark))
    else:
        provenance = inspected.provenance
        assert provenance is not None
        kind, attribute = field.split("-")
        original = provenance.datasets[0]
        record = (
            replace(original, source=mark)
            if attribute == "source"
            else replace(original, name=mark)
        )
        marked = (
            replace(provenance, datasets=(record,))
            if kind == "dataset"
            else replace(provenance, encoder=record)
        )
        manifest = replace(inspected, provenance=marked)

    def inspect(**kwargs: Any) -> ModelManifest:
        return manifest

    monkeypatch.setattr(UtteranceAnalyzer, "inspect_model", inspect)
    monkeypatch.setattr(run, "run_cell", _unexpected_run)
    assert run.main(["--release-check", "u8", *release_args(path)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["error"] == "stand_in_model" and result["passed"] is False
    assert result["runs"] == 0 and result["measurements"] == []


def test_release_reports_untracked_files_as_dirty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "checkout"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "commit",
            "--allow-empty",
            "-qm",
            "test: start repository",
        ],
        check=True,
    )
    monkeypatch.setattr(run, "REPO_ROOT", repo)
    assert run.main(["--release-check", "u8", "--stand-in"]) == 1
    assert json.loads(capsys.readouterr().out)["ser"]["dirty"] is False
    (repo / "untracked.txt").touch()
    assert run.main(["--release-check", "u8", "--stand-in"]) == 1
    assert json.loads(capsys.readouterr().out)["ser"]["dirty"] is True


def test_git_commit_checks_its_own_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkout, clean = tmp_path / "checkout", tmp_path / "clean"
    for repo in (checkout, clean):
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.org",
                "commit",
                "--allow-empty",
                "-qm",
                f"test: start {repo.name}",
            ],
            check=True,
        )
    expected = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    (checkout / "notes.txt").touch()
    monkeypatch.setenv("GIT_WORK_TREE", str(clean))
    monkeypatch.setenv("GIT_DIR", str(clean / ".git"))

    assert run.system.git_commit(checkout, include_untracked=True) == (expected, True)


@pytest.mark.parametrize("flag", ["--max-load-before", "--max-other-busy-cores"])
def test_release_rejects_noise_threshold_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    opts = release_args(safe_model(tmp_path / "candidate.ser"))
    monkeypatch.setattr(run, "run_cell", _unexpected_run)
    with pytest.raises(SystemExit) as exc:
        run.main(["--release-check", "u8", flag, "10000", *opts])
    assert exc.value.code == 2
    assert "release noise thresholds are fixed" in capsys.readouterr().err


def test_full_run_can_override_noise_thresholds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def full(args: Any, path: Path) -> int:
        assert args.max_load_before == 7 and args.max_other_busy_cores == 8
        return 0

    monkeypatch.setattr(run, "_full_run", full)
    assert (
        run.main(
            [
                "--model-path",
                str(tmp_path / "candidate.ser"),
                "--max-load-before",
                "7",
                "--max-other-busy-cores",
                "8",
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["--model-path", "candidate.ser", "--profile", "accurate-research"],
        ["--stand-in", "--budget", "30", "--profile", "accurate-research"],
        ["--stand-in", "--contention", "--profile", "accurate-research"],
        ["--release-check", "u7", "--profile", "accurate-research", "--stand-in"],
        [
            "--release-check",
            "u8",
            "--profile",
            "accurate-research",
            "--model-path",
            "candidate.ser",
            "--model-sha256",
            "a" * 64,
        ],
    ],
)
def test_unsupported_profile_has_usage_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    monkeypatch.setattr(run, "run_cell", _unexpected_run)
    with pytest.raises(SystemExit) as exc:
        run.main(argv)
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "accurate-research" in output.err


@pytest.mark.parametrize("profile", ["medium", "accurate"])
@pytest.mark.parametrize("check", ["u7", "u8"])
def test_release_supports_medium_and_accurate_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profile: SafeProfile,
    check: str,
) -> None:
    path = safe_model(tmp_path / f"{profile}.ser", profile=profile)
    opts = release_args(path)
    inspected_profiles: list[str] = []
    inspect_model = UtteranceAnalyzer.inspect_model

    def spy_inspect(**kwargs: Any) -> ModelManifest:
        inspected_profiles.append(kwargs["profile"])
        return inspect_model(**kwargs)

    def measured(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        assert cfg["profile"] == profile
        assert cfg["model_sha256"] == opts[-1]
        return measure(cfg, pin)

    monkeypatch.setattr(UtteranceAnalyzer, "inspect_model", spy_inspect)
    monkeypatch.setattr(run, "run_cell", measured)
    assert run.main(["--release-check", check, "--profile", profile, *opts]) == 0
    result = json.loads(capsys.readouterr().out)
    assert inspected_profiles == [profile]
    assert result["passed"] is True
    assert result["model"]["profile"] == profile
    assert result["model"]["model_id"] == f"small-{profile}"
    assert isinstance(result["model"]["provenance"]["encoder"], dict)
    assert result["model"]["provenance"]["encoder"]["licence_class"] == "open"
    schema = json.loads(Path(run.__file__).with_name("release.schema.json").read_text())
    assert not validate(result, schema)


@pytest.mark.parametrize("profile", ["medium", "accurate"])
def test_release_rejects_mismatched_model_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profile: SafeProfile,
) -> None:
    opts = release_args(safe_model(tmp_path / "fast.ser", profile="fast"))
    monkeypatch.setattr(run, "run_cell", _unexpected_run)
    assert run.main(["--release-check", "u8", "--profile", profile, *opts]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["error"] == "model_inspection_failed" and result["passed"] is False
    assert result["runs"] == 0 and result["measurements"] == []


@pytest.mark.parametrize("check", ["u7", "u8"])
def test_release_hints_a_proven_language_and_counts_low_confidence_as_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    check: str,
) -> None:
    policy = ReadingPolicy(0.9, "en-only", ("en",))
    opts = release_args(safe_model(tmp_path / "candidate.ser", reading_policy=policy))

    def measured(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        assert cfg["language"] == "en"
        result = measure(cfg, pin)
        result["first_status"] = "low_confidence"
        result["cells"][1]["statuses"] = {"ok": 20, "low_confidence": 10}
        return result

    monkeypatch.setattr(run, "run_cell", measured)
    assert run.main(["--release-check", check, *opts]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] is True and result["failures"] == []
    assert result["model"]["policy"]["proven_languages"] == ["en"]
    assert result["measurements"][0]["cells"][1]["statuses"] == [
        {"status": "ok", "count": 20},
        {"status": "low_confidence", "count": 10},
    ]


def test_release_gives_no_language_hint_to_a_model_without_a_proven_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    opts = release_args(safe_model(tmp_path / "candidate.ser"))

    def measured(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        assert cfg["language"] is None
        return measure(cfg, pin)

    monkeypatch.setattr(run, "run_cell", measured)
    assert run.main(["--release-check", "u8", *opts]) == 0
    capsys.readouterr()


def test_release_inspection_names_the_unsupported_feature_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = safe_model(tmp_path / "future.ser")
    data = path.read_bytes()
    size = int.from_bytes(data[14:18], "big")
    manifest = json.loads(data[18 : 18 + size])
    manifest["features"]["version"] = 4
    header = json.dumps(manifest).encode()
    body = data[:14] + len(header).to_bytes(4, "big") + header + data[18 + size : -32]
    path.write_bytes(body + hashlib.sha256(body).digest())
    monkeypatch.setattr(run, "run_cell", _unexpected_run)
    assert run.main(["--release-check", "u8", *release_args(path)]) == 1
    output = capsys.readouterr()
    assert "feature version 4" in output.err
    verdict = json.loads(output.out)
    assert verdict["error"] == "model_inspection_failed"
    assert not verdict["passed"] and verdict["runs"] == 0
