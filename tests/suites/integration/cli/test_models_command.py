"""Check real subprocess conversion and manifest inspection."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

from ser._internal.models.artifact_envelope import build_model_artifact
from ser._internal.models.artifact_safe import ReadingPolicy, encode_model, verify_artifact
from ser.runtime.contracts import LanguageHint, LicenceRecord, TrainingAudioForm


def _models(*argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "ser", "models", *argv],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )


def test_convert_and_show_a_legacy_model(tmp_path: Path) -> None:
    legacy, safe = tmp_path / "legacy.pkl", tmp_path / "model.ser"
    x = np.random.default_rng(20).normal(size=(24, 3))
    labels = ["calm", "happy"] * 12
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(3,), random_state=20).fit(x, labels)
    legacy.write_bytes(pickle.dumps(build_model_artifact(model, 3, len(x), labels)))

    no_opt_in = _models("convert", str(legacy), str(safe))
    assert no_opt_in.returncode != 0
    assert "unpickles" in no_opt_in.stderr and "trust" in no_opt_in.stderr
    assert not safe.exists()
    converted = _models("convert", "--trust-pickle", str(legacy), str(safe))
    assert converted.returncode == 0, converted.stderr
    assert "Only convert files you trust" in converted.stderr
    data = safe.read_bytes()
    assert _models("convert", "--trust-pickle", str(legacy), str(safe)).returncode == 1
    assert safe.read_bytes() == data
    invalid = _models("convert", "--trust-pickle", str(safe), str(tmp_path / "invalid.ser"))
    assert invalid.returncode == 1 and "ser models convert:" in invalid.stderr
    probe = np.random.default_rng(42).normal(size=(18, 3))
    restored = verify_artifact(data).classifier
    expected_labels = model.predict(probe)
    assert isinstance(expected_labels, np.ndarray)
    np.testing.assert_array_equal(restored.predict(probe), expected_labels)
    np.testing.assert_array_equal(restored.predict_proba(probe), model.predict_proba(probe))

    shown = _models("show", str(safe))
    assert shown.returncode == 0, shown.stderr
    result = json.loads(shown.stdout)
    assert result["verified"] is True
    assert result["manifest"]["labels"] == ["calm", "happy"]
    assert result["manifest"]["provenance"]["datasets"] == []
    assert "coefs" not in shown.stdout

    safe.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    failed = _models("show", str(safe))
    assert failed.returncode != 0 and "digest" in failed.stderr


def test_show_prints_the_verified_licence_record(tmp_path: Path) -> None:
    path = tmp_path / "model.ser"
    x = np.random.default_rng(1).normal(size=(24, 3))
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(3,), random_state=1)
    model.fit(x, ["calm", "happy"] * 12)
    path.write_bytes(
        encode_model(
            model,
            feature_version=1,
            model_id="fixture",
            training_audio=TrainingAudioForm(16000, 1, True),
            datasets=(
                LicenceRecord("fixture", "cc-by-nc-4.0", "non-commercial", "https://example.org"),
            ),
            split_ledger_digest="a" * 64,
            ser_version="1.0.0",
        )
    )
    shown = _models("show", str(path))
    assert shown.returncode == 0, shown.stderr
    result = json.loads(shown.stdout)
    assert result["verified"] is True
    assert result["manifest"]["provenance"]["datasets"] == [
        {
            "name": "fixture",
            "licence": "cc-by-nc-4.0",
            "licence_class": "non-commercial",
            "source": "https://example.org",
        }
    ]


def test_converted_feature_subset_scores_in_worker(tmp_path: Path) -> None:
    from ser.api import AnalysisConfig, UtteranceAnalyzer

    legacy, safe = tmp_path / "legacy.pkl", tmp_path / "model.ser"
    x = np.random.default_rng(20).normal(size=(24, 12))
    labels = ["calm", "happy"] * 12
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(3,), random_state=20).fit(x, labels)
    legacy.write_bytes(pickle.dumps(build_model_artifact(model, 12, len(x), labels)))
    provenance = tmp_path / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "name": "fixture",
                        "licence": "MIT",
                        "source": "fixture",
                        "licence_class": "open",
                    }
                ],
                "training_audio": {
                    "sample_rate_hz": 16000,
                    "channels": 1,
                    "canonical_conversion": True,
                },
            }
        )
    )
    converted = _models(
        "convert", "--trust-pickle", "--provenance", str(provenance), str(legacy), str(safe)
    )
    assert converted.returncode == 0, converted.stderr
    features = json.loads(_models("show", str(safe)).stdout)["manifest"]["features"]
    assert features["enabled"] == ["chroma"]
    assert (
        features["frame_size_seconds"],
        features["frame_stride_seconds"],
        features["pooling_strategy"],
    ) == (3, 1, "mean")
    # Neither time nor priority is under test (see UNHURRIED in the analysis tests).
    unhurried = AnalysisConfig(timeout_floor_s=30.0, worker_nice=0)
    with UtteranceAnalyzer.load(profile="fast", model_path=safe, config=unhurried) as analyzer:
        assert (
            analyzer.analyze(
                np.random.default_rng(1).uniform(-0.5, 0.5, 16000).astype(np.float32),
                sample_rate_hz=16000,
            )["status"]
            == "ok"
        )


_NO_POLICY = ReadingPolicy()


def _trained_model(path: Path, *, policy: ReadingPolicy = _NO_POLICY, seed: int = 5) -> bytes:
    x = np.random.default_rng(seed).normal(size=(30, 12))
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(4,), random_state=seed)
    model.fit(x, ["calm", "happy", "sad"] * 10)
    data = encode_model(
        model,
        feature_version=2,
        model_id="trained",
        enabled_features=("chroma",),
        training_audio=TrainingAudioForm(16000, 1, True),
        datasets=(LicenceRecord("fixture", "MIT", "open", "generated"),),
        split_ledger_digest="c" * 64,
        ser_version="1.0.0",
        reading_policy=policy,
    )
    path.write_bytes(data)
    return data


def _policy_file(path: Path, policy: dict[str, object]) -> Path:
    path.write_text(json.dumps(policy), encoding="utf-8")
    return path


_POLICY = {"confidence_floor": 0.75, "proven_language_set": {"id": "set-en", "languages": ["en"]}}


def _refused(result: subprocess.CompletedProcess[str], text: str) -> None:
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert result.stderr.splitlines() == [f"ser models set-policy: {text}"]


def test_set_policy_help_states_the_replace_rule() -> None:
    shown = _models("set-policy", "--help")
    assert shown.returncode == 0, shown.stderr
    text = " ".join(shown.stdout.split())
    assert "--policy" in text and "--replace-policy" in text and "--overwrite" in text
    assert "a key absent from the file is absent from the copy" in text
    assert "ser models convert" in text


def test_set_policy_writes_a_copy_that_differs_only_by_its_policy(tmp_path: Path) -> None:
    source = _trained_model(tmp_path / "model.ser")
    policy = _policy_file(tmp_path / "policy.json", _POLICY)
    out = tmp_path / "declared.ser"
    result = _models("set-policy", "--policy", str(policy), str(tmp_path / "model.ser"), str(out))
    assert result.returncode == 0, result.stderr
    declared = out.read_bytes()
    assert json.loads(result.stdout) == {
        "input_sha256": hashlib.sha256(source).hexdigest(),
        "output_sha256": hashlib.sha256(declared).hexdigest(),
    }
    assert declared != source
    before, after = verify_artifact(source), verify_artifact(declared)
    assert after.payload == before.payload
    unchanged = {"required", "confidence_floor", "proven_language_set"}
    assert {k: v for k, v in after.manifest.items() if k not in unchanged} == {
        k: v for k, v in before.manifest.items() if k not in unchanged
    }
    assert after.manifest["required"] == ["confidence_floor", "proven_language_set"]
    manifest = json.loads(_models("show", str(out)).stdout)["manifest"]
    assert manifest["confidence_floor"] == 0.75
    assert manifest["proven_language_set"] == {"id": "set-en", "languages": ["en"]}
    assert manifest["features"]["version"] == 2


def test_set_policy_refuses_an_existing_policy_unless_replacing(tmp_path: Path) -> None:
    model = tmp_path / "model.ser"
    _trained_model(model, policy=ReadingPolicy(0.5, "old-set", ("es",)))
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.25})
    out = tmp_path / "declared.ser"
    _refused(
        _models("set-policy", "--policy", str(policy), str(model), str(out)),
        "The model already declares a reading policy. Pass --replace-policy to replace it.",
    )
    assert not out.exists()
    replaced = _models(
        "set-policy", "--replace-policy", "--policy", str(policy), str(model), str(out)
    )
    assert replaced.returncode == 0, replaced.stderr
    manifest = verify_artifact(out.read_bytes()).manifest
    assert manifest["confidence_floor"] == 0.25
    assert "proven_language_set" not in manifest
    assert manifest["required"] == ["confidence_floor"]


def test_set_policy_never_writes_over_its_input_or_an_existing_file(tmp_path: Path) -> None:
    model = tmp_path / "model.ser"
    source = _trained_model(model)
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    link = tmp_path / "link.ser"
    link.symlink_to(model)
    hard = tmp_path / "hard.ser"
    os.link(model, hard)
    for target in (model, link, hard):
        for extra in ((), ("--overwrite",)):
            _refused(
                _models("set-policy", *extra, "--policy", str(policy), str(model), str(target)),
                "The input and output must be different files.",
            )
    assert model.read_bytes() == source
    out = tmp_path / "out.ser"
    out.write_bytes(b"keep")
    _refused(
        _models("set-policy", "--policy", str(policy), str(model), str(out)),
        "The output already exists. Pass --overwrite to replace it.",
    )
    assert out.read_bytes() == b"keep"
    assert (
        _models(
            "set-policy", "--overwrite", "--policy", str(policy), str(model), str(out)
        ).returncode
        == 0
    )
    assert verify_artifact(out.read_bytes()).reading_policy == ReadingPolicy(0.5)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "hard.ser",
        "link.ser",
        "model.ser",
        "out.ser",
        "policy.json",
    ]


def test_set_policy_refuses_a_pickle_without_unpickling_it(tmp_path: Path) -> None:
    witness = tmp_path / "unpickled"
    legacy = tmp_path / "legacy.pkl"
    legacy.write_bytes(pickle.dumps(_Witness(str(witness))))
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    _refused(
        _models("set-policy", "--policy", str(policy), str(legacy), str(tmp_path / "out.ser")),
        "The input is not a safe model file. Convert a trusted legacy pickle with "
        "`ser models convert --trust-pickle --provenance FILE OLD.pkl NEW.ser` first.",
    )
    assert not witness.exists()
    assert not (tmp_path / "out.ser").exists()


class _Witness:
    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self) -> tuple[object, tuple[Path]]:
        return (Path.touch, (Path(self.path),))


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        (
            {},
            "Invalid policy file. A policy file declares confidence_floor, "
            "proven_language_set or both, and no other key.",
        ),
        ({"confidence_floor": 2}, "Invalid policy file. Invalid safe model confidence floor."),
        (
            {"proven_language_set": {"id": "x", "languages": ["fr"]}},
            "Invalid policy file. Invalid safe model proven languages.",
        ),
    ],
)
def test_set_policy_refuses_an_invalid_policy_file(
    tmp_path: Path, policy: dict[str, object], message: str
) -> None:
    model = tmp_path / "model.ser"
    _trained_model(model)
    path = _policy_file(tmp_path / "policy.json", policy)
    _refused(
        _models("set-policy", "--policy", str(path), str(model), str(tmp_path / "o.ser")), message
    )


def test_set_policy_refuses_an_unreadable_policy_file(tmp_path: Path) -> None:
    model = tmp_path / "model.ser"
    _trained_model(model)
    _refused(
        _models(
            "set-policy",
            "--policy",
            str(tmp_path / "absent.json"),
            str(model),
            str(tmp_path / "o.ser"),
        ),
        "The policy file could not be read.",
    )


def test_set_policy_refuses_a_model_that_fails_verification(tmp_path: Path) -> None:
    model = tmp_path / "model.ser"
    data = _trained_model(model)
    model.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    _refused(
        _models("set-policy", "--policy", str(policy), str(model), str(tmp_path / "o.ser")),
        "The safe model digest does not match.",
    )


def test_set_policy_builds_the_output_from_the_bytes_it_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.models import artifact_cli

    model, other = tmp_path / "model.ser", tmp_path / "other.ser"
    source = _trained_model(model, seed=5)
    replacement = _trained_model(other, seed=6)
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    original = artifact_cli.read_model_file
    reads: list[Path] = []

    def swap_after_read(path: Path) -> bytes:
        data = original(path)
        reads.append(Path(path))
        if Path(path) == model:
            model.write_bytes(replacement)
        return data

    monkeypatch.setattr(artifact_cli, "read_model_file", swap_after_read)
    out = tmp_path / "out.ser"
    assert (
        artifact_cli.run_models_command(
            ["set-policy", "--policy", str(policy), str(model), str(out)]
        )
        == 0
    )
    assert reads.count(model) == 1
    assert verify_artifact(out.read_bytes()).payload == verify_artifact(source).payload


def _reading(model: Path, audio: np.ndarray, language: LanguageHint | None) -> dict[str, object]:
    from ser.api import AnalysisConfig, UtteranceAnalyzer

    config = AnalysisConfig(isolation="inline", timeout_floor_s=60.0)
    with UtteranceAnalyzer.load(profile="fast", model_path=model, config=config) as analyzer:
        return dict(analyzer.analyze(audio, sample_rate_hz=16000, language=language))


def _scores(record: dict[str, object]) -> list[str]:
    labels = record["labels"]
    if labels is None:
        labels = cast(dict[str, object], record["unaccepted_model_output"])["scores"]
    return [
        f"{name}={float(value).hex()}"
        for name, value in sorted(cast(dict[str, float], labels).items())
    ]


def test_declared_policy_changes_only_the_status_at_the_floor_boundary(tmp_path: Path) -> None:
    model = tmp_path / "model.ser"
    _trained_model(model)
    audio = np.random.default_rng(11).uniform(-0.5, 0.5, 48000).astype(np.float32)
    plain = _reading(model, audio, "en")
    assert plain["status"] == "ok"
    confidence = cast(float, plain["confidence"])

    def declared(name: str, policy: dict[str, object]) -> Path:
        out = tmp_path / f"{name}.ser"
        path = _policy_file(tmp_path / f"{name}.json", policy)
        result = _models("set-policy", "--policy", str(path), str(model), str(out))
        assert result.returncode == 0, result.stderr
        return out

    at_floor = declared("at", {"confidence_floor": confidence})
    above = declared("above", {"confidence_floor": float(np.nextafter(confidence, 1.0))})
    english = declared("en", {"proven_language_set": {"id": "set-en", "languages": ["en"]}})
    cases: list[tuple[Path, LanguageHint | None, str]] = [
        (at_floor, "en", "ok"),
        (above, "en", "low_confidence"),
        (english, "en", "ok"),
        (english, "es", "language_unproven"),
        (english, None, "language_unproven"),
    ]
    for path, language, status in cases:
        record = _reading(path, audio, language)
        assert record["status"] == status, (path.name, language)
        assert _scores(record) == _scores(plain)
        if status == "ok":
            assert record["labels"] == plain["labels"] and record["frames"] == plain["frames"]
            assert record["top_label"] == plain["top_label"]


def test_set_policy_refuses_a_missing_model(tmp_path: Path) -> None:
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    out = tmp_path / "out.ser"
    out.write_bytes(b"keep")
    _refused(
        _models(
            "set-policy",
            "--overwrite",
            "--policy",
            str(policy),
            str(tmp_path / "absent.ser"),
            str(out),
        ),
        "No model file is available.",
    )
    assert out.read_bytes() == b"keep"
