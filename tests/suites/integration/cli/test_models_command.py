"""Check real subprocess conversion and manifest inspection."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

from ser._internal.models import artifact_cli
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
    taken = _models("convert", "--trust-pickle", str(legacy), str(safe))
    assert taken.returncode == 2
    assert taken.stderr.splitlines() == [
        "ser models convert: The destination already exists.",
    ]
    assert safe.read_bytes() == data
    invalid = _models("convert", "--trust-pickle", str(safe), str(tmp_path / "invalid.ser"))
    assert invalid.returncode == 2
    assert invalid.stderr.splitlines() == [
        "ser models convert: Could not read the trusted legacy model envelope."
    ]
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
    assert failed.returncode == 2 and "digest" in failed.stderr
    assert len(failed.stderr.splitlines()) == 1


def test_show_refuses_a_missing_file_with_exit_code_2(tmp_path: Path) -> None:
    missing = _models("show", str(tmp_path / "absent.ser"))
    assert missing.returncode == 2
    assert missing.stdout == ""
    assert len(missing.stderr.splitlines()) == 1
    assert missing.stderr.startswith("ser models show: ")


def _legacy(path: Path) -> Path:
    x = np.random.default_rng(20).normal(size=(24, 3))
    labels = ["calm", "happy"] * 12
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(3,), random_state=20).fit(x, labels)
    path.write_bytes(pickle.dumps(build_model_artifact(model, 3, len(x), labels)))
    return path


@pytest.mark.parametrize(
    ("profile", "backend"), [("medium", "hf_xlsr"), ("accurate", "hf_whisper")]
)
def test_convert_refuses_unpinned_encoder(tmp_path: Path, profile: str, backend: str) -> None:
    source, out = tmp_path / "legacy.pkl", tmp_path / "medium.ser"
    x = np.random.default_rng(20).normal(size=(24, 4))
    labels = ["calm", "happy"] * 12
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(3,), random_state=20).fit(x, labels)
    envelope = build_model_artifact(
        model,
        4,
        len(x),
        labels,
        backend,
        profile,
        backend_model_id="speech/encoder",
        pooling_strategy="mean_std",
        frame_size_seconds=1.5,
        frame_stride_seconds=0.75,
    )
    data = pickle.dumps(envelope)
    if profile == "accurate":
        import sklearn

        version = sklearn.__version__.encode()
        data = data.replace(version, b"x" * len(version))
    source.write_bytes(data)
    result = _models("convert", "--trust-pickle", str(source), str(out))
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        "ser models convert: Invalid safe model pinned encoder model id.",
    ]
    assert not out.exists()


def test_convert_refuses_an_input_symlink_loop_with_exit_code_2(tmp_path: Path) -> None:
    loop, out = tmp_path / "input-loop", tmp_path / "out.ser"
    loop.symlink_to(loop)
    result = _models("convert", "--trust-pickle", str(loop), str(out))
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        "ser models convert: The model file could not be read.",
    ]
    assert not out.exists()


def test_convert_refuses_an_output_symlink_loop_with_exit_code_2(tmp_path: Path) -> None:
    legacy, loop = _legacy(tmp_path / "legacy.pkl"), tmp_path / "output-loop"
    loop.symlink_to(loop)
    result = _models("convert", "--trust-pickle", str(legacy), str(loop))
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        "ser models convert: The destination could not be resolved.",
    ]
    assert loop.is_symlink()


def test_show_refuses_an_input_symlink_loop_with_exit_code_2(tmp_path: Path) -> None:
    loop = tmp_path / "input-loop"
    loop.symlink_to(loop)
    result = _models("show", str(loop))
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert result.stderr.splitlines() == ["ser models show: The model file could not be read."]


def _main_exit_code(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *argv: str) -> object:
    from ser.__main__ import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["ser", *argv])
    with pytest.raises(SystemExit) as exited:
        main()
    return exited.value.code


def _raise(error: Exception) -> object:
    def fail(*args: object, **kwargs: object) -> object:
        raise error

    return fail


@pytest.mark.parametrize("error", [ValueError("injected"), OSError(5, "injected")])
def test_show_reports_an_error_after_verification_as_internal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    model = tmp_path / "model.ser"
    _trained_model(model)
    monkeypatch.setattr(artifact_cli, "json", SimpleNamespace(dumps=_raise(error)))
    assert _main_exit_code(monkeypatch, tmp_path, "models", "show", str(model)) == 1


@pytest.mark.parametrize("error", [ValueError("injected"), OSError(5, "injected")])
def test_convert_reports_an_encoder_error_after_accepted_provenance_as_internal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    legacy, out = _legacy(tmp_path / "legacy.pkl"), tmp_path / "out.ser"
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
    monkeypatch.setattr(artifact_cli, "encode_model", _raise(error))
    code = _main_exit_code(
        monkeypatch,
        tmp_path,
        "models",
        "convert",
        "--trust-pickle",
        "--provenance",
        str(provenance),
        str(legacy),
        str(out),
    )
    assert code == 1
    assert not out.exists()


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


def _policy_file(path: Path, policy: dict[str, object] | str) -> Path:
    path.write_text(policy if isinstance(policy, str) else json.dumps(policy), encoding="utf-8")
    return path


_POLICY = {"confidence_floor": 0.75, "proven_language_set": {"id": "set-en", "languages": ["en"]}}


_STAGING = ".{}.set-policy-partial"


def _hooked(tmp_path: Path, hook: str, *argv: str | Path) -> subprocess.CompletedProcess[str]:
    """Run the command with an audit hook installed before it starts."""
    directory = tmp_path / "hook"
    directory.mkdir(exist_ok=True)
    (directory / "sitecustomize.py").write_text(
        "import builtins, os, signal, sys\n"
        "from pathlib import Path\n"
        "builtins_open = builtins.open\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        + hook
        + "\nsys.addaudithook(hook)\n",
        encoding="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-m", "ser", "models", *map(str, argv)],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(None, [str(directory), os.environ.get("PYTHONPATH")])
            ),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
    )


def _fsync_hook(action: str) -> str:
    """Run ``action`` when the command first syncs its staging file."""
    return f"""
original_fsync = os.fsync
def fsync(fd):
    os.fsync = original_fsync
    {action}
    return original_fsync(fd)
os.fsync = fsync
def hook(event, args):
    pass
"""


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
    assert result.stderr == ""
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
            '{"confidence_floor": 0.5, "confidence_floor": 0.6}',
            "Invalid policy file. Invalid safe model reading policy.",
        ),
        (
            {"proven_language_set": {"id": "x", "languages": ["fr"]}},
            "Invalid policy file. Invalid safe model proven languages.",
        ),
    ],
)
def test_set_policy_refuses_an_invalid_policy_file(
    tmp_path: Path, policy: dict[str, object] | str, message: str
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


def test_set_policy_builds_the_output_from_the_bytes_it_verified(tmp_path: Path) -> None:
    model, other = tmp_path / "model.ser", tmp_path / "other.ser"
    source = _trained_model(model, seed=5)
    _trained_model(other, seed=6)
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    out = tmp_path / "out.ser"
    opens = tmp_path / "opens.txt"
    hook = f"""
model, other, opens = {str(model)!r}, {str(other)!r}, {str(opens)!r}
def hook(event, args):
    if event != "open":
        return
    if str(args[0]) == model:
        with builtins_open(opens, "a") as stream:
            stream.write("open\\n")
    if str(args[0]) == {_STAGING.format("out.ser")!r}:
        os.replace(other, model)
"""
    result = _hooked(tmp_path, hook, "set-policy", "--policy", policy, model, out)
    assert result.returncode == 0, result.stderr
    assert opens.read_text().splitlines() == ["open"]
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


def _staging_open_hook(name: str, action: str) -> str:
    """Run ``action`` once, when the command creates its staging file for ``name``."""
    return f"""
done = []
def hook(event, args):
    if event == "open" and str(args[0]) == {_STAGING.format(name)!r} and not done:
        done.append(True)
        {action}
"""


def test_set_policy_publishes_in_the_directory_it_checked(tmp_path: Path) -> None:
    source_dir, initial = tmp_path / "source", tmp_path / "initial"
    source_dir.mkdir()
    initial.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(initial, target_is_directory=True)
    model = source_dir / "model.ser"
    original = _trained_model(model)
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    redirect = (
        f"os.unlink({str(alias)!r}); "
        f"os.symlink({str(source_dir)!r}, {str(alias)!r}, target_is_directory=True)"
    )
    result = _hooked(
        tmp_path,
        _staging_open_hook("model.ser", redirect),
        "set-policy",
        "--overwrite",
        "--policy",
        policy,
        model,
        alias / "model.ser",
    )
    assert result.returncode == 0, result.stderr
    assert alias.resolve() == source_dir
    assert model.read_bytes() == original
    assert sorted(path.name for path in source_dir.iterdir()) == ["model.ser"]
    assert sorted(path.name for path in initial.iterdir()) == ["model.ser"]
    assert verify_artifact((initial / "model.ser").read_bytes()).reading_policy == ReadingPolicy(
        0.5
    )


def test_set_policy_compares_identities_again_at_publication(tmp_path: Path) -> None:
    model, out = tmp_path / "model.ser", tmp_path / "out" / "out.ser"
    original = _trained_model(model)
    out.parent.mkdir()
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    alias = f"os.link({str(model)!r}, {str(out)!r})"
    result = _hooked(
        tmp_path,
        _staging_open_hook("out.ser", alias),
        "set-policy",
        "--overwrite",
        "--policy",
        policy,
        model,
        out,
    )
    _refused(result, "The input and output must be different files.")
    assert model.read_bytes() == original
    assert sorted(path.name for path in out.parent.iterdir()) == ["out.ser"]


@pytest.mark.parametrize("moment", ["staging", "publication"])
def test_set_policy_keeps_an_output_that_appears_before_publication(
    tmp_path: Path, moment: str
) -> None:
    model, out = tmp_path / "model.ser", tmp_path / "out" / "out.ser"
    _trained_model(model)
    out.parent.mkdir()
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    appear = f"builtins_open({str(out)!r}, 'wb').write(b'keep')"
    hook = (
        _staging_open_hook("out.ser", appear)
        if moment == "staging"
        else f"""
def hook(event, args):
    if event in ("os.link", "os.rename"):
        {appear}
"""
    )
    result = _hooked(
        tmp_path,
        hook,
        "set-policy",
        "--policy",
        policy,
        model,
        out,
    )
    _refused(result, "The output already exists. Pass --overwrite to replace it.")
    assert out.read_bytes() == b"keep"
    assert sorted(path.name for path in out.parent.iterdir()) == ["out.ser"]


@pytest.mark.parametrize(
    ("action", "returncode"),
    [
        ("os.kill(os.getpid(), signal.SIGTERM)", -15),
        ("os.kill(os.getpid(), signal.SIGINT)", None),
        ("raise OSError(28, 'No space left on device')", 2),
    ],
)
def test_set_policy_removes_its_staging_file_on_a_handled_failure(
    tmp_path: Path, action: str, returncode: int | None
) -> None:
    model, out = tmp_path / "model.ser", tmp_path / "out" / "out.ser"
    _trained_model(model)
    out.parent.mkdir()
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    result = _hooked(tmp_path, _fsync_hook(action), "set-policy", "--policy", policy, model, out)
    assert result.returncode != 0
    if returncode is not None:
        assert result.returncode == returncode, result.stderr
    if returncode == 2:
        assert result.stderr.splitlines() == [
            "ser models set-policy: The output could not be written: No space left on device."
        ]
    assert list(out.parent.iterdir()) == []


def test_set_policy_removes_a_stale_staging_file_of_exactly_its_name(tmp_path: Path) -> None:
    model, out = tmp_path / "model.ser", tmp_path / "out" / "out.ser"
    _trained_model(model)
    out.parent.mkdir()
    stale = out.parent / _STAGING.format("out.ser")
    stale.write_bytes(b"SER-MODEL\0fragment")
    kept = [
        out.parent / (_STAGING.format("out.ser") + ".keep"),
        out.parent / ("x" + _STAGING.format("out.ser")),
        out.parent / _STAGING.format("other.ser"),
    ]
    for path in kept:
        path.write_bytes(b"keep")
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    result = _models("set-policy", "--policy", str(policy), str(model), str(out))
    assert result.returncode == 0, result.stderr
    assert not stale.exists()
    assert all(path.read_bytes() == b"keep" for path in kept)
    assert verify_artifact(out.read_bytes()).reading_policy == ReadingPolicy(0.5)


@pytest.mark.parametrize("how", ["path", "hard-link"])
def test_set_policy_refuses_an_input_that_is_its_own_staging_file(tmp_path: Path, how: str) -> None:
    out = tmp_path / "out.ser"
    staged = tmp_path / _STAGING.format("out.ser")
    source = staged if how == "path" else tmp_path / "model.ser"
    _trained_model(source)
    if how == "hard-link":
        os.link(source, staged)
    before = source.read_bytes()
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    result = _models("set-policy", "--policy", str(policy), str(source), str(out))
    assert result.returncode == 2, result.stderr
    assert len(result.stderr.splitlines()) == 1 and "staging file" in result.stderr, result.stderr
    assert staged.read_bytes() == before and source.read_bytes() == before
    assert not out.exists()


def test_set_policy_help_names_its_staging_file() -> None:
    text = " ".join(_models("set-policy", "--help").stdout.split())
    assert ".OUT.set-policy-partial" in text and "safe to delete" in text


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("broken", ["input-loop", "output-loop", "input-not-dir", "output-not-dir"])
def test_set_policy_refuses_a_path_it_cannot_inspect(
    tmp_path: Path, broken: str, overwrite: bool
) -> None:
    model, out = tmp_path / "model.ser", tmp_path / "out.ser"
    _trained_model(model)
    plain = tmp_path / "plain"
    plain.write_bytes(b"not a directory")
    loop = tmp_path / "loop.ser"
    loop.symlink_to(loop)
    if broken == "input-loop":
        model = loop
    elif broken == "output-loop":
        out = loop
    elif broken == "input-not-dir":
        model = plain / "model.ser"
    else:
        out = plain / "out.ser"
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    flags = ("--overwrite",) if overwrite else ()
    result = _models("set-policy", *flags, "--policy", str(policy), str(model), str(out))
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    lines = result.stderr.splitlines()
    assert len(lines) == 1 and lines[0].startswith("ser models set-policy: "), lines
    assert loop.is_symlink() and plain.read_bytes() == b"not a directory"


def _noncanonical(data: bytes) -> bytes:
    size = int.from_bytes(data[14:18], "big")
    manifest = json.loads(data[18 : 18 + size])
    header = json.dumps(manifest, indent=1, ensure_ascii=False).encode()
    body = data[:14] + len(header).to_bytes(4, "big") + header + data[18 + size : -32]
    return body + hashlib.sha256(body).digest()


def test_set_policy_reencodes_a_noncanonical_manifest_and_says_so(tmp_path: Path) -> None:
    model = tmp_path / "model.ser"
    x = np.random.default_rng(5).normal(size=(30, 12))
    classifier = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(4,), random_state=5)
    classifier.fit(x, ["calm", "happy", "sad"] * 10)
    canonical = encode_model(
        classifier,
        feature_version=2,
        model_id="modèle",
        enabled_features=("chroma",),
        training_audio=TrainingAudioForm(16000, 1, True),
        datasets=(LicenceRecord("fixture", "MIT", "open", "generated"),),
        ser_version="1.0.0",
    )
    source = _noncanonical(canonical)
    assert source != canonical
    model.write_bytes(source)
    assert _models("show", str(model)).returncode == 0
    policy = _policy_file(tmp_path / "policy.json", {"confidence_floor": 0.5})
    out = tmp_path / "out.ser"
    result = _models("set-policy", "--policy", str(policy), str(model), str(out))
    assert result.returncode == 0, result.stderr
    assert result.stderr.splitlines() == [
        "ser models set-policy: The input manifest is not in canonical encoding;"
        " the copy's manifest was re-encoded, with every retained field equal in value."
    ]
    before, after = verify_artifact(source), verify_artifact(out.read_bytes())
    assert after.payload == before.payload
    retained = set(before.manifest) - {"required"}
    assert retained <= set(after.manifest)
    for key in retained:
        assert after.manifest[key] == before.manifest[key], key
    assert after.manifest["confidence_floor"] == 0.5
