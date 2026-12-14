"""Verify the safe fast-model format at its writer and reader interfaces."""

from __future__ import annotations

import base64
import builtins
import hashlib
import json
import os
import pickle
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Literal

import joblib
import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ser._internal.analysis import artifact
from ser._internal.analysis.artifact import open_model, read_model_file
from ser._internal.analysis.errors import AnalysisModelLoadError, AnalysisModelNotConformingError
from ser._internal.models import artifact_safe
from ser._internal.models.artifact_envelope import build_model_artifact
from ser.api import AnalysisConfig, ModelCalibration, ModelManifest, UtteranceAnalyzer
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm


def _fit(dimension: int = 5) -> Pipeline:
    rng = np.random.default_rng(42)
    train = rng.normal(size=(48, dimension))
    y = ["calm", "happy", "sad"] * 16
    classifier = MLPClassifier(hidden_layer_sizes=(4, 3), solver="lbfgs", random_state=42)
    model = make_pipeline(StandardScaler(), classifier)
    model.fit(train, y)
    return model


@pytest.fixture
def safe_bytes() -> bytes:
    return artifact_safe.encode_model(
        _fit(19),
        feature_version=1,
        model_id="fixture-fast",
        enabled_features=("chroma", "contrast"),
        training_audio=TrainingAudioForm(16000, 1, True),
        datasets=(
            LicenceRecord("fixture", "cc-by-nc-4.0", "non-commercial", "https://example.org"),
        ),
        split_ledger_digest="a" * 64,
        ser_version="1.0.0",
    )


@pytest.mark.parametrize(
    ("scaled", "class_count", "dtype"), [(True, 3, "float64"), (False, 2, "float32")]
)
def test_converted_predictions_match_exactly_without_unsafe_loads(
    scaled: bool, class_count: int, dtype: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(17)
    x = rng.normal(size=(42, 4)).astype(dtype)
    y = [("a", "b", "c")[index % class_count] for index in range(len(x))]
    clf = MLPClassifier(
        hidden_layer_sizes=(4,),
        solver="lbfgs",
        random_state=17,
        activation="logistic",
        max_iter=1000,
    )
    model = make_pipeline(StandardScaler(), clf) if scaled else clf
    model.fit(x, y)
    legacy = pickle.loads(pickle.dumps(model))
    probe = rng.normal(size=(29, 4)).astype(dtype)
    expected_labels, expected_proba = legacy.predict(probe), legacy.predict_proba(probe)
    data = artifact_safe.encode_model(legacy, feature_version=1, model_id="fixture")

    def forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unsafe deserializer used")

    original_import = builtins.__import__

    def restricted_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        if name.split(".")[0] in {"pickle", "joblib", "sklearn"}:
            forbid()
        return original_import(name, globals, locals, fromlist, level)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", restricted_import)
        patch.setattr(pickle, "load", forbid)
        patch.setattr(pickle, "loads", forbid)
        patch.setattr(joblib, "load", forbid)
        patch.setattr(np, "load", forbid)
        restored = artifact_safe.verify_artifact(data).classifier
        np.testing.assert_array_equal(restored.predict(probe), expected_labels)
        np.testing.assert_array_equal(restored.predict_proba(probe), expected_proba)


def test_every_single_byte_is_covered_by_verification(safe_bytes: bytes) -> None:
    for i in range(len(safe_bytes)):
        tampered = bytearray(safe_bytes)
        tampered[i] ^= 1
        with pytest.raises(AnalysisModelLoadError, match="digest|format"):
            open_model(
                bytes(tampered), profile="fast", expected_sha256=None, allow_legacy_baseline=False
            )


def test_newer_version_refused_explicitly(safe_bytes: bytes) -> None:
    changed = safe_bytes[:10] + (2).to_bytes(4, "big") + safe_bytes[14:]
    with pytest.raises(AnalysisModelLoadError, match="newer.*version 2"):
        open_model(changed, profile="fast", expected_sha256=None, allow_legacy_baseline=False)


def test_consumer_can_refuse_a_disallowed_licence_before_loading(
    safe_bytes: bytes, tmp_path: Path
) -> None:
    model_path = tmp_path / "model.ser"
    model_path.write_bytes(safe_bytes)
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=model_path)
    assert manifest.provenance is not None
    assert not all(record.licence_class == "open" for record in manifest.provenance.datasets)
    assert manifest.identity.model_sha256 == hashlib.sha256(safe_bytes).hexdigest()


def test_payload_digest_is_checked_even_if_trailer_is_recomputed(safe_bytes: bytes) -> None:
    changed = safe_bytes[:-33] + b" "
    changed += hashlib.sha256(changed).digest()
    with pytest.raises(AnalysisModelLoadError, match="payload digest"):
        open_model(changed, profile="fast", expected_sha256=None, allow_legacy_baseline=False)


@pytest.mark.parametrize(
    ("extensions", "required"),
    [
        ({"confidence_floor": 0.5}, []),
        ({"proven_language_set": {"id": "fixture/v1", "languages": ["en"]}}, []),
        ({}, ["confidence_floor"]),
        ({"confidence_floor": 0.5}, ["confidence_floor", "confidence_floor"]),
        ({"confidence_floor": True}, ["confidence_floor"]),
        ({"confidence_floor": 1.01}, ["confidence_floor"]),
        ({"proven_language_set": {"id": "bad id", "languages": ["en"]}}, ["proven_language_set"]),
        ({"proven_language_set": {"id": "fixture", "languages": []}}, ["proven_language_set"]),
        ({"proven_language_set": {"id": "fixture", "languages": ["fr"]}}, ["proven_language_set"]),
        (
            {"proven_language_set": {"id": "fixture", "languages": ["en", "en"]}},
            ["proven_language_set"],
        ),
    ],
)
def test_reading_policy_extensions_fail_closed(
    safe_bytes: bytes, extensions: dict[str, object], required: list[str]
) -> None:
    size = int.from_bytes(safe_bytes[14:18], "big")
    manifest = json.loads(safe_bytes[18 : 18 + size])
    header = json.dumps({**manifest, **extensions, "required": required}).encode()
    body = safe_bytes[:14] + len(header).to_bytes(4, "big") + header + safe_bytes[18 + size : -32]
    with pytest.raises(ValueError):
        artifact_safe.verify_artifact(body + hashlib.sha256(body).digest())


def test_incomplete_conversion_cannot_bypass_analysis_licence_gate() -> None:
    data = artifact_safe.encode_model(
        _fit(12), feature_version=1, model_id="historical", enabled_features=("chroma",)
    )
    with pytest.raises(AnalysisModelLoadError, match="licence"):
        open_model(data, profile="fast", expected_sha256=None, allow_legacy_baseline=True)


def test_legacy_opt_in_warns_without_a_path(tmp_path: Path) -> None:
    path = tmp_path / "private-model.pkl"
    model = _fit()
    path.write_bytes(pickle.dumps(build_model_artifact(model, 5, 48, ["calm", "happy", "sad"])))
    raw = path.read_bytes()
    with pytest.raises(AnalysisModelNotConformingError):
        open_model(raw, profile="fast", expected_sha256=None, allow_legacy_baseline=False)
    with pytest.warns(FutureWarning, match="legacy.*deprecated") as records:
        manifest = UtteranceAnalyzer.inspect_model(
            profile="fast", model_path=path, allow_legacy_baseline=True
        )
    assert records[0].filename == __file__
    assert path.name not in str(records[0].message)
    assert manifest.baseline


def test_api_import_leaves_scipy_unloaded() -> None:
    subprocess.run(
        [sys.executable, "-c", "import sys, ser.api; assert 'scipy' not in sys.modules"], check=True
    )


@pytest.mark.parametrize(
    "part",
    [
        "enabled-unknown",
        "enabled-duplicate",
        "enabled-unordered",
        "frame-size",
        "required",
        "missing-required",
        "undeclared-calibration",
        "label_set_id",
        "utc",
        "duplicate",
        "older",
        "nonfinite",
        "zero-scale",
    ],
)
def test_invalid_manifest_or_weights(safe_bytes: bytes, part: str) -> None:
    size = int.from_bytes(safe_bytes[14:18], "big")
    manifest = json.loads(safe_bytes[18 : 18 + size])
    payload = json.loads(safe_bytes[18 + size : -32])
    version = 1
    if part == "enabled-unknown":
        manifest["features"]["enabled"].append("unknown")
    elif part == "enabled-duplicate":
        manifest["features"]["enabled"].append("chroma")
    elif part == "enabled-unordered":
        manifest["features"]["enabled"].reverse()
    elif part == "frame-size":
        manifest["features"]["frame_size_seconds"] = 2
    elif part == "required":
        manifest["required"] = ["calibration"]
    elif part == "undeclared-calibration":
        manifest["calibration"] = {"temperature": 2}
    elif part == "missing-required":
        manifest.pop("required", None)
    elif part == "label_set_id":
        manifest["label_set_id"] = "unrelated"
    elif part == "utc":
        manifest["provenance"]["created_at"] = "2020-01-01T01:00:00+01:00"
    elif part == "older":
        version = manifest["format_version"] = 0
    elif part in {"nonfinite", "zero-scale"}:
        array = payload["scale"]
        values = np.ones(array["shape"], dtype=array["dtype"])
        values[0] = np.nan if part == "nonfinite" else 0
        array["data"] = base64.b64encode(values.tobytes()).decode()
    raw = json.dumps(payload).encode()
    manifest["payload_sha256"] = hashlib.sha256(raw).hexdigest()
    header = json.dumps(manifest).encode()
    if part == "duplicate":
        header = b'{"profile":"fast",' + header[1:]
    body = (
        artifact_safe.MAGIC
        + version.to_bytes(4, "big")
        + len(header).to_bytes(4, "big")
        + header
        + raw
    )
    with pytest.raises(ValueError):
        artifact_safe.verify_artifact(body + hashlib.sha256(body).digest())


def test_bounded_model_reads(tmp_path: Path) -> None:
    path = tmp_path / "oversize"
    raw = bytes(artifact_safe.MAX_FILE_SIZE + 1)
    path.write_bytes(raw)
    with pytest.raises(AnalysisModelLoadError, match="size"):
        read_model_file(path)
    with pytest.raises(ValueError, match="size"):
        artifact_safe.verify_artifact(raw)
    with pytest.raises(AnalysisModelLoadError):
        read_model_file("/dev/null")


@pytest.mark.parametrize("activation", ["identity", "tanh"])
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_scaled_parity(activation: str, dtype: str) -> None:
    model = _fit()
    clf = model.steps[-1][1]
    clf.activation = activation
    clf.coefs_[0] = np.asfortranarray(clf.coefs_[0])
    probe = np.random.default_rng(404).normal(size=(32, 5)).astype(dtype)
    classifier = artifact_safe.verify_artifact(
        artifact_safe.encode_model(model, feature_version=1, model_id="parity")
    ).classifier
    np.testing.assert_array_equal(classifier.predict_proba(probe), model.predict_proba(probe))


def test_binary_tie_and_extra_pipeline_step() -> None:
    clf = MLPClassifier(hidden_layer_sizes=(2,), solver="lbfgs", random_state=1).fit(
        [[0], [1]], ["a", "b"]
    )
    clf.intercepts_[-1].fill(0)
    clf.coefs_[-1].fill(0)
    classifier = artifact_safe.verify_artifact(
        artifact_safe.encode_model(clf, feature_version=1, model_id="tie")
    ).classifier
    assert classifier.predict([[1]]).tolist() == ["a"]
    pipeline = _fit()
    pipeline.steps.append(("extra", "passthrough"))
    with pytest.raises(ValueError):
        artifact_safe.encode_model(pipeline, feature_version=1, model_id="extra")


def test_fast_loader_needs_no_legacy_modules(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    model = MLPClassifier(hidden_layer_sizes=(3,), solver="lbfgs", random_state=42)
    model.fit(rng.normal(size=(12, 12)), ["calm", "happy"] * 6)
    path = tmp_path / "subset.ser"
    path.write_bytes(
        artifact_safe.encode_model(
            model,
            feature_version=1,
            model_id="subset",
            enabled_features=("chroma",),
            training_audio=TrainingAudioForm(16000, 1, True),
            datasets=(LicenceRecord("fixture", "MIT", "open", "fixture"),),
        )
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
from ser._internal.analysis.artifact import open_model
from ser._internal.analysis.backend import BackendLoadRequest

class RefuseLegacyImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"ser._internal.analysis.legacy", "ser._internal.models.artifact_envelope", "joblib", "sklearn"}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, RefuseLegacyImports())
from ser._internal.analysis.fast import load_fast
manifest, opened = open_model(Path(sys.argv[1]).read_bytes(), profile="fast",
                              expected_sha256=None, allow_legacy_baseline=False)
request = BackendLoadRequest("safe", opened.payload, manifest, None,
                             enabled_features=opened.metadata.enabled_features)
load_fast(request).close()
""",
            str(path),
        ],
        check=True,
    )


def test_conversion_preserves_destination_created_during_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.models import artifact_cli

    legacy, destination = tmp_path / "legacy.pkl", tmp_path / "safe.ser"
    model = _fit()
    legacy.write_bytes(pickle.dumps(build_model_artifact(model, 5, 48, ["calm", "happy", "sad"])))

    def concurrent_writer(*args: object, **kwargs: object) -> bytes:
        destination.write_bytes(b"another conversion")
        return b"this conversion"

    monkeypatch.setattr(artifact_cli, "encode_model", concurrent_writer)
    assert (
        artifact_cli.run_models_command(
            ["convert", "--trust-pickle", str(legacy), str(destination)]
        )
        == 2
    )
    assert destination.read_bytes() == b"another conversion"


@pytest.mark.parametrize("legacy", [False, True], ids=["safe", "legacy"])
@pytest.mark.parametrize("inspect_only", [True, False], ids=["inspect", "load"])
def test_public_manifest_matches_snapshot(
    safe_bytes: bytes, tmp_path: Path, repo_root: Path, legacy: bool, inspect_only: bool
) -> None:
    path = tmp_path / "model"
    path.write_bytes(
        pickle.dumps(build_model_artifact(_fit(193), 193, 48, ["calm", "happy", "sad"]))
        if legacy
        else safe_bytes
    )
    with pytest.warns(FutureWarning) if legacy else nullcontext():
        if inspect_only:
            manifest = UtteranceAnalyzer.inspect_model(
                profile="fast", model_path=path, allow_legacy_baseline=legacy
            )
        else:
            with UtteranceAnalyzer.load(
                profile="fast",
                model_path=path,
                allow_legacy_baseline=legacy,
                config=AnalysisConfig(isolation="inline"),
            ) as analyzer:
                manifest = analyzer.model_manifest

    snapshot = repo_root / "tests/suites/integration/architecture/public_api_snapshot.json"
    contract = json.loads(snapshot.read_text())["modules"]["ser.api"]["exports"]["ModelManifest"]
    assert type(manifest) is ModelManifest
    assert {field.name for field in fields(manifest)} == set(contract["contract"]["members"])


def test_inspect_model_exposes_verified_calibration(safe_bytes: bytes, tmp_path: Path) -> None:
    verified = artifact_safe.verify_artifact(safe_bytes)
    calibration = artifact_safe.Calibration(
        method="temperature_scaling",
        temperature=1.25,
        fitted_on="dev",
        n_samples=42,
        pre_ece=0.2,
        post_ece=0.1,
    )
    path = tmp_path / "calibrated.ser"
    path.write_bytes(artifact_safe.declare_calibration(verified, calibration))

    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)

    assert manifest.calibration == ModelCalibration(
        method="temperature_scaling",
        temperature=1.25,
        fitted_on="dev",
        n_samples=42,
        pre_ece=0.2,
        post_ece=0.1,
    )


def test_inspect_model_has_no_calibration_when_not_declared(
    safe_bytes: bytes, tmp_path: Path
) -> None:
    path = tmp_path / "uncalibrated.ser"
    path.write_bytes(safe_bytes)

    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)

    assert manifest.calibration is None


def test_public_inspection_imports_no_torch_or_scipy(safe_bytes: bytes, tmp_path: Path) -> None:
    path = tmp_path / "model.ser"
    path.write_bytes(safe_bytes)
    script = (
        "import sys; from ser.api import UtteranceAnalyzer; "
        f"UtteranceAnalyzer.inspect_model(profile='fast', model_path={str(path)!r}); "
        "assert not {'torch', 'scipy'} & sys.modules.keys()"
    )

    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("subset", [None, ["mfcc"]], ids=["missing", "wrong-width"])
@pytest.mark.parametrize("inspect_only", [True, False], ids=["inspect", "load"])
def test_analysis_requires_matching_feature_subset(
    safe_bytes: bytes, tmp_path: Path, subset: list[str] | None, inspect_only: bool
) -> None:
    length = int.from_bytes(safe_bytes[14:18], "big")
    header = json.loads(safe_bytes[18 : 18 + length])
    header["features"]["enabled"] = subset
    encoded = json.dumps(header).encode()
    body = (
        safe_bytes[:14] + len(encoded).to_bytes(4, "big") + encoded + safe_bytes[18 + length : -32]
    )
    path = tmp_path / "model.ser"
    path.write_bytes(body + hashlib.sha256(body).digest())
    error = AnalysisModelNotConformingError if subset is None else AnalysisModelLoadError
    message = "does not record its feature subset" if subset is None else "feature dimension"
    with pytest.raises(error, match=message):
        if inspect_only:
            UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)
        else:
            with UtteranceAnalyzer.load(
                profile="fast", model_path=path, config=AnalysisConfig(isolation="inline")
            ):
                pass


@pytest.mark.parametrize("invalid", ["provenance", "existing", "dangling", "parent", "long-name"])
def test_conversion_validates_inputs_before_legacy_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    from ser._internal.models.artifact_cli import run_models_command

    source, destination = tmp_path / "legacy.pkl", tmp_path / "out.ser"
    witness = tmp_path / "deserialized"
    source.write_bytes(pickle.dumps(build_model_artifact(_fit(), 5, 48, ["calm", "happy", "sad"])))
    original_loads = pickle.loads

    def record_load(data: bytes) -> object:
        value = original_loads(data)
        witness.touch()
        return value

    monkeypatch.setattr(pickle, "loads", record_load)
    args = ["convert", "--trust-pickle"]
    if invalid == "provenance":
        provenance = tmp_path / "invalid.json"
        provenance.write_text("{}")
        args += ["--provenance", str(provenance)]
    elif invalid == "long-name":
        destination = tmp_path / ("m" * 1024)
    elif invalid == "parent":
        destination = source / "out.ser"
    elif invalid == "dangling":
        destination.symlink_to(tmp_path / "absent")
    else:
        destination.touch()
    try:
        assert run_models_command([*args, str(source), str(destination)]) == 2
        assert not witness.exists()
        if invalid == "provenance":
            assert (
                run_models_command(["convert", "--trust-pickle", str(source), str(destination)])
                == 0
            )
            assert witness.is_file()
    finally:
        witness.unlink(missing_ok=True)
        source.unlink()


@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_converted_file_respects_umask(tmp_path: Path, mask: int) -> None:
    from ser._internal.models.artifact_cli import run_models_command

    source, dest = tmp_path / "model.pkl", tmp_path / "out.ser"
    source.write_bytes(pickle.dumps(build_model_artifact(_fit(), 5, 48, ["calm", "happy", "sad"])))
    previous = os.umask(mask)
    try:
        assert run_models_command(["convert", "--trust-pickle", str(source), str(dest)]) == 0
    finally:
        os.umask(previous)
    assert dest.stat().st_mode & 0o777 == 0o666 & ~mask


@pytest.mark.parametrize("kind", ["missing", "directory", "oversized", "malformed"])
def test_unreadable_provenance_error(
    tmp_path: Path, kind: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from ser._internal.models.artifact_cli import run_models_command

    provenance = tmp_path / "private-name"
    if kind == "malformed":
        provenance.write_text("{}")
    elif kind == "directory":
        provenance.mkdir()
    elif kind == "oversized":
        with provenance.open("wb") as stream:
            stream.truncate(artifact_safe.MAX_FILE_SIZE + 1)
    source = tmp_path / "model.pkl"
    source.write_bytes(pickle.dumps(build_model_artifact(_fit(), 5, 48, ["calm", "happy", "sad"])))
    assert (
        run_models_command(
            [
                "convert",
                "--trust-pickle",
                "--provenance",
                str(provenance),
                str(source),
                str(tmp_path / "out.ser"),
            ]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert "provenance file" in error
    assert "model file" not in error and provenance.name not in error and str(tmp_path) not in error


def test_digest_valid_model_at_size_cap(safe_bytes: bytes, tmp_path: Path) -> None:
    end = 18 + int.from_bytes(safe_bytes[14:18], "big")
    payload = safe_bytes[end:-32]
    padded = payload + b" " * (artifact_safe.MAX_FILE_SIZE - len(safe_bytes))
    header = safe_bytes[:end].replace(
        hashlib.sha256(payload).hexdigest().encode(), hashlib.sha256(padded).hexdigest().encode()
    )
    body = header + padded
    path = tmp_path / "at-cap.ser"
    path.write_bytes(body + hashlib.sha256(body).digest())
    assert path.stat().st_size == artifact_safe.MAX_FILE_SIZE
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)
    assert manifest.identity.model_id == "fixture-fast"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires FIFOs")
def test_fifo_refused_without_blocking(tmp_path: Path) -> None:
    path = tmp_path / "fifo"
    os.mkfifo(path)
    probe = """
import signal, sys
from ser._internal.analysis.artifact import read_model_file
from ser._internal.analysis.errors import AnalysisModelLoadError

signal.alarm(3)
try:
    read_model_file(sys.argv[1])
except AnalysisModelLoadError as err:
    assert "regular file" in str(err)
else:
    raise AssertionError("FIFO accepted")
"""
    subprocess.run([sys.executable, "-c", probe, str(path)], timeout=20, check=True)


def test_read_is_bounded_when_size_is_underreported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "underreported"
    with path.open("wb") as stream:
        stream.truncate(artifact_safe.MAX_FILE_SIZE * 2)
    with path.open("rb") as reader:
        info = SimpleNamespace(st_mode=path.stat().st_mode, st_size=0)
        monkeypatch.setattr(os, "fstat", lambda fd: info)
        monkeypatch.setattr(artifact, "open", lambda *a, **kw: nullcontext(reader), raising=False)
        with pytest.raises(AnalysisModelLoadError, match="size"):
            read_model_file(path)
        assert reader.tell() == artifact_safe.MAX_FILE_SIZE + 1


def test_unknown_feature_version_is_named(safe_bytes: bytes, tmp_path: Path) -> None:
    size = int.from_bytes(safe_bytes[14:18], "big")
    manifest = json.loads(safe_bytes[18 : 18 + size])
    manifest["features"]["version"] = 4
    header = json.dumps(manifest).encode()
    body = safe_bytes[:14] + len(header).to_bytes(4, "big") + header + safe_bytes[18 + size : -32]
    changed = body + hashlib.sha256(body).digest()
    with pytest.raises(AnalysisModelLoadError, match="feature version 4"):
        open_model(
            changed,
            profile="fast",
            expected_sha256=None,
            allow_legacy_baseline=False,
        )

    path = tmp_path / "future.ser"
    path.write_bytes(changed)
    manifest_path = tmp_path / "input.jsonl"
    manifest_path.write_text('{"id":"generated","path":"audio/generated.wav"}\n')
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ser",
            "analyze",
            "--model",
            str(path),
            "--manifest",
            str(manifest_path),
            "--out",
            str(tmp_path / "output.jsonl"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == (
        "ser: error: Unsupported handcrafted feature version 4 in fast feature contract.\n"
    )


def test_v3_artifact_round_trips_recorded_feature_version() -> None:
    data = artifact_safe.encode_model(
        _fit(7),
        feature_version=3,
        model_id="portable",
        enabled_features=("contrast",),
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("fixture", "MIT", "open", "https://example.org"),),
    )
    verified = artifact_safe.verify_artifact(data)
    features = verified.manifest["features"]
    assert isinstance(features, dict)
    assert features["version"] == 3
    _, opened = open_model(data, profile="fast", expected_sha256=None, allow_legacy_baseline=False)
    assert opened.metadata.feature_version == 3


def test_v3_artifact_records_mfcc_statistics() -> None:
    data = artifact_safe.encode_model(
        _fit(70),
        feature_version=3,
        model_id="portable-mfcc-stats",
        enabled_features=("mfcc", "mfcc_stats"),
    )
    verified = artifact_safe.verify_artifact(data)
    assert verified.enabled_features == ("mfcc", "mfcc_stats")
    assert verified.classifier.n_features_in_ == 70


@pytest.mark.parametrize(
    ("version", "enabled"), [(2, ("mfcc", "mfcc_stats")), (3, ("mfcc_stats",))]
)
def test_mfcc_statistics_require_v3_and_mfcc(version: int, enabled: tuple[str, ...]) -> None:
    with pytest.raises(artifact_safe.InvalidModelDataError, match="enabled features"):
        artifact_safe.encode_model(
            _fit(70 if version == 2 else 30),
            feature_version=version,
            model_id="invalid-mfcc-stats",
            enabled_features=enabled,
        )


@pytest.mark.parametrize("version", [2, 3])
def test_conversion_preserves_trained_feature_version(tmp_path: Path, version: int) -> None:
    from ser._internal.models.artifact_cli import run_models_command

    path = tmp_path / "trained.pkl"
    path.write_bytes(
        pickle.dumps(
            build_model_artifact(
                model=_fit(7),
                feature_vector_size=7,
                labels=["calm", "happy", "sad"],
                training_samples=48,
                model_revision=f"handcrafted-v{version}-16000hz-contrast",
            )
        )
    )
    converted = tmp_path / "trained.ser"
    assert run_models_command(["convert", "--trust-pickle", str(path), str(converted)]) == 0
    verified = artifact_safe.verify_artifact(converted.read_bytes())
    features = verified.manifest["features"]
    assert isinstance(features, dict)
    assert features["version"] == version


def test_read_only_conversion_directory_is_refused_before_legacy_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.models import artifact_cli

    if os.geteuid() == 0:
        pytest.skip("Root can write to read-only directories.")
    source = tmp_path / "legacy.pkl"
    source.write_bytes(b"legacy model")
    readonly = tmp_path / "readonly"
    readonly.mkdir()
    monkeypatch.setattr(
        artifact_cli, "read_model_file", lambda _: pytest.fail("opened the legacy model")
    )
    readonly.chmod(0o555)
    try:
        assert (
            artifact_cli.run_models_command(
                ["convert", "--trust-pickle", str(source), str(readonly / "out.ser")]
            )
            == 2
        )
    finally:
        readonly.chmod(0o755)


def test_safe_encoder_requires_the_feature_version() -> None:
    import inspect

    version = inspect.signature(artifact_safe.encode_model).parameters["feature_version"]
    assert version.kind is inspect.Parameter.KEYWORD_ONLY
    assert version.default is inspect.Parameter.empty


@pytest.mark.parametrize(
    ("profile", "backend"), [("medium", "hf_xlsr"), ("accurate", "hf_whisper")]
)
def test_encoder_conversion_policy_and_exact_scores(
    profile: Literal["medium", "accurate"],
    backend: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.models.artifact_cli import run_models_command

    model = _fit(16)
    encoder = default_profile_model_id(profile)
    envelope = build_model_artifact(
        model,
        16,
        48,
        list(model.classes_),
        backend,
        profile,
        backend_model_id=encoder,
        pooling_strategy="mean_std",
        frame_size_seconds=1.5,
        frame_stride_seconds=0.75,
    )
    source = tmp_path / "old.pkl"
    source.write_bytes(pickle.dumps(envelope))
    safe = tmp_path / "head.ser"
    provenance = tmp_path / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "training_audio": {
                    "sample_rate_hz": 16000,
                    "channels": 1,
                    "canonical_conversion": True,
                },
                "datasets": [
                    {
                        "name": "fixture",
                        "licence": "MIT",
                        "licence_class": "open",
                        "source": "fixture",
                    }
                ],
            }
        )
    )
    assert (
        run_models_command(
            ["convert", "--trust-pickle", "--provenance", str(provenance), str(source), str(safe)]
        )
        == 0
    )
    policy = tmp_path / "policy.json"
    policy.write_text(
        '{"confidence_floor":0.6,"proven_language_set":{"id":"v1","languages":["en","es"]}}'
    )
    declared = tmp_path / "policy.ser"
    assert (
        run_models_command(["set-policy", "--policy", str(policy), str(safe), str(declared)]) == 0
    )
    capsys.readouterr()
    assert run_models_command(["show", str(declared)]) == 0
    manifest = json.loads(capsys.readouterr().out)["manifest"]
    assert manifest["profile"] == profile
    assert manifest["features"]["backend_id"] == backend
    assert (
        UtteranceAnalyzer.inspect_model(profile=profile, model_path=declared).identity.profile
        == profile
    )
    other_encoder_profile: Literal["fast", "medium", "accurate"] = (
        "medium" if profile == "accurate" else "accurate"
    )
    for mismatched_profile in ("fast", other_encoder_profile):
        with pytest.raises(artifact.ModelProfileMismatch):
            UtteranceAnalyzer.inspect_model(profile=mismatched_profile, model_path=declared)
    assert manifest["features"]["model_id"] == encoder
    assert manifest["features"]["expected_feature_dim"] == 16
    assert manifest["features"]["pooling_strategy"] == "mean_std"
    assert manifest["features"]["frame_size_seconds"] == 1.5
    assert manifest["confidence_floor"] == 0.6
    verified = artifact_safe.verify_artifact(declared.read_bytes())
    assert verified.reading_policy.proven_languages == ("en", "es")
    probe = np.random.default_rng(41).normal(size=(33, 16))
    np.testing.assert_array_equal(
        verified.classifier.predict_proba(probe), model.predict_proba(probe)
    )
    for field, invalid in (
        ("model_id", encoder.split("@")[0]),
        ("pooling_strategy", "mean"),
        ("expected_feature_dim", 18),
        ("expected_feature_dim", 15),
        ("backend_id", "handcrafted"),
        ("frame_stride_seconds", False),
        ("frame_stride_seconds", 0.00001),
        ("frame_stride_seconds", 2.0),
    ):
        broken = {**manifest, "features": {**manifest["features"], field: invalid}}
        with pytest.raises(ValueError):
            artifact_safe._frame(broken, verified.payload)

    if profile == "accurate":
        for audio in (None, {"sample_rate_hz": 44100, "channels": 1, "canonical_conversion": True}):
            broken = {**manifest, "features": {**manifest["features"], "training_audio": audio}}
            with pytest.raises(ValueError, match="training audio"):
                artifact_safe._frame(broken, verified.payload)


@pytest.mark.parametrize("profile", ["medium", "accurate"])
def test_mean_std_encoder_head_refuses_an_odd_feature_dimension(
    profile: Literal["medium", "accurate"],
) -> None:
    from ser._internal.config.schema import default_profile_model_id

    training_audio = (
        TrainingAudioForm(sample_rate_hz=16000, channels=1, canonical_conversion=True)
        if profile == "accurate"
        else None
    )
    with pytest.raises(ValueError, match="mean/std pooled dimension"):
        artifact_safe.encode_model(
            _fit(15),
            profile=profile,
            encoder_model_id=default_profile_model_id(profile),
            training_audio=training_audio,
            model_id=f"{profile}-head",
            feature_version=1,
            pooling_strategy="mean_std",
        )


@pytest.mark.parametrize("profile", ["medium", "accurate"])
def test_encoder_training_publishes_fitted_rows(
    profile: Literal["medium", "accurate"], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.data import Utterance
    from ser._internal.models.medium_training_preparation import persist_encoder_model
    from ser.config import reload_settings

    monkeypatch.delenv("SER_MODEL_FILE_NAME", raising=False)
    settings = reload_settings()
    settings = replace(settings, models=replace(settings.models, folder=tmp_path))
    inventory = tmp_path / "inventory"
    monkeypatch.setenv("SER_TRAINING_INVENTORY_FILE", str(inventory))
    sample = Utterance(1, "fitted", "crema-d", tmp_path / "x.wav", "happy")
    result, calibration = persist_encoder_model(
        _fit(16),
        profile=profile,
        settings=settings,
        encoder_model_id=default_profile_model_id(profile),
        train_windows=["fitted", "fitted"],
        fitted_count=2,
        train_utterances=[sample, replace(sample, sample_id="dropped")],
        split_digest="b" * 64,
    )
    assert calibration is None
    assert result.suffix == ".ser"
    manifest = UtteranceAnalyzer.inspect_model(profile=profile, settings=settings)
    assert manifest.identity.model_sha256 == hashlib.sha256(result.read_bytes()).hexdigest()
    artifact = artifact_safe.verify_artifact(result.read_bytes())
    assert artifact.manifest["profile"] == profile
    assert artifact.datasets[0].licence_class == "share-alike"
    assert artifact.training_rows_sha256 == hashlib.sha256(inventory.read_bytes()).hexdigest()
    assert json.loads(inventory.read_bytes())["sample_id"] == "fitted"


def test_fast_discovery_passes_over_medium_head(tmp_path: Path) -> None:
    from dataclasses import replace

    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.models.fast_model import choose_fast_model
    from ser.config import reload_settings

    settings = reload_settings()
    settings = replace(settings, models=replace(settings.models, folder=tmp_path))
    data = artifact_safe.encode_model(
        _fit(16),
        encoder_model_id=default_profile_model_id("medium"),
        model_id="medium-head",
        feature_version=1,
        pooling_strategy="mean_std",
        datasets=(LicenceRecord("fixture", "test", "open", "fixture"),),
        training_audio=TrainingAudioForm(16000, 1, True),
    )
    (tmp_path / "ser_model_medium.ser").write_bytes(data)
    assert choose_fast_model(settings).file is None


_CALIBRATION = {
    "method": "temperature_scaling",
    "temperature": 2.0,
    "fitted_on": "dev",
    "n_samples": 10,
    "pre_ece": 0.4,
    "post_ece": 0.2,
}


def _calibration_artifact(
    safe_bytes: bytes, extensions: dict[str, object], required: list[str]
) -> bytes:
    size = int.from_bytes(safe_bytes[14:18], "big")
    manifest = json.loads(safe_bytes[18 : 18 + size])
    header = json.dumps({**manifest, **extensions, "required": required}).encode()
    header = header.replace(b'"temperature": "overflow"', b'"temperature": 1e400')
    body = safe_bytes[:14] + len(header).to_bytes(4, "big") + header + safe_bytes[18 + size : -32]
    return body + hashlib.sha256(body).digest()


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": 0},
        {"temperature": -1.0},
        {"temperature": True},
        {"temperature": "2.0"},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": "overflow"},
        {"temperature": 10**400},
        {"method": "other"},
        {"fitted_on": "train"},
        {"fitted_on": "test"},
        {"n_samples": 0},
        {"n_samples": True},
        {"n_samples": 10.0},
        {"pre_ece": -0.01},
        {"post_ece": 1.01},
        {"post_ece": False},
        {"extra": 0},
    ],
)
def test_rejects_invalid_calibration_values(safe_bytes: bytes, change: dict[str, object]) -> None:
    changed = _calibration_artifact(
        safe_bytes, {"calibration": {**_CALIBRATION, **change}}, ["calibration"]
    )
    with pytest.raises(ValueError, match="calibration|manifest"):
        artifact_safe.verify_artifact(changed)


@pytest.mark.parametrize(
    ("block", "required"),
    [
        ({}, ["calibration"]),
        ({"calibration": None}, ["calibration"]),
        ({"calibration": {}}, ["calibration"]),
        ({"calibration": _CALIBRATION}, []),
        ({"calibration": _CALIBRATION}, ["calibration", "calibration"]),
    ],
)
def test_calibration_extension_must_be_complete_and_declared(
    safe_bytes: bytes, block: dict[str, object], required: list[str]
) -> None:
    with pytest.raises(ValueError, match="calibration|required extensions"):
        artifact_safe.verify_artifact(_calibration_artifact(safe_bytes, block, required))


def test_reading_policy_keeps_calibration_and_its_required_entry(safe_bytes: bytes) -> None:
    data = _calibration_artifact(safe_bytes, {"calibration": _CALIBRATION}, ["calibration"])
    original = artifact_safe.verify_artifact(data)
    updated = artifact_safe.verify_artifact(
        artifact_safe.declare_reading_policy(original, artifact_safe.ReadingPolicy(0.8))
    )
    assert updated.manifest["calibration"] == _CALIBRATION
    assert updated.manifest["required"] == ["confidence_floor", "calibration"]
    assert updated.payload == original.payload


@pytest.mark.parametrize("labels", [("a", "b"), ("a", "b", "c")])
def test_calibrated_safe_classifier_scales_logits(
    labels: tuple[str, ...],
) -> None:
    x = np.random.default_rng(52).normal(size=(30, 4))
    model = MLPClassifier(hidden_layer_sizes=(), solver="lbfgs", random_state=52)
    model.fit(x, [labels[index % len(labels)] for index in range(len(x))])
    original = artifact_safe.encode_model(model, feature_version=1, model_id="fixture")
    changed = _calibration_artifact(original, {"calibration": _CALIBRATION}, ["calibration"])
    probe = x[:5]
    baseline = model.predict_proba(probe)
    np.testing.assert_array_equal(
        artifact_safe.verify_artifact(original).classifier.predict_proba(probe), baseline
    )
    expected = np.sqrt(baseline)
    expected /= expected.sum(axis=1, keepdims=True)
    calibrated = artifact_safe.verify_artifact(changed).classifier
    np.testing.assert_allclose(calibrated.predict_proba(probe), expected, rtol=1e-12, atol=1e-12)


def test_medium_cli_preserves_and_displays_calibration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.models.artifact_cli import run_models_command

    data = artifact_safe.encode_model(
        _fit(16),
        encoder_model_id=default_profile_model_id("medium"),
        model_id="medium-head",
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=0.5,
    )
    source = tmp_path / "medium.ser"
    source.write_bytes(_calibration_artifact(data, {"calibration": _CALIBRATION}, ["calibration"]))
    output = tmp_path / "declared.ser"
    policy = tmp_path / "policy.json"
    policy.write_text('{"confidence_floor":0.6}')
    assert (
        run_models_command(["set-policy", "--policy", str(policy), str(source), str(output)]) == 0
    )
    capsys.readouterr()
    assert run_models_command(["show", str(output)]) == 0
    manifest = json.loads(capsys.readouterr().out)["manifest"]
    assert manifest["calibration"] == _CALIBRATION
    assert manifest["required"] == ["confidence_floor", "calibration"]

    source.write_bytes(
        _calibration_artifact(
            data, {"calibration": {**_CALIBRATION, "temperature": 0}}, ["calibration"]
        )
    )
    assert run_models_command(["show", str(source)]) == 2
    assert "calibration" in capsys.readouterr().err


_ENCODER_RUNTIME_SOURCES: dict[str, str] = {
    "config.json": "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac",
    "model.safetensors": "683ca455157e8c9da75a67eb0c7737768f3db9f0876e3ca1fec53320babdfe6b",
    "preprocessor_config.json": (
        "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335"
    ),
}
_ENCODER_RUNTIME: dict[str, object] = {
    "kind": "onnx-int8",
    "onnx_sha256": "b" * 64,
    "onnx_size_bytes": 354_942_976,
    "source_sha256": _ENCODER_RUNTIME_SOURCES,
    "max_chunk_seconds": 10,
}


def _medium_bytes(*, encoder_runtime: artifact_safe.EncoderRuntime | None = None) -> bytes:
    from ser._internal.config.schema import default_profile_model_id

    return artifact_safe.encode_model(
        _fit(16),
        encoder_model_id=default_profile_model_id("medium"),
        model_id="medium-head",
        feature_version=1,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=0.5,
        encoder_runtime=encoder_runtime,
    )


def test_medium_encoder_runtime_round_trip_and_existing_torch_head_unchanged() -> None:
    runtime = artifact_safe.EncoderRuntime(
        onnx_sha256="b" * 64,
        onnx_size_bytes=354_942_976,
        source_sha256=dict(_ENCODER_RUNTIME_SOURCES),
    )
    onnx_head = artifact_safe.verify_artifact(_medium_bytes(encoder_runtime=runtime))
    assert onnx_head.encoder_runtime == runtime
    assert onnx_head.manifest["encoder_runtime"] == _ENCODER_RUNTIME
    assert onnx_head.manifest["required"] == ["encoder_runtime"]

    torch_head = artifact_safe.verify_artifact(_medium_bytes())
    assert torch_head.encoder_runtime is None
    assert "encoder_runtime" not in torch_head.manifest
    assert torch_head.manifest["required"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "torch-fp32"},
        {"kind": ""},
        {"kind": 1},
        {"onnx_sha256": "b" * 63},
        {"onnx_sha256": "B" * 64},
        {"onnx_sha256": "g" * 64},
        {"onnx_sha256": None},
        {"onnx_size_bytes": 0},
        {"onnx_size_bytes": -1},
        {"onnx_size_bytes": True},
        {"onnx_size_bytes": 10.0},
        {"onnx_size_bytes": "100"},
        {"max_chunk_seconds": 30},
        {"max_chunk_seconds": 0},
        {"max_chunk_seconds": 10.0},
        {"max_chunk_seconds": True},
        {"source_sha256": {}},
        {
            "source_sha256": {
                "config.json": "a" * 64,
                "model.safetensors": "b" * 64,
            }
        },
        {
            "source_sha256": {
                **_ENCODER_RUNTIME_SOURCES,
                "extra.json": "c" * 64,
            }
        },
        {
            "source_sha256": {
                **_ENCODER_RUNTIME_SOURCES,
                "config.json": "not-a-digest",
            }
        },
        {"extra": "unexpected"},
    ],
)
def test_rejects_invalid_encoder_runtime_values(change: dict[str, object]) -> None:
    base = _medium_bytes()
    changed = _calibration_artifact(
        base,
        {"encoder_runtime": {**_ENCODER_RUNTIME, **change}},
        ["encoder_runtime"],
    )
    with pytest.raises(ValueError, match="encoder runtime|manifest"):
        artifact_safe.verify_artifact(changed)


@pytest.mark.parametrize(
    ("block", "required"),
    [
        ({}, ["encoder_runtime"]),
        ({"encoder_runtime": None}, ["encoder_runtime"]),
        ({"encoder_runtime": {}}, ["encoder_runtime"]),
        ({"encoder_runtime": _ENCODER_RUNTIME}, []),
        ({"encoder_runtime": _ENCODER_RUNTIME}, ["encoder_runtime", "encoder_runtime"]),
    ],
)
def test_encoder_runtime_extension_must_be_complete_and_declared(
    block: dict[str, object], required: list[str]
) -> None:
    base = _medium_bytes()
    with pytest.raises(ValueError, match="encoder runtime|required extensions"):
        artifact_safe.verify_artifact(_calibration_artifact(base, block, required))


@pytest.mark.parametrize("profile", ["fast", "accurate"])
def test_encoder_runtime_refused_on_non_medium_profiles(
    safe_bytes: bytes, profile: Literal["fast", "accurate"]
) -> None:
    from ser._internal.config.schema import default_profile_model_id

    runtime = artifact_safe.EncoderRuntime(
        onnx_sha256="b" * 64,
        onnx_size_bytes=1024,
        source_sha256=dict(_ENCODER_RUNTIME_SOURCES),
    )
    if profile == "fast":
        base = safe_bytes
        with pytest.raises(ValueError, match="encoder runtime"):
            artifact_safe.encode_model(
                _fit(19),
                feature_version=1,
                model_id="fast-head",
                enabled_features=("chroma", "contrast"),
                encoder_runtime=runtime,
            )
    else:
        base = artifact_safe.encode_model(
            _fit(16),
            profile="accurate",
            encoder_model_id=default_profile_model_id("accurate"),
            model_id="accurate-head",
            feature_version=1,
            pooling_strategy="mean_std",
            frame_size_seconds=1.0,
            frame_stride_seconds=0.5,
            training_audio=TrainingAudioForm(16000, 1, True),
        )
        with pytest.raises(ValueError, match="encoder runtime"):
            artifact_safe.encode_model(
                _fit(16),
                profile="accurate",
                encoder_model_id=default_profile_model_id("accurate"),
                model_id="accurate-head",
                feature_version=1,
                pooling_strategy="mean_std",
                frame_size_seconds=1.0,
                frame_stride_seconds=0.5,
                training_audio=TrainingAudioForm(16000, 1, True),
                encoder_runtime=runtime,
            )

    tampered = _calibration_artifact(
        base,
        {"encoder_runtime": _ENCODER_RUNTIME},
        ["encoder_runtime"],
    )
    with pytest.raises(ValueError, match="encoder runtime"):
        artifact_safe.verify_artifact(tampered)


def test_medium_cli_preserves_and_displays_encoder_runtime(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ser._internal.models.artifact_cli import run_models_command

    runtime = artifact_safe.EncoderRuntime(
        onnx_sha256="b" * 64,
        onnx_size_bytes=354_942_976,
        source_sha256=dict(_ENCODER_RUNTIME_SOURCES),
    )
    data = _medium_bytes(encoder_runtime=runtime)
    source = tmp_path / "medium-onnx.ser"
    source.write_bytes(data)
    output = tmp_path / "declared.ser"
    policy = tmp_path / "policy.json"
    policy.write_text('{"confidence_floor":0.6}')

    assert (
        run_models_command(["set-policy", "--policy", str(policy), str(source), str(output)]) == 0
    )
    capsys.readouterr()
    assert run_models_command(["show", str(output)]) == 0
    manifest = json.loads(capsys.readouterr().out)["manifest"]
    assert manifest["encoder_runtime"] == _ENCODER_RUNTIME
    assert manifest["required"] == ["confidence_floor", "encoder_runtime"]

    original = artifact_safe.verify_artifact(data)
    updated = artifact_safe.verify_artifact(output.read_bytes())
    assert updated.payload == original.payload
    assert updated.encoder_runtime == runtime

    source.write_bytes(
        _calibration_artifact(
            data,
            {"encoder_runtime": {**_ENCODER_RUNTIME, "max_chunk_seconds": 30}},
            ["encoder_runtime"],
        )
    )
    assert run_models_command(["show", str(source)]) == 2
    assert "encoder runtime" in capsys.readouterr().err


@pytest.mark.parametrize(
    "source_file",
    ["config.json", "preprocessor_config.json", "model.safetensors"],
)
def test_encoder_runtime_source_sha256_must_match_project_pins(source_file: str) -> None:
    mismatched_sources = {**_ENCODER_RUNTIME_SOURCES, source_file: "0" * 64}
    runtime = artifact_safe.EncoderRuntime(
        onnx_sha256="b" * 64,
        onnx_size_bytes=354_942_976,
        source_sha256=mismatched_sources,
    )
    with pytest.raises(ValueError, match="encoder runtime source_sha256"):
        _medium_bytes(encoder_runtime=runtime)

    tampered = _calibration_artifact(
        _medium_bytes(),
        {"encoder_runtime": {**_ENCODER_RUNTIME, "source_sha256": mismatched_sources}},
        ["encoder_runtime"],
    )
    with pytest.raises(ValueError, match="encoder runtime source_sha256"):
        artifact_safe.verify_artifact(tampered)


@pytest.mark.parametrize("raw_env", [None, "", "   "])
def test_created_at_env_unset_or_blank_stamps_current_utc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_env: str | None
) -> None:
    from ser._internal.data import Utterance
    from ser._internal.models import fast_training
    from ser.config import FeatureFlags

    if raw_env is None:
        monkeypatch.delenv("SER_MODEL_CREATED_AT", raising=False)
    else:
        monkeypatch.setenv("SER_MODEL_CREATED_AT", raw_env)

    assert artifact_safe.model_created_at() is None
    path = tmp_path / "ser_model.ser"
    sample = Utterance(1, "ravdess:1.wav", "ravdess", tmp_path / "1.wav", "calm")
    before = datetime.now(UTC)
    manifest = fast_training.persist_fast_model(
        _fit(193),
        path=path,
        model_revision="handcrafted-v3-16000hz-mfcc+chroma+mel+contrast+tonnetz",
        feature_version=3,
        feature_flags=FeatureFlags(),
        fit_utterances=[sample],
        split_ledger_digest="a" * 64,
    )
    after = datetime.now(UTC)

    provenance = manifest["provenance"]
    assert isinstance(provenance, dict)
    created = datetime.fromisoformat(str(provenance["created_at"]))
    assert created.utcoffset() == timedelta(0)
    assert before <= created <= after


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-12-03T00:00:00Z",
        "2026-12-03T00:00:00+00:00",
        "2026-12-03T05:15:30.123456Z",
    ],
)
@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_created_at_env_produces_byte_identical_artifacts_across_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timestamp: str,
    profile: Literal["fast", "medium", "accurate"],
) -> None:
    import time
    from dataclasses import replace

    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.data import Utterance
    from ser._internal.models import fast_training
    from ser._internal.models.medium_training_preparation import persist_encoder_model
    from ser.config import FeatureFlags, reload_settings

    monkeypatch.delenv("SER_MODEL_FILE_NAME", raising=False)
    monkeypatch.delenv("SER_TRAINING_INVENTORY_FILE", raising=False)
    monkeypatch.setenv("SER_MODEL_CREATED_AT", timestamp)

    run_bytes: list[bytes] = []
    for index in range(2):
        if index == 1:
            time.sleep(0.002)
        run_dir = tmp_path / f"run-{index}"
        run_dir.mkdir()
        sample = Utterance(1, "crema-d:1.wav", "crema-d", run_dir / "1.wav", "happy")
        if profile == "fast":
            out = run_dir / "ser_model.ser"
            fast_training.persist_fast_model(
                _fit(193),
                path=out,
                model_revision="handcrafted-v3-16000hz-mfcc+chroma+mel+contrast+tonnetz",
                feature_version=3,
                feature_flags=FeatureFlags(),
                fit_utterances=[sample],
                split_ledger_digest="b" * 64,
            )
        else:
            base = reload_settings()
            settings = replace(base, models=replace(base.models, folder=run_dir))
            out, _ = persist_encoder_model(
                _fit(16),
                profile=profile,
                settings=settings,
                encoder_model_id=default_profile_model_id(profile),
                train_windows=["crema-d:1.wav", "crema-d:1.wav"],
                fitted_count=2,
                train_utterances=[sample],
                split_digest="b" * 64,
            )
        run_bytes.append(out.read_bytes())

    assert run_bytes[0] == run_bytes[1]
    verified = artifact_safe.verify_artifact(run_bytes[0])
    provenance = verified.manifest["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["created_at"] == timestamp


@pytest.mark.parametrize(
    "malformed",
    [
        "not-a-timestamp",
        "2026-12-03",
        "2026-12-03T00:00:00",
        "2026-12-03T01:00:00+01:00",
        "2026-12-03T00:00:00-00:00",
        "2026-12-03 00:00:00Z",
        "20261203T000000Z",
        "2026-12-03T00:00Z",
        "2026-02-29T00:00:00Z",
        "2026-12-03T25:00:00Z",
        "2026-12-03T00:00:00Z\n",
        "2026-12-03T00:00:00Z\r\n",
        " 2026-12-03T00:00:00Z",
        "2026-12-03T00:00:00Z ",
        " 2026-12-03T00:00:00Z ",
    ],
)
def test_malformed_created_at_env_is_refused_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, malformed: str
) -> None:
    from dataclasses import replace

    from ser._internal.config.schema import default_profile_model_id, encoder_analysis_file
    from ser._internal.data import Utterance
    from ser._internal.models import fast_training
    from ser._internal.models.medium_training_preparation import persist_encoder_model
    from ser.config import FeatureFlags, reload_settings

    monkeypatch.delenv("SER_MODEL_FILE_NAME", raising=False)
    monkeypatch.setenv("SER_MODEL_CREATED_AT", malformed)

    with pytest.raises(ValueError, match="SER_MODEL_CREATED_AT"):
        artifact_safe.encode_model(_fit(5), feature_version=1, model_id="fixture")

    existing = tmp_path / "ser_model.ser"
    existing.write_bytes(b"unchanged")
    sample = Utterance(1, "ravdess:1.wav", "ravdess", tmp_path / "1.wav", "calm")
    with pytest.raises(ValueError, match="SER_MODEL_CREATED_AT"):
        fast_training.persist_fast_model(
            _fit(193),
            path=existing,
            model_revision="handcrafted-v3-16000hz-mfcc+chroma+mel+contrast+tonnetz",
            feature_version=3,
            feature_flags=FeatureFlags(),
            fit_utterances=[sample],
            split_ledger_digest="c" * 64,
        )
    assert existing.read_bytes() == b"unchanged"

    base = reload_settings()
    settings = replace(base, models=replace(base.models, folder=tmp_path))
    for profile in ("medium", "accurate"):
        encoder_existing = encoder_analysis_file(settings.models, profile)
        encoder_existing.write_bytes(b"unchanged-encoder")
        with pytest.raises(ValueError, match="SER_MODEL_CREATED_AT"):
            persist_encoder_model(
                _fit(16),
                profile=profile,
                settings=settings,
                encoder_model_id=default_profile_model_id(profile),
                train_windows=["ravdess:1.wav"],
                fitted_count=1,
                train_utterances=[sample],
                split_digest="c" * 64,
            )
        assert encoder_existing.read_bytes() == b"unchanged-encoder"


@pytest.mark.parametrize(
    "malformed",
    [
        "not-utc",
        "2026-12-03T00:00:00Z\n",
        "2026-12-03T00:00:00Z\r\n",
        " 2026-12-03T00:00:00Z ",
    ],
)
@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_cli_train_refuses_malformed_created_at_before_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    profile: str,
    malformed: str,
) -> None:
    import ser.__main__ as cli
    from ser.config import AppConfig, ModelsConfig

    settings = AppConfig(
        emotions={"01": "calm"},
        models=ModelsConfig(folder=tmp_path / "models", model_cache_dir=tmp_path / "cache"),
    )
    monkeypatch.setenv("SER_MODEL_CREATED_AT", malformed)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        cli.sys, "argv", ["ser", "--train", "--profile", profile, "--preflight", "strict"]
    )
    monkeypatch.setattr(cli, "run_restricted_backend_cli_gate", lambda **_kwargs: ((), None))

    def unexpected_preflight(**_kwargs: object) -> None:
        pytest.fail("Startup preflight ran with a malformed SER_MODEL_CREATED_AT")

    monkeypatch.setattr(cli, "run_startup_preflight_cli_gate", unexpected_preflight)
    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert "SER_MODEL_CREATED_AT" in caplog.text


@pytest.mark.parametrize(
    "legacy_created_at",
    [
        "2026-12-03 00:00:00+00:00",
        "2026-12-03T00:00:00-00:00",
        "20260101T000000Z",
    ],
)
def test_v1_reader_preserves_backward_compatibility_for_utc_created_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_created_at: str
) -> None:
    monkeypatch.delenv("SER_MODEL_CREATED_AT", raising=False)
    data = artifact_safe.encode_model(
        _fit(19),
        feature_version=1,
        model_id="legacy-v1-compat",
        enabled_features=("chroma", "contrast"),
        training_audio=TrainingAudioForm(16000, 1, True),
        datasets=(LicenceRecord("fixture", "MIT", "open", "https://example.org"),),
        split_ledger_digest="a" * 64,
        ser_version="1.0.0",
        created_at=legacy_created_at,
    )
    verified = artifact_safe.verify_artifact(data)
    provenance = verified.manifest["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["created_at"] == legacy_created_at

    path = tmp_path / "compat.ser"
    path.write_bytes(data)
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)
    assert manifest.identity.model_id == "legacy-v1-compat"
