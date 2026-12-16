"""U13: `ser models show` prints the model's licence record; a caller can refuse a
licence class it does not allow, before the model loads.

An unsigned legacy pickle is refused unless the caller opts in, before anything of it
is unpickled (an audit hook counts the unpickler's class resolutions in the calling
thread; the opted-in inspection is its positive control); an opted-in pickle is
reported as a baseline with no provenance, and a file that does not match the digest
the caller approved is refused. ``ser models convert --provenance`` turns a legacy
pickle into a data-only file with a licence record; ``ser models show`` prints
exactly the verified manifest and its file digest, without the weights (ADR 0004).
SER keeps no allow-list (ADR 0001, D4): the caller refuses a class from the
inspected manifest. The inspected provenance must be the file's own: its payload
digest, encoder and datasets.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from tests.suites.contract._safe_model import CANONICAL_AUDIO, read_safe_model, write_safe_model
from tests.suites.contract._support import (
    clean_environment,
    samples_of,
    ser_command,
    sha256_of,
)
from tests.suites.contract.conftest import ContractModel, Models

from ser.api import (
    AnalysisConfig,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    LicenceClass,
    LicenceRecord,
    ModelProvenance,
    UtteranceAnalyzer,
)

SHOWN_KEYS = {"verified", "model_sha256", "manifest"}
LICENSED: tuple[LicenceClass, ...] = ("non-commercial", "open", "share-alike")
CLI_WAIT_S = 120.0
pytestmark = pytest.mark.usefixtures("warm_inline_features")


def _resolutions_during(call: Callable[[], object]) -> list[str]:
    """The classes the unpickler resolved in this thread while ``call`` ran."""
    thread, resolved, active = threading.get_ident(), [], [True]

    def hook(event: str, args: tuple[object, ...]) -> None:
        if active[0] and event == "pickle.find_class" and threading.get_ident() == thread:
            resolved.append(f"{args[0]}:{args[1]}")

    sys.addaudithook(hook)
    try:
        call()
    finally:
        active[0] = False
    return resolved


def _refused(call: Callable[[], object]) -> Callable[[], None]:
    def refused() -> None:
        with pytest.raises(AnalysisModelNotConformingError):
            call()

    return refused


def test_a_legacy_pickle_is_refused_without_the_opt_in(models: Models) -> None:
    def inspect(allow_legacy_baseline: bool = False) -> object:
        return UtteranceAnalyzer.inspect_model(
            profile="fast", model_path=models.legacy, allow_legacy_baseline=allow_legacy_baseline
        )

    def load() -> object:
        return UtteranceAnalyzer.load(profile="fast", model_path=models.legacy)

    assert _resolutions_during(_refused(inspect)) == []
    assert _resolutions_during(_refused(load)) == []
    assert _resolutions_during(lambda: inspect(allow_legacy_baseline=True)) != []


def test_an_opted_in_pickle_is_a_baseline_without_provenance(models: Models) -> None:
    manifest = UtteranceAnalyzer.inspect_model(
        profile="fast", model_path=models.legacy, allow_legacy_baseline=True
    )
    assert manifest.provenance is None
    assert manifest.identity.model_id.startswith("baseline:")
    assert manifest.identity.model_sha256 == sha256_of(models.legacy)


def test_a_file_that_does_not_match_the_expected_digest_is_refused(models: Models) -> None:
    def load(expected_sha256: str) -> UtteranceAnalyzer:
        return UtteranceAnalyzer.load(
            profile="fast",
            model_path=models.other.path,
            expected_sha256=expected_sha256,
            config=AnalysisConfig(isolation="inline"),
        )

    load(models.other.sha256).close()
    with pytest.raises(AnalysisModelLoadError):
        load(models.primary.sha256)


def _run_all(commands: dict[str, list[str]]) -> dict[str, subprocess.CompletedProcess[str]]:
    """Runs the ``ser`` commands side by side; every one is killed if it outlives the wait."""
    started = {
        name: subprocess.Popen(
            ser_command(*args),
            env=clean_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for name, args in commands.items()
    }
    done: dict[str, subprocess.CompletedProcess[str]] = {}
    try:
        for name, process in started.items():
            out, err = process.communicate(timeout=CLI_WAIT_S)
            done[name] = subprocess.CompletedProcess(process.args, process.returncode, out, err)
    finally:
        for process in started.values():
            process.kill()
            process.wait()
    return done


def _payload_tensor_data(node: object) -> list[str]:
    """Collects every base64-encoded weight tensor string from a safe model payload."""
    if isinstance(node, dict):
        data = node.get("data")
        if isinstance(data, str) and "shape" in node and "dtype" in node:
            return [data]
        found: list[str] = []
        for value in node.values():
            found.extend(_payload_tensor_data(value))
        return found
    if isinstance(node, list):
        found = []
        for item in node:
            found.extend(_payload_tensor_data(item))
        return found
    return []


def _check_shown(model: Path, shown: subprocess.CompletedProcess[str]) -> dict[str, object]:
    """What ``ser models show`` printed, checked against the file read independently: the
    verified manifest on stdout, and no part of the model payload in either stream."""
    assert shown.returncode == 0, shown.stderr[-500:]
    manifest, payload = read_safe_model(model.read_bytes())
    tensors = _payload_tensor_data(json.loads(payload))
    assert tensors, "expected at least one weight tensor in the safe model payload"
    for stream in (shown.stdout, shown.stderr):
        assert payload.hex()[:64] not in stream
        assert base64.b64encode(payload).decode()[:64] not in stream
        assert [data for data in tensors if data in stream] == []
    assert shown.stderr == ""
    printed = json.loads(shown.stdout)
    assert isinstance(printed, dict) and set(printed) == SHOWN_KEYS
    assert printed["verified"] is True
    assert printed["model_sha256"] == sha256_of(model)
    assert printed["manifest"] == manifest
    return printed


@dataclasses.dataclass(frozen=True)
class Converted:
    files: dict[str, Path]
    shown: dict[str, subprocess.CompletedProcess[str]]


@pytest.fixture(scope="module")
def converted(models: Models, tmp_path_factory: pytest.TempPathFactory) -> Converted:
    """Converted stand-ins with distinct licence records, no record or tampering."""
    folder = tmp_path_factory.mktemp("converted")
    files = {name: folder / f"{name}.ser" for name in (*LICENSED, "unlicensed")}
    commands: dict[str, list[str]] = {}
    for name, out in files.items():
        args = ["models", "convert", "--trust-pickle"]
        if name != "unlicensed":
            provenance = folder / f"{name}.provenance.json"
            datasets = [dataclasses.asdict(_licence(cast(LicenceClass, name)))]
            provenance.write_text(
                json.dumps({"datasets": datasets, "training_audio": CANONICAL_AUDIO})
            )
            args += ["--provenance", str(provenance)]
        commands[name] = [*args, str(models.legacy), str(out)]
    for name, result in _run_all(commands).items():
        assert result.returncode == 0, (name, result.stderr[-500:])
    tampered = bytearray(files["open"].read_bytes())
    tampered[len(tampered) // 2] ^= 0xFF
    files["tampered"] = folder / "tampered.ser"
    files["tampered"].write_bytes(bytes(tampered))
    shown = _run_all(
        {
            name: ["models", "show", str(files[name])]
            for name in ("open", "share-alike", "unlicensed", "tampered")
        }
    )
    return Converted(files, shown)


def _file_provenance(model: Path) -> ModelProvenance:
    """The provenance a verified manifest of ``model`` must carry, read from the file."""
    manifest, payload = read_safe_model(model.read_bytes())
    provenance = cast(dict[str, object], manifest["provenance"])
    encoder = provenance["encoder"]
    datasets = cast(list[dict[str, Any]], provenance["datasets"])
    return ModelProvenance(
        payload_sha256=hashlib.sha256(payload).hexdigest(),
        encoder="none" if encoder == "none" else LicenceRecord(**cast(dict[str, Any], encoder)),
        datasets=tuple(LicenceRecord(**record) for record in datasets),
        training_rows_sha256=cast(str | None, provenance.get("training_rows_sha256")),
    )


def _licence(licence_class: LicenceClass) -> LicenceRecord:
    if licence_class == "share-alike":
        return LicenceRecord(
            "crema-d",
            "odbl-1.0",
            licence_class,
            "https://github.com/CheyneyComputerScience/CREMA-D",
        )
    return LicenceRecord(
        f"stand-in-{licence_class}", "stand-in-licence", licence_class, "generated"
    )


def test_show_prints_the_licence_record_and_a_caller_refuses_a_class_before_load(
    converted: Converted,
) -> None:
    allowed: frozenset[LicenceClass] = frozenset({"open"})
    files = converted.files
    attempts: list[Path] = []

    def load_if_allowed(model: Path) -> UtteranceAnalyzer | None:
        manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=model)
        assert manifest.provenance is not None
        if not {record.licence_class for record in manifest.provenance.datasets} <= allowed:
            return None
        attempts.append(model)
        return UtteranceAnalyzer.load(
            profile="fast",
            model_path=model,
            expected_sha256=manifest.identity.model_sha256,
            config=AnalysisConfig(isolation="inline"),
        )

    printed = _check_shown(files["open"], converted.shown["open"])
    assert printed["manifest"]["provenance"]["datasets"] == [  # type: ignore[index]
        dataclasses.asdict(_licence("open"))
    ]
    for name in LICENSED:
        manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=files[name])
        if name == "open":
            assert printed["model_sha256"] == manifest.identity.model_sha256
        assert manifest.provenance is not None
        assert manifest.provenance.datasets == (_licence(name),)
        assert manifest.provenance == _file_provenance(files[name])

    share_alike = _check_shown(files["share-alike"], converted.shown["share-alike"])
    assert share_alike["manifest"]["provenance"]["datasets"] == [  # type: ignore[index]
        dataclasses.asdict(_licence("share-alike"))
    ]
    assert load_if_allowed(files["share-alike"]) is None
    assert load_if_allowed(files["non-commercial"]) is None
    assert attempts == []
    analyzer = load_if_allowed(files["open"])
    assert analyzer is not None and attempts == [files["open"]]
    with analyzer:
        record = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)
    assert (record["status"], record["model_sha256"]) == ("ok", sha256_of(files["open"]))

    assert converted.shown["tampered"].returncode != 0
    with pytest.raises(AnalysisModelLoadError):
        UtteranceAnalyzer.inspect_model(profile="fast", model_path=files["tampered"])


def test_medium_licence_is_available_before_loading_its_graph(
    medium_model: ContractModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = medium_model.artifact
    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", str(tmp_path / "absent.onnx"))
    shown = subprocess.run(
        ser_command("models", "show", str(artifact.path)),
        env=clean_environment(),
        capture_output=True,
        text=True,
        timeout=CLI_WAIT_S,
    )
    printed = _check_shown(artifact.path, shown)
    manifest = UtteranceAnalyzer.inspect_model(
        profile="medium", model_path=artifact.path, expected_sha256=artifact.sha256
    )
    assert printed["model_sha256"] == manifest.identity.model_sha256
    assert manifest.provenance == _file_provenance(artifact.path)
    assert manifest.provenance is not None
    classes = {licence.licence_class for licence in manifest.provenance.datasets}
    assert classes
    # An allow-list containing no dataset classes refuses the head using inspection alone.
    allowed: set[LicenceClass] = set()
    assert not classes <= allowed


def test_a_converted_pickle_without_a_licence_record_is_refused_at_inspection(
    converted: Converted,
) -> None:
    unlicensed, licensed = converted.files["unlicensed"], converted.files["open"]

    printed = _check_shown(unlicensed, converted.shown["unlicensed"])
    assert printed["manifest"]["provenance"]["datasets"] == []  # type: ignore[index]
    for allow_legacy_baseline in (False, True):
        with pytest.raises(AnalysisModelLoadError):
            UtteranceAnalyzer.inspect_model(
                profile="fast", model_path=unlicensed, allow_legacy_baseline=allow_legacy_baseline
            )
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=licensed)
    assert manifest.provenance is not None
    assert manifest.provenance.datasets == (_licence("open"),)
    assert manifest.provenance == _file_provenance(licensed)
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=licensed,
        expected_sha256=manifest.identity.model_sha256,
        config=AnalysisConfig(isolation="inline"),
    ) as analyzer:
        assert analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)["status"] == "ok"


@pytest.mark.parametrize("other", ["open", "non-commercial", "research-only", "academic-only"])
def test_inspection_preserves_each_class_in_a_mix(tmp_path: Path, other: LicenceClass) -> None:
    records = (_licence("share-alike"), _licence(other))
    model = write_safe_model(
        tmp_path / "mixed.ser", datasets=[dataclasses.asdict(record) for record in records]
    )
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=model.path)
    assert manifest.provenance is not None
    assert manifest.provenance.datasets == records
    with UtteranceAnalyzer.load(
        profile="fast", model_path=model.path, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        assert analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)["status"] == "ok"


def test_historical_crema_d_record_stays_open(tmp_path: Path) -> None:
    record = dataclasses.replace(_licence("share-alike"), licence_class="open")
    model = write_safe_model(tmp_path / "old.ser", datasets=[dataclasses.asdict(record)])
    shown = _run_all({"old": ["models", "show", str(model.path)]})
    _check_shown(model.path, shown["old"])
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=model.path)
    assert manifest.provenance is not None
    assert manifest.provenance.datasets == (record,)
    with UtteranceAnalyzer.load(
        profile="fast", model_path=model.path, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        assert analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)["status"] == "ok"


def test_unknown_class_is_refused(tmp_path: Path) -> None:
    dataset = {**dataclasses.asdict(_licence("share-alike")), "licence_class": "unknown"}
    model = write_safe_model(tmp_path / "unknown.ser", datasets=[dataset])
    with pytest.raises(AnalysisModelLoadError, match="dataset licence class"):
        UtteranceAnalyzer.inspect_model(profile="fast", model_path=model.path)
    shown = _run_all({"unknown": ["models", "show", str(model.path)]})
    assert shown["unknown"].returncode == 2
    assert "dataset licence class" in shown["unknown"].stderr


def test_payload_tensor_extractor_covers_mlp_and_residual_head_payloads() -> None:
    mlp = {
        "layers": [
            {
                "coefs": {"dtype": "float32", "shape": [2, 2], "data": "mlp-w"},
                "bias": {"dtype": "float32", "shape": [2], "data": "mlp-b"},
            }
        ]
    }
    residual = {
        "residual_head": {
            "projection": {
                "coefs": {"dtype": "float32", "shape": [2, 4], "data": "proj-w"},
                "bias": {"dtype": "float32", "shape": [4], "data": "proj-b"},
                "norm": {
                    "weight": {"dtype": "float32", "shape": [4], "data": "proj-ln-w"},
                    "bias": {"dtype": "float32", "shape": [4], "data": "proj-ln-b"},
                    "eps": 1e-5,
                },
            },
            "blocks": [],
            "output": {
                "coefs": {"dtype": "float32", "shape": [4, 8], "data": "out-w"},
                "bias": {"dtype": "float32", "shape": [8], "data": "out-b"},
            },
        },
        "vad_trunk": {
            "layers": [],
            "output": {
                "coefs": {"dtype": "float32", "shape": [4, 3], "data": "vad-w"},
                "bias": {"dtype": "float32", "shape": [3], "data": "vad-b"},
            },
        },
    }
    assert _payload_tensor_data(mlp) == ["mlp-w", "mlp-b"]
    assert _payload_tensor_data(residual) == [
        "proj-w",
        "proj-b",
        "proj-ln-w",
        "proj-ln-b",
        "out-w",
        "out-b",
        "vad-w",
        "vad-b",
    ]
