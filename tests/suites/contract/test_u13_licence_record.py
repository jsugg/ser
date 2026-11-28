"""U13: `ser models show` prints the model's licence record; a caller can refuse a
licence class it does not allow, before the model loads.

An unsigned legacy pickle is refused unless the caller opts in, an opted-in pickle is
reported as a baseline with no provenance, and a file that does not match the digest
the caller approved is refused. ``ser models convert --provenance`` turns a legacy
pickle into a data-only file with a licence record; ``ser models show`` prints
exactly the verified manifest and its file digest, without the weights (ADR 0004).
SER keeps no allow-list (ADR 0001, D4): the caller refuses a class from the
inspected manifest.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path

import pytest
from tests.suites.contract._safe_model import CANONICAL_AUDIO, read_safe_model
from tests.suites.contract._support import (
    clean_environment,
    samples_of,
    ser_command,
    sha256_of,
)
from tests.suites.contract.conftest import Models

from ser.api import (
    AnalysisConfig,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    LicenceClass,
    LicenceRecord,
    UtteranceAnalyzer,
)

SHOWN_KEYS = {"verified", "model_sha256", "manifest"}


def test_a_legacy_pickle_is_refused_without_the_opt_in(models: Models) -> None:
    with pytest.raises(AnalysisModelNotConformingError):
        UtteranceAnalyzer.inspect_model(profile="fast", model_path=models.legacy)
    with pytest.raises(AnalysisModelNotConformingError):
        UtteranceAnalyzer.load(profile="fast", model_path=models.legacy)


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


def _ser(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ser_command(*args), env=clean_environment(), capture_output=True, text=True, timeout=120
    )


def _convert(pickle: Path, out: Path, licence: LicenceRecord | None) -> Path:
    args = ["models", "convert", "--trust-pickle"]
    if licence is not None:
        provenance = out.with_suffix(".provenance.json")
        datasets = [dataclasses.asdict(licence)]
        provenance.write_text(json.dumps({"datasets": datasets, "training_audio": CANONICAL_AUDIO}))
        args += ["--provenance", str(provenance)]
    converted = _ser(*args, str(pickle), str(out))
    assert converted.returncode == 0, converted.stderr[-500:]
    return out


def _shown(model: Path) -> dict[str, object]:
    """What ``ser models show`` prints, checked against the file read independently."""
    shown = _ser("models", "show", str(model))
    assert shown.returncode == 0, shown.stderr[-500:]
    printed = json.loads(shown.stdout)
    manifest, payload = read_safe_model(model.read_bytes())
    tensors = [
        tensor["data"]
        for layer in json.loads(payload)["layers"]
        for tensor in (layer["coefs"], layer["bias"])
    ]
    assert isinstance(printed, dict) and set(printed) == SHOWN_KEYS
    assert printed["verified"] is True
    assert printed["model_sha256"] == sha256_of(model)
    assert printed["manifest"] == manifest
    assert [data for data in tensors if data in shown.stdout] == []
    return printed


def _licence(licence_class: LicenceClass) -> LicenceRecord:
    return LicenceRecord(
        f"stand-in-{licence_class}", "stand-in-licence", licence_class, "generated"
    )


def test_show_prints_the_licence_record_and_a_caller_refuses_a_class_before_load(
    models: Models, tmp_path: Path
) -> None:
    assert _shown(models.primary.path)["manifest"] == models.primary.manifest
    allowed: frozenset[LicenceClass] = frozenset({"open"})
    licences = {name: _licence(name) for name in ("non-commercial", "open")}
    files = {
        name: _convert(models.legacy, tmp_path / f"{name}.ser", licence)
        for name, licence in licences.items()
    }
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

    for name, model in files.items():
        printed = _shown(model)
        manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=model)
        assert printed["model_sha256"] == manifest.identity.model_sha256 == sha256_of(model)
        assert printed["manifest"]["provenance"]["datasets"] == [  # type: ignore[index]
            dataclasses.asdict(licences[name])
        ]
        assert manifest.provenance is not None
        assert manifest.provenance.datasets == (licences[name],)

    assert load_if_allowed(files["non-commercial"]) is None
    assert attempts == []
    analyzer = load_if_allowed(files["open"])
    assert analyzer is not None and attempts == [files["open"]]
    with analyzer:
        record = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)
    assert (record["status"], record["model_sha256"]) == ("ok", sha256_of(files["open"]))

    tampered = bytearray(files["open"].read_bytes())
    tampered[len(tampered) // 2] ^= 0xFF
    files["open"].write_bytes(bytes(tampered))
    assert _ser("models", "show", str(files["open"])).returncode != 0
    with pytest.raises(AnalysisModelLoadError):
        UtteranceAnalyzer.inspect_model(profile="fast", model_path=files["open"])


def test_a_converted_pickle_without_a_licence_record_is_refused_at_inspection(
    models: Models, tmp_path: Path
) -> None:
    unlicensed = _convert(models.legacy, tmp_path / "unlicensed.ser", None)
    licensed = _convert(models.legacy, tmp_path / "licensed.ser", _licence("open"))

    assert _shown(unlicensed)["manifest"]["provenance"]["datasets"] == []  # type: ignore[index]
    for allow_legacy_baseline in (False, True):
        with pytest.raises(AnalysisModelLoadError):
            UtteranceAnalyzer.inspect_model(
                profile="fast", model_path=unlicensed, allow_legacy_baseline=allow_legacy_baseline
            )
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=licensed)
    assert manifest.provenance is not None
    assert manifest.provenance.datasets == (_licence("open"),)
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=licensed,
        expected_sha256=manifest.identity.model_sha256,
        config=AnalysisConfig(isolation="inline"),
    ) as analyzer:
        assert analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)["status"] == "ok"
