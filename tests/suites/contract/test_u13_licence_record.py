"""U13: `ser models show` prints the model's licence record; a caller can refuse a
licence class it does not allow, before the model loads.

Proven now: an unsigned legacy pickle is refused unless the caller opts in, an
opted-in pickle is reported as a baseline with no provenance, and a file that does
not match the digest the caller approved is refused. The licence record itself needs
the safe model format, its writer and ``ser models show``/``convert`` (brief P2-4,
not on main), and ``fast`` scoring of safe files. SER keeps no allow-list (ADR 0001,
D4): the caller refuses a class from the inspected manifest.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from tests.suites.contract._support import (
    NotOnMain,
    clean_environment,
    samples_of,
    ser_command,
    sha256_of,
    write_licensed_stand_in_model,
)
from tests.suites.contract.conftest import CommandProbes, Models

from ser.api import (
    AnalysisConfig,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    UtteranceAnalyzer,
)

NOT_ON_MAIN = (
    "the safe model format, its writer, `ser models show` and `ser models convert` "
    "(brief P2-4, branch feat/safe-model-artifact) are not on main; `fast` must also "
    "score safe files"
)
ALLOWED_CLASSES = frozenset({"open"})


def test_a_legacy_pickle_is_refused_without_the_opt_in(models: Models) -> None:
    with pytest.raises(AnalysisModelNotConformingError):
        UtteranceAnalyzer.inspect_model(profile="fast", model_path=models.primary)
    with pytest.raises(AnalysisModelNotConformingError):
        UtteranceAnalyzer.load(profile="fast", model_path=models.primary)


def test_an_opted_in_pickle_is_a_baseline_without_provenance(models: Models) -> None:
    manifest = UtteranceAnalyzer.inspect_model(
        profile="fast", model_path=models.primary, allow_legacy_baseline=True
    )
    assert manifest.provenance is None
    assert manifest.identity.model_id.startswith("baseline:")
    assert manifest.identity.model_sha256 == models.primary_sha256


def test_a_file_that_does_not_match_the_expected_digest_is_refused(models: Models) -> None:
    def load(expected_sha256: str) -> UtteranceAnalyzer:
        return UtteranceAnalyzer.load(
            profile="fast",
            model_path=models.other,
            expected_sha256=expected_sha256,
            allow_legacy_baseline=True,
            config=AnalysisConfig(isolation="inline"),
            settings=models.settings,
        )

    load(sha256_of(models.other)).close()
    with pytest.raises(AnalysisModelLoadError):
        load(models.primary_sha256)


def _ser(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ser_command(*args), env=clean_environment(), capture_output=True, text=True, timeout=120
    )


@pytest.mark.xfail(strict=True, raises=NotOnMain, reason=NOT_ON_MAIN)
def test_show_prints_the_licence_record_and_a_caller_refuses_a_class_before_load(
    models: Models, command_probes: CommandProbes, tmp_path: Path
) -> None:
    command_probes.models.require()
    model = write_licensed_stand_in_model(
        tmp_path / "model.ser", licence_class="non-commercial", settings=models.settings
    )

    shown = _ser("models", "show", str(model))
    assert shown.returncode == 0, "ser models show failed"
    printed = json.loads(shown.stdout)
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=model)
    assert manifest.provenance is not None
    assert printed["model_sha256"] == manifest.identity.model_sha256 == sha256_of(model)
    printed_classes = [d["licence_class"] for d in printed["manifest"]["provenance"]["datasets"]]
    inspected_classes = [record.licence_class for record in manifest.provenance.datasets]
    assert printed_classes == inspected_classes == ["non-commercial"]
    assert not set(inspected_classes) <= ALLOWED_CLASSES, "the caller would refuse this model"

    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=model,
        expected_sha256=manifest.identity.model_sha256,
        config=AnalysisConfig(isolation="inline"),
        settings=models.settings,
    ) as analyzer:
        record = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)
    assert record["status"] == "ok"
    assert record["model_sha256"] == manifest.identity.model_sha256

    tampered = bytearray(model.read_bytes())
    tampered[len(tampered) // 2] ^= 0xFF
    model.write_bytes(bytes(tampered))
    assert _ser("models", "show", str(model)).returncode != 0
    with pytest.raises(AnalysisModelLoadError):
        UtteranceAnalyzer.inspect_model(profile="fast", model_path=model)


@pytest.mark.xfail(strict=True, raises=NotOnMain, reason=NOT_ON_MAIN)
def test_a_converted_pickle_without_a_licence_record_never_loads(
    models: Models, command_probes: CommandProbes, tmp_path: Path
) -> None:
    command_probes.models.require()
    converted = tmp_path / "converted.ser"

    trusted = _ser("models", "convert", "--trust-pickle", str(models.primary), str(converted))

    assert trusted.returncode == 0, "ser models convert --trust-pickle failed"
    for allow_legacy_baseline in (False, True):
        with pytest.raises(AnalysisModelLoadError):
            UtteranceAnalyzer.load(
                profile="fast",
                model_path=converted,
                allow_legacy_baseline=allow_legacy_baseline,
                settings=models.settings,
            )
