"""Tests for `ser doctor` command behavior."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest
from tests.suites.unit.models.test_training_readiness import _inventory, _settings

import ser.config as config_module
from ser import __version__
from ser.__main__ import main
from ser._internal.diagnostics import service
from ser._internal.diagnostics.command import run_doctor_command
from ser.diagnostics.domain import DiagnosticFinding, DiagnosticReport


def test_run_doctor_command_strict_returns_one_for_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict mode should fail with exit code 1 when only warnings are present."""
    settings = config_module.reload_settings()
    report = DiagnosticReport(
        findings=(
            DiagnosticFinding(
                code="transcription_operational_faster_whisper_mps_unsupported",
                severity="warning",
                message="Operational warning",
            ),
        )
    )

    monkeypatch.setattr(
        "ser._internal.diagnostics.command.run_doctor_diagnostics",
        lambda **_kwargs: report,
    )

    exit_code = run_doctor_command(["--strict"], settings=settings)
    assert exit_code == 1


def test_run_doctor_command_strict_returns_zero_for_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict mode should not fail when report contains only informational findings."""
    settings = config_module.reload_settings()
    report = DiagnosticReport(
        findings=(
            DiagnosticFinding(
                code="transcription_operational_torio_ffmpeg_abi_mismatch",
                severity="info",
                message="Non-blocking informational advisory",
            ),
        )
    )

    monkeypatch.setattr(
        "ser._internal.diagnostics.command.run_doctor_diagnostics",
        lambda **_kwargs: report,
    )

    exit_code = run_doctor_command(["--strict"], settings=settings)
    assert exit_code == 0


def test_run_doctor_command_returns_two_for_blocking_findings(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Blocking diagnostics findings should return exit code 2."""
    settings = config_module.reload_settings()
    report = DiagnosticReport(
        findings=(
            DiagnosticFinding(
                code="runtime_capability_unavailable",
                severity="error",
                message="Missing dependency",
                remediation=("Install the dependency.",),
                blocking=True,
            ),
        )
    )

    monkeypatch.setattr(
        "ser._internal.diagnostics.command.run_doctor_diagnostics",
        lambda **_kwargs: report,
    )

    exit_code = run_doctor_command([], settings=settings)
    assert exit_code == 2
    assert capsys.readouterr().out == (
        "SER diagnostics report\n"
        "summary: info=0 warning=0 error=1\n"
        "[ERROR] runtime_capability_unavailable: blocking Missing dependency\n"
        "  remediation: Install the dependency.\n"
    )


def test_run_doctor_command_json_output(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """JSON output flag should print a JSON diagnostics payload."""
    settings = config_module.reload_settings()
    report = DiagnosticReport(findings=())

    monkeypatch.setattr(
        "ser._internal.diagnostics.command.run_doctor_diagnostics",
        lambda **_kwargs: report,
    )

    exit_code = run_doctor_command(["--format", "json"], settings=settings)
    output = capsys.readouterr().out
    assert exit_code == 0
    assert '"summary"' in output
    assert '"findings"' in output


_WARNING = DiagnosticFinding(
    code="environment_bytecode_missing",
    severity="warning",
    message="Missing compiled bytecode.",
    remediation=("Check the installation under /home/example/private.",),
)
_ERROR = DiagnosticFinding(
    code="dataset_registry_source_provenance_mismatch",
    severity="error",
    message="Source mismatch.",
)
_INFO = DiagnosticFinding(
    code="environment_transcription_lane",
    severity="info",
    message="Resolved transcription compatibility lane: cpu.",
)
_BLOCKING_WARNING = DiagnosticFinding(
    code="environment_blocking_warning",
    severity="warning",
    message="Blocking warning finding.",
    blocking=True,
)


@pytest.mark.parametrize(
    ("findings", "flags", "exit_code", "counts"),
    [
        pytest.param((), [], 0, (0, 0, 0), id="clean"),
        pytest.param((_WARNING,), [], 0, (0, 1, 0), id="warning"),
        pytest.param((_WARNING,), ["--strict"], 1, (0, 1, 0), id="strict-warning"),
        pytest.param((_BLOCKING_WARNING,), [], 2, (0, 1, 0), id="blocking-warning"),
        pytest.param((_INFO, _WARNING, _ERROR), [], 2, (1, 1, 1), id="error"),
    ],
)
def test_doctor_json_health_report(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    findings: tuple[DiagnosticFinding, ...],
    flags: list[str],
    exit_code: int,
    counts: tuple[int, int, int],
) -> None:
    monkeypatch.setattr(sys, "argv", ["ser", "doctor", "--json", *flags])

    def _run_diagnostics(**_kwargs: object) -> DiagnosticReport:
        print("A dependency wrote to stdout")
        return DiagnosticReport(findings=findings)

    monkeypatch.setattr(
        "ser._internal.diagnostics.command.run_doctor_diagnostics",
        _run_diagnostics,
    )

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == exit_code
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is (exit_code == 0)
    assert payload == {
        "ok": exit_code == 0,
        "ser_version": __version__,
        "findings": [
            {"code": finding.code, "severity": finding.severity, "message": finding.message}
            for finding in findings
        ],
        "summary": dict(zip(("info", "warning", "error"), counts, strict=True)),
    }


@pytest.mark.parametrize("fmt", ["json", "text"])
def test_doctor_json_and_format_are_mutually_exclusive(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fmt: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["ser", "doctor", "--json", "--format", fmt])

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not allowed with argument" in captured.err


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        ({"torch", "transformers", "onnxruntime"}, ("available", "available", "available")),
        (
            set(),
            ("missing torch, transformers", "missing torch, transformers", "missing onnxruntime"),
        ),
        ({"torch", "onnxruntime"}, ("missing transformers", "missing transformers", "available")),
        ({"transformers"}, ("missing torch", "missing torch", "missing onnxruntime")),
    ],
)
@pytest.mark.parametrize("blocking", [False, True])
def test_doctor_json_reports_optional_profile_runtimes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    installed: set[str],
    expected: tuple[str, str, str],
    blocking: bool,
) -> None:
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: ModuleSpec(name, loader=None) if name in installed else None,
    )
    monkeypatch.setattr(service, "_run_checks", lambda **kwargs: [_ERROR] if blocking else [])
    monkeypatch.setattr(service, "_check_complete_training_readiness", lambda **kwargs: ())

    exit_code = run_doctor_command(["--json", "--strict"], settings=config_module.reload_settings())

    assert exit_code == (2 if blocking else 0)
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"ok", "ser_version", "findings", "summary"}
    assert payload["ok"] is not blocking
    assert payload["summary"] == {"info": 3, "warning": 0, "error": int(blocking)}
    assert payload["findings"][int(blocking) :] == [
        {
            "code": f"optional_profile_runtime_{profile.replace('-', '_')}",
            "severity": "info",
            "message": f"{profile} runtime dependencies: {status}.",
        }
        for profile, status in zip(("medium", "accurate", "medium-onnx"), expected, strict=True)
    ]


def test_doctor_text_reports_optional_profile_runtimes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(service, "_run_checks", lambda **kwargs: [])
    monkeypatch.setattr(service, "_check_complete_training_readiness", lambda **kwargs: ())

    assert run_doctor_command([], settings=config_module.reload_settings()) == 0
    output = capsys.readouterr().out
    for profile in ("medium", "accurate", "medium-onnx"):
        assert f"{profile} runtime dependencies: missing" in output


@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_api_import_and_doctor_do_not_load_optional_runtimes(profile: str) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

import ser.api

heavy_modules = {"torch", "transformers", "onnxruntime"}
assert not heavy_modules.intersection(sys.modules)
from ser.__main__ import main

sys.argv = ["ser", "doctor", "--json", "--profile", sys.argv[1]]
try:
    main()
except SystemExit as exc:
    assert exc.code in (0, 2)
assert not heavy_modules.intersection(sys.modules), heavy_modules.intersection(sys.modules)
""",
            profile,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("profile", ["medium", "accurate"])
def test_doctor_json_fails_when_selected_training_backend_smoke_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    profile: str,
) -> None:
    inventory = _inventory(tmp_path)

    def fail_smoke(**_kwargs: object) -> None:
        raise ImportError("Selected training backend failed to load.")

    monkeypatch.setattr(service, "_run_checks", lambda **kwargs: [])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: ModuleSpec(name, loader=None))
    monkeypatch.setattr(
        "ser._internal.data.data_loader.load_utterances", lambda **kwargs: inventory
    )
    monkeypatch.setattr(
        "ser._internal.models.training_readiness._resource_findings", lambda *args, **kwargs: []
    )
    monkeypatch.setattr(
        "ser._internal.models.training_orchestration.run_selected_backend_smoke", fail_smoke
    )

    exit_code = run_doctor_command(["--json", "--profile", profile], settings=_settings(tmp_path))

    assert exit_code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert {
        "code": "training_readiness_backend_unavailable",
        "severity": "error",
        "message": "Selected training backend failed to load.",
    } in payload["findings"]
