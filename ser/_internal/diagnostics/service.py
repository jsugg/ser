"""Diagnostics service for startup preflight and doctor command workflows."""

from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Literal, cast

from ser._internal.config.bootstrap import resolve_profile_transcription_config
from ser._internal.data.dataset_prepare import collect_dataset_registry_health_issues
from ser._internal.runtime.registry import resolve_runtime_capability
from ser._internal.transcript.backends import (
    BackendRuntimeRequest,
    CompatibilityIssueImpact,
    resolve_transcription_backend_adapter,
)
from ser._internal.transcript.backends.dependencies import missing_transcription_dependencies
from ser._internal.transcript.runtime_policy import (
    DEFAULT_MPS_LOW_MEMORY_THRESHOLD_GB,
    resolve_transcription_runtime_policy,
)
from ser._internal.utils.logger import get_logger
from ser._internal.utils.torch_inference import normalize_torch_device_selector
from ser._internal.utils.transcription_compat import (
    FASTER_WHISPER_OPENMP_CONFLICT_ISSUE_CODE,
    resolve_transcription_compatibility_lane,
)
from ser.config import AppConfig
from ser.diagnostics.domain import (
    DiagnosticFinding,
    DiagnosticReport,
    DiagnosticSeverity,
    PreflightMode,
)
from ser.profiles import ProfileName, get_profile_catalog, resolve_profile_name

logger: logging.Logger = get_logger(__name__)
_SUPPORTED_PREFLIGHT_MODES: frozenset[str] = frozenset({"off", "warn", "strict"})
# The analysis worker compiles these at every start unless the installer wrote their bytecode,
# because it writes none itself (ADR 0001, D14).
_BYTECODE_PACKAGES: tuple[str, ...] = ("librosa", "numba")


def parse_preflight_mode(raw_mode: str) -> PreflightMode:
    """Parses one user-facing preflight mode string."""
    normalized = raw_mode.strip().lower()
    if normalized in _SUPPORTED_PREFLIGHT_MODES:
        return cast(PreflightMode, normalized)
    return "warn"


def apply_profile_override_for_diagnostics(
    settings: AppConfig,
    *,
    profile: ProfileName | None,
) -> AppConfig:
    """Returns settings with runtime profile flags overridden for diagnostics only."""
    if profile is None:
        return settings
    runtime_flags = replace(
        settings.runtime_flags,
        profile_pipeline=True,
        medium_profile=profile == "medium",
        accurate_profile=profile == "accurate",
        accurate_research_profile=profile == "accurate-research",
        restricted_backends=bool(settings.runtime_flags.restricted_backends),
    )
    return replace(settings, runtime_flags=runtime_flags)


def _run_startup_preflight(
    *,
    settings: AppConfig,
    include_transcription_checks: bool,
    include_dataset_registry_checks: bool = False,
    include_training_readiness: bool = False,
) -> DiagnosticReport:
    """Runs one fast startup preflight report for command execution gating."""
    started_at = time.perf_counter()
    logger.info(
        "PREFLIGHT_START include_transcription=%s include_registry=%s "
        "include_training_readiness=%s",
        include_transcription_checks,
        include_dataset_registry_checks,
        include_training_readiness,
    )
    try:
        findings = _run_checks(
            settings=settings,
            include_transcription_checks=include_transcription_checks,
            include_noise_findings=False,
            include_lane_info=False,
            include_dataset_registry_checks=include_dataset_registry_checks,
        )
        if include_training_readiness:
            findings.extend(_check_complete_training_readiness(settings=settings))
    except Exception:
        logger.exception(
            "PREFLIGHT_DONE status=FAIL elapsed=%.1fs",
            time.perf_counter() - started_at,
        )
        raise
    status = (
        "FAIL" if any(finding.blocking for finding in findings) else "WARN" if findings else "PASS"
    )
    logger.info(
        "PREFLIGHT_DONE status=%s findings=%d elapsed=%.1fs",
        status,
        len(findings),
        time.perf_counter() - started_at,
    )
    return DiagnosticReport(findings=tuple(findings))


def run_doctor_diagnostics(
    *,
    settings: AppConfig,
    include_transcription_checks: bool,
    include_noise_findings: bool,
    include_training_readiness: bool = False,
) -> DiagnosticReport:
    """Runs one comprehensive diagnostics report for interactive troubleshooting."""
    findings = _run_checks(
        settings=settings,
        include_transcription_checks=include_transcription_checks,
        include_noise_findings=include_noise_findings,
        include_lane_info=True,
        include_dataset_registry_checks=True,
        probe_runtime=False,
    )
    findings.extend(_check_optional_profile_runtimes())
    findings.extend(_check_installed_bytecode())
    if include_training_readiness:
        findings.extend(_check_complete_training_readiness(settings=settings, probe_runtime=False))
    return DiagnosticReport(findings=tuple(findings))


def _check_optional_profile_runtimes() -> list[DiagnosticFinding]:
    catalog = get_profile_catalog()
    requirements = {
        "medium": catalog["medium"].required_modules,
        "accurate": catalog["accurate"].required_modules,
        "medium-onnx": ("onnxruntime",),
    }
    missing_modules = {
        name
        for name in {module for modules in requirements.values() for module in modules}
        if importlib.util.find_spec(name) is None
    }
    findings: list[DiagnosticFinding] = []
    for profile, modules in requirements.items():
        missing = [name for name in modules if name in missing_modules]
        status = f"missing {', '.join(missing)}" if missing else "available"
        findings.append(
            DiagnosticFinding(
                code=f"optional_profile_runtime_{profile.replace('-', '_')}",
                severity="info",
                message=f"{profile} runtime dependencies: {status}.",
            )
        )
    return findings


def _has_current_bytecode(source: Path) -> bool:
    try:
        header = Path(importlib.util.cache_from_source(str(source))).read_bytes()[:16]
        if len(header) < 16 or header[:4] != importlib.util.MAGIC_NUMBER:
            return False
        if int.from_bytes(header[4:8], "little") & 1:
            return header[8:16] == importlib.util.source_hash(source.read_bytes())
        info = source.stat()
    except OSError:
        return False
    return (
        int.from_bytes(header[8:12], "little") == int(info.st_mtime) & 0xFFFFFFFF
        and int.from_bytes(header[12:16], "little") == info.st_size & 0xFFFFFFFF
    )


def _check_installed_bytecode() -> tuple[DiagnosticFinding, ...]:
    """Checks bytecode for the top-level files of installed numerical packages."""
    missing: list[str] = []
    for name in _BYTECODE_PACKAGES:
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            continue
        sources = [
            source
            for location in spec.submodule_search_locations
            for source in Path(location).glob("*.py")
            if source.is_file()
        ]
        if any(not _has_current_bytecode(source) for source in sources):
            missing.append(name)
    if not missing:
        return ()
    return (
        DiagnosticFinding(
            code="environment_bytecode_missing",
            severity="warning",
            message=(
                "slower start: install with compiled bytecode; the analysis worker compiles"
                f" {', '.join(missing)} from source at every start."
            ),
            remediation=(
                "Reinstall with `pip install`, or with uv's `--compile-bytecode` option.",
            ),
        ),
    )


def _check_complete_training_readiness(
    *, settings: AppConfig, probe_runtime: bool = True
) -> tuple[DiagnosticFinding, ...]:
    """Runs the same bounded checker/backend smoke used by every training entrypoint."""
    from ser._internal.data.data_loader import load_utterances
    from ser._internal.models.training_orchestration import (
        ensure_entrypoint_readiness,
        training_operation_active,
        training_operation_scope,
    )
    from ser._internal.models.training_readiness import (
        FailureSeverity,
        ReadinessReport,
        TrainingMode,
        TrainingOperation,
        TrainingReadinessError,
    )

    def _run() -> ReadinessReport:
        try:
            report, _ = ensure_entrypoint_readiness(
                settings=settings,
                include_backend_smoke=probe_runtime or resolve_profile_name(settings) == "fast",
                load_utterances=lambda: load_utterances(
                    settings=settings,
                    allow_prepare=False,
                ),
            )
        except TrainingReadinessError as error:
            return error.report
        return report

    if training_operation_active():
        report = _run()
    else:
        with training_operation_scope(TrainingOperation(mode=TrainingMode.DRY_RUN)):
            report = _run()
    severity_map: dict[FailureSeverity, DiagnosticSeverity] = {
        FailureSeverity.DEBUG: "info",
        FailureSeverity.INFO: "info",
        FailureSeverity.WARNING: "warning",
        FailureSeverity.ERROR: "error",
    }
    return tuple(
        DiagnosticFinding(
            code=f"training_readiness_{finding.reason_code.value}",
            severity=severity_map[finding.severity],
            message=finding.message,
            blocking=finding.blocking,
        )
        for finding in report.findings
    )


def should_fail_preflight(*, report: DiagnosticReport, mode: PreflightMode) -> bool:
    """Returns whether one startup preflight report should block command execution."""
    if mode == "off":
        return False
    if report.has_blocking_findings:
        return True
    return mode == "strict" and report.has_warning_or_higher


def format_report_text(report: DiagnosticReport) -> str:
    """Formats one diagnostic report into human-readable CLI text."""
    counts = report.counts_by_severity()
    lines: list[str] = [
        "SER diagnostics report",
        (f"summary: info={counts['info']} warning={counts['warning']} error={counts['error']}"),
    ]
    if not report.findings:
        lines.append("status: ok (no findings)")
        return "\n".join(lines)
    for finding in report.findings:
        level = finding.severity.upper()
        status_label = (
            " blocking"
            if finding.blocking
            else (
                " advisory"
                if finding.severity == "warning"
                else (" informational" if finding.severity == "info" else "")
            )
        )
        lines.append(f"[{level}] {finding.code}:{status_label} {finding.message}")
        for remediation in finding.remediation:
            lines.append(f"  remediation: {remediation}")
    return "\n".join(lines)


def format_report_brief(
    report: DiagnosticReport,
    *,
    max_findings: int = 3,
    max_message_chars: int = 180,
) -> str:
    """Formats one compact report variant for startup log hygiene."""
    counts = report.counts_by_severity()
    lines: list[str] = [
        "SER diagnostics preflight summary",
        (f"summary: info={counts['info']} warning={counts['warning']} error={counts['error']}"),
    ]
    if not report.findings:
        lines.append("status: ok (no findings)")
        return "\n".join(lines)
    for finding in report.findings[:max_findings]:
        status_label = (
            "blocking"
            if finding.blocking
            else ("advisory" if finding.severity == "warning" else "info")
        )
        lines.append(
            f"[{finding.severity.upper()}] {finding.code} ({status_label}): "
            f"{_condense_message(finding.message, max_chars=max_message_chars)}"
        )
    omitted_count = len(report.findings) - max_findings
    if omitted_count > 0:
        lines.append(f"... {omitted_count} additional finding(s) omitted.")
    return "\n".join(lines)


def format_startup_preflight_one_liner(
    report: DiagnosticReport,
    *,
    doctor_command: str,
) -> str:
    """Formats one single-line preflight summary for concise startup logging."""
    if not report.findings:
        return "Startup preflight: no findings."
    dependency_finding = next(
        (
            finding
            for finding in report.findings
            if finding.blocking
            and (
                finding.code.startswith("transcription_functional_missing_dependency_")
                or finding.code == "runtime_capability_unavailable"
            )
        ),
        None,
    )
    primary = dependency_finding or report.findings[0]
    additional = len(report.findings) - 1
    additional_suffix = f" (+{additional} more)" if additional > 0 else ""
    if primary.blocking or report.has_error:
        detail = f"{primary.message} " if dependency_finding is not None else ""
        return (
            f"Startup preflight blocking issue [{primary.code}]{additional_suffix}. "
            f"{detail}Execution halted. Run `{doctor_command}` for full details."
        )
    return (
        f"Startup preflight advisory [{primary.code}]{additional_suffix}. "
        f"Runtime will continue. Run `{doctor_command}` for full details."
    )


def format_report_json(report: DiagnosticReport) -> str:
    """Formats one diagnostic report as stable JSON output."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True)


def _run_checks(
    *,
    settings: AppConfig,
    include_transcription_checks: bool,
    include_noise_findings: bool,
    include_lane_info: bool,
    include_dataset_registry_checks: bool = False,
    probe_runtime: bool = True,
) -> list[DiagnosticFinding]:
    """Runs one deterministic diagnostics check suite."""
    findings: list[DiagnosticFinding] = []
    if include_lane_info:
        lane = resolve_transcription_compatibility_lane()
        findings.append(
            DiagnosticFinding(
                code="environment_transcription_lane",
                severity="info",
                message=f"Resolved transcription compatibility lane: {lane}.",
            )
        )
    findings.extend(_check_runtime_capability(settings))
    if include_transcription_checks:
        findings.extend(_check_ffmpeg_binary())
        findings.extend(
            _check_transcription_backend_compatibility(
                settings=settings,
                include_noise_findings=include_noise_findings,
                probe_runtime=probe_runtime,
            )
        )
    if include_dataset_registry_checks:
        findings.extend(_check_dataset_registry_health(settings=settings))
    return findings


def _check_runtime_capability(settings: AppConfig) -> tuple[DiagnosticFinding, ...]:
    """Validates runtime profile dependency availability for selected profile."""
    known_backend_ids: frozenset[str] = frozenset(
        {"handcrafted", *(entry.backend_id for entry in get_profile_catalog().values())}
    )
    capability = resolve_runtime_capability(
        settings,
        available_backend_hooks=known_backend_ids,
    )
    if capability.available:
        return ()
    return (
        DiagnosticFinding(
            code="runtime_capability_unavailable",
            severity="error",
            message=capability.message or "Selected runtime profile capability is unavailable.",
            blocking=True,
        ),
    )


def _check_ffmpeg_binary() -> tuple[DiagnosticFinding, ...]:
    """Ensures one ffmpeg executable is available on PATH for transcription workflows."""
    if shutil.which("ffmpeg") is not None:
        return ()
    return (
        DiagnosticFinding(
            code="ffmpeg_binary_missing",
            severity="error",
            message=(
                "ffmpeg executable was not found on PATH; transcription workflows require ffmpeg."
            ),
            remediation=("Install ffmpeg and rerun diagnostics (`brew install ffmpeg` on macOS).",),
            blocking=True,
        ),
    )


def _check_transcription_backend_compatibility(
    *,
    settings: AppConfig,
    include_noise_findings: bool,
    probe_runtime: bool,
) -> tuple[DiagnosticFinding, ...]:
    """Collects transcription backend compatibility findings for active profile."""
    profile_name = resolve_profile_name(settings)
    backend_id, model_name, use_demucs, use_vad = resolve_profile_transcription_config(profile_name)
    missing = missing_transcription_dependencies(backend_id, use_demucs=use_demucs)
    if missing is not None:
        return (
            DiagnosticFinding(
                code=f"transcription_functional_missing_dependency_{backend_id}",
                severity="error",
                message=missing,
                blocking=True,
            ),
        )
    torch_runtime = settings.torch_runtime
    requested_device = torch_runtime.device if isinstance(torch_runtime.device, str) else "cpu"
    requested_dtype = torch_runtime.dtype if isinstance(torch_runtime.dtype, str) else "auto"
    runtime_request = BackendRuntimeRequest(
        model_name=model_name,
        use_demucs=use_demucs,
        use_vad=use_vad,
        probe_runtime=probe_runtime,
    )
    if probe_runtime:
        requested_threshold = settings.transcription.mps_low_memory_threshold_gb
        runtime_policy = resolve_transcription_runtime_policy(
            backend_id=backend_id,
            requested_device=requested_device,
            requested_dtype=requested_dtype,
            mps_low_memory_threshold_gb=(
                requested_threshold
                if (
                    isinstance(requested_threshold, int | float)
                    and not isinstance(requested_threshold, bool)
                )
                else DEFAULT_MPS_LOW_MEMORY_THRESHOLD_GB
            ),
        )
        runtime_request = replace(
            runtime_request,
            device_spec=runtime_policy.device_spec,
            device_type=runtime_policy.device_type,
            precision_candidates=runtime_policy.precision_candidates,
            memory_tier=runtime_policy.memory_tier,
        )
    else:
        device = normalize_torch_device_selector(requested_device)
        if device is not None and device != "auto":
            runtime_request = replace(
                runtime_request, device_spec=device, device_type=device.split(":", 1)[0]
            )
    adapter = resolve_transcription_backend_adapter(backend_id)
    report = adapter.check_compatibility(
        runtime_request=runtime_request,
        settings=settings,
    )
    findings: list[DiagnosticFinding] = []
    for issue in report.functional_issues:
        if _is_advisory_faster_whisper_openmp_conflict(
            backend_id=backend_id,
            issue_code=issue.code,
        ):
            findings.append(
                DiagnosticFinding(
                    code=f"transcription_operational_{issue.code}",
                    severity="info",
                    message=issue.message,
                )
            )
            continue
        findings.append(
            DiagnosticFinding(
                code=f"transcription_functional_{issue.code}",
                severity="error",
                message=issue.message,
                blocking=True,
            )
        )
    for issue in report.operational_issues:
        findings.append(
            DiagnosticFinding(
                code=f"transcription_operational_{issue.code}",
                severity=_resolve_operational_issue_severity(issue.impact),
                message=issue.message,
            )
        )
    if include_noise_findings:
        for issue in report.noise_issues:
            findings.append(
                DiagnosticFinding(
                    code=f"transcription_noise_{issue.code}",
                    severity="info",
                    message=issue.message,
                )
            )
    return tuple(findings)


def _is_advisory_faster_whisper_openmp_conflict(
    *,
    backend_id: str,
    issue_code: str,
) -> bool:
    """Returns whether one faster-whisper OpenMP conflict is non-blocking in CLI runtime."""
    return (
        backend_id == "faster_whisper" and issue_code == FASTER_WHISPER_OPENMP_CONFLICT_ISSUE_CODE
    )


def _resolve_operational_issue_severity(
    issue_impact: CompatibilityIssueImpact,
) -> Literal["info", "warning"]:
    """Maps one operational compatibility impact to diagnostics severity."""
    if issue_impact == "informational":
        return "info"
    return "warning"


def _condense_message(message: str, *, max_chars: int) -> str:
    """Returns one single-line message summary bounded by max chars."""
    normalized = " ".join(message.split())
    if len(normalized) <= max_chars:
        return normalized
    return f"{normalized[: max_chars - 3].rstrip()}..."


def _check_dataset_registry_health(
    *,
    settings: AppConfig,
) -> tuple[DiagnosticFinding, ...]:
    """Collects dataset registry consistency findings for diagnostics."""

    issues = collect_dataset_registry_health_issues(settings=settings)
    return tuple(
        DiagnosticFinding(
            code=f"dataset_registry_{issue.code}",
            severity="error",
            message=f"[{issue.dataset_id}] {issue.message}",
        )
        for issue in issues
    )
