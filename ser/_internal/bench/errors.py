"""Exception family of the benchmark harness (ADR 0003, decision 8).

Every error carries a stable ``code``. The command line prints it as the single
stderr line ``ser-bench: error: <code>``; messages are for programmatic callers.
Codes and messages never contain a path, a user name or audio content, and errors
are raised ``from None``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from ser._internal.bench.audit import AuditResult

NOT_IMPLEMENTED: Final = "pending implementation (docs/adr/0003-benchmark-harness.md)"

type BenchErrorCode = Literal[
    "analysis_failed",
    "audio_identity_mismatch",
    "audit_failed",
    "bundle_audio_changed",
    "bundle_audio_missing",
    "bundle_invalid",
    "bundle_unreadable",
    "comparator_invalid",
    "cost_evidence_invalid",
    "environment_mismatch",
    "history_incomplete",
    "late_designation",
    "model_card_invalid",
    "model_card_required",
    "model_load_failed",
    "model_mismatch",
    "model_reading_policy",
    "native_probe_inconclusive",
    "native_rate_unsupported",
    "output_exists",
    "output_unwritable",
    "own_recordings_invalid",
    "plan_invalid",
    "plan_mismatch",
    "plan_uncommitted",
    "protocol_mismatch",
    "run_invalid",
    "run_log_invalid",
    "run_not_logged",
    "usage",
]


type BundleCheck = Literal["files", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9"]
"""The load check of ADR 0003, decision 1, that refused a bundle."""


class BenchError(Exception):
    """Base class of every harness error."""

    def __init__(self, code: BenchErrorCode, message: str = "") -> None:
        super().__init__(message or code)
        self.code: BenchErrorCode = code


class BenchUsageError(BenchError):
    """Malformed command line; argparse's own exit status 2 is never used."""

    def __init__(self, message: str = "") -> None:
        super().__init__("usage", message)


class OutputExistsError(BenchError):
    """``--out`` or its staging directory already exists; nothing was touched."""

    def __init__(self) -> None:
        super().__init__("output_exists")


class BundleError(BenchError):
    """The bundle cannot be read or breaks ``ser.bench.bundle/v1`` (load checks L1 to L9).

    ``check`` names the failed check of ADR 0003, decision 1; the command line prints
    only ``code``.
    """

    def __init__(self, code: BenchErrorCode, check: BundleCheck, message: str = "") -> None:
        super().__init__(code, message)
        self.check: BundleCheck = check


class ModelCardError(BenchError):
    """A model or comparator card is missing, invalid, or disagrees with its artifact."""


class PlanError(BenchError):
    """The selection plan, run log, own-recordings status or cost evidence is invalid or stale."""


class EnvironmentMismatchError(BenchError):
    """The installed decoder or resampler differs from what the bundle pins."""

    def __init__(self) -> None:
        super().__init__("environment_mismatch")


class AudioIdentityError(BenchError):
    """A scored row's audio hashes differently from its ledger ``audio_sha256``."""

    def __init__(self) -> None:
        super().__init__("audio_identity_mismatch")


class RunIntegrityError(BenchError):
    """A run directory being replayed or compared has an input whose digest differs."""

    def __init__(self) -> None:
        super().__init__("run_invalid")


class AuditFailedError(BenchError):
    """Checks A1 to A5 failed: the command prints the audit and exits with status 2."""

    def __init__(self, audit: AuditResult) -> None:
        super().__init__("audit_failed")
        self.audit = audit


__all__ = [
    "AuditFailedError",
    "AudioIdentityError",
    "BenchError",
    "BenchErrorCode",
    "BenchUsageError",
    "BundleCheck",
    "BundleError",
    "EnvironmentMismatchError",
    "ModelCardError",
    "NOT_IMPLEMENTED",
    "OutputExistsError",
    "PlanError",
    "RunIntegrityError",
]
