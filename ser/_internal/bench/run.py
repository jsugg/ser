"""``ser bench run``: audit, observe three configurations, score, write a run directory."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

from ser._internal.bench.audit import AuditResult
from ser._internal.bench.contracts import CallOptions, CodeVersion
from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser._internal.bench.observe import Observer, open_observer
from ser._internal.bench.provenance import LoadedModelCard

type ObserverFactory = Callable[[LoadedModelCard, CallOptions], AbstractContextManager[Observer]]


@dataclass(frozen=True, slots=True)
class RunRequest:
    bundle: Path
    model: Path
    comparator: Path
    out: Path
    selection_plan: Path | None
    own_recordings: Path | None


@dataclass(frozen=True, slots=True)
class RunOutcome:
    audit: AuditResult
    report_sha256: str | None
    """``None`` when the audit failed and nothing was observed."""


def code_version() -> CodeVersion:
    """Commit and clean-tree state of the SER source if it is a git checkout, else
    ``commit: null, clean_tree: false``; SER, numpy and Python versions."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def run_benchmark(
    request: RunRequest, *, observer_factory: ObserverFactory = open_observer
) -> RunOutcome:
    """Order: refuse an existing ``out``; load and check the bundle, cards, plan and
    environment; audit; stop if it failed; verify scored audio; observe ``model``,
    ``fast@16k`` and ``fast@native`` row by row, checking each row's 16 kHz hash
    against the ledger; score from the archives exactly as ``replay_run`` does; write.

    Raises:
        BenchError: Any refusal of ADR 0002, decision 4, before ``out`` exists.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["ObserverFactory", "RunOutcome", "RunRequest", "code_version", "run_benchmark"]
