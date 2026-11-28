"""Command line of ``ser bench`` (ADR 0003, decision 4).

Exit status 0 on success, 1 when the command could not do its job (one stderr line
``ser-bench: error: <code>``, nothing on stdout), 2 when the leakage audit failed (the
audit block on stdout, nothing on stderr). argparse's own exit status 2 is never used.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Final, TextIO

from ser._internal.bench.designation import GitRepository
from ser._internal.bench.errors import NOT_IMPLEMENTED

USAGE: Final = (
    "usage: ser bench audit --bundle DIR\n"
    "       ser bench run --bundle DIR --model CARD [--comparator CARD]"
    " [--selection-plan COMMIT:PATH] [--own-recordings FILE] [--native-archive FILE]"
    " [--attempt ID] --out DIR\n"
    "       ser bench replay --bundle DIR --run DIR --out DIR\n"
    "       ser bench compare --bundle DIR --run-a DIR --run-b DIR"
    " --basis {reference,common} --run-log COMMIT:PATH --out DIR\n"
    "       ser bench select --bundle DIR --plan COMMIT:PATH --cost-evidence FILE"
    " --run-log COMMIT:PATH --run DIR [--run DIR ...] --out DIR\n"
)
"""Printed to stdout by ``--help`` (exit 0) and to stderr before a usage error line."""


def build_parser() -> argparse.ArgumentParser:
    """``ser bench {audit,run,replay,compare,select}`` with the flags of ``USAGE``.

    ``exit_on_error=False`` and ``add_help=False``: the command maps every parse error
    to ``BenchUsageError`` and handles ``--help`` itself. A flag given twice (other
    than ``--run`` of ``select``), an unknown flag, a missing required flag or a stray
    argument is a usage error, and so is a ``COMMIT:PATH`` (``--selection-plan``,
    ``--plan``, ``--run-log``) that ``designation.parse_plan_ref`` refuses, or an
    ``--attempt`` other than exactly 32 lowercase hexadecimal digits (checked with
    ``re.fullmatch``, never a ``$`` anchor, so a trailing newline is refused).
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def run_bench_command(
    argv: Sequence[str],
    *,
    stdout: TextIO,
    stderr: TextIO,
    repository: GitRepository | None = None,
) -> int:
    """Runs one ``ser bench`` subcommand; ``argv`` excludes ``ser bench`` itself.

    ``--help`` anywhere: ``USAGE`` on ``stdout``, status 0, nothing else read. A usage
    error: ``USAGE`` then ``ser-bench: error: usage`` on ``stderr``, status 1. Any other
    ``BenchError``: only ``ser-bench: error: <code>`` on ``stderr``, status 1. ``run``
    writes its audit block and summary to a buffer copied to ``stdout`` only on status
    0 or 2, so a refused run leaves ``stdout`` empty. Refusal precedence is
    ``run_benchmark``'s, with ``usage`` first. ``repository`` is passed to the command
    that reads a plan or a run log (decision 10).
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["USAGE", "build_parser", "run_bench_command"]
