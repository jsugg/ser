"""Command line of ``ser bench`` (ADR 0002, decision 4).

Exit status 0 on success, 1 when the command could not do its job (one stderr line
``ser-bench: error: <code>``, nothing on stdout), 2 when the leakage audit failed (the
audit block on stdout, nothing on stderr). argparse's own exit status 2 is never used.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import TextIO

from ser._internal.bench.errors import NOT_IMPLEMENTED


def build_parser() -> argparse.ArgumentParser:
    """``ser bench {audit,run,replay,compare,select}`` with the flags of decision 4."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def run_bench_command(argv: Sequence[str], *, stdout: TextIO, stderr: TextIO) -> int:
    """Runs one ``ser bench`` subcommand; ``argv`` excludes ``ser bench`` itself."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["build_parser", "run_bench_command"]
