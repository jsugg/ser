"""Markdown rendering of a report: a pure function of the parsed ``report.json``.

The layout is fixed in ADR 0002, decision 6, and pinned by a golden file. It uses only
values present in the report, never recomputes one, writes a null as ``—``, and ends
with one LF.
"""

from __future__ import annotations

from ser._internal.bench.contracts import Report
from ser._internal.bench.errors import NOT_IMPLEMENTED


def render_markdown(report: Report) -> str:
    """The report as Markdown, LF line endings, no trailing spaces."""
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["render_markdown"]
