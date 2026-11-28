"""Markdown rendering of a report: a pure function of the parsed ``report.json``.

The layout is fixed in ADR 0002, decision 6, and pinned by a golden file. It uses only
values present in the report, never recomputes one, writes a null as ``—``, and ends
with one LF.
"""

from __future__ import annotations

from ser._internal.bench.contracts import Report
from ser._internal.bench.errors import NOT_IMPLEMENTED


def render_markdown(report: Report) -> str:
    """The report as Markdown, LF line endings, no trailing spaces.

    Every string taken from the report passes ``escape_cell`` before it is written.
    The ``### fast@16k on the reference labels`` table of ``## Acceptance`` appears only
    when some language has ``comparator_datasets``; every other heading always appears,
    and an empty list renders as ``—``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def escape_cell(text: str) -> str:
    r"""``text`` safe inside a table cell or inline code span.

    ``\`` becomes ``\\``, ``|`` becomes ``\|``, a backtick becomes ``\` ``, and every
    control character (U+0000 to U+001F, U+007F) becomes ``\uXXXX`` with four
    lowercase hex digits; nothing else changes. ``escape_cell("a|b") == "a\\|b"``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["escape_cell", "render_markdown"]
