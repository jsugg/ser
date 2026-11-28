"""Markdown rendering of a report: a pure function of the parsed ``report.json``.

The layout is fixed in ADR 0003, decision 6, and pinned by a golden file. It uses only
values present in the report, never recomputes one, writes a null as ``—``, and ends
with one LF.
"""

from __future__ import annotations

from ser._internal.bench.contracts import Report
from ser._internal.bench.errors import NOT_IMPLEMENTED


def render_markdown(report: Report) -> str:
    """The report as Markdown, LF line endings, no trailing spaces.

    Three contexts, nothing else:

    - ``audit.text`` is written verbatim, unescaped, inside a fenced ```` ```text ````
      block; the report schema admits no backtick in it, so it cannot close the fence;
    - an inline code span holds only a SHA-256 digest, a commit or a
      ``public_label_set_id``, written raw: their schema patterns admit no backtick,
      backslash, ``|`` or control character, and a null there renders as ``—``;
    - every other string from the report is plain text passed through ``escape_cell``.

    The ``### fast@16k on the reference labels`` table of ``## Acceptance`` appears only
    when some language has ``comparator_datasets``; every other heading always appears,
    and an empty list renders as ``—``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def escape_cell(text: str) -> str:
    r"""``text`` safe as plain text inside a table cell or a list item; never in a code span,
    where a backslash escapes nothing.

    ``\`` becomes ``\\``, ``|`` becomes ``\|``, a backtick becomes ``\` ``, and every
    control character (U+0000 to U+001F, U+007F) becomes ``\uXXXX`` with four
    lowercase hex digits; nothing else changes. ``escape_cell("a|b") == "a\\|b"``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["escape_cell", "render_markdown"]
