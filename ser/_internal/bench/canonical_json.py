"""Byte-level serialisation shared by every benchmark file (ADR 0003, decision 5).

Two forms exist. A *line* is a JSON Lines record exactly as protocol 5.5 serialises the
split ledger. A *document* is a JSON file: ``json.dumps(obj, ensure_ascii=False,
sort_keys=True, indent=2)`` and one LF, UTF-8 without BOM. Keys are therefore always in
code-point order. Every computed value is a decimal string with exactly six places and
every probability a ``repr(float)`` string; the only JSON floats are pinned settings
copied from an input (``AnalysisConfig`` fields), which ``json`` writes with ``repr``.
Every number written is finite. Arrays keep the order the writer gives them; ADR 0003,
decision 5, fixes that order for every array of every file.
"""

from __future__ import annotations

from fractions import Fraction

from ser._internal.bench.errors import NOT_IMPLEMENTED

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]


def dumps_line(obj: object) -> bytes:
    """``json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))``, UTF-8, LF."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def dumps_lines(objs: object) -> bytes:
    """Concatenation of ``dumps_line`` over an iterable already in its file's order."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def dumps_document(obj: object) -> bytes:
    """Sorted keys, two-space indent, ``ensure_ascii=False``, one trailing LF, UTF-8."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def sha256_hex(data: bytes) -> str:
    """Lowercase hexadecimal SHA-256 of ``data``."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def format_decimal(value: Fraction) -> str:
    """Exact rational to a decimal string, rounded once half to even to six places.

    Always six fractional digits and a leading ``0``; a value that rounds to zero is
    ``"0.000000"`` (never ``"-0.000000"``); negative values keep their ``-``.
    Examples: ``Fraction(25, 36)`` gives ``"0.694444"``, ``Fraction(1, 19)`` gives
    ``"0.052632"``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def round_half_even(value: Fraction) -> Fraction:
    """``value`` rounded half to even to six places, still exact (protocol 10.4)."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def format_probability(value: float) -> str:
    """``repr(float(value))``: the shortest string that reads back to the same double.

    Raises:
        ValueError: ``value`` is not finite (the row is archived as ``non_finite``).
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def parse_probability(text: str) -> Fraction:
    """``Fraction(text)``, the exact value of the decimal string; never ``Fraction(float)``.

    ``parse_probability("0.6") * 10 == 6``, which puts a confidence of 0.6 in bin 7.

    Raises:
        ValueError: ``text`` is not a finite decimal literal.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def check_probability_text(text: str) -> None:
    """``text`` is the canonical ``repr`` of a finite binary64: ``repr(float(text)) == text``.

    A separate validation step on archived probabilities; scoring still reads the exact
    decimal with ``parse_probability``. ``"0.1"`` and ``"1e-05"`` pass; ``"00.10"``,
    ``"0.10"``, ``"1E-05"`` and ``"nan"`` are refused.

    Raises:
        ValueError: ``text`` is not such a repr.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def loads_strict(data: bytes) -> JsonValue:
    """Parses one UTF-8 JSON text strictly, the only way the harness reads JSON input.

    Refused: a BOM, invalid UTF-8, a duplicate key in any object, the constants
    ``NaN``, ``Infinity`` and ``-Infinity``, and a number literal whose float value is
    not finite (such as ``1e999``).

    Raises:
        ValueError: Any of the above, or malformed JSON.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "JsonValue",
    "check_probability_text",
    "dumps_document",
    "dumps_line",
    "dumps_lines",
    "format_decimal",
    "format_probability",
    "loads_strict",
    "parse_probability",
    "round_half_even",
    "sha256_hex",
]
