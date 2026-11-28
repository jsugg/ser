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

import hashlib
import json
import math
import re
from collections.abc import Iterable
from fractions import Fraction
from typing import Final, cast

_SCALE: Final = 10**6
_BOM: Final = b"\xef\xbb\xbf"
_SURROGATE: Final = re.compile("[\ud800-\udfff]")
_DECIMAL_LITERAL: Final = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]


def dumps_line(obj: object) -> bytes:
    """``json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))``, UTF-8, LF."""
    text = json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return (text + "\n").encode("utf-8")


def dumps_lines(objs: object) -> bytes:
    """Concatenation of ``dumps_line`` over an iterable already in its file's order."""
    return b"".join(dumps_line(obj) for obj in cast(Iterable[object], objs))


def dumps_document(obj: object) -> bytes:
    """Sorted keys, two-space indent, ``ensure_ascii=False``, one trailing LF, UTF-8."""
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    return (text + "\n").encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Lowercase hexadecimal SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def format_decimal(value: Fraction) -> str:
    """Exact rational to a decimal string, rounded once half to even to six places.

    Always six fractional digits and a leading ``0``; a value that rounds to zero is
    ``"0.000000"`` (never ``"-0.000000"``); negative values keep their ``-``.
    Examples: ``Fraction(25, 36)`` gives ``"0.694444"``, ``Fraction(1, 19)`` gives
    ``"0.052632"``.
    """
    scaled = round(value * _SCALE)
    sign = "-" if scaled < 0 else ""
    whole, fraction = divmod(abs(scaled), _SCALE)
    return f"{sign}{whole}.{fraction:06d}"


def round_half_even(value: Fraction) -> Fraction:
    """``value`` rounded half to even to six places, still exact (protocol 10.4)."""
    return Fraction(round(value * _SCALE), _SCALE)


def format_probability(value: float) -> str:
    """``repr(float(value))``: the shortest string that reads back to the same double.

    Raises:
        ValueError: ``value`` is not finite (the row is archived as ``non_finite``).
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("probability is not finite")
    return repr(number)


def parse_probability(text: str) -> Fraction:
    """``Fraction(text)``, the exact value of the decimal string; never ``Fraction(float)``.

    ``parse_probability("0.6") * 10 == 6``, which puts a confidence of 0.6 in bin 7.

    Raises:
        ValueError: ``text`` is not a finite decimal literal.
    """
    if _DECIMAL_LITERAL.fullmatch(text) is None:
        raise ValueError("probability is not a finite decimal literal")
    return Fraction(text)


def check_probability_text(text: str) -> None:
    """``text`` is the canonical ``repr`` of a finite binary64: ``repr(float(text)) == text``.

    A separate validation step on archived probabilities; scoring still reads the exact
    decimal with ``parse_probability``. ``"0.1"`` and ``"1e-05"`` pass; ``"00.10"``,
    ``"0.10"``, ``"1E-05"`` and ``"nan"`` are refused.

    Raises:
        ValueError: ``text`` is not such a repr.
    """
    if _DECIMAL_LITERAL.fullmatch(text) is None:
        raise ValueError("probability is not a finite decimal literal")
    number = float(text)
    if not math.isfinite(number) or repr(number) != text:
        raise ValueError("probability is not the canonical repr of a finite double")


class InexactFloat(float):
    """A float read from a number token whose exact decimal value it does not have.

    ``token`` is the token as written, for example ``1.00000000000000001`` (read as 1.0).
    """

    __slots__ = ("token",)
    token: str


def loads_strict(data: bytes, *, mark_inexact: bool = False) -> JsonValue:
    """Parses one UTF-8 JSON text strictly, the only way the harness reads JSON input.

    Refused: a BOM, invalid UTF-8, a duplicate key in any object, the constants
    ``NaN``, ``Infinity`` and ``-Infinity``, and a number literal whose float value is
    not finite (such as ``1e999``), and a string or key holding a lone surrogate
    (an escape such as ``\\ud800`` that is not half of a pair), which is not Unicode text.

    With ``mark_inexact``, a token with a fraction or an exponent whose decimal value
    differs from that of the float's shortest round-trip ``repr`` is read as an
    ``InexactFloat``, so a caller can refuse a number that only rounds to a value.
    The test compares the significant digits and decimal exponents of the token and of
    that ``repr``, so no value is built from the token's exponent. An integer token of
    more than 4300 digits, and nesting deeper than the interpreter can parse, are refused.

    Raises:
        ValueError: Any of the above, or malformed JSON.
    """
    if data.startswith(_BOM):
        raise ValueError("JSON input starts with a byte order mark")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("JSON input is not valid UTF-8") from None
    try:
        value = cast(
            JsonValue,
            json.loads(
                text,
                object_pairs_hook=_unique_object,
                parse_constant=_refuse_constant,
                parse_float=_marked_float if mark_inexact else _finite_float,
                parse_int=_integer,
            ),
        )
    except RecursionError:
        raise ValueError("JSON input is nested too deeply") from None
    _refuse_surrogates(value)
    return value


def _refuse_surrogates(value: JsonValue) -> None:
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(cast(dict[str, object], item))
            pending.extend(cast(dict[str, object], item).values())
        elif isinstance(item, list):
            pending.extend(cast(list[object], item))
        elif isinstance(item, str) and _SURROGATE.search(item):
            raise ValueError("JSON string is not Unicode text (lone surrogate)")


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON object has a duplicate key")
        result[key] = value
    return result


def _refuse_constant(name: str) -> JsonValue:
    raise ValueError(f"JSON constant {name} is not allowed")


def _finite_float(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("JSON number is not finite")
    return number


def _integer(text: str) -> int:
    if len(text) - text.startswith("-") > _MAX_INTEGER_DIGITS:
        raise ValueError("JSON integer has too many digits")
    return int(text)


_NUMBER: Final = re.compile(r"-?([0-9]+)(?:\.([0-9]+))?(?:[eE]([+-]?)([0-9]+))?")
_EXPONENT_DIGITS: Final = 20
"""An exponent with more significant digits than this puts a nonzero token's value far
outside binary64 whatever its coefficient, which a file within the read budget cannot
offset."""
_MAX_INTEGER_DIGITS: Final = 4300
"""The longest integer token read; longer is refused whatever the interpreter allows."""


def _decimal_parts(text: str) -> tuple[str, int] | None | bool:
    """``(digits, exponent)`` with ``value == ±int(digits) * 10**exponent`` and no
    trailing zero in ``digits``; ``None`` for a zero; ``False`` for a nonzero value whose
    exponent is too large to compare. No value is built from the token's exponent."""
    match = _NUMBER.fullmatch(text)
    if match is None:
        raise ValueError("JSON number is malformed")
    whole, fraction, sign, exponent = match.groups(default="")
    digits = (whole + fraction).lstrip("0")
    if not digits:
        return None
    significant = exponent.lstrip("0")
    if len(significant) > _EXPONENT_DIGITS:
        return False
    stripped = digits.rstrip("0")
    power = int(significant or "0") * (-1 if sign == "-" else 1)
    return stripped, power - len(fraction) + len(digits) - len(stripped)


def _marked_float(text: str) -> float:
    number = _finite_float(text)
    parts = _decimal_parts(text)
    if parts is None or parts == _decimal_parts(repr(number)):
        return number
    marked = InexactFloat(number)
    marked.token = text
    return marked


__all__ = [
    "InexactFloat",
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
