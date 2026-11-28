"""Serialisation rules of ADR 0003, decision 5."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import cast

import pytest
from tests.suites.unit.bench import _toy as toy

from ser._internal.bench.canonical_json import (
    InexactFloat,
    check_probability_text,
    dumps_document,
    dumps_line,
    dumps_lines,
    format_decimal,
    format_probability,
    loads_strict,
    parse_probability,
    round_half_even,
    sha256_hex,
)


def test_a_line_is_the_protocol_5_5_serialisation() -> None:
    assert dumps_line(toy.ledger_entries()[0]) == toy.FIRST_LEDGER_LINE.encode()
    assert dumps_line({"b": "é", "a": None}) == '{"a":null,"b":"é"}\n'.encode()


def test_lines_concatenate_without_separator() -> None:
    entries = toy.ledger_entries()[:2]
    assert dumps_lines(entries) == dumps_line(entries[0]) + dumps_line(entries[1])


def test_a_document_is_sorted_indented_utf8_with_one_final_lf() -> None:
    assert (
        dumps_document({"z": [1, "ñ"], "a": {"y": None, "b": True}})
        == (
            '{\n  "a": {\n    "b": true,\n    "y": null\n  },\n  "z": [\n    1,\n    "ñ"\n  ]\n}\n'
        ).encode()
    )


def test_sha256_is_lowercase_hex() -> None:
    assert sha256_hex(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (Fraction(25, 36), "0.694444"),
        (Fraction(1), "1.000000"),
        (Fraction(0), "0.000000"),
        (Fraction(5, 10**7), "0.000000"),
        (Fraction(15, 10**7), "0.000002"),
        (Fraction(-1, 10**8), "0.000000"),
        (Fraction(-1, 8), "-0.125000"),
        (Fraction(-3, 2), "-1.500000"),
    ],
)
def test_decimals_have_six_places_half_even_and_no_negative_zero(
    value: Fraction, text: str
) -> None:
    assert format_decimal(value) == text


def test_round_half_even_is_exact() -> None:
    assert round_half_even(Fraction(25, 10**7)) == Fraction(2, 10**6)
    assert round_half_even(Fraction(35, 10**7)) == Fraction(4, 10**6)


def test_probabilities_are_lossless_repr_strings() -> None:
    value = 0.1 + 0.2
    assert format_probability(value) == "0.30000000000000004"
    assert parse_probability(format_probability(value)) == Fraction(30000000000000004, 10**17)
    assert parse_probability(format_probability(value)) != Fraction(value)
    assert parse_probability("0.6") == Fraction(3, 5)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_probabilities_are_refused(value: float) -> None:
    with pytest.raises(ValueError):
        format_probability(value)


@pytest.mark.parametrize(
    "data",
    [
        b'{"a": 1, "a": 2}',
        b'{"timeout_seconds": NaN}',
        b'{"x": Infinity}',
        b"[-Infinity]",
        b'{"x": 1e999}',
        b"\xef\xbb\xbf{}",
        b'{"x": "\xff"}',
        b'{"x": 1',
    ],
    ids=[
        "duplicate-key",
        "nan",
        "infinity",
        "minus-infinity",
        "overflow",
        "bom",
        "utf8",
        "truncated",
    ],
)
def test_strict_json_refuses_what_python_json_would_accept_or_mangle(data: bytes) -> None:
    with pytest.raises(ValueError):
        loads_strict(data)


def test_strict_json_reads_a_canonical_document() -> None:
    assert loads_strict(dumps_document({"a": [1, "ñ", None], "b": 0.5})) == {
        "a": [1, "ñ", None],
        "b": 0.5,
    }


@pytest.mark.parametrize("text", ["0.1", "1e-05", "0.30000000000000004", "1.0", "0.0", "5e-324"])
def test_canonical_probability_text_passes(text: str) -> None:
    check_probability_text(text)


@pytest.mark.parametrize(
    "text", ["00.10", "0.10", "1E-05", "1e-5", "nan", "inf", "1e999", "+0.1", ".5", "1"]
)
def test_non_canonical_probability_text_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        check_probability_text(text)


@pytest.mark.parametrize(
    "data",
    [b'{"a": "\\ud800"}', b'{"\\udc00": 1}', b'["x\\ude00y"]', b'"\\ud83d"'],
    ids=["value", "key", "nested", "high-alone"],
)
def test_strict_json_refuses_a_lone_surrogate(data: bytes) -> None:
    with pytest.raises(ValueError):
        loads_strict(data)


def test_strict_json_keeps_a_surrogate_pair_and_non_ascii() -> None:
    assert loads_strict(b'{"\\ud83d\\ude00": "caf\\u00e9 \xc3\xa9"}') == {"\U0001f600": "café é"}


def test_a_token_that_only_rounds_to_its_float_is_marked_when_asked() -> None:
    data = b"[1.00000000000000001, 1.0, 1e0, 10E-1, 0.1, 1e-99999999, 7]"
    marked = loads_strict(data, mark_inexact=True)
    assert isinstance(marked, list)
    assert [type(v) for v in marked] == [
        InexactFloat,
        float,
        float,
        float,
        float,
        InexactFloat,
        int,
    ]
    assert cast(InexactFloat, marked[0]).token == "1.00000000000000001"
    assert not any(isinstance(v, InexactFloat) for v in cast(list[object], loads_strict(data)))
