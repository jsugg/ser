"""Serialisation rules of ADR 0002, decision 5."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
from tests.suites.unit.bench import _toy as toy
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.canonical_json import (
    dumps_document,
    dumps_line,
    dumps_lines,
    format_decimal,
    format_probability,
    parse_probability,
    round_half_even,
    sha256_hex,
)


@PENDING
def test_a_line_is_the_protocol_5_5_serialisation() -> None:
    assert dumps_line(toy.ledger_entries()[0]) == toy.FIRST_LEDGER_LINE.encode()
    assert dumps_line({"b": "é", "a": None}) == '{"a":null,"b":"é"}\n'.encode()


@PENDING
def test_lines_concatenate_without_separator() -> None:
    entries = toy.ledger_entries()[:2]
    assert dumps_lines(entries) == dumps_line(entries[0]) + dumps_line(entries[1])


@PENDING
def test_a_document_is_sorted_indented_utf8_with_one_final_lf() -> None:
    assert (
        dumps_document({"z": [1, "ñ"], "a": {"y": None, "b": True}})
        == (
            '{\n  "a": {\n    "b": true,\n    "y": null\n  },\n  "z": [\n    1,\n    "ñ"\n  ]\n}\n'
        ).encode()
    )


@PENDING
def test_sha256_is_lowercase_hex() -> None:
    assert sha256_hex(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


@PENDING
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


@PENDING
def test_round_half_even_is_exact() -> None:
    assert round_half_even(Fraction(25, 10**7)) == Fraction(2, 10**6)
    assert round_half_even(Fraction(35, 10**7)) == Fraction(4, 10**6)


@PENDING
def test_probabilities_are_lossless_repr_strings() -> None:
    value = 0.1 + 0.2
    assert format_probability(value) == "0.30000000000000004"
    assert parse_probability(format_probability(value)) == Fraction(value)
    assert parse_probability("0.6") * 10 == 6


@PENDING
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_probabilities_are_refused(value: float) -> None:
    with pytest.raises(ValueError):
        format_probability(value)
