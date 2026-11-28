"""Marker for tests of the benchmark harness stubs (ADR 0002)."""

import pytest

PENDING = pytest.mark.xfail(
    strict=True,
    raises=NotImplementedError,
    reason="ser bench is a stub until brief E3-2b; remove this marker with the change that implements it.",
)
