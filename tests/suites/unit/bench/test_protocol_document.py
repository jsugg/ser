"""The harness against the protocol document it pins (ADR 0003, O8)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ser._internal.bench.contracts import PROTOCOL_DOCUMENT_SHA256

PROTOCOL = Path(__file__).resolve().parents[4] / "docs" / "benchmark-protocol.md"


def test_the_pin_is_the_digest_of_the_protocol_document() -> None:
    assert hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() == PROTOCOL_DOCUMENT_SHA256
