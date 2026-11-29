"""The performance harness refuses to run where it cannot measure."""

from __future__ import annotations

import pytest
from perf import run


def test_the_harness_refuses_a_platform_other_than_linux(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run.sys, "platform", "darwin")

    with pytest.raises(SystemExit) as refused:
        run.main([])

    assert refused.value.code == 2
    assert "the performance harness runs on Linux only" in capsys.readouterr().err
