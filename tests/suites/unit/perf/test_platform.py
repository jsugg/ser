"""Checks of the performance harness that hold on every platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest
from perf import run

from ser.api import LicenceClass


def test_the_harness_refuses_a_platform_other_than_linux(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run.sys, "platform", "darwin")

    with pytest.raises(SystemExit) as refused:
        run.main([])

    assert refused.value.code == 2
    assert "the performance harness runs on Linux only" in capsys.readouterr().err


def _licence_class_enums(node: object) -> list[list[str]]:
    found: list[list[str]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "licence_class" and isinstance(value, dict) and "enum" in value:
                found.append(list(value["enum"]))
            found.extend(_licence_class_enums(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_licence_class_enums(value))
    return found


def test_the_release_schema_accepts_every_licence_class_a_model_file_can_carry() -> None:
    """The harness prints nothing when its output fails its closed schema, so a class the
    schema lacks would silence the release check for every model that carries it."""
    schema = json.loads(
        Path(run.__file__).with_name("release.schema.json").read_text(encoding="utf-8")
    )
    enums = _licence_class_enums(schema)

    assert len(enums) == 2
    for enum in enums:
        assert sorted(enum) == sorted(get_args(LicenceClass.__value__))


def test_the_release_schema_accepts_only_supported_harness_profiles() -> None:
    schema = json.loads(
        Path(run.__file__).with_name("release.schema.json").read_text(encoding="utf-8")
    )
    profile_schema = schema["properties"]["model"]["properties"]["profile"]
    assert profile_schema == {"enum": list(run.PROFILES)}
    assert "accurate-research" not in profile_schema["enum"]
