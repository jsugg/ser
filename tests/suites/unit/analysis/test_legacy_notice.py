"""The opted-in legacy load notice: a warning for API callers, one line for the CLI's load."""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import pickle
import subprocess
import sys
import threading
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone

from ser._internal.analysis import artifact
from ser._internal.analysis.analyzer import load_reporting_legacy_notice
from ser._internal.analysis.batch import run_analyze_command
from ser.api import AnalysisConfig, AnalysisModelLoadError, UtteranceAnalyzer
from ser.config import get_settings

_INLINE = AnalysisConfig(isolation="inline")


def _inspect(model: Path) -> None:
    UtteranceAnalyzer.inspect_model(profile="fast", model_path=model, allow_legacy_baseline=True)


def _assert_api_warns(model: Path) -> None:
    with pytest.warns(FutureWarning) as raised:
        _inspect(model)
    assert [(item.filename, str(item.message)) for item in raised] == [
        (__file__, artifact.LEGACY_MODEL_NOTICE)
    ]


def test_api_load_warns_once_at_the_caller_line(fast_model_path: Path) -> None:
    with pytest.warns(FutureWarning) as raised:
        UtteranceAnalyzer.load(
            profile="fast", model_path=fast_model_path, allow_legacy_baseline=True, config=_INLINE
        ).close()
    assert [(item.filename, str(item.message)) for item in raised] == [
        (__file__, artifact.LEGACY_MODEL_NOTICE)
    ]
    assert str(fast_model_path.parent) not in artifact.LEGACY_MODEL_NOTICE


def _load_reporting(
    report: Callable[[str], None], model: Path, config: AnalysisConfig = _INLINE
) -> UtteranceAnalyzer:
    return load_reporting_legacy_notice(
        legacy_notice=report,
        profile="fast",
        model_path=model,
        expected_sha256=None,
        allow_legacy_baseline=True,
        config=config,
        settings=None,
    )


@pytest.mark.parametrize("config", [_INLINE, AnalysisConfig()], ids=["inline", "worker"])
def test_reported_notice_replaces_the_warning_in_the_caller_process(
    fast_model_path: Path, config: AnalysisConfig, capfd: pytest.CaptureFixture[str]
) -> None:
    notices: list[str] = []

    def report(notice: str) -> None:
        notices.append(notice)

    # A reporter that reached the worker process would fail its start.
    with pytest.raises((AttributeError, pickle.PicklingError)):
        pickle.dumps(report)
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        with _load_reporting(report, fast_model_path, config) as analyzer:
            assert analyzer.analyze(tone(0.5), sample_rate_hz=CANONICAL_RATE_HZ)["status"] == "ok"
    assert notices == [artifact.LEGACY_MODEL_NOTICE]
    assert raised == []
    assert capfd.readouterr() == ("", "")
    _assert_api_warns(fast_model_path)


def test_failed_reporting_load_leaves_the_api_warning(
    fast_model_path: Path, tmp_path: Path
) -> None:
    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(b"\x80\x05private-model-content")
    notices: list[str] = []
    with pytest.raises(AnalysisModelLoadError):
        _load_reporting(notices.append, corrupt)
    assert notices == [artifact.LEGACY_MODEL_NOTICE]
    _assert_api_warns(fast_model_path)


_COMMAND_NOTICE = f"ser analyze: {artifact.LEGACY_MODEL_NOTICE}\n"


def _run_command(model: Path, directory: Path) -> int:
    manifest = directory / "input.jsonl"
    manifest.write_text('{"id":"first","path":"audio/x.wav"}\n')
    argv = [
        "--manifest",
        str(manifest),
        "--out",
        str(directory / "out.jsonl"),
        "--model",
        str(model),
    ]
    return run_analyze_command([*argv, "--allow-legacy-baseline"], settings=get_settings())


def _during_command_load(monkeypatch: pytest.MonkeyPatch, action: Callable[[], None]) -> None:
    read = artifact.read_model_file
    calls = 0

    def read_once(path: str | os.PathLike[str]) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            action()
        return read(path)

    monkeypatch.setattr(artifact, "read_model_file", read_once)


def _public_load(model: Path) -> None:
    UtteranceAnalyzer.load(
        profile="fast", model_path=model, allow_legacy_baseline=True, config=_INLINE
    ).close()


def test_reentrant_api_call_during_the_command_load_warns(
    fast_model_path: Path, tmp_path: Path
) -> None:
    script = """
import json, sys, warnings
from pathlib import Path
from ser.api import UtteranceAnalyzer
from ser._internal.analysis.batch import run_analyze_command
from ser.config import get_settings

model, directory = Path(sys.argv[1]), Path(sys.argv[2])
nested = []

def hook(event, args):
    if event == "open" and not nested and Path(str(args[0])) == model:
        nested.append([])
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            UtteranceAnalyzer.inspect_model(profile="fast", model_path=model, allow_legacy_baseline=True)
        nested[0] = [[item.category.__name__, item.filename, str(item.message)] for item in raised]

sys.addaudithook(hook)
manifest = directory / "input.jsonl"
manifest.write_text('{"id":"first","path":"audio/x.wav"}\\n')
argv = ["--manifest", str(manifest), "--out", str(directory / "out.jsonl"), "--model", str(model)]
code = run_analyze_command([*argv, "--allow-legacy-baseline"], settings=get_settings())
print(json.dumps({"code": code, "nested": nested}))
"""
    done = subprocess.run(
        [sys.executable, "-c", script, str(fast_model_path), str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(done.stdout) == {
        "code": 0,
        "nested": [[["FutureWarning", "<string>", artifact.LEGACY_MODEL_NOTICE]]],
    }
    assert done.stderr == _COMMAND_NOTICE


@pytest.mark.parametrize("inherit", ["copied-context", "task"])
def test_context_inherited_from_the_command_load_warns_later(
    fast_model_path: Path,
    tmp_path: Path,
    inherit: str,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    loop = asyncio.new_event_loop()
    started: list[contextvars.Context | asyncio.Task[None]] = []
    released = asyncio.Event()

    async def load_later() -> None:
        await released.wait()
        _public_load(fast_model_path)

    def inherit_context() -> None:
        if inherit == "task":
            started.append(loop.create_task(load_later()))
        else:
            started.append(contextvars.copy_context())

    _during_command_load(monkeypatch, inherit_context)
    try:
        assert _run_command(fast_model_path, tmp_path) == 0
        assert capfd.readouterr() == ("", _COMMAND_NOTICE)
        [inherited] = started
        with pytest.warns(FutureWarning) as raised:
            if isinstance(inherited, asyncio.Task):
                loop.call_soon(released.set)
                loop.run_until_complete(inherited)
            else:
                inherited.run(_public_load, fast_model_path)
    finally:
        loop.close()
    assert [(item.filename, str(item.message)) for item in raised] == [
        (__file__, artifact.LEGACY_MODEL_NOTICE)
    ]
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("inherit", [False, True], ids=["fresh-thread", "inherited-context"])
def test_concurrent_api_load_on_another_thread_warns(
    fast_model_path: Path,
    tmp_path: Path,
    inherit: bool,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """``fresh-thread`` guards against process-global state, such as a module flag set
    during the command load; it is not a regression test for the context-variable bug,
    which ``inherited-context`` covers."""
    errors: list[BaseException] = []

    def load_elsewhere() -> None:
        try:
            _public_load(fast_model_path)
        except BaseException as error:
            errors.append(error)

    def run_thread() -> None:
        target = contextvars.copy_context().run if inherit else None
        thread = (
            threading.Thread(target=target, args=(load_elsewhere,))
            if target is not None
            else threading.Thread(target=load_elsewhere)
        )
        thread.start()
        thread.join()

    _during_command_load(monkeypatch, run_thread)
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        assert _run_command(fast_model_path, tmp_path) == 0
    assert errors == []
    assert [(item.category, item.filename, str(item.message)) for item in raised] == [
        (FutureWarning, __file__, artifact.LEGACY_MODEL_NOTICE)
    ]
    assert capfd.readouterr() == ("", _COMMAND_NOTICE)
