"""The opted-in legacy load notice: a warning for API callers, one line for the CLI's load."""

from __future__ import annotations

import asyncio
import contextvars
import json
import linecache
import logging
import os
import pickle
import subprocess
import sys
import threading
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest
import sklearn
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone

from ser._internal.analysis import analyzer as analyzer_module
from ser._internal.analysis import artifact
from ser._internal.analysis.analyzer import load as load_reporting_legacy_notice
from ser._internal.analysis.batch import run_analyze_command
from ser.api import AnalysisConfig, AnalysisModelLoadError, UtteranceAnalyzer
from ser.config import get_settings

_INLINE = AnalysisConfig(isolation="inline", timeout_floor_s=60.0)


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


@pytest.mark.parametrize(
    "config",
    [_INLINE, AnalysisConfig(timeout_floor_s=30.0, worker_start_timeout_s=120.0, worker_nice=0)],
    ids=["inline", "worker"],
)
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
    assert notices == []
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


def _version_mismatched(model: Path, directory: Path) -> Path:
    current = sklearn.__version__.encode()
    old = bytes(57 if char == 48 else 48 if 48 < char <= 57 else char for char in current)
    original = model.read_bytes()
    assert old != current and current in original
    path = directory / "mismatch.pkl"
    path.write_bytes(original.replace(current, old))
    return path


_RECORD_FIELDS = (
    "name",
    "levelno",
    "levelname",
    "msg",
    "args",
    "funcName",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
)


@pytest.mark.parametrize("route", ["api", "command"])
def test_version_mismatch_log_record_is_attributed_to_load(
    fast_model_path: Path,
    tmp_path: Path,
    route: str,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The record is the one the public ``load`` emitted before the command had its own
    entry, down to the function name a ``%(funcName)s`` formatter shows."""
    model = _version_mismatched(fast_model_path, tmp_path)
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING):
        warnings.simplefilter("ignore")
        if route == "api":
            _public_load(model)
        else:
            assert _run_command(model, tmp_path) == 0
    capfd.readouterr()
    [record] = [item for item in caplog.records if item.name == analyzer_module.__name__]
    assert {field: getattr(record, field) for field in _RECORD_FIELDS} == {
        "name": "ser._internal.analysis.analyzer",
        "levelno": logging.WARNING,
        "levelname": "WARNING",
        "msg": "Legacy analysis model was saved with a different scikit-learn version.",
        "args": (),
        "funcName": "load",
        "pathname": analyzer_module.__file__,
        "filename": "analyzer.py",
        "module": "analyzer",
        "exc_info": None,
        "exc_text": None,
        "stack_info": None,
    }
    assert linecache.getline(record.pathname, record.lineno).lstrip().startswith("_LOGGER.warning(")
