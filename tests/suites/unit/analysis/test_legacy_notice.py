"""The opted-in legacy load notice: a warning for API callers, a private route for the CLI."""

from __future__ import annotations

import threading
import warnings
from pathlib import Path

import pytest
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone

from ser._internal.analysis import artifact
from ser.api import AnalysisConfig, AnalysisModelLoadError, UtteranceAnalyzer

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


@pytest.mark.parametrize("config", [_INLINE, AnalysisConfig()], ids=["inline", "worker"])
def test_routed_notice_replaces_the_warning_in_the_caller_process(
    fast_model_path: Path, config: AnalysisConfig, capfd: pytest.CaptureFixture[str]
) -> None:
    notices: list[str] = []
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        with artifact.routed_legacy_notice(notices.append):
            analyzer = UtteranceAnalyzer.load(
                profile="fast",
                model_path=fast_model_path,
                allow_legacy_baseline=True,
                config=config,
            )
        with analyzer:
            assert analyzer.analyze(tone(0.5), sample_rate_hz=CANONICAL_RATE_HZ)["status"] == "ok"
    assert notices == [artifact.LEGACY_MODEL_NOTICE]
    assert raised == []
    assert capfd.readouterr() == ("", "")
    _assert_api_warns(fast_model_path)


def test_routed_notice_is_removed_when_the_load_fails(
    fast_model_path: Path, tmp_path: Path
) -> None:
    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(b"\x80\x05private-model-content")
    notices: list[str] = []
    with pytest.raises(AnalysisModelLoadError), artifact.routed_legacy_notice(notices.append):
        _inspect(corrupt)
    assert notices == [artifact.LEGACY_MODEL_NOTICE]
    _assert_api_warns(fast_model_path)


def test_routed_notices_nest_and_restore(fast_model_path: Path) -> None:
    outer: list[str] = []
    inner: list[str] = []
    with artifact.routed_legacy_notice(outer.append):
        with artifact.routed_legacy_notice(inner.append):
            _inspect(fast_model_path)
        _inspect(fast_model_path)
    assert inner == outer == [artifact.LEGACY_MODEL_NOTICE]
    _assert_api_warns(fast_model_path)


def test_routed_notice_does_not_reach_another_thread(fast_model_path: Path) -> None:
    notices: list[str] = []
    errors: list[BaseException] = []

    def load_elsewhere() -> None:
        try:
            _inspect(fast_model_path)
        except BaseException as error:
            errors.append(error)

    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        with artifact.routed_legacy_notice(notices.append):
            thread = threading.Thread(target=load_elsewhere)
            thread.start()
            thread.join()
            _inspect(fast_model_path)
    assert errors == []
    assert notices == [artifact.LEGACY_MODEL_NOTICE]
    assert [(item.category, str(item.message)) for item in raised] == [
        (FutureWarning, artifact.LEGACY_MODEL_NOTICE)
    ]
