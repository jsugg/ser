"""Content stays out of logs and errors (plan brief T8-3; checklist U5's log half).

Input file names, directories and file contents carry a marker string; so does the
model path. No record, exception text, traceback, log line, warning or output of
the caller or the worker may contain either marker, for good inputs, failing
inputs and deadline overruns. The caller supplies no field of the record, so no
field may carry a marker.
"""

from __future__ import annotations

import logging
import os
import traceback
import warnings
from pathlib import Path
from typing import Any

import pytest
import soundfile as sf
from tests.suites.contract._support import (
    MARKER,
    MODEL_MARKER,
    probe_log_lines,
    samples_of,
    truncated_header_wav,
)
from tests.suites.contract.conftest import Models, Served

from ser.api import AnalysisError, UtteranceAnalyzer

_MARKERS = (MARKER, MODEL_MARKER)


def _marked_inputs(tmp_path: Path) -> list[Path]:
    folder = tmp_path / f"{MARKER}-turns"
    folder.mkdir()
    ok = folder / f"{MARKER}-ok.wav"
    with sf.SoundFile(str(ok), "w", samplerate=16_000, channels=1, subtype="FLOAT") as wav:
        wav.title = MARKER
        wav.comment = MARKER
        wav.write(samples_of(1.0))
    empty = folder / f"{MARKER}-empty.wav"
    empty.touch()
    not_audio = folder / f"{MARKER}-text.wav"
    not_audio.write_text(f"{MARKER}\n" * 64, encoding="utf-8")
    locked = folder / f"{MARKER}-locked.wav"
    locked.write_bytes(ok.read_bytes())
    locked.chmod(0)
    return [
        ok,
        truncated_header_wav(folder / f"{MARKER}-cut.wav"),
        empty,
        folder / f"{MARKER}-missing.wav",
        not_audio,
        locked,
        folder,
    ]


def _error_text(error: BaseException) -> str:
    return "\n".join([str(error), repr(error), *traceback.format_exception(error)])


def _leaks(*texts: str) -> list[str]:
    return [marker for marker in _MARKERS for text in texts if marker in text]


def test_no_path_or_content_reaches_records_errors_or_logs(
    served: Served,
    models: Models,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    inputs = _marked_inputs(tmp_path)
    assert MARKER.encode() in inputs[0].read_bytes()
    corrupt_model = tmp_path / f"{MODEL_MARKER}-corrupt.pkl"
    corrupt_model.write_bytes(b"\x80garbage")
    caplog.set_level(logging.DEBUG)
    capfd.readouterr()
    mark = served.watch.mark()
    errors: list[BaseException] = []
    analyze_any: Any = served.analyzer.analyze

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        records = [served.analyzer.analyze(path) for path in inputs]
        for misuse in (
            lambda: analyze_any(inputs[0], sample_rate_hz=16_000),
            lambda: UtteranceAnalyzer.load(
                profile="fast", model_path=models.model_dir / f"{MODEL_MARKER}-absent.pkl"
            ),
            lambda: UtteranceAnalyzer.load(
                profile="fast", model_path=corrupt_model, allow_legacy_baseline=True
            ),
            lambda: UtteranceAnalyzer.inspect_model(profile="fast", model_path=models.primary),
            lambda: UtteranceAnalyzer.load(
                profile="fast",
                model_path=models.other,
                expected_sha256=models.primary_sha256,
                allow_legacy_baseline=True,
                settings=models.settings,
            ),
        ):
            with pytest.raises(AnalysisError) as raised:
                misuse()
            errors.append(raised.value)

    worker_output, probe = served.watch.since(mark)
    caller_output = capfd.readouterr()
    assert [r["status"] for r in records] == ["ok"] + ["unreadable"] * 6
    assert len(errors) == 5
    assert probe_log_lines(probe), "the worker probe recorded nothing"
    assert _leaks(*(repr(r) for r in records)) == []
    assert _leaks(*(_error_text(e) for e in errors)) == []
    assert _leaks(*(r.getMessage() for r in caplog.records), caplog.text) == []
    assert _leaks(*(str(w.message) for w in caught)) == []
    assert _leaks(caller_output.out, caller_output.err, worker_output, probe) == []


def test_a_deadline_overrun_on_a_marked_path_leaks_nothing(
    served: Served,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    analyzer = served.background_analyzer("privacy")
    folder = tmp_path / f"{MARKER}-long"
    folder.mkdir()
    long_turn = folder / f"{MARKER}-long.wav"
    sf.write(str(long_turn), samples_of(30.0), 16_000, subtype="FLOAT")
    blocking = folder / f"{MARKER}-pipe.wav"
    os.mkfifo(blocking)
    caplog.set_level(logging.DEBUG)
    capfd.readouterr()
    mark = served.watch.mark()

    records = [analyzer.analyze(long_turn), analyzer.analyze(blocking)]

    worker_output, probe = served.watch.since(mark)
    caller_output = capfd.readouterr()
    assert [r["status"] for r in records] == ["timeout", "timeout"]
    assert records[0]["audio"]["duration_s"] == 30.0, "the worker never read the marked file"
    assert any(
        r.name.startswith("ser.") and r.levelno == logging.WARNING for r in caplog.records
    ), "the eviction was not logged"
    assert _leaks(*(repr(r) for r in records), caplog.text) == []
    assert _leaks(caller_output.out, caller_output.err, worker_output, probe) == []
