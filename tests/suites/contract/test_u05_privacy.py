"""Content stays out of logs and errors (plan brief T8-3; checklist U5's log half).

Input file names, directories and file contents carry a marker string; so does the
model path. No record, exception text, traceback, log line, warning or output of
the caller or the worker may contain either marker, for good and failing inputs, in
worker and in inline isolation. The caller supplies no field of the record, so no
field may carry a marker. Deadline overruns on marked paths are checked in
``test_u09_bad_inputs.py``, each on its own analyser.
"""

from __future__ import annotations

import logging
import traceback
import warnings
from pathlib import Path
from typing import Any

import pytest
import soundfile as sf
from tests.suites.contract._support import (
    MARKER,
    MODEL_MARKER,
    assert_scored_record,
    can_read,
    probe_lines,
    proven_language,
    samples_of,
    truncated_header_wav,
)
from tests.suites.contract.conftest import Models, Served

from ser.api import AnalysisError, UtteranceAnalyzer

MARKERS = (MARKER, MODEL_MARKER)


def leaks(*texts: str) -> list[str]:
    return [marker for marker in MARKERS for text in texts if marker in text]


def _marked_inputs(tmp_path: Path) -> tuple[list[Path], list[str]]:
    """Marked inputs and the status each must get."""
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
    inputs = [
        ok,
        truncated_header_wav(folder / f"{MARKER}-cut.wav"),
        empty,
        folder / f"{MARKER}-missing.wav",
        not_audio,
        locked,
        folder,
    ]
    statuses = ["ok"] + ["unreadable"] * 6
    if can_read(locked):
        statuses[5] = "ok"
    return inputs, statuses


def _error_text(error: BaseException) -> str:
    return "\n".join([str(error), repr(error), *traceback.format_exception(error)])


def test_no_path_or_content_reaches_records_errors_or_logs(
    contract_served: Served,
    models: Models,
    contract_inline: UtteranceAnalyzer,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    served = contract_served
    manifest = served.analyzer.model_manifest
    language = proven_language(manifest)
    inputs, statuses = _marked_inputs(tmp_path)
    assert MARKER.encode() in inputs[0].read_bytes()
    corrupt_model = tmp_path / f"{MODEL_MARKER}-corrupt.pkl"
    corrupt_model.write_bytes(b"\x80garbage")
    caplog.set_level(logging.DEBUG)
    capfd.readouterr()
    mark = served.watch.mark()
    errors: list[BaseException] = []
    analyzers = (served.analyzer, contract_inline)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        records = [
            analyzer.analyze(path, language=language) for analyzer in analyzers for path in inputs
        ]
        for analyzer in analyzers:
            analyze_any: Any = analyzer.analyze
            with pytest.raises(AnalysisError) as raised:
                analyze_any(inputs[0], sample_rate_hz=16_000)
            errors.append(raised.value)
        for misuse in (
            lambda: UtteranceAnalyzer.load(
                profile="fast", model_path=models.model_dir / f"{MODEL_MARKER}-absent.pkl"
            ),
            lambda: UtteranceAnalyzer.load(
                profile="fast", model_path=corrupt_model, allow_legacy_baseline=True
            ),
            lambda: UtteranceAnalyzer.inspect_model(profile="fast", model_path=models.legacy),
            lambda: UtteranceAnalyzer.load(
                profile="fast",
                model_path=models.other.path,
                expected_sha256=models.primary.sha256,
            ),
        ):
            with pytest.raises(AnalysisError) as raised:
                misuse()
            errors.append(raised.value)

    worker_output, probe = served.watch.since(mark)
    caller_output = capfd.readouterr()
    for record, expected_status in zip(records, statuses * 2, strict=True):
        if expected_status == "ok":
            assert_scored_record(record, manifest, language=language)
        else:
            assert record["status"] == expected_status
    assert len(errors) == 6
    assert probe_lines(probe, "LOG", served.worker_pid), "the worker probe recorded nothing"
    assert any(r.name.startswith("ser.") for r in caplog.records), "no SER log was captured"
    assert leaks(*(repr(r) for r in records)) == []
    assert leaks(*(_error_text(e) for e in errors)) == []
    assert leaks(*(r.getMessage() for r in caplog.records), caplog.text) == []
    assert leaks(*(str(w.message) for w in caught)) == []
    assert leaks(caller_output.out, caller_output.err, worker_output, probe) == []
