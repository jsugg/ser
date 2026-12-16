"""U9: too short, silent, corrupt and missing inputs each give their documented status
or exception; nothing hangs past the timeout.

Each deadline overrun runs on its own ready analyser, on a marked path, and shows the
stage it reached: the worker probe saw the file opened (a read that blocks forever,
whose duration stays unknown, so its deadline is the floor) or the stand-in's scoring
entered (scoring that blocks on a clip whose duration sets the deadline). The call
must return ``timeout`` no earlier than its deadline and no later than a scheduling
allowance after it. A watchdog bounds every call, so a broken deadline fails the test
instead of hanging it. The same calls are checked for leaks of the marked paths
(brief T8-3) and for file writes in the caller and the worker.
"""

from __future__ import annotations

import logging
import os
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from tests.suites.contract._audio import silence, write_wav
from tests.suites.contract._blocking import SCORING_AUDIT_EVENT
from tests.suites.contract._support import (
    MARKER,
    CallerWrites,
    assert_scored_record,
    call_bounded,
    can_read,
    kill_workers,
    path_digest,
    probe_lines,
    proven_language,
    samples_of,
    truncated_header_wav,
    wait_until,
)
from tests.suites.contract.conftest import DEADLINE_CONFIG, SCORING_CONFIG, ContractModel, Served
from tests.suites.contract.test_u05_privacy import leaks

from ser.api import (
    AnalysisConfig,
    AnalysisError,
    AnalysisModelUnavailableError,
    AnalysisUsageError,
    UtteranceAnalyzer,
    UtteranceRecord,
)

# Real-clock allowance for thread scheduling on a shared machine; the rule allows no overrun.
SCHEDULING_SLACK_S = 0.25
# The deadline returns no earlier than this before its time (clock resolution only).
EARLY_TOLERANCE_S = 0.001
WATCHDOG_S = 5.0

type Analyze = Callable[[UtteranceAnalyzer, Path], UtteranceRecord]
type Audio = tuple[float | None, int | None]


@pytest.fixture(scope="module", autouse=True)
def _deadline_workers(contract_served: Served) -> None:
    """The deadline cases' workers load while this module's other tests run, so that a
    freshly started worker's first call does not decide a two-second deadline."""
    contract_served.prepare("blocking-read", "blocked-scoring")


def _array(samples: np.ndarray) -> Analyze:
    return lambda analyzer, _: analyzer.analyze(samples.astype(np.float32), sample_rate_hz=16_000)


def _file(make: Callable[[Path], Path]) -> Analyze:
    return lambda analyzer, tmp_path: analyzer.analyze(make(tmp_path))


def _empty(tmp_path: Path) -> Path:
    path = tmp_path / "empty.wav"
    path.touch()
    return path


def _not_audio(tmp_path: Path) -> Path:
    path = tmp_path / "text.wav"
    path.write_bytes(b"this is not audio\n" * 64)
    return path


def _truncated_payload(tmp_path: Path) -> Path:
    path = write_wav(tmp_path / "cut-payload.wav", samples_of(2.0), subtype="PCM_16")
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    return path


def _no_permission(tmp_path: Path) -> Path:
    path = write_wav(tmp_path / "locked.wav", samples_of(1.0))
    path.chmod(0)
    return path


UNKNOWN: Audio = (None, None)
CASES: dict[str, tuple[Analyze, str, Audio]] = {
    "short array": (_array(samples_of(0.1)), "too_short", (0.1, 16_000)),
    "short wav at 44.1 kHz": (
        _file(
            lambda p: write_wav(
                p / "short.wav", samples_of(0.1, sample_rate_hz=44_100), sample_rate_hz=44_100
            )
        ),
        "too_short",
        (0.1, 44_100),
    ),
    "empty array": (_array(np.zeros(0)), "too_short", (0.0, 16_000)),
    "silent array": (_array(np.zeros(16_000)), "silent", (1.0, 16_000)),
    "silent wav": (
        _file(lambda p: write_wav(p / "silent.wav", np.zeros(16_000, np.float32))),
        "silent",
        (1.0, 16_000),
    ),
    "silent array at the 120 s limit": (_array(silence(120.0)), "silent", (120.0, 16_000)),
    "long array": (_array(np.zeros(121 * 16_000)), "too_long", (121.0, 16_000)),
    "long wav at 8 kHz": (
        _file(
            lambda p: write_wav(
                p / "long.wav",
                samples_of(121.0, sample_rate_hz=8_000),
                sample_rate_hz=8_000,
                subtype="PCM_16",
            )
        ),
        "too_long",
        (121.0, 8_000),
    ),
    "empty file": (_file(_empty), "unreadable", UNKNOWN),
    "truncated header": (
        _file(lambda p: truncated_header_wav(p / "cut.wav")),
        "unreadable",
        UNKNOWN,
    ),
    "truncated payload": (_file(_truncated_payload), "unreadable", UNKNOWN),
    "not audio": (_file(_not_audio), "unreadable", UNKNOWN),
    "directory": (_file(lambda p: p), "unreadable", UNKNOWN),
    "missing file": (_file(lambda p: p / "absent.wav"), "unreadable", UNKNOWN),
    "no read permission": (_file(_no_permission), "unreadable", UNKNOWN),
    "non-finite samples": (_array(np.full(16_000, np.nan)), "unreadable", (1.0, 16_000)),
}


@pytest.mark.parametrize("case", list(CASES))
def test_bad_input_gives_its_documented_status(
    contract_served: Served, tmp_path: Path, case: str
) -> None:
    analyze, expected, (duration_s, rate_hz) = CASES[case]
    if case == "no read permission" and can_read(_no_permission(tmp_path / "check")):
        pytest.skip("this process reads files without read permission")
    record = analyze(contract_served.analyzer, tmp_path)
    assert record["status"] == expected
    assert (record["audio"]["duration_s"], record["audio"]["input_sample_rate_hz"]) == (
        duration_s,
        rate_hz,
    )
    assert (record["labels"], record["top_label"], record["confidence"], record["frames"]) == (
        None,
    ) * 4


def test_audio_at_the_shortest_accepted_length_is_scored(contract_served: Served) -> None:
    manifest = contract_served.analyzer.model_manifest
    language = proven_language(manifest)
    record = contract_served.analyzer.analyze(
        samples_of(0.3), sample_rate_hz=16_000, language=language
    )
    assert_scored_record(record, manifest, language=language)
    assert record["audio"]["duration_s"] == 0.3


def test_misuse_and_a_missing_model_raise_the_documented_family(
    contract_served: Served, contract_model: ContractModel, tmp_path: Path
) -> None:
    float64_samples: Any = samples_of(1.0).astype(np.float64)
    with pytest.raises(AnalysisUsageError):
        contract_served.analyzer.analyze(float64_samples, sample_rate_hz=16_000)
    with pytest.raises(AnalysisModelUnavailableError) as missing:
        UtteranceAnalyzer.load(profile=contract_model.profile, model_path=tmp_path / "absent.ser")
    assert isinstance(missing.value, AnalysisError)
    if contract_model.profile == "fast":
        with pytest.raises(AnalysisModelUnavailableError):
            UtteranceAnalyzer.load(
                profile="fast", model_path=tmp_path / "absent.pkl", allow_legacy_baseline=True
            )


def _blocking_read(folder: Path) -> tuple[Path, float | None]:
    path = folder / f"{MARKER}-pipe.wav"
    os.mkfifo(path)
    return path, None


def _blocked_scoring(folder: Path) -> tuple[Path, float | None]:
    path = folder / f"{MARKER}-long.wav"
    with sf.SoundFile(str(path), "w", samplerate=16_000, channels=1, subtype="FLOAT") as wav:
        wav.title = MARKER
        wav.write(samples_of(4.0))
    return path, 4.0


def _deadline_s(config: AnalysisConfig, duration_s: float | None) -> float:
    """ADR 0001: ``max(timeout_floor_s, timeout_per_audio_second * duration)`` once the
    source duration is known, ``timeout_floor_s`` before."""
    if duration_s is None:
        return config.timeout_floor_s
    return max(config.timeout_floor_s, config.timeout_per_audio_second * duration_s)


SCENARIOS = {
    "blocking read": (_blocking_read, "READ", DEADLINE_CONFIG),
    "blocked scoring": (_blocked_scoring, "AUDIT", SCORING_CONFIG),
}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_a_call_past_its_deadline_returns_timeout_in_time_and_leaks_nothing(
    contract_served: Served,
    contract_model: ContractModel,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    make, witness_kind, config = SCENARIOS[scenario]
    analyzer, worker_pid = contract_served.background(scenario.replace(" ", "-"))
    contract_served.settle()
    staging = tmp_path / "restart-staging"
    if contract_model.graph is not None:
        staging.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(staging))
    folder = tmp_path / f"{MARKER}-turns"
    folder.mkdir()
    path, duration_s = make(folder)
    witness = path_digest(path) if witness_kind == "READ" else SCORING_AUDIT_EVENT
    deadline_s = _deadline_s(config, duration_s)
    caller = CallerWrites.get()
    caplog.set_level(logging.DEBUG)
    capfd.readouterr()
    mark = contract_served.watch.mark()

    try:
        with (
            contract_model.approved(),
            caller.watching() as found,
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            language = proven_language(analyzer.model_manifest)
            record, elapsed = call_bounded(
                lambda: analyzer.analyze(path, language=language),
                limit_s=WATCHDOG_S,
                on_expiry=lambda: kill_workers({worker_pid}),
            )
    finally:
        kill_workers({worker_pid})
        analyzer.close()

    worker_output, probe = contract_served.watch.since(mark)
    caller_output = capfd.readouterr()
    print(f"U9 {scenario}: {record['status']} after {elapsed:.3f} s (deadline {deadline_s} s)")
    assert [line.split()[-1] for line in probe_lines(probe, witness_kind, worker_pid)] == [witness]
    assert record["status"] == "timeout"
    assert deadline_s - EARLY_TOLERANCE_S <= elapsed <= deadline_s + SCHEDULING_SLACK_S
    assert record["audio"]["duration_s"] == duration_s
    # Eviction can start a replacement, which stages its own graph before it is ready.
    if contract_model.graph is not None:
        found = [
            write
            for write in found
            if not (
                write.event in {"os.mkdir", "os.rmdir"}
                and len(write.paths) == 1
                and Path(write.paths[0]).parent == staging
                and Path(write.paths[0]).name.startswith("ser-onnx-worker-")
            )
        ]
        assert list(staging.iterdir()) == []
    assert found == []
    assert probe_lines(probe, "VIOLATION", worker_pid) == []
    assert sorted(p.name for p in folder.iterdir()) == [path.name]
    assert wait_until(
        lambda: any(
            r.name.startswith("ser.") and r.levelno >= logging.WARNING for r in caplog.records
        )
    ), "the eviction was not logged"
    assert leaks(repr(record), caplog.text, *(str(w.message) for w in caught)) == []
    assert leaks(caller_output.out, caller_output.err, worker_output, probe) == []
