"""Tests for the CPU contention report and local-only contender."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray
from perf import contention as benchmark


def test_cell_reports_latency_rtf_rss_and_decode_overlap() -> None:
    cell = benchmark.summarize_cell(
        "shared",
        5.0,
        [(10.0, 11.0, 9.5, 10.5), (20.0, 23.0, 19.5, 24.0)],
        idle_kib=256 * 1024,
        peak_kib=300 * 1024,
    )
    assert benchmark.SCHEMA == "ser.perf.contention/v1"
    assert cell["condition"] == "shared"
    assert cell["duration_s"] == 5.0
    assert cell["p50_s"] == 2.0
    assert cell["p95_s"] == pytest.approx(2.9)
    assert cell["max_s"] == 3.0
    assert cell["rtf_p95"] == pytest.approx(0.58)
    assert cell["rtf_max"] == pytest.approx(0.6)
    assert cell["idle_rss_mib"] == 256.0
    assert cell["peak_rss_mib"] == 300.0
    assert cell["contender_p50_s"] == 2.75
    assert cell["fully_overlapped_calls"] == 1
    assert cell["overlap_fraction"] == pytest.approx(0.875)


def test_unloaded_cell_has_no_contender_times() -> None:
    cell = benchmark.summarize_cell("alone", 5.0, [(10.0, 11.0, None, None)], 1, 2)
    assert cell["contender_p50_s"] is None
    assert cell["overlap_fraction"] is None


def test_whisper_refuses_model_id_and_snapshot_missing_tokenizer(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="local Whisper snapshot"):
        benchmark.whisper_snapshot(Path("model/id"))
    for name in ("model.bin", "config.json", "vocabulary.json"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="tokenizer.json"):
        benchmark.whisper_snapshot(tmp_path)
    (tmp_path / "tokenizer.json").touch()
    assert benchmark.whisper_snapshot(tmp_path) == tmp_path.resolve()


def test_burner_process_reports_start_and_completion() -> None:
    with benchmark.contender_process("cpu-burn", None, None, 1, {}, 0.03, 10.0) as connection:
        connection.send(5.0)
        started = benchmark.receive(connection, 10.0)
        finished = benchmark.receive(connection, 10.0)
    assert finished - started >= 0.03


def test_contender_child_failure_is_reported() -> None:
    with (
        pytest.raises(RuntimeError, match="contender failed.*TypeError"),
        benchmark.contender_process("whisper", None, None, 1, {}, 1.0, 10.0),
    ):
        pass


def test_whisper_uses_local_cpu_model_and_consumes_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("model.bin", "config.json", "vocabulary.json", "tokenizer.json"):
        (tmp_path / name).touch()
    consumed: list[bool] = []

    def make_model(path: str, **options: object) -> SimpleNamespace:
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert path == str(tmp_path.resolve())
        assert options == {
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": 2,
            "num_workers": 1,
            "local_files_only": True,
        }

        def transcribe(audio: NDArray[np.float32], **options: object) -> tuple[object, None]:
            assert len(audio) == 8000
            assert options["vad_filter"] is False

            def segments() -> Iterator[None]:
                consumed.append(True)
                yield None

            return segments(), None

        return SimpleNamespace(transcribe=transcribe)

    for key in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "CUDA_VISIBLE_DEVICES",
        "TOKENIZERS_PARALLELISM",
    ):
        monkeypatch.setenv(key, "before")
    monkeypatch.setattr(
        benchmark, "import_module", lambda _: SimpleNamespace(WhisperModel=make_model)
    )
    benchmark._whisper_decoder(tmp_path, 2)(np.zeros(8000, dtype=np.float32))
    assert consumed == [True]
