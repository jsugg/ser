"""Tests for the CPU contention report and local-only contender."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from contextlib import nullcontext
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from numpy.typing import NDArray
from perf import contention as benchmark


@pytest.fixture
def contention_args(tmp_path: Path) -> list[str]:
    return [
        "contention",
        "--model",
        str(tmp_path / "model.ser"),
        "--output",
        str(tmp_path / "report.json"),
        "--durations",
        "0.3",
        "--repeats",
        "1",
    ]


@pytest.fixture
def stub_analyzer(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    analyzer = MagicMock()
    analyzer.__enter__.return_value = analyzer
    analyzer.analyze.return_value = {"status": "ok"}
    api = SimpleNamespace(
        inspect_model=Mock(
            return_value=SimpleNamespace(
                identity=SimpleNamespace(model_sha256="a" * 64), proven_languages=()
            )
        ),
        load=Mock(return_value=analyzer),
    )
    monkeypatch.setattr(benchmark, "UtteranceAnalyzer", api)
    monkeypatch.setattr(benchmark, "_get_affinity", lambda: {0, 1, 2, 3})
    monkeypatch.setattr(benchmark, "_core_members", lambda cpu: {cpu})
    monkeypatch.setattr(benchmark, "_affinity", lambda cpus: nullcontext())
    monkeypatch.setattr(benchmark, "contender_process", lambda *args: nullcontext())
    children = cycle(([], [SimpleNamespace(pid=123)]))
    monkeypatch.setattr(benchmark.mp, "active_children", lambda: next(children))
    monkeypatch.setattr(benchmark.os, "getpriority", lambda *_: benchmark.SER_NICE)
    monkeypatch.setattr(benchmark, "_rss_kib", lambda _: 1024)
    return api


@pytest.mark.skipif(sys.platform != "linux", reason="contention requires Linux")
@pytest.mark.parametrize(
    ("profile_args", "profile"),
    [((), "fast"), (("--profile", "medium"), "medium"), (("--profile", "accurate"), "accurate")],
)
def test_cli_uses_profile_in_analyzer_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contention_args: list[str],
    stub_analyzer: SimpleNamespace,
    profile_args: tuple[str, ...],
    profile: str,
) -> None:
    monkeypatch.setattr(sys, "argv", [*contention_args, *profile_args])
    benchmark.main()

    stub_analyzer.inspect_model.assert_called_once_with(
        profile=profile, model_path=tmp_path / "model.ser", expected_sha256=None
    )
    assert [call.kwargs["profile"] for call in stub_analyzer.load.call_args_list] == [profile] * 3
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["profile"] == profile
    assert report["schema"] == benchmark.SCHEMA
    assert [row["condition"] for row in report["results"]] == ["alone", "separate", "shared"]


@pytest.mark.skipif(sys.platform != "linux", reason="contention requires Linux")
def test_cli_resumes_report_written_before_profile_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contention_args: list[str],
    stub_analyzer: SimpleNamespace,
) -> None:
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", contention_args)
    benchmark.main()
    legacy = json.loads(output.read_text())
    legacy.pop("profile", None)
    legacy["results"].pop()
    output.write_text(json.dumps(legacy))
    stub_analyzer.load.reset_mock()

    monkeypatch.setattr(sys, "argv", [*contention_args, "--resume"])
    benchmark.main()

    stub_analyzer.load.assert_called_once()
    resumed = json.loads(output.read_text())
    assert resumed["profile"] == "fast"
    assert resumed["results"][:2] == legacy["results"]
    assert resumed["results"][2]["condition"] == "shared"


def test_cli_rejects_invalid_profile(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    contention_args: list[str],
) -> None:
    monkeypatch.setattr(sys, "argv", [*contention_args, "--profile", "slow"])
    with pytest.raises(SystemExit) as exc:
        benchmark.main()

    assert exc.value.code == 2
    assert "argument --profile: invalid choice: 'slow'" in capsys.readouterr().err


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
