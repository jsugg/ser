"""Statistics, noisy/unstable marking, budget mode and reports. No real timing."""

from __future__ import annotations

import errno
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from perf import load, report, run, system
from perf.clips import SAMPLE_RATE_HZ, make_clip
from perf.measure import ThreadedPeakSampler, measure_cell
from perf.stats import agreement, assess_noise, check_budget, percentile, summarise
from tests.suites.unit.analysis._json_schema_subset import validate
from tests.suites.unit.perf.test_release import release_args, safe_model

if sys.platform != "linux":
    pytest.skip("the performance harness runs on Linux only", allow_module_level=True)


class FakeClock:
    def __init__(self, steps: list[float]) -> None:
        self._steps = iter(steps)
        self.now = 0.0

    def __call__(self) -> float:
        self.now += next(self._steps)
        return self.now


class FakeSampler:
    def reset(self) -> None:
        pass

    def peak_kib(self) -> int:
        return 2048


class FakeAnalyzer:
    def __init__(self, status: str = "ok") -> None:
        self.calls = 0
        self.status = status
        self.languages: list[str | None] = []

    def analyze(
        self, audio: Any, *, sample_rate_hz: int, language: str | None = None
    ) -> dict[str, str]:
        assert audio.dtype == np.float32 and sample_rate_hz == SAMPLE_RATE_HZ
        self.calls += 1
        self.languages.append(language)
        return {"status": self.status}

    def close(self) -> None:
        pass


def test_percentile_interpolates_and_rejects_bad_input() -> None:
    assert percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_summary_reports_real_time_factor() -> None:
    summary = summarise([1.0, 2.0, 3.0], audio_s=4.0)
    assert summary["p50_s"] == 2.0
    assert summary["rtf_p50"] == 0.5
    assert summary["n"] == 3


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1.00, 1.05, 1.09], True),
        ([1.00, 1.20, 1.00], False),
        ([1.0, 1.1], True),
        ([1.0, 1.2], False),
        ([1.0], None),
    ],
)
def test_agreement_uses_ten_percent_of_the_median(
    values: list[float], expected: bool | None
) -> None:
    assert agreement(values) is expected


def test_noise_is_marked_with_reasons() -> None:
    assert not assess_noise(load_before=0.2, other_busy_cores=0.1).noisy
    busy = assess_noise(load_before=5.0, other_busy_cores=0.1)
    assert busy.noisy and "load average" in busy.reasons[0]
    other = assess_noise(load_before=0.0, other_busy_cores=2.0)
    assert other.noisy and "other processes" in other.reasons[0]
    assert assess_noise(load_before=0.0, other_busy_cores=None).noisy


def test_budget_passes_under_the_limit() -> None:
    result = check_budget(lambda: True, 5.0, FakeClock([0.0, 3.0]))
    assert result.passed and result.elapsed_s == 3.0


@pytest.mark.parametrize(("ok", "steps"), [(True, [0.0, 6.0]), (False, [0.0, 1.0])])
def test_budget_fails_when_slow_or_not_ok(ok: bool, steps: list[float]) -> None:
    assert not check_budget(lambda: ok, 5.0, FakeClock(steps)).passed


def test_measure_cell_times_with_the_injected_clock() -> None:
    analyzer = FakeAnalyzer()
    clock = FakeClock([0.0, 1.0, 0.0, 3.0])
    cell = measure_cell(
        analyzer,
        duration_s=2.0,
        repeats=2,
        warmup=1,
        clock=clock,
        sampler=FakeSampler(),
    )
    assert analyzer.calls == 3
    assert cell["times_s"] == [1.0, 3.0]
    assert cell["p50_s"] == 2.0 and cell["rtf_p50"] == 1.0
    assert cell["peak_rss_mib"] == 2.0
    assert cell["statuses"] == {"ok": 2}
    assert analyzer.languages == [None] * 3


def test_measure_cell_passes_the_language_hint_to_every_call() -> None:
    analyzer = FakeAnalyzer()
    measure_cell(
        analyzer,
        duration_s=2.0,
        repeats=2,
        warmup=1,
        clock=FakeClock([0.0, 1.0, 0.0, 3.0]),
        sampler=FakeSampler(),
        language="en",
    )
    assert analyzer.languages == ["en"] * 3


def test_cell_child_passes_the_language_hint_to_the_first_and_timed_calls(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    analyzer = FakeAnalyzer()
    monkeypatch.setattr(run, "_load_attempt", lambda cfg, phase, timeout_s: analyzer)
    monkeypatch.setattr(system, "tree_rss_kib", lambda pid: 0)
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    run.run_cell_child(
        {"threads": 2, "durations_s": [2.0], "repeats": 2, "warmup": 1, "language": "en"}
    )
    capsys.readouterr()
    assert analyzer.languages == ["en"] * 4


def _run(p50s: list[float]) -> list[dict[str, Any]]:
    return [
        {
            "cold_start_s": 1.0,
            "load_s": 0.5,
            "idle_rss_mib": 100.0,
            "peak_rss_mib": 150.0,
            "cells": [
                {
                    "duration_s": 2.0,
                    "p50_s": p,
                    "p95_s": p * 1.2,
                    "rtf_p50": p / 2,
                    "rtf_p95": p * 0.6,
                    "peak_rss_mib": 120.0,
                }
            ],
        }
        for p in p50s
    ]


def test_aggregation_marks_unstable_runs() -> None:
    steady = report.aggregate_runs(_run([1.0, 1.04, 1.08]))
    assert steady["stable"] is True and steady["durations"][0]["p50_s"] == 1.04
    wobbly = report.aggregate_runs(_run([1.0, 1.3, 1.0]))
    assert wobbly["stable"] is False
    single = report.aggregate_runs(_run([1.0]))
    assert single["stable"] is None
    assert report.verdict([wobbly], [])["unstable"] is True
    assert report.verdict([single], [])["stability_checked"] is False
    assert report.verdict([steady], ["busy"]) == {
        "noisy": True,
        "noisy_reasons": ["busy"],
        "unstable": False,
        "stability_checked": True,
    }


def _document(noisy: bool) -> dict[str, Any]:
    entry = {"threads": 2, **report.aggregate_runs(_run([1.0, 1.0, 1.0]))}
    return {
        "date": "2026-01-01",
        "host": "box",
        "machine": {"cpu_model": "cpu", "cores": 8, "mem_total_gib": 16.0, "kernel": "k"},
        "ser": {"commit": "abc", "dirty": False},
        "model": {"profile": "fast", "model_id": "m", "sha256": "ff", "stand_in": True},
        "load": {"before": 0.1, "after": 0.2},
        "status": {**report.verdict([entry], ["x"] if noisy else []), "non_ok_records": 0},
        "results": [entry],
    }


def test_markdown_shows_the_noisy_mark_and_the_table() -> None:
    noisy = report.render_markdown(_document(True))
    assert "**NOISY**" in noisy
    assert "| 2 | 0 | 19 | 2 | 3 | 0 | 0/0 | 1.000 | 1.200 | n/a | 0.500 | 0.600 |" in noisy
    assert "NOISY" not in report.render_markdown(_document(False))


def test_private_paths_and_user_names_are_refused(tmp_path: Path) -> None:
    clean = {"a": ["/opt/x/model.pkl", "cloud-host"]}
    report.assert_no_private_data(clean, ["/home/someone", "someone"])
    with pytest.raises(ValueError):
        report.assert_no_private_data({"a": "/home/someone/m.pkl"}, ["/home/someone"])
    with pytest.raises(ValueError):
        report.assert_no_private_data({"a": ["x", "owner someone here"]}, ["someone"])
    assert json.loads(report.to_json(clean)) == clean


def test_tree_memory_sums_descendants(tmp_path: Path) -> None:
    def process(pid: int, children: str, rss_kib: int) -> None:
        directory = tmp_path / str(pid)
        task = directory / "task" / str(pid)
        task.mkdir(parents=True)
        (task / "children").write_text(children)
        (directory / "status").write_text(f"Name:\tx\nVmRSS:\t   {rss_kib} kB\n")

    process(10, "11 ", 100)
    process(11, "12 ", 200)
    process(12, "", 400)
    process(20, "", 800)
    assert system.tree_rss_kib(10, tmp_path) == 700
    assert system.process_tree(10, tmp_path) == [10, 11, 12]


def test_tree_memory_follows_children_from_all_threads(tmp_path: Path) -> None:
    for pid, tid, children, rss in [(10, 10, "", 100), (10, 13, "11 ", 100), (11, 11, "", 200)]:
        task = tmp_path / str(pid) / "task" / str(tid)
        task.mkdir(parents=True)
        (task / "children").write_text(children)
        (tmp_path / str(pid) / "status").write_text(f"VmRSS:\t{rss} kB\n")
    assert system.tree_rss_kib(10, tmp_path) == 300


def test_generated_clip_is_deterministic_mono_float32_at_the_requested_length() -> None:
    clip: Callable[[], Any] = lambda: make_clip(1.0, seed=3)  # noqa: E731
    first = clip()
    assert first.dtype == np.float32 and first.shape == (SAMPLE_RATE_HZ,)
    assert np.array_equal(first, clip())
    assert float(np.abs(first).max()) <= 1.0
    assert not np.array_equal(first, make_clip(1.0, seed=4))


def test_whole_run_peak_survives_clip_reset() -> None:
    rss = iter([4096, 1024, 2048])
    sampler = ThreadedPeakSampler(lambda: next(rss))
    sampler.reset()
    sampler.reset()
    assert sampler.run_peak_kib() == 4096


@pytest.mark.parametrize("mode", ["spawn", "fork"])
def test_release_rss_counts_only_shared_address_spaces_once(tmp_path: Path, mode: str) -> None:
    fifo = tmp_path / "hold-child"
    os.mkfifo(fifo)
    worker = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            """
import mmap, os, sys
with mmap.mmap(-1, 24 * 1024**2, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as pages:
    for offset in range(0, len(pages), mmap.PAGESIZE):
        pages[offset] = 1
    print("ready", flush=True)
    sys.stdin.read(1)
    if sys.argv[2] == "fork":
        child = os.fork()
        if not child:
            os.close(os.open(sys.argv[1], os.O_RDONLY))
            os._exit(0)
    else:
        child = os.posix_spawn(
            "/bin/true", ["/bin/true"], os.environ,
            file_actions=[(os.POSIX_SPAWN_OPEN, 10, sys.argv[1], os.O_RDONLY, 0)],
        )
    os.waitpid(child, 0)
""",
            str(fifo),
            mode,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert worker.stdin is not None and worker.stdout is not None
        assert select.select([worker.stdout], [], [], 10)[0]
        assert worker.stdout.readline() == b"ready\n"
        sample = system.ReleaseMemorySampler(worker.pid)
        before = sample()
        worker.stdin.write(b"x")
        worker.stdin.flush()
        until = time.monotonic() + 5
        while len(pids := system.process_tree(worker.pid)) < 2:
            assert time.monotonic() < until
            time.sleep(0.01)

        if mode == "spawn":
            try:
                if not system._same_address_space(*pids):
                    pytest.skip("posix_spawn does not share its pre-exec address space")
            except OSError as exc:
                pytest.skip(f"address-space identity is unavailable: {exc}")

        measured = sample()
        assert sample.peak_rss_kib - before >= 20 * 1024
        assert sample.dedup_samples == int(mode == "spawn")
        if mode == "spawn":
            assert measured - before < 4 * 1024
            assert sample.checks_unavailable == 0
        else:
            assert measured == sample.peak_rss_kib
            assert measured - before >= 20 * 1024

        until = time.monotonic() + 5
        while True:
            try:
                fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno != errno.ENXIO or time.monotonic() >= until:
                    raise
                time.sleep(0.01)
            else:
                os.close(fd)
                break
        assert worker.wait(timeout=5) == 0
    finally:
        if worker.poll() is None:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)
        if worker.stdin is not None:
            worker.stdin.close()
        if worker.stdout is not None:
            worker.stdout.close()


@pytest.mark.parametrize("mode", ["shared", "refused", "reused"])
def test_release_rss_conservatively_attributes_child_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    root = tmp_path / "1"
    child = tmp_path / "2"
    root.mkdir()
    child.mkdir()
    (root / "status").write_text("VmRSS:\t4100 kB\n")
    (child / "status").write_text("VmRSS:\t3000 kB\n")
    identity = (1, 0x40, "100")
    read_text = Path.read_text

    def read_status(path: Path) -> str:
        nonlocal identity
        status = read_text(path)
        if path == child / "status" and mode == "reused":
            identity = (1, 0x40, "200")
        return status

    def compare(parent: int, pid: int) -> bool:
        assert (parent, pid) == (1, 2)
        if mode == "refused":
            raise PermissionError(errno.EPERM, "kcmp blocked")
        return True

    monkeypatch.setattr(Path, "read_text", read_status)
    monkeypatch.setattr(system, "process_tree", lambda *_, **_kwargs: [1, 2])
    monkeypatch.setattr(system, "_process_stat", lambda _: identity)
    monkeypatch.setattr(system, "_same_address_space", compare)
    sample = system.ReleaseMemorySampler(1, proc=tmp_path)
    assert sample() == (4100 if mode == "shared" else 7100)
    assert sample.peak_rss_kib == 7100
    assert sample.dedup_samples == int(mode == "shared")
    assert sample.checks_unavailable == int(mode == "refused")


def test_release_rss_skips_unreadable_children_and_requires_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "1"
    unreadable = tmp_path / "2"
    root.mkdir()
    unreadable.mkdir()
    (root / "status").write_text("VmRSS:\t4321 kB\n")
    monkeypatch.setattr(system, "process_tree", lambda *_, **_kwargs: [1, 2, 3])
    read_text = Path.read_text

    def read(path: Path) -> str:
        if path == unreadable / "status":
            raise PermissionError(path)
        return read_text(path)

    monkeypatch.setattr(Path, "read_text", read)
    sample = system.ReleaseMemorySampler(1, proc=tmp_path)
    assert sample() == 4321
    (root / "status").unlink()
    with pytest.raises(FileNotFoundError):
        sample()


def test_release_rss_skips_unreadable_descendant_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "1"
    root.mkdir()
    (root / "status").write_text("VmRSS:\t4321 kB\n")
    child = tmp_path / "2"
    child.mkdir()
    (child / "status").write_text("VmRSS:\t1234 kB\n")

    def children(pid: int, _proc: Path) -> list[int]:
        if pid == 1:
            return [2]
        raise PermissionError(child / "task")

    monkeypatch.setattr(system, "_children", children)
    assert system.ReleaseMemorySampler(1, proc=tmp_path)() == 5555


def test_release_rss_reader_failure_is_surfaced_by_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempted = threading.Event()

    def unreadable(pid: int, *args: object, **kwargs: object) -> list[int]:
        if not attempted.is_set():
            attempted.set()
            raise OSError("cannot read the tree")
        return [pid]

    monkeypatch.setattr(system, "process_tree", unreadable)
    sampler = ThreadedPeakSampler(system.ReleaseMemorySampler(os.getpid()))
    sampler.start()
    try:
        assert attempted.wait(5)
    finally:
        sampler.stop()
    with pytest.raises(OSError, match="cannot read the tree"):
        sampler.run_peak_kib()


def _release_run(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "cold_start_s": 2.0,
        "first_status": "ok",
        "peak_rss_bytes": 1_000_000_000,
        "peak_rss_per_address_space_bytes": 1_000_000_000,
        "address_space_dedup_samples": 0,
        "address_space_checks_unavailable": 0,
        "pinned_cpus": "2,3",
        "host_load": {"before": {"load_1m": 2.0}, "after": {"load_1m": 2.0}},
        "other_busy_cores": 0.25,
        "settle": {"load_before_wait": 2.0, "settle_wait_s": 0.0},
        "cells": [
            {
                "duration_s": duration,
                "times_s": [duration * 0.4] * cfg["repeats"],
                "statuses": {"ok": cfg["repeats"]},
                "warmup_status_counts": {"ok": cfg["warmup"]},
            }
            for duration in cfg["durations_s"]
        ],
    }


@pytest.fixture
def candidate_args(tmp_path: Path) -> list[str]:
    return release_args(safe_model(tmp_path / "model.ser"))


@pytest.mark.parametrize(("gate", "ratio", "rc"), [("u7", 0.4, 0), ("u7", 0.51, 1), ("u8", 0.4, 0)])
def test_release_check_prints_one_json_verdict(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    gate: str,
    ratio: float,
    rc: int,
    candidate_args: list[str],
) -> None:
    def measure(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        assert pin and cfg["threads"] == 2 and cfg["model_path"].endswith("model.ser")
        result = _release_run(cfg)
        result["cells"][2]["times_s"] = [10 * ratio] * cfg["repeats"]
        return result

    monkeypatch.setattr(run, "run_cell", measure)
    assert run.main(["--release-check", gate, *candidate_args]) == rc
    result = json.loads(capsys.readouterr().out)
    assert result["check"] == gate and result["passed"] is (rc == 0)
    assert result["runs"] == 3
    assert result["noisy"] is True and "load average" in result["noisy_reasons"][0]
    assert (result["limit"], result["measured"]) == (
        (0.5, pytest.approx(ratio)) if gate == "u7" else (1_000_000_000, 1_000_000_000)
    )


@pytest.mark.parametrize("peak,passed", [(1_000_000_000, True), (1_000_000_001, False)])
def test_u8_gates_on_worst_rss_per_address_space_and_reports_raw_rss(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    candidate_args: list[str],
    peak: int,
    passed: bool,
) -> None:
    peaks = iter((800_000_000, peak, 850_000_000))

    def measure(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        assert pin
        return _release_run(cfg) | {
            "peak_rss_bytes": 1_200_000_000,
            "peak_rss_per_address_space_bytes": next(peaks),
            "address_space_dedup_samples": 2,
            "address_space_checks_unavailable": 1,
        }

    monkeypatch.setattr(run, "run_cell", measure)
    assert run.main(["--release-check", "u8", *candidate_args]) == int(not passed)
    result = json.loads(capsys.readouterr().out)
    assert result["schema"] == "ser.perf.release/v2"
    assert result["memory_metric"] == "rss_per_address_space"
    assert result["measured"] == peak
    assert result["measurements"][1]["peak_rss_bytes"] == 1_200_000_000
    assert result["measurements"][1]["peak_rss_per_address_space_bytes"] == peak
    assert result["measurements"][1]["address_space_dedup_samples"] == 2
    assert result["measurements"][1]["address_space_checks_unavailable"] == 1
    schema = json.loads(Path(run.__file__).with_name("release.schema.json").read_text())
    result.pop("memory_metric")
    assert validate(result, schema)
    assert "onnxruntime" in result["libraries"]


@pytest.mark.parametrize("option", ["--runs", "--repeats"])
def test_release_refuses_too_few_samples(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
    candidate_args: list[str],
) -> None:
    monkeypatch.setattr(run, "run_cell", lambda cfg, pin: _release_run(cfg))
    with pytest.raises(SystemExit) as exc:
        run.main(
            [
                "--release-check",
                "u7",
                option,
                "29" if option == "--repeats" else "2",
                *candidate_args,
            ]
        )
    assert exc.value.code == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize("gate", ["u7", "u8"])
def test_release_fails_for_stand_in(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], gate: str
) -> None:
    monkeypatch.setattr(run, "run_cell", lambda cfg, pin: _release_run(cfg))
    rc = run.main(["--release-check", gate, "--stand-in"])
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] is False
    assert result["error"] == "stand_in_model" and rc == 1


def test_release_checks_first_call_limit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], candidate_args: list[str]
) -> None:
    monkeypatch.setattr(
        run, "run_cell", lambda cfg, pin: _release_run(cfg) | {"cold_start_s": 20.01}
    )
    assert run.main(["--release-check", "u7", *candidate_args]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["first_result_s"] == 20.01 and result["passed"] is False


def test_release_rejects_non_ok_first_result(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], candidate_args: list[str]
) -> None:
    monkeypatch.setattr(
        run, "run_cell", lambda cfg, pin: _release_run(cfg) | {"first_status": "language_unproven"}
    )
    assert run.main(["--release-check", "u8", *candidate_args]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["failures"][0] == {
        "run": 1,
        "duration_s": 2.0,
        "phase": "first_result",
        "status": "language_unproven",
    }


@pytest.mark.parametrize("status", ["language_unproven", "timeout", "error"])
def test_release_identifies_non_ok_timed_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: str,
    candidate_args: list[str],
) -> None:
    def measure(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        result = _release_run(cfg)
        result["cells"][1]["statuses"] = {"ok": 29, status: 1}
        return result

    monkeypatch.setattr(run, "run_cell", measure)
    assert run.main(["--release-check", "u8", *candidate_args]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["failures"][0] == {
        "run": 1,
        "duration_s": 5.0,
        "phase": "timed",
        "status": status,
        "count": 1,
    }


@pytest.mark.parametrize("check", ["u7", "u8"])
@pytest.mark.parametrize(("status", "passed"), [("timeout", False), ("low_confidence", True)])
def test_release_reports_warmup_status_separately(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    candidate_args: list[str],
    check: str,
    status: str,
    passed: bool,
) -> None:
    def measure(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        warmup = cfg["warmup"]
        repeats = cfg["repeats"]

        class ScriptedAnalyzer(FakeAnalyzer):
            def analyze(
                self, audio: Any, *, sample_rate_hz: int, language: str | None = None
            ) -> dict[str, str]:
                self.status = status if self.calls < warmup else "ok"
                return super().analyze(audio, sample_rate_hz=sample_rate_hz, language=language)

        result = _release_run(cfg)
        result["cells"] = [
            measure_cell(
                ScriptedAnalyzer(),
                duration_s=duration,
                repeats=repeats,
                warmup=warmup,
                clock=FakeClock([0.0, duration * 0.25] * repeats),
                sampler=FakeSampler(),
            )
            for duration in cfg["durations_s"]
        ]
        return result

    monkeypatch.setattr(run, "run_cell", measure)
    assert run.main(["--release-check", check, *candidate_args]) == int(not passed)
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] is passed
    schema = json.loads(Path(run.__file__).with_name("release.schema.json").read_text())
    assert not validate(result, schema)
    count = result["warmup"]
    cell = result["measurements"][0]["cells"][0]
    assert cell["warmup_status_counts"] == {status: count}
    assert cell["statuses"] == [{"status": "ok", "count": result["repeats"]}]
    if passed:
        assert result["failures"] == []
    else:
        assert result["failures"][0] == {
            "run": 1,
            "duration_s": 2.0,
            "phase": "warmup",
            "status": status,
            "count": count,
        }


def test_load_worker_exits_when_parent_is_lost(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parents = iter([42, 42, 1])
    clock = FakeClock([1.0, 1.0])
    monkeypatch.setattr(load.os, "getppid", lambda: next(parents))
    monkeypatch.setattr(load.time, "monotonic", clock)
    load._burn(42, 60.0)
    assert capsys.readouterr().out == "ready\n"
    assert clock.now == 2.0


def test_stand_in_scratch_avoids_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = tmp_path / "checkout"
    repo.mkdir()
    monkeypatch.setattr(run, "REPO_ROOT", repo)
    paths: list[Path] = []

    def measure(args: Any, model_path: Path) -> int:
        assert model_path.exists()
        assert not model_path.is_relative_to(repo)
        assert not args.out_dir.is_relative_to(repo)
        paths.append(model_path.parent)
        return 0

    monkeypatch.setattr(run, "_budget_mode", measure)
    assert run.main(["--stand-in", "--budget", "30"]) == 0
    assert paths and not paths[0].exists()
    assert list(repo.iterdir()) == []


def test_failed_full_run_exits_nonzero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def measure(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        return _release_run(cfg) | {
            "cells": [],
            "first_status": None,
            "pinned_cpus": None,
            "starts": {"cold": {"status": "timeout", "seconds": 60.0}},
            "worker_start_timeout_s": 60.0,
        }

    monkeypatch.setattr(run, "run_cell", measure)
    assert (
        run.main(["--stand-in", "--threads", "1", "--runs", "1", "--out-dir", str(tmp_path)]) == 1
    )


def test_failed_cold_start_has_no_warm_start(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []

    def attempt(cfg: dict[str, Any], phase: str, timeout_s: float) -> None:
        attempts.append(phase)

    monkeypatch.setattr(run, "_load_attempt", attempt)
    monkeypatch.setattr(system, "tree_rss_kib", lambda pid: 0)
    run.run_cell_child({"threads": 1, "durations_s": [2.0], "contention": True})
    assert attempts == ["cold", "cold_retry"]


def test_worker_options_are_forwarded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], candidate_args: list[str]
) -> None:
    monkeypatch.setattr(run.os, "nice", lambda _: 0)

    def measure(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        assert cfg["worker_nice"] == 5 and cfg["worker_start_timeout_s"] == 300.0
        return _release_run(cfg)

    monkeypatch.setattr(run, "run_cell", measure)
    assert (
        run.main(
            [
                "--release-check",
                "u8",
                "--worker-nice",
                "5",
                "--worker-start-timeout",
                "300",
                *candidate_args,
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["worker_nice"] == 5 and result["worker_start_timeout_s"] == 300.0


def test_contention_matrix_and_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run.os, "nice", lambda _: 0)
    monkeypatch.setattr(run, "_full_run", lambda args, path: 0)
    with pytest.raises(SystemExit) as exc:
        run.main(["--contention", "--repeats", "29", "--stand-in"])
    assert exc.value.code == 2
    assert run.CONTENTION_PROCESSES == (0, 1, 2, 4, 16)


def test_aggregation_counts_missing_start_and_returned_timeouts() -> None:
    runs = _run([1.0, 1.0])
    runs[0]["starts"] = {"cold": {"status": "ready", "seconds": 1.2}}
    runs[0]["cells"][0].update(p99_s=2.0, statuses={"ok": 8, "timeout": 2})
    runs[1] = {"starts": {"cold": {"status": "timeout", "seconds": 60.0}}, "cells": []}
    result = report.aggregate_runs(runs)
    assert result["startup"]["cold"]["timeouts"] == 1
    assert result["startup"]["cold"]["attempts"] == 2
    assert result["startup"]["cold"]["ready_s"] == 1.2
    row = result["durations"][0]
    assert (row["runs"], row["calls"], row["timeouts"], row["p99_s"]) == (1, 10, 2, 2.0)


def test_load_worker_exits_when_its_watchdog_is_already_expired() -> None:
    worker = subprocess.run(
        [sys.executable, "-m", "perf.load", str(os.getpid()), str(time.monotonic())],
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert worker.returncode == 0 and worker.stdout == b""


def test_cell_child_exits_if_parent_was_lost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "run_cell_child", lambda cfg: 0)
    with pytest.raises(SystemExit) as exc:
        run.main(["--cell-child", '{"parent_pid": 0}'])
    assert exc.value.code == 1


def test_contention_report_explains_core_share() -> None:
    document = _document(False)
    document["settings"] = {"contention": True}
    document["results"][0]["estimated_core_share"] = run._core_share(2, 19, 1)
    markdown = report.render_markdown(document)
    assert run._core_share(2, 19, 0) == 1
    assert run._core_share(2, 19, 1) == pytest.approx(15 / 1039)
    assert run._core_share(2, 0, 16) == pytest.approx(1 / 9)
    assert "Sharing a CPU with a busy process can delay" in markdown
    assert "Estimated core share |" in markdown and "1.44% |" in markdown


def test_settle_waits_for_the_load_average_to_fall_to_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads = iter([2.3, 1.6, 1.0, 0.4])
    slept: list[float] = []
    monkeypatch.setattr(system, "load_average", lambda: next(loads))
    monkeypatch.setattr(run.time, "sleep", slept.append)
    monkeypatch.setattr(run.time, "monotonic", FakeClock([0.0, 5.0, 10.0, 15.0]))
    assert run._settle(1.0, 600.0) == {"load_before_wait": 2.3, "settle_wait_s": 30.0}
    assert slept == [run.SETTLE_POLL_S] * 2


def test_settle_gives_up_at_its_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(system, "load_average", lambda: 3.0)
    monkeypatch.setattr(run.time, "sleep", slept.append)
    monkeypatch.setattr(run.time, "monotonic", FakeClock([0.0, 5.0, 4.0, 5.0, 1.0]))
    assert run._settle(1.0, 10.0) == {"load_before_wait": 3.0, "settle_wait_s": 15.0}
    assert len(slept) == 2


def test_a_release_run_settles_before_it_reads_the_load(monkeypatch: pytest.MonkeyPatch) -> None:
    class Settled(Exception):
        pass

    def settle(limit: float, timeout_s: float) -> None:
        assert (limit, timeout_s) == (1.0, run.SETTLE_LIMIT_S)
        raise Settled

    monkeypatch.setattr(run, "_settle", settle)
    monkeypatch.setattr(system, "load_snapshot", lambda: pytest.fail("read the load first"))
    with pytest.raises(Settled):
        run.run_cell({"threads": 2, "settle_load": 1.0}, pin=False)


def test_release_runs_ask_to_settle_and_other_runs_do_not(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    candidate_args: list[str],
) -> None:
    seen: list[object] = []

    def measure(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        seen.append(cfg.get("settle_load"))
        return _release_run(cfg)

    monkeypatch.setattr(run, "run_cell", measure)
    run.main(["--release-check", "u8", *candidate_args])
    assert seen == [1.0] * 3
    seen.clear()
    run.main(["--stand-in", "--threads", "1", "--runs", "1", "--out-dir", str(tmp_path)])
    assert seen == [None]
    capsys.readouterr()


class _FakeChild:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        events = [
            {"event": "cold", "status": "ready", "seconds": 1.0},
            {"event": "first_result", "status": "ok"},
            {"event": "done", "peak_rss_bytes": 1, "cells": [], "cpu_seconds": 0.0},
        ]
        self.stdout = iter(run.MARKER + json.dumps(event) + "\n" for event in events)
        self.returncode = 0
        self.pid = 0

    def __enter__(self) -> _FakeChild:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def wait(self) -> int:
        return 0


@pytest.mark.parametrize(
    ("settle_load", "expected"),
    [(1.0, {"load_before_wait": 2.3, "settle_wait_s": 45.0}), (None, None)],
)
def test_a_cell_records_how_long_it_waited_for_the_load_to_settle(
    monkeypatch: pytest.MonkeyPatch, settle_load: float | None, expected: object
) -> None:
    monkeypatch.setattr(
        run, "_settle", lambda limit, timeout_s: {"load_before_wait": 2.3, "settle_wait_s": 45.0}
    )
    monkeypatch.setattr(run.subprocess, "Popen", _FakeChild)
    monkeypatch.setattr(system, "load_snapshot", lambda: {"load_1m": 0.5})
    monkeypatch.setattr(system, "system_busy_cores_seconds", lambda: 0.0)
    done = run.run_cell({"threads": 2, "settle_load": settle_load}, pin=False)
    assert done["settle"] == expected


def test_performance_loader_uses_v3_from_the_artifact(tmp_path: Path) -> None:
    from tests.suites.unit.analysis.test_analyzer_inputs import (
        contrast_model,
        direct_contrast_scores,
    )

    path = contrast_model(tmp_path / "v3.ser", 3)
    digest = release_args(path)[-1]
    cfg = {
        "profile": "fast",
        "model_path": path,
        "model_sha256": digest,
        "allow_legacy": False,
        "worker_nice": 0,
        "worker_start_timeout_s": 60.0,
    }
    probabilities: list[dict[str, float] | None] = []

    class ObserveScores:
        def analyze(self, audio: Any, *, sample_rate_hz: int, language: Any = None) -> Any:
            record = analyzer.analyze(audio, sample_rate_hz=sample_rate_hz, language=language)
            probabilities.append(record["labels"])
            return record

    probe = make_clip(0.7)[::2].copy()
    expected_probe = direct_contrast_scores(path, probe, 8000, 3)[0]
    with run._load(cfg, 1) as analyzer:
        assert analyzer.model_manifest.identity.model_sha256 == digest
        observed_probe = analyzer.analyze(probe, sample_rate_hz=8000)
        assert observed_probe["labels"] == pytest.approx(expected_probe, abs=1e-12, rel=0)
        cell = measure_cell(
            ObserveScores(),
            duration_s=0.35,
            repeats=2,
            warmup=1,
            clock=time.monotonic,
            sampler=FakeSampler(),
        )
    assert cell["statuses"] == {"ok": 2}
    assert cell["warmup_status_counts"] == {"ok": 1}
    expected = direct_contrast_scores(path, make_clip(0.35), SAMPLE_RATE_HZ, 3)[0]
    assert probabilities == [pytest.approx(expected, abs=1e-12, rel=0)] * 3


@pytest.mark.parametrize("profile", ["medium", "accurate"])
@pytest.mark.parametrize("use_stand_in", [False, True])
def test_full_run_supports_medium_and_accurate_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profile: Any,
    use_stand_in: bool,
) -> None:
    from ser.api import UtteranceAnalyzer

    out_dir = tmp_path / "out"
    inspected: list[str] = []
    seen_profiles: list[str] = []
    orig_inspect = UtteranceAnalyzer.inspect_model

    def spy_inspect(**kwargs: Any) -> Any:
        inspected.append(kwargs["profile"])
        return orig_inspect(**kwargs)

    def fake_cell(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        seen_profiles.append(cfg["profile"])
        return {
            **_release_run(cfg),
            "load_s": 0.5,
            "idle_rss_mib": 128.0,
            "peak_rss_mib": 256.0,
            "starts": {"cold": {"status": "ready", "seconds": 1.0}},
            "cells": [
                {
                    "duration_s": duration,
                    "times_s": [0.1] * cfg["repeats"],
                    "statuses": {"ok": cfg["repeats"]},
                    "warmup_status_counts": {"ok": cfg["warmup"]},
                    "p50_s": 0.1,
                    "p95_s": 0.12,
                    "p99_s": 0.15,
                    "rtf_p50": 0.1 / duration,
                    "rtf_p95": 0.12 / duration,
                    "peak_rss_mib": 200.0,
                }
                for duration in cfg["durations_s"]
            ],
        }

    source_args = (
        ["--stand-in"]
        if use_stand_in
        else ["--model-path", str(safe_model(tmp_path / f"{profile}.ser", profile=profile))]
    )
    monkeypatch.setattr(UtteranceAnalyzer, "inspect_model", spy_inspect)
    monkeypatch.setattr(run, "run_cell", fake_cell)
    rc = run.main(
        [
            "--profile",
            profile,
            *source_args,
            "--threads",
            "2",
            "--durations",
            "2",
            "--repeats",
            "2",
            "--runs",
            "1",
            "--out-dir",
            str(out_dir),
        ]
    )
    capsys.readouterr()
    assert rc == 0
    assert inspected == [profile]
    assert seen_profiles == [profile]
    written = list(out_dir.glob("*.json"))
    assert len(written) == 1
    doc = json.loads(written[0].read_text())
    assert doc["model"]["profile"] == profile
    assert doc["model"]["stand_in"] is use_stand_in
    md = (out_dir / f"{written[0].stem}.md").read_text()
    assert f"({profile})" in md


@pytest.mark.parametrize("profile", ["medium", "accurate"])
def test_budget_and_cell_loader_forward_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profile: str,
) -> None:
    from ser.api import UtteranceAnalyzer

    loaded_calls: list[dict[str, Any]] = []

    class _ContextAnalyzer(FakeAnalyzer):
        def __enter__(self) -> _ContextAnalyzer:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def fake_load(**kwargs: Any) -> _ContextAnalyzer:
        loaded_calls.append(kwargs)
        return _ContextAnalyzer()

    monkeypatch.setattr(UtteranceAnalyzer, "load", fake_load)
    assert run.main(["--stand-in", "--profile", profile, "--budget", "30"]) == 0
    assert "PASS:" in capsys.readouterr().out
    assert loaded_calls[-1]["profile"] == profile
    assert loaded_calls[-1]["allow_legacy_baseline"] is True

    model_file = tmp_path / f"{profile}.ser"
    cfg = {
        "profile": profile,
        "model_path": str(model_file),
        "model_sha256": "b" * 64,
        "allow_legacy": False,
        "worker_nice": 5,
        "worker_start_timeout_s": 60.0,
    }
    with run._load(cfg, 2):
        pass
    assert loaded_calls[-1]["profile"] == profile
    assert loaded_calls[-1]["model_path"] == str(model_file)
    assert loaded_calls[-1]["expected_sha256"] == "b" * 64


class _Xlsr1024Config:
    hidden_size = 1024
    _commit_hash = "13c621bf60edceade45b15915ef17bfbe73e4979"
    conv_kernel = (400,)
    conv_stride = (320,)


class _Xlsr1024Output:
    def __init__(self, hidden: Any) -> None:
        self.last_hidden_state = hidden


class _Xlsr1024Extractor:
    def __call__(
        self,
        audio: Any,
        *,
        sampling_rate: int,
        return_tensors: str,
        padding: bool,
    ) -> dict[str, object]:
        del sampling_rate, return_tensors, padding
        return {"input_values": np.asarray(audio, dtype=np.float32)}


class _Xlsr1024EncoderModel:
    """Stand-in XLS-R 300M encoder with the real 1,024 hidden width (2,048 pooled)."""

    def __init__(self) -> None:
        self._config = _Xlsr1024Config()
        self._proj = np.random.default_rng(7).normal(0.0, 0.25, size=(4, 1024)).astype(np.float32)

    @property
    def config(self) -> _Xlsr1024Config:
        return self._config

    def eval(self) -> object:
        return self

    def __call__(self, **kwargs: object) -> _Xlsr1024Output:
        raw = np.asarray(kwargs["input_values"], dtype=np.float32)
        step = self._config.conv_stride[0]
        kernel = self._config.conv_kernel[0]
        frame_count = max(1, 1 + (int(raw.size) - kernel) // step)
        stats = np.array(
            [
                float(np.mean(raw)),
                float(np.std(raw)),
                float(np.mean(np.abs(raw))),
                float(np.max(np.abs(raw))),
            ],
            dtype=np.float32,
        )
        frame = stats @ self._proj
        frames = np.broadcast_to(frame, (frame_count, 1024)).copy()
        return _Xlsr1024Output(frames[np.newaxis, :, :])


def _load_xlsr1024_medium_worker(request: Any) -> Any:
    """Module-level worker loader exercising real load_medium + load_medium_head at width 2,048."""
    from unittest.mock import patch

    import ser._internal.analysis.medium as medium_module
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.repr.hf_xlsr import XLSRBackend

    def _offline_encoder(model_id: str, *, max_chunk_seconds: float) -> XLSRBackend:
        assert model_id == default_profile_model_id("medium")
        return XLSRBackend(
            model_id=model_id,
            max_chunk_seconds=max_chunk_seconds,
            device="cpu",
            dtype="float32",
            feature_extractor=_Xlsr1024Extractor(),
            model=_Xlsr1024EncoderModel(),
        )

    with (
        patch.object(medium_module, "_require_medium_dependencies", lambda: None),
        patch.object(medium_module, "build_offline_xlsr_encoder", _offline_encoder),
    ):
        return medium_module.load_medium(request)


def test_medium_stand_in_runs_through_real_loader_and_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from perf.stand_in import write_stand_in

    import ser._internal.analysis.backend as backend_module
    from ser.api import UtteranceAnalyzer

    stand_in_path = write_stand_in(tmp_path / "medium-stand-in.ser", profile="medium")
    manifest = UtteranceAnalyzer.inspect_model(profile="medium", model_path=stand_in_path)
    assert manifest.identity.profile == "medium"
    assert manifest.artifact_format == "safe"
    assert run._stand_in_manifest(manifest) is True

    monkeypatch.setattr(
        backend_module,
        "backend_loaders",
        lambda: {"medium": _load_xlsr1024_medium_worker},
    )
    monkeypatch.setattr(run.os, "nice", lambda _: 0)
    assert (
        run.main(
            [
                "--stand-in",
                "--profile",
                "medium",
                "--threads",
                "1",
                "--worker-nice",
                "0",
                "--budget",
                "30",
            ]
        )
        == 0
    )
    assert "PASS:" in capsys.readouterr().out


def test_accurate_stand_in_matches_whisper_pooled_width_through_loader(tmp_path: Path) -> None:
    from perf.stand_in import write_stand_in

    from ser._internal.models.training_support import ModelCandidate, load_secure_model
    from ser._internal.repr import EncodedSequence
    from ser._internal.runtime.accurate_execution import run_accurate_inference_once
    from ser.api import UtteranceAnalyzer
    from ser.config import reload_settings

    stand_in_path = write_stand_in(tmp_path / "accurate-stand-in.ser", profile="accurate")
    manifest = UtteranceAnalyzer.inspect_model(profile="accurate", model_path=stand_in_path)
    assert manifest.identity.profile == "accurate"
    assert manifest.artifact_format == "safe"
    assert run._stand_in_manifest(manifest) is True

    settings = reload_settings()
    loaded = load_secure_model(
        ModelCandidate(stand_in_path, "skops", encoder_profile="accurate"),
        settings,
    )
    assert loaded.expected_feature_size == 2560

    rng = np.random.default_rng(3)
    whisper_embeddings = rng.normal(size=(4, 1280)).astype(np.float32)
    encoded = EncodedSequence(
        embeddings=whisper_embeddings,
        frame_start_seconds=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        frame_end_seconds=np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
        backend_id="hf_whisper",
    )

    def _predict(model: Any, matrix: Any) -> list[str]:
        return [str(label) for label in model.predict(matrix)]

    def _proba(
        model: Any, matrix: Any, rows: int
    ) -> tuple[list[float], list[dict[str, float] | None]]:
        probs = np.asarray(model.predict_proba(matrix), dtype=np.float64)
        classes = [str(c) for c in model.classes_]
        assert probs.shape == (rows, len(classes))
        return (
            [float(np.max(row)) for row in probs],
            [dict(zip(classes, map(float, row), strict=True)) for row in probs],
        )

    inference = run_accurate_inference_once(
        loaded_model=loaded,
        encoded=encoded,
        runtime_config=settings.accurate_runtime,
        predict_labels=_predict,
        confidence_and_probabilities=_proba,
    )
    assert len(inference.frames) == 2
    for frame in inference.frames:
        assert frame.probabilities is not None
        assert sum(frame.probabilities.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_budget_mode_passes_first_proven_language_for_policy_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profile: Any,
) -> None:
    import ser._internal.analysis.backend as backend_module
    from ser._internal.models.artifact_safe import ReadingPolicy
    from ser.api import UtteranceAnalyzer

    policy = ReadingPolicy(None, "es-pt", ("es", "pt"))
    path = safe_model(tmp_path / f"policy-{profile}.ser", profile=profile, reading_policy=policy)

    if profile in ("fast", "medium"):
        if profile == "medium":
            monkeypatch.setattr(
                backend_module,
                "backend_loaders",
                lambda: {"medium": _load_xlsr1024_medium_worker},
            )
        monkeypatch.setattr(run.os, "nice", lambda _: 0)
        rc = run.main(
            [
                "--profile",
                profile,
                "--model-path",
                str(path),
                "--threads",
                "1",
                "--worker-nice",
                "0",
                "--budget",
                "30",
            ]
        )
        assert rc == 0
        assert "PASS:" in capsys.readouterr().out
        return

    real_manifest = UtteranceAnalyzer.inspect_model(profile="accurate", model_path=path)

    class _PolicyCheckingAnalyzer(FakeAnalyzer):
        model_manifest = real_manifest

        def __enter__(self) -> _PolicyCheckingAnalyzer:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

        def analyze(
            self, audio: Any, *, sample_rate_hz: int, language: str | None = None
        ) -> dict[str, str]:
            self.status = (
                "ok"
                if real_manifest.proven_languages is None
                or language in real_manifest.proven_languages
                else "language_unproven"
            )
            return super().analyze(audio, sample_rate_hz=sample_rate_hz, language=language)

    seen: list[_PolicyCheckingAnalyzer] = []

    def _load_accurate(**kwargs: Any) -> _PolicyCheckingAnalyzer:
        assert kwargs["profile"] == "accurate"
        instance = _PolicyCheckingAnalyzer()
        seen.append(instance)
        return instance

    monkeypatch.setattr(UtteranceAnalyzer, "load", _load_accurate)
    assert run.main(["--profile", "accurate", "--model-path", str(path), "--budget", "30"]) == 0
    assert "PASS:" in capsys.readouterr().out
    assert seen and seen[0].languages == ["es"]


@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_full_run_passes_first_proven_language_for_policy_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profile: Any,
) -> None:
    from ser._internal.models.artifact_safe import ReadingPolicy

    policy = ReadingPolicy(None, "pt-en", ("pt", "en"))
    path = safe_model(tmp_path / f"full-{profile}.ser", profile=profile, reading_policy=policy)
    out_dir = tmp_path / "out"
    captured_cfgs: list[dict[str, Any]] = []

    class _StrictLanguageAnalyzer(FakeAnalyzer):
        def analyze(
            self, audio: Any, *, sample_rate_hz: int, language: str | None = None
        ) -> dict[str, str]:
            self.status = "ok" if language == "pt" else "language_unproven"
            return super().analyze(audio, sample_rate_hz=sample_rate_hz, language=language)

    child_analyzer = _StrictLanguageAnalyzer()

    def fake_cell(cfg: dict[str, Any], pin: bool) -> dict[str, Any]:
        del pin
        captured_cfgs.append(dict(cfg))
        monkeypatch.setattr(run, "_load_attempt", lambda _c, _p, _t: child_analyzer)
        monkeypatch.setattr(system, "tree_rss_kib", lambda _pid: 1024)
        monkeypatch.setattr(run.time, "sleep", lambda _s: None)
        run.run_cell_child(cfg)
        lines = [
            json.loads(line[len(run.MARKER) :])
            for line in capsys.readouterr().out.splitlines()
            if line.startswith(run.MARKER)
        ]
        events = {item["event"]: item for item in lines}
        done = events["done"]
        return {
            **done,
            "cold_start_s": 0.5,
            "first_status": events["first_result"]["status"],
            "load_s": 0.2,
            "starts": {"cold": {"status": "ready", "seconds": 0.2}},
            "other_busy_cores": 0.0,
            "intentional_busy_cores": 0.0,
            "pinned_cpus": "0",
            "settle": None,
            "host_load": {"before": {"load_1m": 0.1}, "after": {"load_1m": 0.1}},
        }

    monkeypatch.setattr(run, "run_cell", fake_cell)
    rc = run.main(
        [
            "--profile",
            profile,
            "--model-path",
            str(path),
            "--threads",
            "1",
            "--durations",
            "2",
            "--repeats",
            "2",
            "--warmup",
            "1",
            "--runs",
            "1",
            "--out-dir",
            str(out_dir),
        ]
    )
    capsys.readouterr()
    assert rc == 0
    assert len(captured_cfgs) == 1
    assert captured_cfgs[0]["language"] == "pt"
    assert child_analyzer.languages == ["pt"] * 4
    written = list(out_dir.glob("*.json"))
    assert len(written) == 1
    doc = json.loads(written[0].read_text())
    assert doc["status"]["non_ok_records"] == 0
    assert doc["status"]["failed_runs"] == 0
