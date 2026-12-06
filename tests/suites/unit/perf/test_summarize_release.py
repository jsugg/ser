"""Release evidence summary CLI checks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


def _verdict(check: str) -> dict[str, Any]:
    sha = "a" * 64
    return {
        "schema": "ser.perf.release/v1",
        "check": check,
        "limit": 0.5 if check == "u7" else 1_000_000_000,
        "unit": "real_time_factor" if check == "u7" else "bytes",
        "measured": 0.2 if check == "u7" else 500_000_000,
        "runs": 3,
        "requested_runs": 3,
        "passed": True,
        "model_source": "explicit",
        "requested_model_sha256": sha,
        "model": {
            "model_id": "model-x",
            "model_sha256": sha,
            "profile": "fast",
            "label_set_id": "labels-v1",
            "artifact_format": "safe",
            "policy": {
                "confidence_floor": None,
                "proven_language_set_id": None,
                "proven_languages": None,
            },
            "provenance": {
                "payload_sha256": sha,
                "encoder": "none",
                "datasets": [
                    {
                        "name": "data",
                        "licence": "MIT",
                        "licence_class": "open",
                        "source": "https://example.org",
                    }
                ],
            },
        },
        "failures": [],
        "ser": {"commit": "d" * 40, "dirty": False},
        "analyser": {"record_version": "ser.utterance/v2", "version": "1.2.3"},
        "machine": {
            "cpu_model": "cpu",
            "cores": 8,
            "mem_total_gib": 16,
            "kernel": "linux",
            "python": "3.12",
        },
        "libraries": {
            name: "1" for name in ("numpy", "numba", "llvmlite", "scipy", "scikit-learn", "librosa")
        },
        "started_utc": "2026-01-01T00:00:00Z",
        "ended_utc": "2026-01-01T00:01:00Z",
        "threads": 2,
        "pinned_cpus": "0,1",
        "repeats": 30,
        "warmup": 3,
        "worker_nice": 5,
        "worker_start_timeout_s": 60,
        "max_load_before": 1,
        "max_other_busy_cores": 0.5,
        "clip_encoding": "float32",
        "clip_durations": [2, 5, 10, 30],
        "noisy": False,
        "clean_host": True,
        "noisy_reasons": [],
        "measurements": [
            {
                "run": 1,
                "first_result_s": 8,
                "first_status": "ok",
                "peak_rss_bytes": 500_000_000,
                "pinned_cpus": "0,1",
                "cold_status": "ready",
                "cold_ready_s": 7,
                "load_before_wait": 0.1,
                "settle_wait_s": 0,
                "load_before": 0.1,
                "load_after": 0.2,
                "other_busy_cores": 0,
                "cells": [
                    {
                        "duration_s": 2,
                        "calls": 30,
                        "times_s": [0.4],
                        "statuses": [{"status": "ok", "count": 30}],
                        "warmup_status_counts": {"ok": 3},
                    }
                ],
            }
            for _ in range(3)
        ],
        "first_result_s": 8 if check == "u7" else None,
        "first_result_limit_s": 20,
        "clips": [{"duration_s": 2, "calls": 30, "p95_s": 0.4}] if check == "u7" else [],
    }


def _write_pair(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    u7, u8 = _verdict("u7"), _verdict("u8")
    (tmp_path / "u7.json").write_text(json.dumps(u7))
    (tmp_path / "u8.json").write_text(json.dumps(u8))
    return tmp_path, u7, u8


def _run(path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "perf.summarize_release", str(path), *args],
        text=True,
        capture_output=True,
    )


def test_passing_pair_prints_markdown_and_json(tmp_path: Path) -> None:
    path, _, _ = _write_pair(tmp_path)
    md = _run(path)
    assert md.returncode == 0 and "PASS" in md.stdout and "model-x" in md.stdout
    assert "first_result_s" in md.stdout and "p95 RTF" in md.stdout
    result = _run(path, "--json")
    assert result.returncode == 0
    assert json.loads(result.stdout) == {
        "verdict": "PASS",
        "commit": "d" * 40,
        "version": "1.2.3",
        "model_id": "model-x",
        "model_sha256": "a" * 64,
        "first_result_s": 8,
        "p95_rtf": 0.2,
        "peak_rss_mib": 500_000_000 / (1024 * 1024),
        "host_cpu": "cpu",
        "host_ram_gib": 16,
    }


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("noisy", "clean_host"),
        ("slow", "first_result_s"),
        ("sha", "model_sha256"),
        ("dirty", "dirty"),
    ],
)
def test_failed_pair_lists_check(tmp_path: Path, case: str, reason: str) -> None:
    path, u7, u8 = _write_pair(tmp_path)
    if case == "noisy":
        u8["clean_host"] = False
    elif case == "slow":
        u7["first_result_s"] = 21
    elif case == "sha":
        u8["model"]["model_sha256"] = "b" * 64
    else:
        u7["ser"]["dirty"] = True
    (path / "u7.json").write_text(json.dumps(u7))
    (path / "u8.json").write_text(json.dumps(u8))
    result = _run(path)
    assert result.returncode == 1 and reason in result.stderr


def test_summarize_preserves_both_rss_peaks(tmp_path: Path) -> None:
    path, _, u8 = _write_pair(tmp_path)
    u8["schema"] = "ser.perf.release/v2"
    u8["memory_metric"] = "rss_per_address_space"
    u8["libraries"]["onnxruntime"] = "1.24.2"
    for measurement in u8["measurements"]:
        measurement["peak_rss_per_address_space_bytes"] = 500_000_000
        measurement["address_space_dedup_samples"] = 1
        measurement["address_space_checks_unavailable"] = 0
        measurement["peak_rss_bytes"] = 1_200_000_000
    (path / "u8.json").write_text(json.dumps(u8))

    result = _run(path, "--json")
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["peak_rss_per_address_space_mib"] == 500_000_000 / 1024**2
    assert summary["peak_rss_mib"] == 1_200_000_000 / 1024**2


def test_missing_file_is_a_failure(tmp_path: Path) -> None:
    (tmp_path / "u7.json").write_text("{}")
    result = _run(tmp_path)
    assert result.returncode == 1 and "u8.json" in result.stderr


@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        (b"[]", "schema"),
        (b'{"ser": null}', "$.ser"),
        (b"{", "cannot read JSON"),
        (b"\xff", "cannot read JSON"),
    ],
)
def test_invalid_verdict_still_reports_failures_from_both_files(
    tmp_path: Path, invalid: bytes, reason: str
) -> None:
    path, _, u8 = _write_pair(tmp_path)
    (path / "u7.json").write_bytes(invalid)
    u8["clean_host"] = False
    u8["passed"] = False
    (path / "u8.json").write_text(json.dumps(u8))

    result = _run(path, "--json")
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "u7.json" in result.stderr and reason in result.stderr
    assert "u8.json: clean_host must be true" in result.stderr
    assert "u8.json: passed must be true" in result.stderr
    assert json.loads(result.stdout)["verdict"] == "FAIL"


@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_summarize_accepts_supported_profiles(tmp_path: Path, profile: str) -> None:
    path, u7, u8 = _write_pair(tmp_path)
    encoder: object = (
        "none"
        if profile == "fast"
        else {
            "name": f"org/{profile}-encoder",
            "licence": "Apache-2.0",
            "licence_class": "open",
            "source": "https://example.org/encoder",
        }
    )
    for item, name in ((u7, "u7.json"), (u8, "u8.json")):
        item["model"]["profile"] = profile
        item["model"]["provenance"]["encoder"] = encoder
        (path / name).write_text(json.dumps(item))
    result = _run(path, "--json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["verdict"] == "PASS"


def test_summarize_rejects_unsupported_or_mismatched_profiles(tmp_path: Path) -> None:
    unsupported_dir = tmp_path / "unsupported"
    unsupported_dir.mkdir()
    _, u7, u8 = _write_pair(unsupported_dir)
    u7["model"]["profile"] = "accurate-research"
    u8["model"]["profile"] = "accurate-research"
    (unsupported_dir / "u7.json").write_text(json.dumps(u7))
    (unsupported_dir / "u8.json").write_text(json.dumps(u8))
    bad = _run(unsupported_dir, "--json")
    assert bad.returncode == 1
    assert "$.model.profile" in bad.stderr

    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    _, u7_m, u8_m = _write_pair(mismatch_dir)
    u7_m["model"]["profile"] = "medium"
    u8_m["model"]["profile"] = "accurate"
    (mismatch_dir / "u7.json").write_text(json.dumps(u7_m))
    (mismatch_dir / "u8.json").write_text(json.dumps(u8_m))
    diff = _run(mismatch_dir, "--json")
    assert diff.returncode == 1
    assert "model.profile: u7 and u8 values differ" in diff.stderr
