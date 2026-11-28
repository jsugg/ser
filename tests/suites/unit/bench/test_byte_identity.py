"""Replay from archived predictions is byte-identical and leaks no machine detail."""

from __future__ import annotations

import getpass
import json
import re
import socket
from pathlib import Path

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.errors import OutputExistsError, RunIntegrityError
from ser._internal.bench.render import render_markdown
from ser._internal.bench.replay import replay_run
from ser._internal.bench.schemas import validate

TIMESTAMP = re.compile(rb"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


def _archived(tmp_path: Path, spec: synth.BundleSpec) -> tuple[synth.WrittenBundle, Path]:
    bundle = synth.write_bundle(spec, tmp_path / "bundle")
    run_dir = tmp_path / "run"
    _runs.write_run_dir(bundle, run_dir)
    return bundle, run_dir


@PENDING
def test_two_replays_write_identical_bytes(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    first = replay_run(bundle.root, run_dir, tmp_path / "a")
    second = replay_run(bundle.root, run_dir, tmp_path / "b")
    a, b = _runs.tree(tmp_path / "a"), _runs.tree(tmp_path / "b")
    assert sorted(a) == ["replay.json", "report.json", "report.md"]
    assert a == b
    assert first.report_sha256 == second.report_sha256 == synth.sha256_hex(a["report.json"])
    assert a["replay.json"] == (run_dir / "replay.json").read_bytes()
    assert a["report.md"].decode("utf-8") == render_markdown(json.loads(a["report.json"]))
    validate("ser.bench.report/v1", json.loads(a["report.json"]))


@PENDING
def test_outputs_hold_no_time_host_user_or_path(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    replay_run(bundle.root, run_dir, tmp_path / "out")
    forbidden = [
        str(tmp_path).encode(),
        str(Path.home()).encode(),
        f"/{getpass.getuser()}/".encode(),
    ]
    host = socket.gethostname()
    if len(host) > 3:
        forbidden.append(host.encode())
    for name, data in _runs.tree(tmp_path / "out").items():
        for text in forbidden:
            assert text not in data, name
        assert TIMESTAMP.search(data) is None, name
        for key in (b'"duration', b'"elapsed', b'"timing', b'"created', b'"hostname'):
            assert key not in data, name


@PENDING
def test_a_changed_archive_is_refused(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    archive = run_dir / "predictions" / "model.jsonl"
    archive.write_bytes(archive.read_bytes().replace(b'"0.55"', b'"0.56"', 1))
    with pytest.raises(RunIntegrityError):
        replay_run(bundle.root, run_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@PENDING
def test_an_existing_output_is_refused(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.clean_spec())
    (tmp_path / "out").mkdir()
    with pytest.raises(OutputExistsError):
        replay_run(bundle.root, run_dir, tmp_path / "out")


@PENDING
def test_a_dataset_without_speaker_identity_reports_row_units_and_nulls(tmp_path: Path) -> None:
    bundle, run_dir = _archived(tmp_path, synth.no_speaker_spec())
    replay_run(bundle.root, run_dir, tmp_path / "out")
    report = json.loads((tmp_path / "out" / "report.json").read_bytes())
    gamma = next(d for d in report["datasets"] if d["id"] == "synth-gamma")
    assert (gamma["role"], gamma["resampling_unit"], gamma["n_units"], gamma["n_speakers"]) == (
        "test_only",
        "row",
        4,
        None,
    )
    assert gamma["flags"] == ["ci_utterance_unit", "underpowered"]
    assert gamma["results"]["majority"]["flags"] == ["majority_from_test"]
    chance = gamma["results"]["chance"]
    assert (
        chance["ece"],
        chance["confusion"],
        chance["ece_bins"],
        chance["n_failed"],
        chance["coverage"],
    ) == (
        None,
        None,
        None,
        None,
        None,
    )
    assert chance["intervals"] == {"uar": None, "macro_f1": None, "ece": None}
