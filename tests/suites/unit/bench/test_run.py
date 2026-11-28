"""``run_benchmark`` with a scripted observer in place of the analyser (ADR 0002, decision 8)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.errors import AudioIdentityError, OutputExistsError
from ser._internal.bench.replay import replay_run
from ser._internal.bench.run import RunRequest, run_benchmark

RUN_FILES = [
    "inputs/comparator-card.json",
    "inputs/model-card.json",
    "predictions/fast-16k.jsonl",
    "predictions/fast-native.jsonl",
    "predictions/model.jsonl",
    "replay.json",
    "report.json",
    "report.md",
]


def _request(tmp_path: Path, spec: synth.BundleSpec, out: str = "out") -> RunRequest:
    bundle = synth.write_bundle(spec, tmp_path / "bundle")
    models = tmp_path / "models"
    return RunRequest(
        bundle=bundle.root,
        model=_runs.write_model(models, "synth-candidate"),
        comparator=_runs.write_model(models, "synth-fast", profile="fast"),
        out=tmp_path / out,
        selection_plan=None,
        own_recordings=None,
    )


@PENDING
def test_a_run_writes_the_run_directory(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.clean_spec())
    outcome = run_benchmark(request, observer_factory=_runs.scripted_observer)
    files = _runs.tree(request.out)
    assert sorted(files) == RUN_FILES
    assert outcome.audit.passed
    assert outcome.report_sha256 == synth.sha256_hex(files["report.json"])
    assert files["inputs/model-card.json"] == request.model.read_bytes()
    lines = files["predictions/model.jsonl"].splitlines()
    header = json.loads(lines[0])
    assert (header["configuration"], header["rows"]) == ("model", 8)
    rows = [json.loads(line) for line in lines[1:]]
    assert [r["sample_id"] for r in rows] == sorted(r["sample_id"] for r in rows)
    assert rows[2] == _runs.scripted_row("synth-beta", "synth-beta:a/clip-1.wav", "model")
    native = json.loads(files["predictions/fast-native.jsonl"].splitlines()[0])
    assert native["input_rate"] == "native"
    assert not (tmp_path / "out.incomplete").exists()


@PENDING
def test_two_runs_and_a_replay_agree_byte_for_byte(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.clean_spec())
    run_benchmark(request, observer_factory=_runs.scripted_observer)
    again = replace(request, out=tmp_path / "again")
    run_benchmark(again, observer_factory=_runs.scripted_observer)
    assert _runs.tree(request.out) == _runs.tree(again.out)
    replay_run(request.bundle, request.out, tmp_path / "replayed")
    replayed = _runs.tree(tmp_path / "replayed")
    original = _runs.tree(request.out)
    assert {name: original[name] for name in replayed} == replayed


@PENDING
def test_a_failed_audit_observes_nothing_and_writes_nothing(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.shared_audio_spec())
    outcome = run_benchmark(request, observer_factory=_runs.scripted_observer)
    assert not outcome.audit.passed
    assert outcome.report_sha256 is None
    assert not request.out.exists()
    assert not (tmp_path / "out.incomplete").exists()


@PENDING
def test_an_existing_output_is_refused_before_anything_else(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.shared_audio_spec())
    request.out.mkdir()
    with pytest.raises(OutputExistsError):
        run_benchmark(request, observer_factory=_runs.scripted_observer)
    assert list(request.out.iterdir()) == []


@PENDING
def test_audio_that_no_longer_hashes_to_its_ledger_entry_is_refused(tmp_path: Path) -> None:
    spec = synth.clean_spec()
    target = "audio/synth-beta/a/clip-1.wav"
    replacement = synth.wav_bytes([synth.tone(3000.0)])

    def swap(files: dict[str, bytes]) -> None:
        files[target] = replacement
        lines = [json.loads(line) for line in files["manifest-rows.jsonl"].splitlines()]
        for row in lines:
            if row["sample_id"] == "synth-beta:a/clip-1.wav":
                row["source_sha256"] = synth.sha256_hex(replacement)
        files["manifest-rows.jsonl"] = b"".join(synth.dumps_line(r) for r in lines)
        manifest = json.loads(files["manifest.json"])
        manifest["rows_sha256"] = synth.sha256_hex(files["manifest-rows.jsonl"])
        files["manifest.json"] = synth.dumps_document(manifest)

    spec.tamper.append(swap)
    request = _request(tmp_path, spec)
    with pytest.raises(AudioIdentityError):
        run_benchmark(request, observer_factory=_runs.scripted_observer)
    assert not request.out.exists()
