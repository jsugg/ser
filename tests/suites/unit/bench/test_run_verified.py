"""A run reads the training-row digest of the artifact its card pins, and replay agrees."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench.replay import replay_run
from ser._internal.bench.run import RunRequest, run_benchmark
from ser._internal.models.artifact_safe import encode_model
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

LABEL_SET = "synth-alpha-4-v1"


def _safe_model(training_rows_sha256: str | None, model_id: str = "synth-candidate") -> bytes:
    model = MLPClassifier(hidden_layer_sizes=(3,), max_iter=5, random_state=0)
    with pytest.warns(ConvergenceWarning):
        model.fit(np.random.default_rng(0).normal(size=(8, 193)), synth.SYNTH_LABELS * 2)
    return encode_model(
        model,
        model_id=model_id,
        feature_version=2,
        enabled_features=("mfcc", "chroma", "mel", "contrast", "tonnetz"),
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("synth-alpha", "CC0-1.0", "open", "generated"),),
        training_rows_sha256=training_rows_sha256,
    )


def _request(tmp_path: Path, recorded: str | None, *, listed: bool = True) -> RunRequest:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    models = tmp_path / "models"
    entries = _runs.separating_inventory(written)
    card_path = _runs.write_model(
        models,
        "synth-candidate",
        profile="fast",
        label_set_id=LABEL_SET,
        level="verified",
        inventory=entries if listed else None,
        stages=_runs.SEPARATING_STAGES,
    )
    artifact = _safe_model(recorded)
    (models / "synth-candidate.ser").write_bytes(artifact)
    card: dict[str, Any] = json.loads(card_path.read_bytes())
    card["artifact"].update(
        sha256=hashlib.sha256(artifact).hexdigest(), allow_legacy_baseline=False
    )
    card_path.write_bytes(synth.dumps_document(card))
    return RunRequest(
        bundle=written.root,
        model=card_path,
        comparator=_runs.write_model(models, "synth-fast", profile="fast", label_set_id=LABEL_SET),
        out=tmp_path / "out",
        selection_plan=None,
        own_recordings=None,
    )


def _inventory_digest(tmp_path: Path) -> str:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "reference")
    entries = _runs.separating_inventory(written)
    return hashlib.sha256(b"".join(synth.dumps_line(e) for e in entries)).hexdigest()


def _run(request: RunRequest) -> None:
    run_benchmark(
        request, observer_factory=_runs.scripted_observer, code_version_provider=lambda: _runs.CODE
    )


def _header_model(run_dir: Path, archive: str = "model") -> dict[str, Any]:
    first = (run_dir / "predictions" / f"{archive}.jsonl").read_bytes().split(b"\n", 1)[0]
    model: dict[str, Any] = json.loads(first)["model"]
    return model


def test_a_run_of_a_bound_model_is_verified_and_its_replay_agrees(tmp_path: Path) -> None:
    digest = _inventory_digest(tmp_path)
    request = _request(tmp_path, digest)
    _run(request)
    report = json.loads((request.out / "report.json").read_bytes())
    assert report["model"]["provenance"] == "verified"
    assert report["model"]["provenance_qualifier"] == "calibration_rows_not_recorded"
    assert _header_model(request.out)["training_rows_sha256"] == digest
    replay_run(request.bundle, request.out, tmp_path / "replayed")
    replayed = _runs.tree(tmp_path / "replayed")
    original = _runs.tree(request.out)
    assert {name: original[name] for name in replayed} == replayed


@pytest.mark.parametrize("recorded", [None, "0" * 64], ids=["no-digest", "other-digest"])
def test_a_run_of_an_unbound_model_is_declared_and_its_archive_unchanged(
    tmp_path: Path, recorded: str | None
) -> None:
    request = _request(tmp_path, recorded)
    _run(request)
    report = json.loads((request.out / "report.json").read_bytes())
    assert report["model"]["provenance"] == "declared"
    header = _header_model(request.out)
    assert ("training_rows_sha256" in header) == (recorded is not None)


def test_a_card_that_points_at_another_artifact_is_not_verified(tmp_path: Path) -> None:
    digest = _inventory_digest(tmp_path)
    request = _request(tmp_path, digest)
    bound = request.model.parent / "synth-candidate.ser"
    other = request.model.parent / "other.ser"
    other.write_bytes(_safe_model(digest, model_id="another-model"))
    assert other.read_bytes() != bound.read_bytes()
    card: dict[str, Any] = json.loads(request.model.read_bytes())
    card["artifact"]["path"] = other.name
    request.model.write_bytes(synth.dumps_document(card))
    assert bound.exists()
    _run(replace(request))
    report = json.loads((request.out / "report.json").read_bytes())
    assert report["model"]["provenance"] == "declared"
    assert "training_rows_sha256" not in _header_model(request.out)


def _bound_comparator(request: RunRequest, digest: str, tmp_path: Path) -> RunRequest:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "comparator-bundle")
    models = tmp_path / "comparator"
    card_path = _runs.write_model(
        models,
        "synth-fast",
        profile="fast",
        label_set_id=LABEL_SET,
        level="verified",
        inventory=_runs.separating_inventory(written),
        stages=_runs.SEPARATING_STAGES,
    )
    artifact = _safe_model(digest, model_id="synth-fast")
    (models / "synth-fast.ser").write_bytes(artifact)
    card: dict[str, Any] = json.loads(card_path.read_bytes())
    card["artifact"]["sha256"] = hashlib.sha256(artifact).hexdigest()
    card_path.write_bytes(synth.dumps_document(card))
    return replace(request, comparator=card_path)


def test_an_explicit_comparator_bound_to_its_rows_is_verified_and_its_replay_agrees(
    tmp_path: Path,
) -> None:
    digest = _inventory_digest(tmp_path)
    request = _bound_comparator(_request(tmp_path, digest), digest, tmp_path)
    _run(request)
    report = json.loads((request.out / "report.json").read_bytes())
    assert report["comparator"]["provenance"] == "verified"
    for archive in ("fast-16k", "fast-native"):
        assert _header_model(request.out, archive)["training_rows_sha256"] == digest
    replay_run(request.bundle, request.out, tmp_path / "replayed")
    replayed = _runs.tree(tmp_path / "replayed")
    original = _runs.tree(request.out)
    assert {name: original[name] for name in replayed} == replayed
