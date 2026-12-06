from __future__ import annotations

import hashlib
import io
import pickle
from dataclasses import replace
from pathlib import Path

import pytest
from tests.suites.contract._safe_model import write_safe_model
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench.bundle import load_bundle
from ser._internal.bench.cli import run_bench_command
from ser._internal.bench.provenance import (
    assess_provenance,
    check_against_bundle,
    effective_level,
    load_model_card,
)
from ser._internal.models.artifact_safe import training_inventory_bytes


def _call(*args: str | Path) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = run_bench_command([str(value) for value in args], stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def _mark_unpickled(path: str) -> None:
    Path(path).write_text("loaded")


class _PickleTripwire:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return _mark_unpickled, (str(self.marker),)


def test_make_card_emits_a_loadable_card_for_a_safe_artifact(tmp_path: Path) -> None:
    model = write_safe_model(tmp_path / "model.ser")
    out = tmp_path / "candidate.card.json"
    assert _call("make-card", "--model", model.path, "--out", out, "--notes", "reviewed")[0] == 0
    card = load_model_card(out)
    assert card.card["artifact"]["sha256"] == model.sha256
    assert card.card["provenance"]["level"] in ("declared", "unknown")
    assert card.card["model_id"] == model.manifest["model_id"]
    assert card.card.get("card_id", "").endswith(model.sha256[:8])
    assert card.card.get("notes") == "reviewed"
    check_against_bundle(
        card, load_bundle(synth.write_bundle(synth.clean_spec(), tmp_path / "bundle").root)
    )
    assert card.card["label_set"]["id"] == "ser-8-v1"


def test_make_card_refuses_existing_output_unless_forced(tmp_path: Path) -> None:
    model = write_safe_model(tmp_path / "model.ser")
    out = tmp_path / "card.json"
    out.write_text("old")
    assert _call("make-card", "--model", model.path, "--out", out)[0] == 1
    assert out.read_text() == "old"
    assert _call("make-card", "--model", model.path, "--out", out, "--force")[0] == 0
    load_model_card(out)


def test_make_card_refuses_policy_and_legacy_without_unpickling(tmp_path: Path) -> None:
    policy = write_safe_model(tmp_path / "policy.ser", confidence_floor=0.5)
    out = tmp_path / "card.json"
    code, stdout, stderr = _call("make-card", "--model", policy.path, "--out", out)
    assert (code, stdout) == (1, "")
    assert "model_reading_policy" in stderr
    assert not out.exists()
    legacy = tmp_path / "legacy.pkl"
    marker = tmp_path / "unpickled"
    legacy.write_bytes(pickle.dumps(_PickleTripwire(marker)))
    code, stdout, stderr = _call("make-card", "--model", legacy, "--out", out)
    assert (code, stdout) == (1, "")
    assert "comparator_invalid" in stderr
    assert not out.exists()
    assert not marker.exists()


@pytest.mark.parametrize("recorded_digest", [None, "0" * 64], ids=["missing", "mismatch"])
def test_make_card_inventory_must_match_artifact_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded_digest: str | None
) -> None:
    from ser._internal.bench import make_card

    model = write_safe_model(tmp_path / "model.ser")
    if recorded_digest is not None:
        inspected = make_card.UtteranceAnalyzer.inspect_model(profile="fast", model_path=model.path)
        assert inspected.provenance is not None
        patched = replace(
            inspected,
            provenance=replace(inspected.provenance, training_rows_sha256=recorded_digest),
        )
        monkeypatch.setattr(
            make_card.UtteranceAnalyzer,
            "inspect_model",
            staticmethod(lambda **_kwargs: patched),
        )
    inventory = tmp_path / "rows.jsonl"
    inventory.write_bytes(training_inventory_bytes(["synth-alpha:s01/take-1.wav"]))
    out = tmp_path / "card.json"
    code, stdout, stderr = _call(
        "make-card", "--model", model.path, "--out", out, "--inventory", inventory
    )
    assert (code, stdout) == (1, "")
    assert stderr == "ser-bench: error: model_card_invalid\n"
    assert not out.exists()


def test_make_card_invalid_card_id_is_a_clean_refusal(tmp_path: Path) -> None:
    model = write_safe_model(tmp_path / "model.ser")
    out = tmp_path / "card.json"
    code, stdout, stderr = _call(
        "make-card", "--model", model.path, "--out", out, "--card-id", "BAD_ID"
    )
    assert (code, stdout, stderr) == (
        1,
        "",
        "ser-bench: error: model_card_invalid\n",
    )
    assert not out.exists()


@pytest.mark.parametrize("failure", ["directory", "write"])
def test_make_card_maps_output_os_errors_to_clean_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from ser._internal.bench import make_card

    model = write_safe_model(tmp_path / "model.ser")
    out = tmp_path / "card.json"
    if failure == "directory":
        out.mkdir()
    else:
        monkeypatch.setattr(
            make_card.tempfile,
            "mkstemp",
            lambda **_kwargs: (_ for _ in ()).throw(PermissionError("denied")),
        )
    code, stdout, stderr = _call("make-card", "--model", model.path, "--out", out, "--force")
    assert (code, stdout, stderr) == (1, "", "ser-bench: error: output_unwritable\n")


def test_make_card_rejects_repeated_force(tmp_path: Path) -> None:
    model = write_safe_model(tmp_path / "model.ser")
    code, stdout, stderr = _call(
        "make-card", "--model", model.path, "--out", tmp_path / "card.json", "--force", "--force"
    )
    assert code == 1
    assert stdout == ""
    assert stderr.endswith("ser-bench: error: usage\n")


def test_make_card_rejects_empty_notes_cleanly(tmp_path: Path) -> None:
    model = write_safe_model(tmp_path / "model.ser")
    out = tmp_path / "card.json"
    code, stdout, stderr = _call("make-card", "--model", model.path, "--out", out, "--notes", "")
    assert (code, stdout, stderr) == (
        1,
        "",
        "ser-bench: error: model_card_invalid\n",
    )
    assert not out.exists()


def test_matching_inventory_is_marked_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    sample_ids = sorted(
        row.sample_id
        for row in written.rows
        if row.dataset == "synth-alpha" and row.split == "train"
    )
    inventory = training_inventory_bytes(sample_ids)
    inventory_path = tmp_path / "rows.jsonl"
    inventory_path.write_bytes(inventory)
    model = write_safe_model(tmp_path / "model.ser")
    from ser._internal.bench import make_card

    inspected = make_card.UtteranceAnalyzer.inspect_model(profile="fast", model_path=model.path)
    assert inspected.provenance is not None
    patched = replace(
        inspected,
        provenance=replace(
            inspected.provenance, training_rows_sha256=hashlib.sha256(inventory).hexdigest()
        ),
    )
    monkeypatch.setattr(
        make_card.UtteranceAnalyzer,
        "inspect_model",
        staticmethod(lambda **_kwargs: patched),
    )
    out = tmp_path / "card.json"
    assert (
        _call("make-card", "--model", model.path, "--out", out, "--inventory", inventory_path)[0]
        == 0
    )
    loaded = load_model_card(out)
    loaded = replace(loaded, artifact_training_rows_sha256=hashlib.sha256(inventory).hexdigest())
    assert loaded.card["provenance"]["level"] == "verified"
    bundle = load_bundle(written.root)
    assert effective_level(loaded, bundle) == "verified"
    assessment = assess_provenance(loaded, bundle)
    assert assessment.level == "verified"
    assert loaded.card["provenance"].get("qualifier") == "calibration_rows_not_recorded"
    assert assessment.qualifier == "calibration_rows_not_recorded"


@pytest.mark.parametrize("with_inventory", [False, True])
def test_a_card_names_the_training_datasets_so_a_fitted_test_only_dataset_overlaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_inventory: bool
) -> None:
    from ser._internal.bench import make_card
    from ser.runtime.contracts import LicenceRecord

    written = synth.write_bundle(synth.no_speaker_spec(), tmp_path / "bundle")
    fitted = sorted(
        row.sample_id
        for row in written.rows
        if row.dataset == "synth-gamma" or (row.dataset == "synth-alpha" and row.split == "train")
    )
    inventory = training_inventory_bytes(fitted)
    inventory_path = tmp_path / "rows.jsonl"
    inventory_path.write_bytes(inventory)
    model = write_safe_model(tmp_path / "model.ser")
    inspected = make_card.UtteranceAnalyzer.inspect_model(profile="fast", model_path=model.path)
    assert inspected.provenance is not None
    datasets = (
        LicenceRecord("synth-alpha", "test", "open", "fixture"),
        LicenceRecord("synth-gamma", "test", "open", "fixture"),
    )
    patched = replace(
        inspected,
        provenance=replace(
            inspected.provenance,
            datasets=datasets,
            training_rows_sha256=hashlib.sha256(inventory).hexdigest(),
        ),
    )
    monkeypatch.setattr(
        make_card.UtteranceAnalyzer, "inspect_model", staticmethod(lambda **_kwargs: patched)
    )
    out = tmp_path / "card.json"
    extra = ("--inventory", inventory_path) if with_inventory else ()
    assert _call("make-card", "--model", model.path, "--out", out, *extra)[0] == 0

    loaded = load_model_card(out)
    if with_inventory:
        loaded = replace(
            loaded, artifact_training_rows_sha256=hashlib.sha256(inventory).hexdigest()
        )
    assert loaded.card["provenance"]["named"] == ["synth-alpha", "synth-gamma"]
    assessed = assess_provenance(loaded, load_bundle(written.root))
    assert "synth-gamma" in assessed.test_overlap
    assert ("synth-alpha" in assessed.test_overlap) is not with_inventory


@pytest.mark.parametrize(
    "identity", ["sample_id", "audio_sha256", "both", "outside", "unidentified"]
)
def test_encoder_inventory_checks_calibration_against_benchmark_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identity: str
) -> None:
    import numpy as np
    from sklearn.neural_network import MLPClassifier

    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.data import Utterance
    from ser._internal.models.artifact_safe import verify_artifact
    from ser._internal.models.medium_training_preparation import persist_encoder_model
    from ser.config import AppConfig, ModelsConfig

    written = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    bundle = load_bundle(written.root)
    train, test = (
        synth.first_in([row for row in written.rows if row.dataset == "synth-alpha"], split)
        for split in ("train", "test")
    )
    training_audio = tmp_path / "train.wav"
    training_audio.write_bytes(train.audio)
    calibration_audio = tmp_path / "dev.wav"
    segment_start = segment_duration = None
    if identity in ("outside", "sample_id"):
        calibration_audio.write_bytes(synth.wav_bytes([synth.noise(317)]))
    elif identity == "audio_sha256":
        samples, rate = synth.decode_mono(test.audio)
        padding = np.zeros(rate // 2)
        calibration_audio.write_bytes(synth.wav_bytes([np.concatenate([padding, samples])], rate))
        segment_start, segment_duration = 0.5, len(samples) / rate
    elif identity == "both":
        calibration_audio.write_bytes(test.audio)
    fit = Utterance(
        1,
        "outside:fit.wav" if identity == "outside" else train.sample_id,
        "ravdess",
        training_audio,
        "happy",
    )
    dev = Utterance(
        1,
        test.sample_id if identity in ("sample_id", "both") else "outside:dev.wav",
        "ravdess",
        calibration_audio,
        "sad",
        start_seconds=segment_start,
        duration_seconds=segment_duration,
    )
    settings = AppConfig(
        emotions={"01": "happy", "02": "sad"},
        models=ModelsConfig(folder=tmp_path, model_cache_dir=tmp_path / "cache"),
    )
    inventory = tmp_path / "rows.jsonl"
    model = MLPClassifier(hidden_layer_sizes=(3,), solver="lbfgs", random_state=0)
    vectors = np.random.default_rng(0).normal(size=(6, 16))
    model.fit(vectors, ["happy", "sad", "sad", "happy", "happy", "sad"])

    monkeypatch.setenv("SER_TRAINING_INVENTORY_FILE", str(inventory))
    model_path, calibration = persist_encoder_model(
        model,
        settings=settings,
        encoder_model_id=default_profile_model_id("medium"),
        train_windows=[fit.sample_id],
        fitted_count=1,
        train_utterances=[fit],
        split_digest="a" * 64,
        profile="medium",
        calibration_examples=[(dev, ((0.0, 1.0),), vectors[:1])],
    )
    assert calibration is not None
    out = tmp_path / "card.json"
    assert _call("make-card", "--model", model_path, "--out", out, "--inventory", inventory)[0] == 0
    loaded = load_model_card(out)
    artifact = verify_artifact(model_path.read_bytes())
    loaded = replace(loaded, artifact_training_rows_sha256=artifact.training_rows_sha256)
    assessment = assess_provenance(loaded, bundle)
    if identity in ("sample_id", "audio_sha256", "both"):
        assert assessment.level == "unknown"
        assert assessment.test_overlap == frozenset({"synth-alpha"})
        assert assessment.test_overlap_rows == 1
    elif identity == "outside":
        assert assessment.level == "verified"
        assert assessment.test_overlap == frozenset()
        assert assessment.test_overlap_rows == 0
    else:
        assert assessment.level == "unknown"
        assert assessment.reason == "1 inventory row(s) lack a usable identity"
    assert loaded.inventory is not None
    assert {entry["stage"] for entry in loaded.inventory} == {"fit", "calibrate"}
    if identity == "audio_sha256":
        entry = next(entry for entry in loaded.inventory if entry["stage"] == "calibrate")
        assert entry["audio_sha256"] == synth.pcm16k_sha256(test.audio, test.segment)
