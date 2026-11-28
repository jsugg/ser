"""Model cards, training inventories and audit check A6 (protocol 6.1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.bundle import load_bundle
from ser._internal.bench.errors import ModelCardError
from ser._internal.bench.provenance import assess_provenance, load_model_card


def _expect(code: str, path: Path) -> None:
    with pytest.raises(ModelCardError) as caught:
        load_model_card(path)
    assert caught.value.code == code


@PENDING
def test_a_card_and_its_inventory_load(tmp_path: Path) -> None:
    inventory = [{"audio_sha256": None, "sample_id": "synth-alpha:s01/take-1.wav", "stage": "fit"}]
    path = _runs.write_model(tmp_path, "synth-candidate", inventory=inventory)
    card = load_model_card(path)
    assert card.card_bytes == path.read_bytes()
    assert card.card_sha256 == synth.sha256_hex(path.read_bytes())
    assert card.artifact_path == tmp_path / "synth-candidate.ser"
    assert card.inventory == tuple(inventory)


@PENDING
def test_an_artifact_instead_of_a_card_is_refused(tmp_path: Path) -> None:
    _runs.write_model(tmp_path, "synth-candidate")
    _expect("model_card_required", tmp_path / "synth-candidate.ser")


@PENDING
def test_a_changed_inventory_is_refused(tmp_path: Path) -> None:
    path = _runs.write_model(tmp_path, "synth-candidate", inventory=[])
    (tmp_path / "synth-candidate.inventory.jsonl").write_bytes(b"\n")
    _expect("model_card_invalid", path)


@PENDING
def test_a_verified_claim_cannot_be_bound_to_the_artifact(tmp_path: Path) -> None:
    _expect(
        "provenance_unverifiable",
        _runs.write_model(tmp_path, "synth-candidate", level="verified", inventory=[]),
    )


@PENDING
def test_a_card_breaking_its_schema_is_refused(tmp_path: Path) -> None:
    path = _runs.write_model(tmp_path, "synth-candidate")
    card = json.loads(path.read_bytes())
    card["provenance"]["level"] = "trusted"
    path.write_bytes(synth.dumps_document(card))
    _expect("model_card_invalid", path)


@PENDING
def test_known_rows_in_a_test_partition_set_test_overlap(tmp_path: Path) -> None:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    test_alpha = synth.first_in([r for r in written.rows if r.dataset == "synth-alpha"], "test")
    train_alpha = synth.first_in(written.rows, "train")
    inventory = [
        {"audio_sha256": None, "sample_id": train_alpha.sample_id, "stage": "fit"},
        {
            "audio_sha256": synth.pcm16k_sha256(test_alpha.audio),
            "sample_id": None,
            "stage": "calibrate",
        },
    ]
    card = load_model_card(
        _runs.write_model(tmp_path / "m", "synth-candidate", inventory=inventory)
    )
    assessment = assess_provenance(card, load_bundle(written.root))
    assert assessment.level == "declared"
    assert assessment.test_overlap == frozenset({"synth-alpha"})
    assert assessment.result_flags("synth-alpha") == ("provenance_declared", "test_overlap")
    assert assessment.result_flags("synth-beta") == ("provenance_declared",)


@PENDING
def test_a_named_dataset_sets_test_overlap(tmp_path: Path) -> None:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    card = load_model_card(
        _runs.write_model(tmp_path / "m", "synth-candidate", named=["synth-beta"])
    )
    assert assess_provenance(card, load_bundle(written.root)).test_overlap == frozenset(
        {"synth-beta"}
    )


@PENDING
def test_separation_from_a_dataset_without_speaker_identity_needs_known_rows(
    tmp_path: Path,
) -> None:
    written = synth.write_bundle(synth.no_speaker_spec(), tmp_path / "bundle")
    bundle = load_bundle(written.root)
    unknown = [{"all_rows_known": False, "name": "fit", "source_collections": ["synth-external"]}]
    card = load_model_card(_runs.write_model(tmp_path / "a", "synth-a", stages=unknown))
    assessment = assess_provenance(card, bundle)
    assert assessment.separation_unverified == frozenset({"synth-gamma"})
    assert "separation_unverified" in assessment.result_flags("synth-gamma")
    known = load_model_card(_runs.write_model(tmp_path / "b", "synth-b"))
    assert assess_provenance(known, bundle).separation_unverified == frozenset()
