"""Model cards, training inventories and audit check A6 (protocol 6.1)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench import provenance as provenance_module
from ser._internal.bench.audit import run_audit
from ser._internal.bench.bundle import LoadedBundle, load_bundle
from ser._internal.bench.contracts import BundleManifest
from ser._internal.bench.errors import ModelCardError
from ser._internal.bench.provenance import (
    LoadedModelCard,
    ProvenanceAssessment,
    assess_provenance,
    check_against_bundle,
    check_against_manifest,
    derive_comparator_card,
    effective_level,
    legacy_fast_named,
    load_model_card,
)
from ser._internal.bench.schemas import validate
from ser.runtime.contracts import ModelIdentity, ModelManifest


def _expect(code: str, path: Path) -> None:
    with pytest.raises(ModelCardError) as caught:
        load_model_card(path)
    assert caught.value.code == code


def test_a_card_and_its_inventory_load(tmp_path: Path) -> None:
    inventory = [{"audio_sha256": None, "sample_id": "synth-alpha:s01/take-1.wav", "stage": "fit"}]
    path = _runs.write_model(tmp_path, "synth-candidate", inventory=inventory)
    card = load_model_card(path)
    assert card.card_bytes == path.read_bytes()
    assert card.card_sha256 == synth.sha256_hex(path.read_bytes())
    assert card.artifact_path == tmp_path / "synth-candidate.ser"
    assert card.inventory == tuple(inventory)


def test_an_artifact_instead_of_a_card_is_refused(tmp_path: Path) -> None:
    _runs.write_model(tmp_path, "synth-candidate")
    _expect("model_card_required", tmp_path / "synth-candidate.ser")


def test_a_changed_inventory_is_refused(tmp_path: Path) -> None:
    path = _runs.write_model(tmp_path, "synth-candidate", inventory=[])
    (tmp_path / "synth-candidate.inventory.jsonl").write_bytes(b"\n")
    _expect("model_card_invalid", path)


def _staged(tmp_path: Path, card_name: str, inventory_stage: str) -> Path:
    return _runs.write_model(
        tmp_path,
        "synth-candidate",
        stages=[{"all_rows_known": True, "name": card_name, "source_collections": ["synth-x"]}],
        inventory=[
            {
                "audio_sha256": None,
                "sample_id": "synth-alpha:s01/take-1.wav",
                "stage": inventory_stage,
            }
        ],
    )


def test_a_stage_name_and_its_inventory_reference_follow_one_lexical_rule(tmp_path: Path) -> None:
    for index, (card_name, inventory_stage) in enumerate(
        [("fit\n", "fit\n"), ("fit", "fit\n"), ("fit\n", "fit")]
    ):
        _expect("model_card_invalid", _staged(tmp_path / str(index), card_name, inventory_stage))
    for name in ("fit\nfine", " fit", "étape"):
        card = load_model_card(_staged(tmp_path / f"ok-{len(name)}{name[0]!r}", name, name))
        assert card.card["provenance"]["stages"][0]["name"] == name
        assert card.inventory is not None and card.inventory[0]["stage"] == name


def test_a_verified_claim_gets_only_the_level_its_evidence_supports(tmp_path: Path) -> None:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    bundle = load_bundle(written.root)
    with_list = load_model_card(
        _runs.write_model(tmp_path / "a", "synth-a", level="verified", inventory=[])
    )
    assert effective_level(with_list, bundle) == "declared"
    without = load_model_card(
        _runs.write_model(
            tmp_path / "b", "synth-b", level="verified", inventory=[], publisher_list=False
        )
    )
    assert effective_level(without, bundle) == "unknown"
    assert assess_provenance(without, bundle).level == "unknown"


def test_a_card_breaking_its_schema_is_refused(tmp_path: Path) -> None:
    path = _runs.write_model(tmp_path, "synth-candidate")
    card = json.loads(path.read_bytes())
    card["provenance"]["level"] = "trusted"
    path.write_bytes(synth.dumps_document(card))
    _expect("model_card_invalid", path)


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
    stages = [
        {"all_rows_known": True, "name": name, "source_collections": ["synth-external"]}
        for name in ("calibrate", "fit")
    ]
    card = load_model_card(
        _runs.write_model(tmp_path / "m", "synth-candidate", inventory=inventory, stages=stages)
    )
    assessment = assess_provenance(card, load_bundle(written.root))
    assert assessment.level == "declared"
    assert assessment.test_overlap == frozenset({"synth-alpha"})
    assert assessment.result_flags("synth-alpha") == ("provenance_declared", "test_overlap")
    assert assessment.result_flags("synth-beta") == ("provenance_declared",)


def test_a_named_dataset_sets_test_overlap(tmp_path: Path) -> None:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    card = load_model_card(
        _runs.write_model(tmp_path / "m", "synth-candidate", named=["synth-beta"])
    )
    assert assess_provenance(card, load_bundle(written.root)).test_overlap == frozenset(
        {"synth-beta"}
    )


def _separation(tmp_path: Path, name: str, **card: object) -> frozenset[str]:
    written = synth.write_bundle(synth.no_speaker_spec(), tmp_path / "bundle")
    loaded = load_model_card(_runs.write_model(tmp_path / name, name, **card))  # type: ignore[arg-type]
    return assess_provenance(loaded, load_bundle(written.root)).separation_unverified


def _alpha_train(tmp_path: Path) -> list[dict[str, object]]:
    written = synth.write_bundle(synth.no_speaker_spec(), tmp_path / "rows")
    return _runs.separating_inventory(written)


def _without_split_entry(written: synth.WrittenBundle, sample_id: str) -> LoadedBundle:
    """The bundle with ``sample_id``'s split-ledger line removed, which loads (audit A2)."""
    path = written.root / "split-ledger.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    kept = [line for line in lines if json.loads(line)["sample_id"] != sample_id]
    assert len(kept) == len(lines) - 1
    path.write_bytes(b"".join(kept))
    bundle = load_bundle(written.root)
    assert sample_id in {e["sample_id"] for e in bundle.identity_ledger if e["kind"] == "row"}
    return bundle


def test_a_known_training_only_row_missing_from_the_split_ledger_keeps_the_flags(
    tmp_path: Path,
) -> None:
    written = synth.write_bundle(synth.training_only_spec(), tmp_path / "bundle")
    missing = next(r.sample_id for r in written.rows if r.dataset == "synth-epsilon")
    bundle = _without_split_entry(written, missing)
    card = load_model_card(
        _runs.write_model(
            tmp_path / "m",
            "synth-candidate",
            inventory=[{"audio_sha256": None, "sample_id": missing, "stage": "fit"}],
        )
    )
    assessment = assess_provenance(card, bundle)
    assert assessment.overlap_unverified == frozenset({"synth-alpha", "synth-beta"})
    assert assessment.test_overlap == frozenset()


def test_a_known_row_missing_from_the_split_ledger_leaves_separation_unverified(
    tmp_path: Path,
) -> None:
    written = synth.write_bundle(synth.no_speaker_spec(), tmp_path / "bundle")
    inventory = _runs.separating_inventory(written)
    card = load_model_card(
        _runs.write_model(
            tmp_path / "m", "synth-clear", stages=_runs.SEPARATING_STAGES, inventory=inventory
        )
    )
    whole = assess_provenance(card, load_bundle(written.root))
    assert whole.separation_unverified == frozenset()
    bundle = _without_split_entry(written, str(inventory[0]["sample_id"]))
    assessment = assess_provenance(card, bundle)
    assert assessment.separation_unverified == frozenset({"synth-gamma"})
    assert assessment.test_overlap == whole.test_overlap
    assert assessment.overlap_unverified == whole.overlap_unverified


def test_a_claim_that_all_rows_are_known_without_an_inventory_proves_nothing(
    tmp_path: Path,
) -> None:
    assert _separation(tmp_path, "synth-claim", stages=_runs.SEPARATING_STAGES) == frozenset(
        {"synth-gamma"}
    )


def test_rows_not_all_known_leave_separation_unverified(tmp_path: Path) -> None:
    stages = [{**_runs.SEPARATING_STAGES[0], "all_rows_known": False}]
    assert _separation(
        tmp_path, "synth-partial", stages=stages, inventory=_alpha_train(tmp_path)
    ) == frozenset({"synth-gamma"})


def test_a_listed_inventory_away_from_the_dataset_verifies_separation(tmp_path: Path) -> None:
    assert (
        _separation(
            tmp_path,
            "synth-clear",
            stages=_runs.SEPARATING_STAGES,
            inventory=_alpha_train(tmp_path),
        )
        == frozenset()
    )


def test_a_stage_without_inventory_rows_leaves_separation_unverified(tmp_path: Path) -> None:
    stages = [
        *_runs.SEPARATING_STAGES,
        {"all_rows_known": True, "name": "tune", "source_collections": ["synth-alpha-studio"]},
    ]
    assert _separation(
        tmp_path, "synth-tune", stages=stages, inventory=_alpha_train(tmp_path)
    ) == frozenset({"synth-gamma"})


def test_a_stage_drawing_on_the_datasets_collection_leaves_separation_unverified(
    tmp_path: Path,
) -> None:
    stages = [
        {
            "all_rows_known": True,
            "name": "fit",
            "source_collections": sorted(["synth-alpha-studio", synth.GAMMA.source_collection]),
        }
    ]
    assert _separation(
        tmp_path, "synth-shared", stages=stages, inventory=_alpha_train(tmp_path)
    ) == frozenset({"synth-gamma"})


ABSENT_SAMPLE_ID = "synth-alpha:s99/take-1.wav"


@pytest.mark.parametrize("beside", [False, True], ids=["only-row", "beside-known-rows"])
def test_an_inventory_id_absent_from_the_bundle_never_verifies_separation(
    tmp_path: Path, beside: bool
) -> None:
    inventory = _alpha_train(tmp_path) if beside else []
    inventory.append({"audio_sha256": None, "sample_id": ABSENT_SAMPLE_ID, "stage": "fit"})
    inventory.sort(key=lambda e: synth.dumps_line(e))
    written = synth.write_bundle(synth.no_speaker_spec(), tmp_path / "bundle")
    loaded = load_model_card(
        _runs.write_model(
            tmp_path / "m", "synth-absent", stages=_runs.SEPARATING_STAGES, inventory=inventory
        )
    )
    assessment = assess_provenance(loaded, load_bundle(written.root))
    assert assessment.separation_unverified == frozenset({"synth-gamma"})
    assert assessment.test_overlap == frozenset({"synth-alpha"})
    assert assessment.level == "declared"


def test_an_unresolved_id_beside_a_test_overlap_keeps_both_flags(tmp_path: Path) -> None:
    written = synth.write_bundle(synth.no_speaker_spec(), tmp_path / "bundle")
    test_row = synth.first_in([r for r in written.rows if r.dataset == "synth-alpha"], "test")
    inventory = [
        *_runs.separating_inventory(written),
        {"audio_sha256": None, "sample_id": ABSENT_SAMPLE_ID, "stage": "fit"},
        {"audio_sha256": None, "sample_id": test_row.sample_id, "stage": "fit"},
    ]
    inventory.sort(key=lambda e: synth.dumps_line(e))
    loaded = load_model_card(
        _runs.write_model(
            tmp_path / "m", "synth-mixed", stages=_runs.SEPARATING_STAGES, inventory=inventory
        )
    )
    bundle = load_bundle(written.root)
    assessment = assess_provenance(loaded, bundle)
    assert assessment.separation_unverified == frozenset({"synth-gamma"})
    assert assessment.test_overlap == frozenset({"synth-alpha"})
    audit = run_audit(bundle, assessment)
    assert (audit.passed, audit.model_provenance, audit.test_overlap_datasets) == (
        True,
        "declared",
        1,
    )


def _first_protocol_dataset() -> str:
    text = (Path(__file__).resolve().parents[4] / "docs" / "benchmark-protocol.md").read_text()
    found = re.search(r"^\| `([a-z0-9-]+)` \|", text, re.MULTILINE)
    assert found is not None
    return found.group(1)


@pytest.mark.parametrize(
    ("named", "collections", "flagged"),
    [
        (["unlisted-corpus"], [], {"corpus-a", "corpus-b"}),
        ([], ["unlisted-studio"], {"corpus-a", "corpus-b"}),
        (["corpus-a-studio"], [], set()),
        (["corpus-a"], [], set()),
        ([_first_protocol_dataset()], [], set()),
        ([], [], set()),
    ],
    ids=[
        "unnamed-dataset",
        "unnamed-stage-collection",
        "bundle-collection",
        "bundle-dataset",
        "protocol-dataset",
        "nothing-named",
    ],
)
def test_a_training_source_the_harness_cannot_name_flags_every_test_dataset(
    named: list[str], collections: list[str], flagged: set[str]
) -> None:
    """A string the card names that is no bundle dataset, source collection or identity
    node and no dataset of protocol section 3 may be a training-only entry of the source
    policy, so nothing rules out sharing with any test dataset."""
    bundle = _bundle(
        manifest={
            "datasets": [
                _dataset("corpus-a", "train_dev_test", True),
                _dataset("corpus-b", "train_dev_test", True),
            ]
        },
        rows=[("corpus-a", "t", "test", "a"), ("corpus-b", "t", "test", "b")],
        cards={
            "corpus-a": _dataset_card("corpus-a-studio"),
            "corpus-b": _dataset_card("corpus-b-studio"),
        },
    )
    stages = [{"all_rows_known": True, "name": "fit", "source_collections": collections}]
    card = _runs.model_card("synth-m", b"m", named=named, stages=stages)
    assert _assess(card, bundle).overlap_unverified == frozenset(flagged)


def test_naming_a_test_speaker_node_sets_test_overlap(tmp_path: Path) -> None:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    node = synth.first_in([r for r in written.rows if r.dataset == "synth-alpha"], "test").nodes[0]
    card = load_model_card(_runs.write_model(tmp_path / "m", "synth-candidate", named=[node]))
    assert assess_provenance(card, load_bundle(written.root)).test_overlap == frozenset(
        {"synth-alpha"}
    )


def _may_share_bundle(tmp_path: Path) -> LoadedBundle:
    """``synth-epsilon`` is training-only and its card may share speakers with
    ``synth-alpha``."""
    spec = synth.training_only_spec()
    spec.datasets = [
        (
            synth.replace(d, may_share=(("synth-alpha", ("speakers",)),))
            if d.id == "synth-epsilon"
            else (
                synth.replace(d, may_share=(("synth-epsilon", ("speakers",)),))
                if d.id == "synth-alpha"
                else d
            )
        )
        for d in spec.datasets
    ]
    spec.pairs.append(
        {
            "datasets": ["synth-alpha", "synth-epsilon"],
            "kind": "pair",
            "shares": ["speakers"],
            "status": "unresolved",
        }
    )
    return load_bundle(synth.write_bundle(spec, tmp_path / "bundle").root)


def test_training_on_a_training_only_dataset_of_unknown_revision_flags_every_test_dataset(
    tmp_path: Path,
) -> None:
    """Named without its revision, the bundle's card need not describe the copy the
    model trained on, so its ``may_share`` rules nothing out (protocol 6.1)."""
    bundle = _may_share_bundle(tmp_path)
    card = load_model_card(
        _runs.write_model(tmp_path / "m", "synth-candidate", named=["synth-epsilon"])
    )
    assessment = assess_provenance(card, bundle)
    assert assessment.overlap_unverified == frozenset({"synth-alpha", "synth-beta"})
    assert "overlap_unverified" in assessment.result_flags("synth-alpha")
    assert "overlap_unverified" in assessment.result_flags("synth-beta")


def test_training_on_the_held_revision_of_a_dataset_that_may_share_flags_only_that_dataset(
    tmp_path: Path,
) -> None:
    bundle = _may_share_bundle(tmp_path)
    card = load_model_card(
        _runs.write_model(tmp_path / "m", "synth-candidate", named=["synth-epsilon"])
    )
    held = bundle.cards["synth-epsilon"]["revision"]
    assessment = assess_provenance(
        card, bundle, trained_revisions={"synth-epsilon": frozenset({held})}
    )
    assert assessment.overlap_unverified == frozenset({"synth-alpha"})
    assert "overlap_unverified" in assessment.result_flags("synth-alpha")
    assert assessment.result_flags("synth-beta") == ("provenance_declared",)


LEGACY_LABELS = ("angry", "happy", "neutral", "sad")
LEGACY_LABEL_SET = "labels:" + synth.sha256_hex(
    json.dumps(sorted(LEGACY_LABELS), separators=(",", ":")).encode()
)
LEGACY_SHA = synth.sha256_hex(_runs.artifact_bytes("synth-fast"))


def _legacy_manifest(**changes: object) -> ModelManifest:
    identity = ModelIdentity(
        "fast",
        f"baseline:fast-handcrafted@{LEGACY_SHA}",
        LEGACY_SHA,
        LEGACY_LABEL_SET,
        LEGACY_LABELS,
    )
    fields: dict[str, object] = {
        "identity": identity,
        "artifact_format": "legacy-pickle",
        "training_audio": None,
        "provenance": None,
        "baseline": True,
    }
    fields.update(changes)
    return ModelManifest(**fields)  # type: ignore[arg-type]


def _legacy_card(tmp_path: Path, public_id: str = LEGACY_LABEL_SET) -> Path:
    path = _runs.write_model(tmp_path, "synth-fast", profile="fast")
    card = json.loads(path.read_bytes())
    card["model_id"] = f"baseline:fast-handcrafted@{LEGACY_SHA}"
    card["label_set"]["public_id"] = public_id
    path.write_bytes(synth.dumps_document(card))
    return path


def test_a_legacy_card_carries_the_loaders_label_set_id(tmp_path: Path) -> None:
    card = load_model_card(_legacy_card(tmp_path))
    assert card.card["label_set"] == {
        "id": "synth-4-v1",
        "labels": list(LEGACY_LABELS),
        "public_id": LEGACY_LABEL_SET,
    }
    check_against_manifest(card, _legacy_manifest())


def test_a_legacy_label_set_id_that_is_not_the_labels_digest_is_refused(tmp_path: Path) -> None:
    _expect("model_card_invalid", _legacy_card(tmp_path, public_id="labels:" + "0" * 64))


def test_a_manifest_reporting_another_label_set_is_a_mismatch(tmp_path: Path) -> None:
    card = load_model_card(_legacy_card(tmp_path))
    other = ModelIdentity("fast", card.card["model_id"], LEGACY_SHA, "synth-4-v1", LEGACY_LABELS)
    with pytest.raises(ModelCardError) as caught:
        check_against_manifest(card, _legacy_manifest(identity=other))
    assert caught.value.code == "model_mismatch"


def test_the_derived_comparator_card_pins_the_legacy_artifact() -> None:
    card = derive_comparator_card(
        _legacy_manifest(),
        Path("models") / "fast.pkl",
        {"ser-8-v1": list(synth.REFERENCE_LABELS), "synth-4-v1": list(LEGACY_LABELS)},
    )
    assert card["artifact"] == {
        "allow_legacy_baseline": True,
        "path": "fast.pkl",
        "profile": "fast",
        "sha256": LEGACY_SHA,
    }
    assert card["label_set"] == {
        "id": "synth-4-v1",
        "labels": list(LEGACY_LABELS),
        "public_id": LEGACY_LABEL_SET,
    }
    assert (card["distribution"], card["model_id"]) == (
        "public",
        f"baseline:fast-handcrafted@{LEGACY_SHA}",
    )
    assert dict(card["provenance"]) == {
        "calibrator_sha256": None,
        "inventory": None,
        "level": "unknown",
        "named": list(legacy_fast_named()),
        "publisher_list": None,
        "stages": [],
    }


def test_the_legacy_fast_artifact_was_fitted_on_ravdess_alone() -> None:
    assert legacy_fast_named() == ("ravdess",)


def test_a_safe_artifact_is_not_the_legacy_comparator() -> None:
    with pytest.raises(ModelCardError) as caught:
        derive_comparator_card(
            _legacy_manifest(artifact_format="safe", baseline=False), Path("fast.ser"), {}
        )
    assert caught.value.code == "comparator_invalid"


def test_a_legacy_label_set_no_bundle_set_matches_gets_a_schema_valid_alias() -> None:
    card = derive_comparator_card(
        _legacy_manifest(), Path("fast.pkl"), {"ser-8-v1": list(synth.REFERENCE_LABELS)}
    )
    digest = LEGACY_LABEL_SET.removeprefix("labels:")
    assert card["label_set"] == {
        "id": f"labels-{digest}-4-v1",
        "labels": list(LEGACY_LABELS),
        "public_id": LEGACY_LABEL_SET,
    }
    validate("ser.bench.model-card/v1", card)


def test_a_label_set_alias_that_is_not_the_labels_digest_is_refused(tmp_path: Path) -> None:
    path = _legacy_card(tmp_path)
    card = json.loads(path.read_bytes())
    card["label_set"]["id"] = "labels-" + "0" * 64 + "-4-v1"
    path.write_bytes(synth.dumps_document(card))
    _expect("model_card_invalid", path)


def _loaded(card: dict[str, object]) -> LoadedModelCard:
    return LoadedModelCard(card, b"", "", Path("x.ser"), None, None, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("level", "publisher_list", "effective"),
    [
        ("verified", True, "declared"),
        ("verified", False, "unknown"),
        ("declared", True, "declared"),
        ("declared", False, "unknown"),
        ("unknown", True, "unknown"),
    ],
)
def test_the_effective_level_follows_the_evidence(
    tmp_path: Path, level: str, publisher_list: bool, effective: str
) -> None:
    card = _runs.model_card("synth-a", b"a", level=level, publisher_list=publisher_list)
    bundle = load_bundle(synth.write_bundle(synth.clean_spec(), tmp_path / "bundle").root)
    assert effective_level(_loaded(card), bundle) == effective


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("artifact.sha256", {"model_sha256": "0" * 64}),
        ("artifact.profile", {"profile": "medium"}),
        ("model_id", {"model_id": "baseline:other"}),
        ("label_set.public_id", {"label_set_id": "synth-4-v1"}),
        ("label_set.labels", {"labels": tuple(reversed(LEGACY_LABELS))}),
        ("artifact.allow_legacy_baseline", {"baseline": False}),
    ],
)
def test_the_first_field_a_manifest_disagrees_on_is_named(
    field: str, change: dict[str, object]
) -> None:
    card = _runs.model_card(
        f"baseline:fast-handcrafted@{LEGACY_SHA}",
        _runs.artifact_bytes("synth-fast"),
        profile="fast",
        labels=LEGACY_LABELS,
    )
    card["label_set"]["public_id"] = LEGACY_LABEL_SET
    check_against_manifest(_loaded(card), _legacy_manifest())
    baseline = change.pop("baseline", True)
    identity = _legacy_manifest().identity
    fields = {
        "profile": identity.profile,
        "model_id": identity.model_id,
        "model_sha256": identity.model_sha256,
        "label_set_id": identity.label_set_id,
        "labels": identity.labels,
        **change,
    }
    manifest = _legacy_manifest(identity=ModelIdentity(**fields), baseline=baseline)  # type: ignore[arg-type]
    with pytest.raises(ModelCardError) as caught:
        check_against_manifest(_loaded(card), manifest)
    assert (caught.value.code, str(caught.value)) == ("model_mismatch", field)


def test_result_flags_are_in_code_point_order() -> None:
    every = frozenset({"synth-alpha"})
    assessment = ProvenanceAssessment("unknown", every, every, every)
    assert assessment.result_flags("synth-alpha") == (
        "overlap_unverified",
        "provenance_unknown",
        "separation_unverified",
        "test_overlap",
    )
    assert ProvenanceAssessment("verified", every, every, every).result_flags("synth-beta") == ()


def test_a_card_label_set_named_by_the_bundle_must_carry_its_labels() -> None:
    label_sets = {"synth-4-v1": sorted(synth.SYNTH_LABELS)}
    bundle = LoadedBundle(
        Path("b"),
        cast(BundleManifest, {"label_sets": label_sets}),
        "",
        (),
        (),
        (),
        {},
        {},
        "",
        "",
        {},
    )
    check_against_bundle(_loaded(_runs.model_card("synth-a", b"a")), bundle)
    with pytest.raises(ModelCardError) as caught:
        check_against_bundle(
            _loaded(_runs.model_card("synth-c", b"c", labels=synth.SYNTH_LABELS[:3])), bundle
        )
    assert caught.value.code == "model_card_invalid"


def _label_bundle() -> LoadedBundle:
    label_sets = {"synth-4-v1": sorted(synth.SYNTH_LABELS)}
    return _bundle(manifest={"label_sets": label_sets})


def _alias(labels: list[str]) -> str:
    digest = synth.sha256_hex(json.dumps(sorted(labels), separators=(",", ":")).encode())
    return f"labels-{digest}-{len(labels)}-v1"


THREE_LABELS = sorted(synth.SYNTH_LABELS[:3])


@pytest.mark.parametrize(
    ("label_set_id", "labels", "accepted"),
    [
        (_alias(THREE_LABELS), THREE_LABELS, True),
        ("other-3-v1", THREE_LABELS, False),
        ("other-4-v1", list(synth.SYNTH_LABELS), False),
        (_alias(list(synth.SYNTH_LABELS)), list(synth.SYNTH_LABELS), False),
    ],
    ids=[
        "alias-of-labels-the-bundle-lacks",
        "unknown-id",
        "unknown-id-of-bundle-labels",
        "alias-of-bundle-labels",
    ],
)
def test_a_label_set_id_outside_the_bundle_is_only_the_alias_of_labels_it_lacks(
    label_set_id: str, labels: list[str], accepted: bool
) -> None:
    card = _loaded(_runs.model_card("synth-a", b"a", label_set_id=label_set_id, labels=labels))
    if accepted:
        check_against_bundle(card, _label_bundle())
        return
    with pytest.raises(ModelCardError) as caught:
        check_against_bundle(card, _label_bundle())
    assert caught.value.code == "model_card_invalid"


def _bundle(
    *,
    manifest: dict[str, Any] | None = None,
    rows: Sequence[tuple[str, str, str, str | None]] = (),
    cards: dict[str, dict[str, Any]] | None = None,
) -> LoadedBundle:
    """A loaded bundle given directly: ``rows`` are ``(dataset, name, split,
    speaker_group)``, each a row of both ledgers with audio of its own."""
    split_ledger: tuple[dict[str, Any], ...] = tuple(
        {
            "sample_id": f"{dataset}:{name}",
            "dataset": dataset,
            "split": split,
            "speaker_group": group,
            "audio_sha256": synth.sha256_hex(f"{dataset}:{name}".encode()),
        }
        for dataset, name, split, group in rows
    )
    identity_ledger: tuple[dict[str, Any], ...] = tuple(
        {"kind": "row", "sample_id": entry["sample_id"], "nodes": []} for entry in split_ledger
    )
    return LoadedBundle(
        Path("b"),
        cast(BundleManifest, manifest or {}),
        "",
        (),
        cast(Any, split_ledger),
        cast(Any, identity_ledger),
        cast(Any, cards or {}),
        {},
        "",
        "",
        {},
    )


def _dataset(dataset: str, role: str, speaker_identity: bool) -> dict[str, object]:
    return {"id": dataset, "role": role, "speaker_identity": speaker_identity}


HELD_REVISION = "sha256:" + "1" * 64


def _dataset_card(collection: str) -> dict[str, object]:
    return {"source_collections": [collection], "may_share": [], "revision": HELD_REVISION}


def _assess(
    card: dict[str, object],
    bundle: LoadedBundle,
    inventory: Sequence[Mapping[str, object]] | None = None,
    trained_revisions: Mapping[str, frozenset[str]] | None = None,
) -> ProvenanceAssessment:
    loaded = LoadedModelCard(
        card,  # type: ignore[arg-type]
        b"",
        "",
        Path("x.ser"),
        None if inventory is None else tuple(inventory),  # type: ignore[arg-type]
        None if inventory is None else b"",
        None if inventory is None else "",
    )
    if trained_revisions is None:
        return assess_provenance(loaded, bundle)
    return assess_provenance(loaded, bundle, trained_revisions=trained_revisions)


def test_a_stage_drawing_on_a_test_datasets_collection_sets_test_overlap() -> None:
    """Protocol 6.1: the card naming a test dataset's source collection is enough,
    wherever in the card it names it."""
    bundle = _bundle(
        manifest={"datasets": [_dataset("synth-alpha", "train_dev_test", True)]},
        rows=[("synth-alpha", "t", "test", "g")],
        cards={"synth-alpha": _dataset_card("synth-alpha-studio")},
    )
    stages = [{"all_rows_known": True, "name": "fit", "source_collections": ["synth-alpha-studio"]}]
    assessment = _assess(_runs.model_card("synth-m", b"m", stages=stages), bundle)
    assert assessment.test_overlap == frozenset({"synth-alpha"})
    assert "test_overlap" in assessment.result_flags("synth-alpha")


def test_a_card_listing_no_stage_never_verifies_separation() -> None:
    """An empty inventory and no stage lists no source and no training row: nothing is
    shown separate, though no stage fails a check."""
    bundle = _bundle(
        manifest={"datasets": [_dataset("synth-gamma", "test_only", False)]},
        rows=[("synth-gamma", "t", "test", None)],
        cards={"synth-gamma": _dataset_card("synth-gamma-studio")},
    )
    card = _runs.model_card("synth-m", b"m")
    card["provenance"]["stages"] = []
    assert _assess(card, bundle, inventory=[]).separation_unverified == frozenset({"synth-gamma"})


EPSILON_ROW = "synth-epsilon:m/001.wav"
EPSILON_AUDIO = synth.sha256_hex(EPSILON_ROW.encode())
OTHER_REVISION = "sha256:" + "2" * 64
EVERY_TEST_DATASET = {"synth-alpha", "synth-beta"}


@pytest.mark.parametrize(
    ("named", "inventory", "all_rows_known", "revisions", "flagged"),
    [
        (["synth-epsilon"], None, True, None, EVERY_TEST_DATASET),
        (["synth-epsilon"], "external", True, None, EVERY_TEST_DATASET),
        ([], "bundle", False, None, EVERY_TEST_DATASET),
        ([], "bundle", True, None, EVERY_TEST_DATASET),
        (["synth-epsilon"], "bundle", True, None, EVERY_TEST_DATASET),
        ([], "shared-audio", True, None, EVERY_TEST_DATASET),
        ([], "shared-audio", True, frozenset(), EVERY_TEST_DATASET),
        ([], "shared-audio", True, frozenset({OTHER_REVISION}), EVERY_TEST_DATASET),
        ([], "shared-audio", True, frozenset({HELD_REVISION, OTHER_REVISION}), EVERY_TEST_DATASET),
        ([], "shared-audio", True, frozenset({HELD_REVISION}), set()),
        (["synth-epsilon"], None, True, frozenset({HELD_REVISION}), set()),
    ],
    ids=[
        "named-only",
        "named-beside-external-rows",
        "rows-not-all-known",
        "complete-bundle-rows",
        "named-beside-complete-rows",
        "shared-audio",
        "no-revision-given",
        "another-revision",
        "held-and-another-revision",
        "held-revision",
        "named-held-revision",
    ],
)
def test_a_training_only_card_rules_sharing_out_only_for_the_revision_the_bundle_holds(
    named: list[str],
    inventory: str | None,
    all_rows_known: bool,
    revisions: frozenset[str] | None,
    flagged: set[str],
) -> None:
    """The bundle's card of a training-only dataset says it shares nothing. It speaks
    only for the revision the bundle holds, so it clears ``overlap_unverified`` only
    when explicit evidence gives every revision the model trained on and that revision
    is the held one. A shared row or audio digest shows overlap with the dataset, never
    which revision was used, and a complete inventory does not say it either (protocol
    3, 6.1)."""
    bundle = _bundle(
        manifest={
            "datasets": [
                _dataset("synth-alpha", "train_dev_test", True),
                _dataset("synth-beta", "test_only", True),
                _dataset("synth-epsilon", "training_only", False),
            ]
        },
        rows=[
            ("synth-alpha", "t", "test", "a"),
            ("synth-beta", "t", "test", "b"),
            ("synth-epsilon", "m/001.wav", "train", None),
        ],
        cards={
            "synth-alpha": _dataset_card("synth-alpha-studio"),
            "synth-beta": _dataset_card("synth-beta-studio"),
            "synth-epsilon": _dataset_card("synth-epsilon-studio"),
        },
    )
    stages = [
        {
            "all_rows_known": all_rows_known,
            "name": "fit",
            "source_collections": ["synth-epsilon-studio"],
        }
    ]
    card = _runs.model_card("synth-m", b"m", named=named, stages=stages)
    entries = {
        "bundle": [{"audio_sha256": None, "sample_id": EPSILON_ROW, "stage": "fit"}],
        "external": [{"audio_sha256": "e" * 64, "sample_id": None, "stage": "fit"}],
        "shared-audio": [
            {"audio_sha256": EPSILON_AUDIO, "sample_id": None, "stage": "fit"},
            {"audio_sha256": "e" * 64, "sample_id": None, "stage": "fit"},
        ],
    }
    assessment = _assess(
        card,
        bundle,
        inventory=None if inventory is None else entries[inventory],
        trained_revisions=None if revisions is None else {"synth-epsilon": revisions},
    )
    assert assessment.overlap_unverified == frozenset(flagged)


@pytest.mark.parametrize("unnamed_rule", [True, False], ids=["rule-on", "rule-off"])
def test_a_node_known_only_through_an_alias_is_no_unnamed_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unnamed_rule: bool
) -> None:
    """Protocol 5.2: both endpoints of an identity-ledger alias are identity nodes, even
    when no row carries them."""
    nodes = ["source:synth-alpha-studio/old-a", "source:synth-alpha-studio/old-b"]

    def add_alias(files: dict[str, bytes]) -> None:
        card = json.loads(files["cards/synth-alpha.json"])
        card["same_identity"] = [nodes]
        files["cards/synth-alpha.json"] = synth.dumps_document(card)
        alias = synth.dumps_line({"card": "synth-alpha", "kind": "alias", "nodes": nodes})
        lines = files["identity-ledger.jsonl"].splitlines(keepends=True)
        files["identity-ledger.jsonl"] = b"".join(sorted([*lines, alias]))
        synth.rehash(files)

    spec = synth.clean_spec()
    spec.tamper.append(add_alias)
    bundle = load_bundle(synth.write_bundle(spec, tmp_path / "bundle").root)
    assert not any(
        nodes[0] in e.get("nodes", []) for e in bundle.identity_ledger if e["kind"] == "row"
    )
    card = load_model_card(_runs.write_model(tmp_path / "m", "synth-candidate", named=[nodes[0]]))
    monkeypatch.setattr(provenance_module, "UNNAMED_SOURCE_IS_TRAINING_ONLY", unnamed_rule)
    assert assess_provenance(card, bundle).overlap_unverified == frozenset()


def _own_rows_bundle(
    *,
    speaker_of_train: str = "a",
    audio_of_train: str | None = None,
    node: str | None = None,
    alias: str | None = None,
) -> LoadedBundle:
    """``synth-alpha`` and ``synth-beta``, each with train and test rows, ``synth-alpha``
    with a dev row and ``synth-beta`` with an excluded one; ``synth-alpha:tr`` may share a
    speaker group, audio or a test node, and ``alias`` is a second name of ``node``."""
    bundle = _bundle(
        manifest={
            "datasets": [
                _dataset("synth-alpha", "train_dev_test", True),
                _dataset("synth-beta", "train_dev_test", True),
            ]
        },
        rows=[
            ("synth-alpha", "tr", "train", speaker_of_train),
            ("synth-alpha", "dv", "dev", "b"),
            ("synth-alpha", "te", "test", "c"),
            ("synth-beta", "tr", "train", "d"),
            ("synth-beta", "te", "test", "e"),
            ("synth-beta", "ex", "excluded", "f"),
        ],
        cards={
            "synth-alpha": _dataset_card("synth-alpha-studio"),
            "synth-beta": _dataset_card("synth-beta-studio"),
        },
    )
    split_ledger = [dict(e) for e in bundle.split_ledger]
    if audio_of_train is not None:
        split_ledger[0]["audio_sha256"] = synth.sha256_hex(audio_of_train.encode())
    identity_ledger = [dict(e) for e in bundle.identity_ledger]
    if node is not None:
        identity_ledger[2]["nodes"] = [node]
    if alias is not None:
        identity_ledger.append({"kind": "alias", "card": "synth-alpha", "nodes": [node, alias]})
    return replace(
        bundle,
        split_ledger=cast(Any, tuple(split_ledger)),
        identity_ledger=cast(Any, tuple(identity_ledger)),
    )


def _own_rows_assess(
    monkeypatch: pytest.MonkeyPatch,
    bundle: LoadedBundle,
    *,
    named: Sequence[str] = ("synth-alpha",),
    rows: Sequence[str] = ("synth-alpha:tr", "synth-alpha:dv"),
    collections: Sequence[str] = ("synth-external",),
    level: str = "verified",
) -> ProvenanceAssessment:
    """``level`` ``verified`` is forced: no card reaches it from evidence yet (ADR 0003, O2)."""
    if level == "verified":
        monkeypatch.setattr(provenance_module, "effective_level", lambda card, bundle: "verified")
    stages = [{"all_rows_known": True, "name": "fit", "source_collections": list(collections)}]
    card = _runs.model_card("synth-m", b"m", level=level, named=named, stages=stages)
    inventory = [{"audio_sha256": None, "sample_id": r, "stage": "fit"} for r in rows]
    assessment = _assess(card, bundle, inventory=inventory)
    assert assessment.level == level
    return assessment


def test_a_verified_model_naming_the_dataset_of_its_own_train_and_dev_rows_has_no_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Protocol 5.6 and 6.1: a model trained on the ledger's train and dev rows names that
    dataset truthfully, and at ``verified`` the name alone does not flag it."""
    assessment = _own_rows_assess(monkeypatch, _own_rows_bundle())
    assert assessment.test_overlap == frozenset()
    assert assessment.result_flags("synth-alpha") == ()


def test_a_verified_model_listing_a_test_row_of_the_dataset_it_names_overlaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = ("synth-alpha:tr", "synth-alpha:dv", "synth-alpha:te")
    assessment = _own_rows_assess(monkeypatch, _own_rows_bundle(), rows=rows)
    assert assessment.test_overlap == frozenset({"synth-alpha"})


def test_a_verified_model_listing_a_train_row_of_a_test_speaker_group_overlaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assessment = _own_rows_assess(monkeypatch, _own_rows_bundle(speaker_of_train="c"))
    assert assessment.test_overlap == frozenset({"synth-alpha"})


def test_a_verified_model_listing_a_row_with_test_audio_overlaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _own_rows_bundle(audio_of_train="synth-alpha:te")
    assert _own_rows_assess(monkeypatch, bundle).test_overlap == frozenset({"synth-alpha"})


@pytest.mark.parametrize(
    "node",
    ["synth-alpha:speaker:c", "source:synth-alpha-studio/te.wav"],
    ids=["speaker", "recording"],
)
def test_a_verified_model_naming_a_test_speaker_or_recording_overlaps(
    monkeypatch: pytest.MonkeyPatch, node: str
) -> None:
    bundle = _own_rows_bundle(node=node)
    assessment = _own_rows_assess(monkeypatch, bundle, named=sorted(["synth-alpha", node]))
    assert assessment.test_overlap == frozenset({"synth-alpha"})


@pytest.mark.parametrize(
    "node",
    ["synth-alpha:speaker:c", "source:synth-alpha-studio/te.wav"],
    ids=["speaker", "recording"],
)
def test_a_verified_model_naming_a_test_speaker_or_recording_by_its_alias_overlaps(
    monkeypatch: pytest.MonkeyPatch, node: str
) -> None:
    """Protocol 5.2: an alias record says two nodes are the same person or recording, so
    the second name of a test row's node names that speaker or recording too."""
    alias = node + "-also-known-as"
    bundle = _own_rows_bundle(node=node, alias=alias)
    assessment = _own_rows_assess(monkeypatch, bundle, named=sorted(["synth-alpha", alias]))
    assert assessment.test_overlap == frozenset({"synth-alpha"})


def test_a_verified_model_naming_an_alias_of_no_test_row_has_no_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _own_rows_bundle(node="synth-alpha:speaker:c", alias="synth-alpha:speaker:c-aka")
    named = ["synth-alpha", "synth-alpha:speaker:someone-else"]
    assert _own_rows_assess(monkeypatch, bundle, named=named).test_overlap == frozenset()


@pytest.mark.parametrize(
    ("named", "rows", "flagged"),
    [
        (["synth-beta"], ("synth-beta:ex", "synth-beta:tr"), {"synth-beta"}),
        (
            ["synth-alpha", "synth-beta"],
            ("synth-alpha:tr", "synth-beta:ex"),
            {"synth-beta"},
        ),
    ],
    ids=["one-dataset", "beside-a-dataset-of-own-rows"],
)
def test_a_verified_model_listing_an_excluded_row_of_a_dataset_it_names_overlaps(
    monkeypatch: pytest.MonkeyPatch, named: list[str], rows: tuple[str, ...], flagged: set[str]
) -> None:
    """An excluded row is no train or dev row, and only the name can flag it: the row
    shares no group or audio with a test row. The exemption is per dataset."""
    assessment = _own_rows_assess(monkeypatch, _own_rows_bundle(), named=named, rows=rows)
    assert assessment.test_overlap == frozenset(flagged)


@pytest.mark.parametrize("level", ["declared", "unknown"])
def test_below_verified_naming_the_dataset_of_its_own_train_and_dev_rows_overlaps(
    monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    assessment = _own_rows_assess(monkeypatch, _own_rows_bundle(), level=level)
    assert assessment.test_overlap == frozenset({"synth-alpha"})


@pytest.mark.parametrize(
    ("named", "collections"),
    [(["synth-alpha-studio"], ["synth-external"]), ([], ["synth-alpha-studio"])],
    ids=["named", "stage"],
)
def test_a_verified_model_naming_only_the_source_collection_of_its_own_rows_has_no_overlap(
    monkeypatch: pytest.MonkeyPatch, named: list[str], collections: list[str]
) -> None:
    assessment = _own_rows_assess(
        monkeypatch, _own_rows_bundle(), named=named, collections=collections
    )
    assert assessment.test_overlap == frozenset()


def test_a_verified_model_naming_two_datasets_overlaps_only_where_it_lists_a_test_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = ("synth-alpha:dv", "synth-alpha:tr", "synth-beta:te", "synth-beta:tr")
    assessment = _own_rows_assess(
        monkeypatch, _own_rows_bundle(), named=["synth-alpha", "synth-beta"], rows=rows
    )
    assert assessment.test_overlap == frozenset({"synth-beta"})
