"""``verified`` from the training-row digest a model records (protocol 6.1, ADR 0003 O2)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench.bundle import load_bundle
from ser._internal.bench.contracts import TrainingInventoryEntry
from ser._internal.bench.provenance import (
    LoadedModelCard,
    assess_provenance,
    effective_level,
    inventory_rows_sha256,
    load_model_card,
)
from ser._internal.models.artifact_safe import training_inventory_bytes

type Entry = dict[str, Any]


@pytest.fixture
def written(tmp_path: Path) -> synth.WrittenBundle:
    return synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")


def _digest(entries: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(b"".join(synth.dumps_line(e) for e in entries)).hexdigest()


def _rows(written: synth.WrittenBundle, split: str) -> list[Entry]:
    return [
        {"audio_sha256": None, "sample_id": r.sample_id, "stage": "fit"}
        for r in written.rows
        if r.dataset == "synth-alpha" and r.split == split
    ]


def _card(
    directory: Path,
    entries: Sequence[Mapping[str, Any]],
    recorded: str | None,
    **card: Any,
) -> LoadedModelCard:
    card.setdefault("level", "verified")
    card.setdefault("stages", _runs.SEPARATING_STAGES)
    loaded = load_model_card(
        _runs.write_model(directory, "synth-candidate", inventory=entries, **card)
    )
    return replace(loaded, artifact_training_rows_sha256=recorded)


def test_a_model_trained_on_bundle_rows_with_a_matching_inventory_is_verified(
    tmp_path: Path, written: synth.WrittenBundle
) -> None:
    entries = sorted(_rows(written, "train") + _rows(written, "dev"), key=lambda e: e["sample_id"])
    bundle = load_bundle(written.root)
    card = _card(tmp_path / "m", entries, _digest(entries))
    assert effective_level(card, bundle) == "verified"
    assert assess_provenance(card, bundle).level == "verified"
    assert assess_provenance(card, bundle).result_flags("synth-beta") == ()


def test_an_ambiguous_early_stop_row_is_checked_for_overlap(
    tmp_path: Path, written: synth.WrittenBundle
) -> None:
    entries = [
        {
            **_rows(written, "test")[0],
            "schema": "ser.bench.training-inventory/v2",
            "stage": "fit_or_early_stop",
        }
    ]
    card = _card(
        tmp_path / "m",
        entries,
        _digest(entries),
        stages=[{"name": "fit_or_early_stop", "source_collections": [], "all_rows_known": True}],
        publisher_list=False,
    )
    assessment = assess_provenance(card, load_bundle(written.root))
    assert assessment.level == "unknown"
    assert assessment.test_overlap_rows == 1
    assert assessment.test_overlap == frozenset({"synth-alpha"})


def test_an_empty_bound_inventory_is_unknown(tmp_path: Path, written: synth.WrittenBundle) -> None:
    card = _card(tmp_path / "m", [], _digest([]))
    assessment = assess_provenance(card, load_bundle(written.root))
    assert assessment.level == "unknown"
    assert assessment.reason == "no rows recorded"
    assert assessment.qualifier is None


def test_the_inventory_digest_is_the_one_training_records(written: synth.WrittenBundle) -> None:
    entries = _rows(written, "train")
    ids = [e["sample_id"] for e in entries]
    expected = hashlib.sha256(training_inventory_bytes(ids)).hexdigest()
    ordered = sorted(entries, key=lambda e: str(e["sample_id"]))
    assert inventory_rows_sha256(cast(list[TrainingInventoryEntry], ordered)) == expected


def _added(entries: list[Entry], written: synth.WrittenBundle) -> list[Entry]:
    return [*entries, _rows(written, "dev")[0]]


def _removed(entries: list[Entry], _written: synth.WrittenBundle) -> list[Entry]:
    return entries[:-1]


def _reordered(entries: list[Entry], _written: synth.WrittenBundle) -> list[Entry]:
    return list(reversed(entries))


def _repeated(entries: list[Entry], _written: synth.WrittenBundle) -> list[Entry]:
    return [*entries, entries[0]]


def _restaged(entries: list[Entry], _written: synth.WrittenBundle) -> list[Entry]:
    return [{**entries[0], "stage": "tune"}, *entries[1:]]


@pytest.mark.parametrize("change", [_added, _removed, _reordered, _repeated, _restaged])
def test_an_inventory_other_than_the_recorded_list_is_at_best_declared(
    tmp_path: Path,
    written: synth.WrittenBundle,
    change: Callable[[list[Entry], synth.WrittenBundle], list[Entry]],
) -> None:
    trained = _rows(written, "train")
    assert len(trained) > 1
    listed = change(trained, written)
    stages = [*_runs.SEPARATING_STAGES, {**_runs.SEPARATING_STAGES[0], "name": "tune"}]
    card = _card(tmp_path / "m", listed, _digest(trained), stages=stages)
    bundle = load_bundle(written.root)
    assert effective_level(card, bundle) == "declared"
    assert assess_provenance(card, bundle).level == "declared"


def test_a_model_that_records_no_digest_keeps_todays_level(
    tmp_path: Path, written: synth.WrittenBundle
) -> None:
    entries = _rows(written, "train")
    bundle = load_bundle(written.root)
    assert effective_level(_card(tmp_path / "a", entries, None), bundle) == "declared"
    unlisted = _card(tmp_path / "b", entries, None, publisher_list=False)
    assert effective_level(unlisted, bundle) == "unknown"


def test_a_recorded_digest_of_another_list_is_at_best_declared(
    tmp_path: Path, written: synth.WrittenBundle
) -> None:
    entries = _rows(written, "train")
    other = _digest(_rows(written, "dev"))
    card = _card(tmp_path / "m", entries, other, publisher_list=False)
    assert effective_level(card, load_bundle(written.root)) == "unknown"


@pytest.mark.parametrize(
    "outside",
    [
        {"audio_sha256": None, "sample_id": "synth-alpha:a/not-in-the-bundle.wav", "stage": "fit"},
        {"audio_sha256": "e" * 64, "sample_id": None, "stage": "fit"},
    ],
    ids=["unknown-sample-id", "external-file"],
)
def test_a_row_outside_the_bundle_is_at_best_declared(
    tmp_path: Path, written: synth.WrittenBundle, outside: Entry
) -> None:
    entries = [*_rows(written, "train"), outside]
    card = _card(tmp_path / "m", entries, _digest(entries))
    assert effective_level(card, load_bundle(written.root)) == "declared"


def test_a_row_the_identity_ledger_lacks_is_at_best_declared(
    tmp_path: Path, written: synth.WrittenBundle
) -> None:
    entries = _rows(written, "train")
    bundle = load_bundle(written.root)
    dropped = entries[0]["sample_id"]
    without = replace(
        bundle,
        identity_ledger=tuple(e for e in bundle.identity_ledger if e.get("sample_id") != dropped),
    )
    card = _card(tmp_path / "m", entries, _digest(entries))
    assert effective_level(card, bundle) == "verified"
    assert effective_level(card, without) == "declared"


def test_only_a_verified_claim_is_verified(tmp_path: Path, written: synth.WrittenBundle) -> None:
    entries = _rows(written, "train")
    bundle = load_bundle(written.root)
    declared = _card(tmp_path / "a", entries, _digest(entries), level="declared")
    assert effective_level(declared, bundle) == "declared"
    unknown = _card(tmp_path / "b", entries, _digest(entries), level="unknown")
    assert effective_level(unknown, bundle) == "unknown"
    without_list = _card(tmp_path / "c", entries, _digest(entries), publisher_list=False)
    assert effective_level(without_list, bundle) == "verified"


def _rewritten(card: LoadedModelCard, data: bytes) -> LoadedModelCard:
    assert card.inventory_bytes is not None
    path = card.artifact_path.parent / "synth-candidate.inventory.jsonl"
    path.write_bytes(data)
    card_path = card.artifact_path.parent / "synth-candidate.card.json"
    document = card.card
    reference = document["provenance"]["inventory"]
    assert reference is not None
    reference["sha256"] = hashlib.sha256(data).hexdigest()
    card_path.write_bytes(synth.dumps_document(document))
    return replace(
        load_model_card(card_path), artifact_training_rows_sha256=card.artifact_training_rows_sha256
    )


def test_the_digest_ignores_line_ends_and_key_order(
    tmp_path: Path, written: synth.WrittenBundle
) -> None:
    entries = _rows(written, "train")
    card = _card(tmp_path / "m", entries, _digest(entries))
    crlf = b"".join(
        ('{"stage":"fit","sample_id":"' + e["sample_id"] + '","audio_sha256":null}\r\n').encode()
        for e in entries
    )
    rewritten = _rewritten(card, crlf)
    assert rewritten.inventory_sha256 != card.inventory_sha256
    assert rewritten.inventory == card.inventory
    assert effective_level(rewritten, load_bundle(written.root)) == "verified"


def test_the_digest_is_independent_of_dict_ordering(written: synth.WrittenBundle) -> None:
    entries = _rows(written, "train")
    shuffled = [
        {"stage": e["stage"], "audio_sha256": None, "sample_id": e["sample_id"]} for e in entries
    ]
    digests = {
        inventory_rows_sha256(cast(list[TrainingInventoryEntry], listed))
        for listed in (shuffled, entries)
    }
    assert digests == {_digest(entries)}
