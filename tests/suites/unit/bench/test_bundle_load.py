"""Load checks L1 to L9 of ADR 0003, decision 1, on generated bundles."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench import bundle as bundle_module
from ser._internal.bench.bundle import (
    audio_bytes,
    load_bundle,
    row_for,
    scored_entries,
    verify_scored_audio,
)
from ser._internal.bench.contracts import (
    ANALYSIS_CONFIG_INTEGER_RANGES,
    ANALYSIS_CONFIG_POSITIVE,
    ANALYSIS_CONFIG_SILENCE_MAX_DBFS,
)
from ser._internal.bench.errors import BundleError
from ser.api import (
    AnalysisConfig,
    AnalysisModelUnavailableError,
    AnalysisUsageError,
    UtteranceAnalyzer,
)


def _write(
    tmp_path: Path, spec: synth.BundleSpec, *edits: Callable[[dict[str, bytes]], None]
) -> synth.WrittenBundle:
    spec.tamper.extend(edits)
    return synth.write_bundle(spec, tmp_path / "bundle")


def _edit_manifest(
    change: Callable[[dict[str, object]], None],
) -> Callable[[dict[str, bytes]], None]:
    def edit(files: dict[str, bytes]) -> None:
        manifest = json.loads(files["manifest.json"])
        change(manifest)
        files["manifest.json"] = synth.dumps_document(manifest)

    return edit


def _expect(code: str, root: Path, check: str | None = None) -> None:
    with pytest.raises(BundleError) as caught:
        load_bundle(root)
    assert caught.value.code == code
    if check is not None:
        assert caught.value.check == check


def test_a_clean_bundle_loads_with_recomputed_digests(tmp_path: Path) -> None:
    written = _write(tmp_path, synth.clean_spec())
    bundle = load_bundle(written.root)
    assert bundle.manifest["bundle_id"] == "synth-clean-v1"
    assert bundle.manifest_sha256 == written.manifest_sha256
    assert bundle.split_ledger_sha256 == written.split_ledger_sha256
    assert bundle.identity_ledger_sha256 == written.identity_ledger_sha256
    assert [r["sample_id"] for r in bundle.rows] == [r.sample_id for r in written.rows]
    assert set(bundle.cards) == {"synth-alpha", "synth-beta"}
    assert [e["sample_id"] for e in scored_entries(bundle, "synth-beta")] == [
        r.sample_id
        for r in written.rows
        if r.dataset == "synth-beta" and r.sample_id != synth.UNDECODABLE_SAMPLE_ID
    ]
    assert row_for(bundle, "synth-beta", "synth-beta:a/clip-1.wav")["audio_path"] == "a/clip-1.wav"
    verify_scored_audio(bundle)


def test_a_test_only_dataset_without_speaker_identity_loads(tmp_path: Path) -> None:
    bundle = load_bundle(_write(tmp_path, synth.no_speaker_spec()).root)
    gamma = [e for e in bundle.split_ledger if e["dataset"] == "synth-gamma"]
    assert len(gamma) == 4
    assert {(e["split"], e["reason"], e["speaker_group"]) for e in gamma} == {
        ("test", "test_only_dataset", None)
    }
    rows = [
        e for e in bundle.identity_ledger if e["kind"] == "row" and e["dataset"] == "synth-gamma"
    ]
    assert all(e["nodes"] == [] for e in rows)


@pytest.mark.parametrize(
    "spec", [synth.wrong_ledger_digest_spec, synth.row_missing_from_ledger_spec]
)
def test_digest_and_coverage_defects_are_left_to_the_audit(
    tmp_path: Path, spec: Callable[[], synth.BundleSpec]
) -> None:
    load_bundle(_write(tmp_path, spec()).root)


def test_another_protocol_document_is_refused(tmp_path: Path) -> None:
    def change(manifest: dict[str, object]) -> None:
        manifest["protocol"] = {**synth.PROTOCOL, "document_sha256": "0" * 64}

    _expect("protocol_mismatch", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root)


def test_a_missing_manifest_is_unreadable(tmp_path: Path) -> None:
    root = _write(tmp_path, synth.clean_spec()).root
    (root / "manifest.json").unlink()
    _expect("bundle_unreadable", root)


def test_a_schema_violation_is_invalid(tmp_path: Path) -> None:
    def change(manifest: dict[str, object]) -> None:
        manifest["split_seed"] = 18

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root)


def test_unsorted_rows_are_invalid(tmp_path: Path) -> None:
    def reverse(files: dict[str, bytes]) -> None:
        lines = files["manifest-rows.jsonl"].splitlines(keepends=True)
        files["manifest-rows.jsonl"] = b"".join(reversed(lines))
        manifest = json.loads(files["manifest.json"])
        manifest["rows_sha256"] = synth.sha256_hex(files["manifest-rows.jsonl"])
        files["manifest.json"] = synth.dumps_document(manifest)

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), reverse).root)


def test_a_rows_digest_mismatch_is_invalid(tmp_path: Path) -> None:
    def change(manifest: dict[str, object]) -> None:
        manifest["rows_sha256"] = "0" * 64

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root)


def test_a_changed_dataset_card_is_invalid(tmp_path: Path) -> None:
    def change(files: dict[str, bytes]) -> None:
        files["cards/synth-beta.json"] += b" "

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), change).root)


def test_a_speaker_group_other_than_the_identity_component_is_invalid(tmp_path: Path) -> None:
    def change(files: dict[str, bytes]) -> None:
        entries = [json.loads(line) for line in files["split-ledger.jsonl"].splitlines()]
        entries[0]["speaker_group"] = "synth-alpha:speaker:nobody"
        files["split-ledger.jsonl"] = b"".join(synth.dumps_line(e) for e in entries)
        manifest = json.loads(files["manifest.json"])
        manifest["split_ledger_sha256"] = synth.sha256_hex(files["split-ledger.jsonl"])
        files["manifest.json"] = synth.dumps_document(manifest)

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), change).root)


def test_changed_scored_audio_is_refused(tmp_path: Path) -> None:
    root = _write(tmp_path, synth.clean_spec()).root
    bundle = load_bundle(root)
    (root / "audio/synth-beta/a/clip-1.wav").write_bytes(synth.wav_bytes([synth.silence()]))
    with pytest.raises(BundleError) as caught:
        verify_scored_audio(bundle)
    assert caught.value.code == "bundle_audio_changed"
    assert str(tmp_path) not in str(caught.value)


def test_missing_scored_audio_is_refused(tmp_path: Path) -> None:
    root = _write(tmp_path, synth.clean_spec()).root
    bundle = load_bundle(root)
    (root / "audio/synth-beta/a/clip-1.wav").unlink()
    with pytest.raises(BundleError) as caught:
        verify_scored_audio(bundle)
    assert caught.value.code == "bundle_audio_missing"


def test_symlinked_audio_is_refused(tmp_path: Path) -> None:
    root = _write(tmp_path, synth.clean_spec()).root
    bundle = load_bundle(root)
    target = root / "audio/synth-beta/a/clip-1.wav"
    outside = tmp_path / "outside.wav"
    outside.write_bytes(target.read_bytes())
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(BundleError) as caught:
        verify_scored_audio(bundle)
    assert (caught.value.code, caught.value.check) == ("bundle_invalid", "L9")


def _ledger(change: Callable[[list[dict[str, Any]]], None]) -> Callable[[dict[str, bytes]], None]:
    def edit(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        change(lines)
        return lines

    return synth.edit_lines("split-ledger.jsonl", edit)


def _identity(
    change: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
) -> Callable[[dict[str, bytes]], None]:
    return synth.edit_lines("identity-ledger.jsonl", change)


def _card(
    dataset: str, change: Callable[[dict[str, Any]], None]
) -> Callable[[dict[str, bytes]], None]:
    def edit(files: dict[str, bytes]) -> None:
        card = json.loads(files[f"cards/{dataset}.json"])
        change(card)
        files[f"cards/{dataset}.json"] = synth.dumps_document(card)
        synth.rehash(files)

    return edit


def test_a_rehashed_test_only_row_moved_to_train_is_refused(tmp_path: Path) -> None:
    def move(lines: list[dict[str, Any]]) -> None:
        row = next(e for e in lines if e["dataset"] == "synth-gamma")
        row["split"], row["reason"] = "train", "assigned"

    _expect("bundle_invalid", _write(tmp_path, synth.no_speaker_spec(), _ledger(move)).root, "L8")


def test_a_rehashed_training_only_row_in_test_is_refused(tmp_path: Path) -> None:
    def move(lines: list[dict[str, Any]]) -> None:
        row = next(e for e in lines if e["dataset"] == "synth-epsilon")
        row["split"] = "test"

    _expect(
        "bundle_invalid", _write(tmp_path, synth.training_only_spec(), _ledger(move)).root, "L8"
    )


def test_a_label_that_does_not_follow_the_raw_category_is_refused(tmp_path: Path) -> None:
    def relabel(lines: list[dict[str, Any]]) -> None:
        row = next(e for e in lines if e["dataset"] == "synth-alpha" and e["label"] == "angry")
        row["label"] = "happy"

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _ledger(relabel)).root, "L8")


def test_a_training_only_row_with_a_label_is_refused(tmp_path: Path) -> None:
    def label(lines: list[dict[str, Any]]) -> None:
        next(e for e in lines if e["dataset"] == "synth-epsilon")["label"] = "angry"

    _expect(
        "bundle_invalid", _write(tmp_path, synth.training_only_spec(), _ledger(label)).root, "L8"
    )


def test_an_eligible_no_speaker_dataset_keeps_its_excluded_row(tmp_path: Path) -> None:
    bundle = load_bundle(_write(tmp_path, synth.no_speaker_with_excluded_row_spec()).root)
    excluded = next(e for e in bundle.split_ledger if e["sample_id"] == synth.UNSCORED_SAMPLE_ID)
    assert (excluded["split"], excluded["reason"], excluded["label"]) == (
        "excluded",
        "label_not_scored",
        None,
    )
    assert synth.UNSCORED_SAMPLE_ID not in {
        e["sample_id"] for e in scored_entries(bundle, "synth-gamma")
    }
    assert len(scored_entries(bundle, "synth-gamma")) == 4


def test_a_training_only_dataset_without_speaker_identity_loads(tmp_path: Path) -> None:
    bundle = load_bundle(_write(tmp_path, synth.training_only_spec()).root)
    epsilon = [e for e in bundle.split_ledger if e["dataset"] == "synth-epsilon"]
    assert {(e["split"], e["reason"], e["label"]) for e in epsilon} == {
        ("train", "training_only_dataset", None)
    }
    assert scored_entries(bundle, "synth-epsilon") == ()


def test_source_nodes_on_a_dataset_without_speaker_identity_load(tmp_path: Path) -> None:
    bundle = load_bundle(_write(tmp_path, synth.source_nodes_spec()).root)
    gamma = [e for e in bundle.split_ledger if e["dataset"] == "synth-gamma"]
    assert all(
        e["speaker_group"] == f"source:{synth.GAMMA.source_collection}/{e['sample_id'][12:]}"
        for e in gamma
    )


def test_a_speaker_node_on_a_dataset_without_speaker_identity_is_refused(tmp_path: Path) -> None:
    def add_speaker(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for e in lines:
            if e["kind"] == "row" and e["dataset"] == "synth-gamma":
                e["nodes"] = ["synth-gamma:speaker:x"]
        return lines

    def regroup(lines: list[dict[str, Any]]) -> None:
        for e in lines:
            if e["dataset"] == "synth-gamma":
                e["speaker_group"] = "synth-gamma:speaker:x"

    spec = synth.no_speaker_spec()
    _expect(
        "bundle_invalid",
        _write(tmp_path, spec, _identity(add_speaker), _ledger(regroup)).root,
        "L7",
    )


def test_an_identity_ledger_missing_a_row_is_refused(tmp_path: Path) -> None:
    def drop(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [e for e in lines if e.get("sample_id") != synth.MISSING_SAMPLE_ID]

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _identity(drop)).root, "L7")


def test_removing_a_card_declared_pair_is_refused(tmp_path: Path) -> None:
    def drop(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [e for e in lines if e["kind"] != "pair"]

    _expect(
        "bundle_invalid", _write(tmp_path, synth.declared_pair_spec(), _identity(drop)).root, "L7"
    )


def test_a_one_sided_may_share_is_refused(tmp_path: Path) -> None:
    def one_sided(card: dict[str, Any]) -> None:
        card["may_share"] = []

    spec = synth.declared_pair_spec()
    _expect("bundle_invalid", _write(tmp_path, spec, _card("synth-beta", one_sided)).root, "L4")


def test_an_alias_no_card_states_is_refused(tmp_path: Path) -> None:
    def alias(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            *lines,
            {
                "card": "synth-beta",
                "kind": "alias",
                "nodes": ["synth-alpha:speaker:s01", "synth-beta:speaker:a"],
            },
        ]

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _identity(alias)).root, "L7")


def test_a_declared_unresolved_pair_loads(tmp_path: Path) -> None:
    bundle = load_bundle(_write(tmp_path, synth.declared_pair_spec()).root)
    assert [
        e for e in bundle.identity_ledger if e["kind"] == "pair"
    ] == synth.declared_pair_spec().pairs


def _manifest_dataset(dataset: str, **changes: object) -> Callable[[dict[str, bytes]], None]:
    def edit(files: dict[str, bytes]) -> None:
        manifest = json.loads(files["manifest.json"])
        next(d for d in manifest["datasets"] if d["id"] == dataset).update(changes)
        files["manifest.json"] = synth.dumps_document(manifest)

    return edit


@pytest.mark.parametrize(
    ("spec", "edit"),
    [
        (synth.clean_spec, _manifest_dataset("synth-alpha", speaker_identity=False)),
        (synth.training_only_spec, _manifest_dataset("synth-epsilon", speaker_identity=True)),
        (
            synth.training_only_spec,
            _manifest_dataset("synth-epsilon", label_set_id="synth-alpha-4-v1"),
        ),
        (synth.no_speaker_spec, _manifest_dataset("synth-gamma", language="pt")),
    ],
    ids=[
        "train-dev-test-without-speakers",
        "training-only-with-speakers",
        "training-only-with-labels",
        "test-language-not-benchmarked",
    ],
)
def test_a_role_the_protocol_does_not_allow_is_refused(
    tmp_path: Path,
    spec: Callable[[], synth.BundleSpec],
    edit: Callable[[dict[str, bytes]], None],
) -> None:
    def card_and_rehash(files: dict[str, bytes]) -> None:
        edit(files)
        manifest = json.loads(files["manifest.json"])
        for d in manifest["datasets"]:
            card = json.loads(files[f"cards/{d['id']}.json"])
            card["speaker_identity"] = d["speaker_identity"]
            files[f"cards/{d['id']}.json"] = synth.dumps_document(card)
        language = {d["id"]: d["language"] for d in manifest["datasets"]}
        lines = [json.loads(line) for line in files["split-ledger.jsonl"].splitlines()]
        for line in lines:
            line["language"] = language[line["dataset"]]
        files["split-ledger.jsonl"] = b"".join(synth.dumps_line(line) for line in lines)
        synth.rehash(files)

    _expect("bundle_invalid", _write(tmp_path, spec(), card_and_rehash).root, "L5")


def test_a_dataset_id_the_protocol_does_not_list_is_refused(tmp_path: Path) -> None:
    spec = synth.no_speaker_spec()
    for r in spec.rows:
        if r.dataset == "synth-gamma":
            r.dataset = "unlisted-corpus"
    spec.datasets = [
        synth.replace(d, id="unlisted-corpus") if d.id == "synth-gamma" else d
        for d in spec.datasets
    ]
    _expect("bundle_invalid", _write(tmp_path, spec).root, "L5")


def test_a_changed_reference_label_set_is_refused(tmp_path: Path) -> None:
    def change(manifest: dict[str, Any]) -> None:
        manifest["label_sets"]["ser-8-v1"] = manifest["label_sets"]["ser-8-v1"][:-1]

    _expect(
        "bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root, "L5"
    )


def test_a_wrong_source_listing_digest_is_refused(tmp_path: Path) -> None:
    def change(files: dict[str, bytes]) -> None:
        files["listings/synth-beta.txt"] += b"00\n"

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), change).root, "L3")


def test_a_row_path_missing_from_its_listing_is_refused(tmp_path: Path) -> None:
    def change(files: dict[str, bytes]) -> None:
        lines = files["listings/synth-beta.txt"].splitlines(keepends=True)
        files["listings/synth-beta.txt"] = b"".join(lines[1:])
        synth.rehash(files)

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), change).root, "L3")


def test_a_segment_that_disagrees_with_its_sample_id_is_refused(tmp_path: Path) -> None:
    def shift(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        row = next(e for e in lines if e["sample_id"] == synth.SEGMENT_SAMPLE_ID)
        row["segment"] = {"end": 16001, "start": 8000}
        return lines

    spec = synth.clean_spec()
    _expect(
        "bundle_invalid",
        _write(tmp_path, spec, synth.edit_lines("manifest-rows.jsonl", shift)).root,
        "L3",
    )


def test_an_audio_path_other_than_the_sample_path_is_refused(tmp_path: Path) -> None:
    def move(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        row = next(e for e in lines if e["sample_id"] == "synth-beta:a/clip-1.wav")
        row["audio_path"] = "a/clip-2.wav"
        return lines

    _expect(
        "bundle_invalid",
        _write(tmp_path, synth.clean_spec(), synth.edit_lines("manifest-rows.jsonl", move)).root,
        "L3",
    )


def test_an_unsorted_card_list_is_refused(tmp_path: Path) -> None:
    def unsort(card: dict[str, Any]) -> None:
        card["source_collections"] = ["synth-z", "synth-a"]

    _expect(
        "bundle_invalid",
        _write(tmp_path, synth.clean_spec(), _card("synth-beta", unsort)).root,
        "L4",
    )


def test_a_category_map_outside_the_label_set_is_refused(tmp_path: Path) -> None:
    def remap(card: dict[str, Any]) -> None:
        card["category_map"] = {**card["category_map"], "SUR": "surprised"}

    _expect(
        "bundle_invalid",
        _write(tmp_path, synth.clean_spec(), _card("synth-beta", remap)).root,
        "L4",
    )


def test_a_rehashed_kept_row_with_an_unmapped_category_is_refused(tmp_path: Path) -> None:
    def keep(lines: list[dict[str, Any]]) -> None:
        row = next(e for e in lines if e["sample_id"] == synth.UNSCORED_SAMPLE_ID)
        row["split"], row["reason"] = "test", "test_only_dataset"

    spec = synth.no_speaker_with_excluded_row_spec()
    _expect("bundle_invalid", _write(tmp_path, spec, _ledger(keep)).root, "L8")


def test_an_excluded_row_keeps_its_known_label(tmp_path: Path) -> None:
    bundle = load_bundle(_write(tmp_path, synth.clean_spec()).root)
    broken = next(e for e in bundle.split_ledger if e["sample_id"] == synth.UNDECODABLE_SAMPLE_ID)
    assert (broken["split"], broken["reason"], broken["label"]) == (
        "excluded",
        "decode_invalid",
        "sad",
    )


def test_a_rehashed_null_label_on_an_excluded_row_with_a_known_category_is_refused(
    tmp_path: Path,
) -> None:
    def drop(lines: list[dict[str, Any]]) -> None:
        next(e for e in lines if e["sample_id"] == synth.UNDECODABLE_SAMPLE_ID)["label"] = None

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _ledger(drop)).root, "L8")


def test_a_ledger_language_other_than_the_manifests_is_refused(tmp_path: Path) -> None:
    def relabel(lines: list[dict[str, Any]]) -> None:
        next(e for e in lines if e["dataset"] == "synth-beta")["language"] = "en"

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _ledger(relabel)).root, "L8")


def test_a_ledger_decode_invalid_row_whose_manifest_row_has_audio_is_refused(
    tmp_path: Path,
) -> None:
    def invalidate(lines: list[dict[str, Any]]) -> None:
        row = next(e for e in lines if e["sample_id"] == "synth-beta:a/clip-2.wav")
        row["split"], row["reason"], row["audio_sha256"] = "excluded", "decode_invalid", None

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _ledger(invalidate)).root, "L8")


def _source_rows(bundle: Any) -> list[dict[str, Any]]:
    return [r for r in bundle.rows if "!" in r["sample_id"]]


def test_malformed_bounds_on_a_valid_shared_path_load_as_source_rows(tmp_path: Path) -> None:
    bundle = load_bundle(_write(tmp_path, synth.malformed_bounds_spec()).root)
    records = bundle.source_listings["synth-beta"]
    found = []
    for row in _source_rows(bundle):
        record = records[int(row["sample_id"].split("!")[1])]
        found.append((record.path, record.bounds))
        entry = next(e for e in bundle.split_ledger if e["sample_id"] == row["sample_id"])
        assert (entry["reason"], entry["label"], entry["audio_sha256"]) == (
            "decode_invalid",
            "neutral",
            None,
        )
    assert sorted(found) == [(b"b/long.wav", bounds) for bounds in synth.MALFORMED_BOUNDS]
    assert len(records) == sum(r["dataset"] == "synth-beta" for r in bundle.rows)
    segment = synth.SEGMENT_SAMPLE_ID
    assert row_for(bundle, "synth-beta", segment)["segment"] == {"end": 16000, "start": 8000}


def test_a_source_row_id_on_a_writable_record_is_refused(tmp_path: Path) -> None:
    def writable(files: dict[str, bytes]) -> None:
        old = synth.MALFORMED_BOUNDS[0].hex().encode()
        files["listings/synth-beta.txt"] = files["listings/synth-beta.txt"].replace(
            b"\t" + old + b"\n", b"\t" + b"8000-1".hex().encode() + b"\n"
        )
        synth.rehash(files)

    _expect("bundle_invalid", _write(tmp_path, synth.malformed_bounds_spec(), writable).root, "L3")


def test_a_listing_record_without_a_row_is_refused(tmp_path: Path) -> None:
    def extra(files: dict[str, bytes]) -> None:
        lines = files["listings/synth-beta.txt"].splitlines(keepends=True)
        lines.append(b"a/extra.wav".hex().encode() + b"\t-\n")
        files["listings/synth-beta.txt"] = b"".join(sorted(lines))
        synth.rehash(files)

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), extra).root, "L3")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timeout_seconds", 121),
        ("timeout_floor_s", 60.0),
        ("timeout_per_audio_second", 2.0),
        ("min_duration_s", 2.0),
        ("max_duration_s", 0.5),
    ],
)
def test_a_call_the_pins_do_not_allow_is_refused_at_load(
    tmp_path: Path, field: str, value: float
) -> None:
    def change(manifest: dict[str, Any]) -> None:
        if field == "timeout_seconds":
            manifest["preprocessing"][field] = value
        else:
            manifest["preprocessing"]["call"]["analysis_config"][field] = value

    _expect(
        "bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root, "L2"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_duration_s", 0),
        ("max_duration_s", 0),
        ("timeout_floor_s", 0),
        ("timeout_per_audio_second", 0),
        ("worker_start_timeout_s", 0),
        ("silence_rms_dbfs", 0.5),
        ("max_threads", 0),
        ("max_threads", 1.0),
        ("worker_nice", -1),
        ("worker_nice", 20),
        ("worker_nice", 0.0),
        ("worker_nice", 19.0),
    ],
)
def test_a_call_the_analyser_would_refuse_is_refused_at_load(
    tmp_path: Path, field: str, value: float
) -> None:
    def change(manifest: dict[str, Any]) -> None:
        manifest["preprocessing"]["call"]["analysis_config"][field] = value

    _expect(
        "bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root, "L2"
    )


def test_a_call_at_the_analysers_inclusive_bounds_loads(tmp_path: Path) -> None:
    def change(manifest: dict[str, Any]) -> None:
        manifest["preprocessing"]["call"]["analysis_config"].update(
            max_threads=1,
            silence_rms_dbfs=0,
            worker_nice=0,
            worker_start_timeout_s=86_400.0,
        )

    load_bundle(_write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root)


def _analyser_accepts(tmp_path: Path, **changes: Any) -> bool:
    try:
        UtteranceAnalyzer.load(
            profile="fast",
            model_path=tmp_path / "absent.ser",
            config=dataclasses.replace(AnalysisConfig(), **changes),
        )
    except AnalysisUsageError:
        return False
    except AnalysisModelUnavailableError:
        return True
    raise AssertionError("loaded a model that does not exist")


def test_the_call_bounds_are_the_public_analysers(tmp_path: Path) -> None:
    tiny = math.nextafter(0.0, 1.0)
    for field in ANALYSIS_CONFIG_POSITIVE:
        both = {"min_duration_s": tiny, "max_duration_s": tiny} if "duration" in field else {}
        assert _analyser_accepts(tmp_path, **{**both, field: tiny}), field
        assert not _analyser_accepts(tmp_path, **{field: 0.0}), field
    bound = ANALYSIS_CONFIG_SILENCE_MAX_DBFS
    assert _analyser_accepts(tmp_path, silence_rms_dbfs=float(bound))
    assert not _analyser_accepts(tmp_path, silence_rms_dbfs=math.nextafter(bound, 1.0))
    for field, (low, high) in ANALYSIS_CONFIG_INTEGER_RANGES.items():
        assert _analyser_accepts(tmp_path, **{field: low}), field
        assert not _analyser_accepts(tmp_path, **{field: low - 1}), field
        assert not _analyser_accepts(tmp_path, **{field: float(low)}), field
        if high is not None:
            assert _analyser_accepts(tmp_path, **{field: high}), field
            assert not _analyser_accepts(tmp_path, **{field: high + 1}), field
    assert set(synth.ANALYSIS_CONFIG) == set(ANALYSIS_CONFIG_POSITIVE) | set(
        ANALYSIS_CONFIG_INTEGER_RANGES
    ) | {"isolation", "silence_rms_dbfs"}


def test_equal_malformed_records_load_as_two_source_rows(tmp_path: Path) -> None:
    bundle = load_bundle(_write(tmp_path, synth.equal_malformed_bounds_spec()).root)
    records = bundle.source_listings["synth-beta"]
    ids = sorted(r["sample_id"] for r in _source_rows(bundle))
    assert len(ids) == 2
    first, second = (int(i.split("!")[1]) for i in ids)
    assert second == first + 1
    assert {(records[n].path, records[n].bounds) for n in (first, second)} == {
        (b"b/long.wav", synth.EQUAL_MALFORMED_BOUNDS)
    }
    assert len(records) == sum(r["dataset"] == "synth-beta" for r in bundle.rows)


def _raw_manifest(*replacements: tuple[bytes, bytes]) -> Callable[[dict[str, bytes]], None]:
    """Edits the manifest's bytes, so a number keeps the exact spelling under test."""

    def edit(files: dict[str, bytes]) -> None:
        for old, new in replacements:
            assert files["manifest.json"].count(old) == 1
            files["manifest.json"] = files["manifest.json"].replace(old, new)

    return edit


_WORKER_START = b'"worker_start_timeout_s": 60.0'
_TIMEOUT_FLOOR = b'"timeout_floor_s": 120.0'
_TIMEOUT_RATE = b'"timeout_per_audio_second": 1.0'


@pytest.mark.parametrize(
    ("field", "token"),
    [
        ("timeout_floor_s", _TIMEOUT_FLOOR),
        ("timeout_per_audio_second", _TIMEOUT_RATE),
        ("worker_start_timeout_s", _WORKER_START),
    ],
)
def test_call_time_limits_above_the_api_maximum_are_refused(
    tmp_path: Path, field: str, token: bytes
) -> None:
    above = repr(math.nextafter(86_400.0, math.inf)).encode()
    replacement = token.split(b": ", 1)[0] + b": " + above
    written = _write(tmp_path, synth.clean_spec(), _raw_manifest((token, replacement)))
    with pytest.raises(
        BundleError, match=rf"{field} is above the analyser's bound of 86400"
    ) as caught:
        load_bundle(written.root)
    assert (caught.value.code, caught.value.check) == ("bundle_invalid", "L2")


@pytest.mark.parametrize("token", [_WORKER_START, _TIMEOUT_FLOOR, _TIMEOUT_RATE])
@pytest.mark.parametrize("nonfinite", [b"1e999", b"Infinity", b"NaN"])
def test_nonfinite_call_time_limits_are_refused(
    tmp_path: Path, token: bytes, nonfinite: bytes
) -> None:
    replacement = token.split(b": ", 1)[0] + b": " + nonfinite
    written = _write(tmp_path, synth.clean_spec(), _raw_manifest((token, replacement)))
    _expect("bundle_unreadable", written.root, "files")


@pytest.mark.parametrize(
    "replacements",
    [
        [(_WORKER_START, b'"worker_start_timeout_s": 1e-400')],
        [(_WORKER_START, b'"worker_start_timeout_s": 1' + b"0" * 400)],
        [(b'"min_duration_s": 0.3', b'"min_duration_s": 0.30000000000000001')],
        [
            (b'"timeout_seconds": 120\n', b'"timeout_seconds": 120.00000000000000001\n'),
            (b'"timeout_floor_s": 120.0', b'"timeout_floor_s": 120.00000000000000001'),
        ],
    ],
    ids=["underflows-to-zero", "overflows-a-float", "rounds", "pin-not-120"],
)
def test_a_call_number_the_analyser_would_not_get_exactly_is_refused_at_l2(
    tmp_path: Path, replacements: list[tuple[bytes, bytes]]
) -> None:
    written = _write(tmp_path, synth.clean_spec(), _raw_manifest(*replacements))
    _expect("bundle_invalid", written.root, "L2")


@pytest.mark.parametrize(
    "spelling", [b"6e1", b"60", b"6.0E+1", b"60.000"], ids=["exponent", "integer", "upper", "zeros"]
)
def test_a_call_number_spelled_otherwise_but_exact_loads(tmp_path: Path, spelling: bytes) -> None:
    edit = _raw_manifest((_WORKER_START, b'"worker_start_timeout_s": ' + spelling))
    bundle = load_bundle(_write(tmp_path, synth.clean_spec(), edit).root)
    config = bundle.manifest["preprocessing"]["call"]["analysis_config"]
    assert config["worker_start_timeout_s"] == 60


_VERSION = b'"version": 1\n'


def test_a_version_token_that_only_rounds_to_the_pin_is_another_protocol(
    tmp_path: Path,
) -> None:
    edit = _raw_manifest((_VERSION, b'"version": 1.00000000000000001\n'))
    _expect("protocol_mismatch", _write(tmp_path, synth.clean_spec(), edit).root, "L1")


@pytest.mark.parametrize("spelling", [b"1", b"1.0", b"1e0", b"10E-1"])
def test_an_exact_spelling_of_the_pinned_version_loads(tmp_path: Path, spelling: bytes) -> None:
    edit = _raw_manifest((_VERSION, b'"version": ' + spelling + b"\n"))
    bundle = load_bundle(_write(tmp_path, synth.clean_spec(), edit).root)
    assert bundle.manifest["protocol"]["version"] == 1


def _raw_file(name: str, old: bytes, new: bytes) -> Callable[[dict[str, bytes]], None]:
    """Replaces the first ``old`` of file ``name``'s bytes and rehashes the bundle."""

    def edit(files: dict[str, bytes]) -> None:
        assert old in files[name]
        files[name] = files[name].replace(old, new, 1)
        synth.rehash(files)

    return edit


@pytest.mark.parametrize(
    "edit",
    [
        _raw_manifest(
            (b'"target_sample_rate_hz": 16000,', b'"target_sample_rate_hz": 16000.0000000000001,')
        ),
        _raw_manifest((b'"split_seed": 17\n', b'"split_seed": 17.000000000000001\n')),
        _raw_file("manifest-rows.jsonl", b'"start":8000}', b'"start":8000.0000000000000001}'),
        _raw_file("manifest-rows.jsonl", b'"start":8000}', b'"start":8e-99999999999}'),
        _raw_file(
            "manifest-rows.jsonl",
            b'"native_sample_rate_hz":16000,',
            b'"native_sample_rate_hz":16000.0000000000001,',
        ),
        _raw_file("cards/synth-beta.json", b'"row_count": 9,', b'"row_count": 9.0000000000000001,'),
        _raw_file("cards/synth-beta.json", b"    16000,\n", b"    16000.0000000000001,\n"),
    ],
    ids=[
        "target-rate",
        "split-seed",
        "segment",
        "segment-huge-exponent",
        "row-native-rate",
        "card-row-count",
        "card-native-rates",
    ],
)
def test_a_bundle_number_that_only_rounds_to_its_expected_value_is_refused_at_l2(
    tmp_path: Path, edit: Callable[[dict[str, bytes]], None]
) -> None:
    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), edit).root, "L2")


def test_a_huge_exponent_in_a_call_number_is_refused_promptly(tmp_path: Path) -> None:
    edit = _raw_manifest((_WORKER_START, b'"worker_start_timeout_s": 6e-99999999'))
    root = _write(tmp_path, synth.clean_spec(), edit).root
    outcome: list[BaseException | object] = []

    def load() -> None:
        try:
            outcome.append(load_bundle(root))
        except BaseException as error:  # noqa: BLE001 - reported to the test thread
            outcome.append(error)

    loader = threading.Thread(target=load, daemon=True)
    loader.start()
    loader.join(timeout=5)
    assert not loader.is_alive(), "the load computed the exact value of a huge exponent"
    assert isinstance(outcome[0], BundleError)
    assert (outcome[0].code, outcome[0].check) == ("bundle_invalid", "L2")


_NINES = "9" * 1000
_ZEROS = "0" * 1000
_PIN_PLACES = {
    "version": (_VERSION, b'"version": %s\n', "1"),
    "timeout": (b'"timeout_seconds": 120\n', b'"timeout_seconds": %s\n', "120"),
}


def _load_promptly(root: Path) -> object:
    """``load_bundle`` in a thread given five seconds: the bundle, or the exception raised."""
    outcome: list[object] = []

    def load() -> None:
        try:
            outcome.append(load_bundle(root))
        except BaseException as error:  # noqa: BLE001 - reported to the test thread
            outcome.append(error)

    loader = threading.Thread(target=load, daemon=True)
    loader.start()
    loader.join(timeout=5)
    assert not loader.is_alive(), "the load built a value whose size the token controls"
    return outcome[0]


@pytest.mark.parametrize("place", list(_PIN_PLACES))
@pytest.mark.parametrize(
    ("token", "outcome"),
    [
        ("6e-999999999999999999999", "off-pin"),
        ("-6e-999999999999999999999", "off-pin"),
        ("0e999999999999999999999", "off-pin"),
        ("-0e-999999999999999999999", "off-pin"),
        ("1e-999999999999999999", "off-pin"),
        ("1e-1000000000000000000", "off-pin"),
        (f"1e-{_NINES}", "off-pin"),
        (f"0e{_NINES}", "off-pin"),
        ("1e999999999999999999", "unreadable"),
        ("1e1000000000000000000", "unreadable"),
        (f"1e{_NINES}", "unreadable"),
        (f"-1e{_NINES}", "unreadable"),
        ("1" * 1000, "off-pin"),
        ("1" * 5000, "unreadable"),
        (f"{_NINES}e-{_NINES}", "off-pin"),
        ("pin+1000-zeros", "loads"),
        ("pin+1000-zeros+1", "off-pin"),
    ],
)
def test_a_number_token_of_any_size_at_a_pin_is_exact_or_refused_promptly(
    tmp_path: Path, place: str, token: str, outcome: str
) -> None:
    old, form, pin = _PIN_PLACES[place]
    if token == "pin+1000-zeros":
        token = f"{pin}{_ZEROS}e-1000"
    elif token == "pin+1000-zeros+1":
        token = f"{pin}{_ZEROS[1:]}1e-1000"
    edit = _raw_manifest((old, form % token.encode()))
    result = _load_promptly(_write(tmp_path, synth.clean_spec(), edit).root)
    if outcome == "loads":
        assert not isinstance(result, BaseException), repr(result)
        return
    assert isinstance(result, BundleError), repr(result)
    if outcome == "unreadable":
        assert (result.code, result.check) == ("bundle_unreadable", "files")
    elif place == "version":
        assert (result.code, result.check) == ("protocol_mismatch", "L1")
    else:
        assert (result.code, result.check) == ("bundle_invalid", "L2")


_SILENCE = b'"silence_rms_dbfs": -60.0'


@pytest.mark.parametrize(
    ("token", "loads"),
    [
        ("-6e-999999999999999999999", False),
        (f"-1e-{_NINES}", False),
        ("-0e999999999999999999999", True),
        (f"-0.0e{_NINES}", True),
        (f"-6{_ZEROS}e-999", True),
    ],
)
def test_a_tiny_token_where_zero_is_allowed_is_refused_unless_exact(
    tmp_path: Path, token: str, loads: bool
) -> None:
    edit = _raw_manifest((_SILENCE, b'"silence_rms_dbfs": ' + token.encode()))
    result = _load_promptly(_write(tmp_path, synth.clean_spec(), edit).root)
    if loads:
        assert not isinstance(result, BaseException), repr(result)
    else:
        assert isinstance(result, BundleError), repr(result)
        assert (result.code, result.check) == ("bundle_invalid", "L2")


def test_a_platform_without_descriptor_relative_opens_is_named_by_the_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write(tmp_path, synth.clean_spec()).root
    monkeypatch.setattr(os, "supports_dir_fd", set())
    with pytest.raises(BundleError) as caught:
        load_bundle(root)
    assert (caught.value.code, caught.value.check) == ("bundle_unreadable", "files")
    assert str(caught.value) == (
        "cannot read manifest.json: platform lacks descriptor-relative opens"
    )


def test_a_boolean_protocol_version_is_another_protocol(tmp_path: Path) -> None:
    def change(manifest: dict[str, object]) -> None:
        manifest["protocol"] = {**synth.PROTOCOL, "version": True}

    root = _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root
    _expect("protocol_mismatch", root, "L1")


def test_the_metadata_intake_has_an_aggregate_read_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _write(tmp_path, synth.clean_spec())
    total = sum(len(data) for name, data in written.files.items() if not name.startswith("audio/"))
    monkeypatch.setattr(bundle_module, "MAX_BUNDLE_BYTES", total)
    load_bundle(written.root)
    monkeypatch.setattr(bundle_module, "MAX_BUNDLE_BYTES", total - 1)
    _expect("bundle_unreadable", written.root, "files")


def test_audio_given_out_after_l9_is_the_audio_l9_verified(tmp_path: Path) -> None:
    bundle = load_bundle(_write(tmp_path, synth.clean_spec()).root)
    verify_scored_audio(bundle)
    row = row_for(bundle, "synth-beta", "synth-beta:a/clip-1.wav")
    (bundle.root / "audio" / "synth-beta" / "a" / "clip-1.wav").write_bytes(b"replacement")
    with pytest.raises(BundleError) as caught:
        audio_bytes(bundle, row)
    assert (caught.value.code, caught.value.check) == ("bundle_audio_changed", "L9")


def test_a_lone_surrogate_in_a_ledger_is_unreadable(tmp_path: Path) -> None:
    old = b'"nodes":["synth-alpha:speaker:s01"],"sample_id":"synth-alpha:s01/take-1.wav"'
    new = old.replace(b'["', b'["synth-alpha:session:\\ud800","', 1)

    def edit(files: dict[str, bytes]) -> None:
        assert files["identity-ledger.jsonl"].count(old) == 1
        files["identity-ledger.jsonl"] = files["identity-ledger.jsonl"].replace(old, new)
        synth.rehash(files)

    _expect("bundle_unreadable", _write(tmp_path, synth.clean_spec(), edit).root, "files")


def test_an_unsorted_label_set_is_refused_at_l5(tmp_path: Path) -> None:
    def change(manifest: dict[str, Any]) -> None:
        manifest["label_sets"]["synth-alpha-4-v1"].reverse()

    _expect(
        "bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root, "L5"
    )


def _two_share_pair_spec() -> synth.BundleSpec:
    spec = synth.declared_pair_spec()
    shares = ("recordings", "speakers")
    spec.datasets = [
        dataclasses.replace(d, may_share=tuple((other, shares) for other, _ in d.may_share))
        for d in spec.datasets
    ]
    spec.pairs[0]["shares"] = list(shares)
    return spec


def test_a_pair_whose_shares_are_unsorted_is_refused_at_l6(tmp_path: Path) -> None:
    load_bundle(_write(tmp_path / "control", _two_share_pair_spec()).root)

    def reverse(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        next(e for e in lines if e["kind"] == "pair")["shares"].reverse()
        return lines

    _expect(
        "bundle_invalid", _write(tmp_path, _two_share_pair_spec(), _identity(reverse)).root, "L6"
    )


@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_a_kept_train_dev_test_row_without_a_group_is_refused_at_l8(
    tmp_path: Path, split: str
) -> None:
    spec = synth.clean_spec()
    row = next(r for r in spec.rows if r.dataset == "synth-alpha" and r.split == split)
    row.speaker = None
    _expect("bundle_invalid", _write(tmp_path, spec).root, "L8")


def test_an_empty_bound_record_is_a_source_row(tmp_path: Path) -> None:
    spec = synth.malformed_bounds_spec()
    spec.rows = [r for r in spec.rows if r.bounds_record != synth.MALFORMED_BOUNDS[1]]
    source = next(r for r in spec.rows if r.bounds_record is not None)
    source.bounds_record = b""
    bundle = load_bundle(_write(tmp_path, spec).root)
    assert [r["sample_id"] for r in _source_rows(bundle)] == [source.sample_id]
    assert source.sample_id.startswith("synth-beta!")
    (entry,) = (e for e in bundle.split_ledger if e["sample_id"] == source.sample_id)
    assert entry["reason"] == "decode_invalid"
    assert any(r.bounds == b"" for r in bundle.source_listings["synth-beta"])


def test_another_source_policy_digest_is_refused_at_l5(tmp_path: Path) -> None:
    def change(manifest: dict[str, object]) -> None:
        manifest["source_policy_sha256"] = "0" * 64

    _expect(
        "bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root, "L5"
    )


def test_a_source_revision_other_than_the_cards_is_refused_at_l4(tmp_path: Path) -> None:
    def change(manifest: dict[str, Any]) -> None:
        manifest["datasets"][0]["source_revision"] = "another"

    _expect(
        "bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root, "L4"
    )
