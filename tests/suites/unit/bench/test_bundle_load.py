"""Load checks L1 to L8 of ADR 0002, decision 1, on generated bundles."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.bundle import load_bundle, row_for, scored_entries, verify_scored_audio
from ser._internal.bench.errors import BundleError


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


def _expect(code: str, root: Path) -> None:
    with pytest.raises(BundleError) as caught:
        load_bundle(root)
    assert caught.value.code == code


@PENDING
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
        r.sample_id for r in written.rows if r.dataset == "synth-beta"
    ]
    assert row_for(bundle, "synth-beta", "synth-beta:a/clip-1.wav")["audio_path"] == "a/clip-1.wav"
    verify_scored_audio(bundle)


@PENDING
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


@PENDING
@pytest.mark.parametrize(
    "spec", [synth.wrong_ledger_digest_spec, synth.row_missing_from_ledger_spec]
)
def test_digest_and_coverage_defects_are_left_to_the_audit(
    tmp_path: Path, spec: Callable[[], synth.BundleSpec]
) -> None:
    load_bundle(_write(tmp_path, spec()).root)


@PENDING
def test_another_protocol_document_is_refused(tmp_path: Path) -> None:
    def change(manifest: dict[str, object]) -> None:
        manifest["protocol"] = {**synth.PROTOCOL, "document_sha256": "0" * 64}

    _expect("protocol_mismatch", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root)


@PENDING
def test_a_missing_manifest_is_unreadable(tmp_path: Path) -> None:
    root = _write(tmp_path, synth.clean_spec()).root
    (root / "manifest.json").unlink()
    _expect("bundle_unreadable", root)


@PENDING
def test_a_schema_violation_is_invalid(tmp_path: Path) -> None:
    def change(manifest: dict[str, object]) -> None:
        manifest["split_seed"] = 18

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root)


@PENDING
def test_unsorted_rows_are_invalid(tmp_path: Path) -> None:
    def reverse(files: dict[str, bytes]) -> None:
        lines = files["manifest-rows.jsonl"].splitlines(keepends=True)
        files["manifest-rows.jsonl"] = b"".join(reversed(lines))
        manifest = json.loads(files["manifest.json"])
        manifest["rows_sha256"] = synth.sha256_hex(files["manifest-rows.jsonl"])
        files["manifest.json"] = synth.dumps_document(manifest)

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), reverse).root)


@PENDING
def test_a_rows_digest_mismatch_is_invalid(tmp_path: Path) -> None:
    def change(manifest: dict[str, object]) -> None:
        manifest["rows_sha256"] = "0" * 64

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), _edit_manifest(change)).root)


@PENDING
def test_a_changed_dataset_card_is_invalid(tmp_path: Path) -> None:
    def change(files: dict[str, bytes]) -> None:
        files["cards/synth-beta.json"] += b" "

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), change).root)


@PENDING
def test_a_speaker_group_other_than_the_identity_component_is_invalid(tmp_path: Path) -> None:
    def change(files: dict[str, bytes]) -> None:
        entries = [json.loads(line) for line in files["split-ledger.jsonl"].splitlines()]
        entries[0]["speaker_group"] = "synth-alpha:speaker:nobody"
        files["split-ledger.jsonl"] = b"".join(synth.dumps_line(e) for e in entries)
        manifest = json.loads(files["manifest.json"])
        manifest["split_ledger_sha256"] = synth.sha256_hex(files["split-ledger.jsonl"])
        files["manifest.json"] = synth.dumps_document(manifest)

    _expect("bundle_invalid", _write(tmp_path, synth.clean_spec(), change).root)


@PENDING
def test_changed_scored_audio_is_refused(tmp_path: Path) -> None:
    root = _write(tmp_path, synth.clean_spec()).root
    bundle = load_bundle(root)
    (root / "audio/synth-beta/a/clip-1.wav").write_bytes(synth.wav_bytes([synth.silence()]))
    with pytest.raises(BundleError) as caught:
        verify_scored_audio(bundle)
    assert caught.value.code == "bundle_audio_changed"
    assert str(tmp_path) not in str(caught.value)


@PENDING
def test_missing_scored_audio_is_refused(tmp_path: Path) -> None:
    root = _write(tmp_path, synth.clean_spec()).root
    bundle = load_bundle(root)
    (root / "audio/synth-beta/a/clip-1.wav").unlink()
    with pytest.raises(BundleError) as caught:
        verify_scored_audio(bundle)
    assert caught.value.code == "bundle_audio_missing"


@PENDING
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
    assert caught.value.code == "bundle_invalid"
