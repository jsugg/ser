"""The leakage audit (protocol 6, 6.2) on generated bundles, character for character."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench.audit import render_audit, run_audit
from ser._internal.bench.bundle import load_bundle
from ser._internal.bench.provenance import ProvenanceAssessment


def _block(
    written: synth.WrittenBundle,
    *,
    bundle_id: str,
    recorded_ledger: str | None = None,
    recorded_identity: str | None = None,
    counts: str = "manifest_rows=19 ledger_rows=19 missing_from_ledger=0 missing_from_manifest=0",
    splits: str = "rows=19 train=6 dev=2 test=10 excluded=1",
    speakers: str = "train/dev=0 train/test=0 dev/test=0",
    unresolved: int = 0,
    audio: str = "train/dev=0 train/test=0 dev/test=0",
    duplicates: int = 0,
    provenance: str = "model_provenance=not_checked test_overlap_datasets=null",
    offending: tuple[str, ...] = (),
) -> str:
    ledger = written.split_ledger_sha256
    recorded = recorded_ledger or ledger
    identity = written.identity_ledger_sha256
    recorded_id = recorded_identity or identity
    failed = recorded != ledger or recorded_id != identity or offending
    lines = [
        f"ser-bench leakage-audit protocol=1 bundle={bundle_id}",
        f"ledger_sha256={recorded} recomputed={ledger} match={'true' if recorded == ledger else 'false'}",
        f"identity_ledger_sha256={recorded_id} recomputed={identity} "
        f"match={'true' if recorded_id == identity else 'false'}",
        counts,
        splits,
        f"shared_speakers {speakers} unresolved_pairs={unresolved}",
        f"shared_audio {audio}",
        f"duplicate_audio_scored={duplicates}",
        provenance,
        f"result={'FAIL' if failed else 'PASS'}",
        *offending,
    ]
    return "".join(line + "\n" for line in lines)


def _audit(tmp_path: Path, spec: synth.BundleSpec) -> tuple[synth.WrittenBundle, str, bool]:
    written = synth.write_bundle(spec, tmp_path / "bundle")
    result = run_audit(load_bundle(written.root), None)
    return written, render_audit(result), result.passed


def test_clean_bundle_passes_with_the_exact_6_2_block(tmp_path: Path) -> None:
    written, text, passed = _audit(tmp_path, synth.clean_spec())
    assert passed
    assert text == _block(written, bundle_id="synth-clean-v1")


def test_shared_audio_fails_with_the_exact_6_2_block(tmp_path: Path) -> None:
    spec = synth.shared_audio_spec()
    written, text, passed = _audit(tmp_path, spec)
    shared = synth.pcm16k_sha256(synth.first_in(spec.rows, "train").audio)
    assert not passed
    assert text == _block(
        written,
        bundle_id="synth-shared-audio-v1",
        audio="train/dev=0 train/test=1 dev/test=0",
        duplicates=1,
        offending=(shared,),
    )


def test_a_speaker_shared_between_train_and_test_fails(tmp_path: Path) -> None:
    spec = synth.shared_speaker_spec()
    written, text, passed = _audit(tmp_path, spec)
    group = synth.first_in(spec.rows, "train").nodes[0]
    assert not passed
    assert text == _block(
        written,
        bundle_id="synth-shared-speaker-v1",
        splits="rows=19 train=5 dev=2 test=11 excluded=1",
        speakers="train/dev=0 train/test=1 dev/test=0",
        offending=(group,),
    )


def test_a_wrong_recorded_ledger_digest_fails(tmp_path: Path) -> None:
    written, text, passed = _audit(tmp_path, synth.wrong_ledger_digest_spec())
    assert not passed
    assert text == _block(
        written,
        bundle_id="synth-wrong-digest-v1",
        recorded_ledger=synth.sha256_hex(b"not the ledger"),
    )


def test_a_manifest_row_missing_from_the_ledger_fails(tmp_path: Path) -> None:
    written, text, passed = _audit(tmp_path, synth.row_missing_from_ledger_spec())
    assert not passed
    assert text == _block(
        written,
        bundle_id="synth-missing-row-v1",
        counts="manifest_rows=19 ledger_rows=18 missing_from_ledger=1 missing_from_manifest=0",
        splits="rows=18 train=6 dev=2 test=9 excluded=1",
        offending=(synth.MISSING_SAMPLE_ID,),
    )


def test_a_test_only_dataset_without_speaker_identity_passes(tmp_path: Path) -> None:
    written = synth.write_bundle(synth.no_speaker_spec(), tmp_path / "bundle")
    result = run_audit(load_bundle(written.root), None)
    assert result.passed
    assert result.source_in_training == frozenset()
    assert render_audit(result) == _block(
        written,
        bundle_id="synth-nospk-v1",
        counts="manifest_rows=14 ledger_rows=14 missing_from_ledger=0 missing_from_manifest=0",
        splits="rows=14 train=6 dev=2 test=6 excluded=0",
    )


def test_a7_flags_a_shared_source_collection_without_failing(tmp_path: Path) -> None:
    spec = synth.no_speaker_spec()
    spec.datasets = [
        (
            dataclasses.replace(d, source_collection=synth.ALPHA.source_collection)
            if d.id == "synth-gamma"
            else d
        )
        for d in spec.datasets
    ]
    result = run_audit(load_bundle(synth.write_bundle(spec, tmp_path / "bundle").root), None)
    assert result.passed
    assert result.source_in_training == frozenset({"synth-gamma"})


def test_a_model_assessment_fills_the_provenance_line(tmp_path: Path) -> None:
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    assessment = ProvenanceAssessment(
        level="declared",
        test_overlap=frozenset({"synth-beta"}),
        separation_unverified=frozenset(),
        overlap_unverified=frozenset(),
    )
    result = run_audit(load_bundle(written.root), assessment)
    assert result.passed
    assert render_audit(result) == _block(
        written,
        bundle_id="synth-clean-v1",
        provenance="model_provenance=declared test_overlap_datasets=1",
    )


def test_an_unresolved_pair_is_counted_and_never_fails(tmp_path: Path) -> None:
    written, text, passed = _audit(tmp_path, synth.declared_pair_spec())
    assert passed
    assert text == _block(written, bundle_id="synth-pair-unresolved-v1", unresolved=1)


def test_source_nodes_on_a_dataset_without_speaker_identity_still_pass(tmp_path: Path) -> None:
    written, text, passed = _audit(tmp_path, synth.source_nodes_spec())
    assert passed
    assert text == _block(
        written,
        bundle_id="synth-nospk-sources-v1",
        counts="manifest_rows=14 ledger_rows=14 missing_from_ledger=0 missing_from_manifest=0",
        splits="rows=14 train=6 dev=2 test=6 excluded=0",
    )


def test_a_wrong_recorded_identity_ledger_digest_fails(tmp_path: Path) -> None:
    spec = synth.clean_spec()
    spec.bundle_id = "synth-wrong-identity-digest-v1"
    recorded = synth.sha256_hex(b"not the identity ledger")

    def tamper(files: dict[str, bytes]) -> None:
        manifest = json.loads(files["manifest.json"])
        manifest["identity_ledger_sha256"] = recorded
        files["manifest.json"] = synth.dumps_document(manifest)

    spec.tamper.append(tamper)
    written, text, passed = _audit(tmp_path, spec)
    assert not passed
    assert text == _block(
        written, bundle_id="synth-wrong-identity-digest-v1", recorded_identity=recorded
    )


def test_audio_repeated_inside_one_partition_fails(tmp_path: Path) -> None:
    spec = synth.clean_spec()
    spec.bundle_id = "synth-duplicate-test-audio-v1"
    tests = [r for r in spec.rows if r.dataset == "synth-alpha" and r.split == "test"]
    tests[1].audio = tests[0].audio
    written, text, passed = _audit(tmp_path, spec)
    assert not passed
    assert text == _block(
        written,
        bundle_id="synth-duplicate-test-audio-v1",
        duplicates=1,
        offending=(synth.pcm16k_sha256(tests[0].audio),),
    )
