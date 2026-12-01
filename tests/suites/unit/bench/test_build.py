"""The bundle builder on generated tones (protocol 2.1, 3, 4.1, 5.1 to 5.5)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import wave
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile

from ser._internal.bench import bundle as bundle_module
from ser._internal.bench.audit import render_audit, run_audit
from ser._internal.bench.build import (
    BuildError,
    DatasetSource,
    SourceChangedError,
    SourcePolicy,
    build_bundle,
    content_revision,
    crema_d,
    hash_sources,
    load_source_policy,
    mesd,
    qualification_record,
    ravdess,
)
from ser._internal.bench.bundle import load_bundle
from ser._internal.bench.errors import BundleError
from ser._internal.bench.identity import generated_split_counts, generated_split_order
from ser._internal.bench.schemas import validate
from ser._internal.data.catalog.public_datasets import MESD_DATASET_REVISION

RATE = 16_000
LABELS = ("angry", "happy", "neutral", "sad")
RAW = {"ANG": "angry", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
RAW_SOURCE = "second '_'-separated field of the file name"
REPOSITORY = Path(__file__).resolve().parents[4]
MESD_RECORD = REPOSITORY / "benchmarks" / "datasets" / "records" / "mesd.json"
MESD_ENTRY: dict[str, Any] = {
    "catalogue_policy": "open",
    "label_set": "mesd-6-v1",
    "labels": ["angry", "disgust", "fearful", "happy", "neutral", "sad"],
    "language": "es",
    "licence_id": "cc-by-4.0",
    "may_train": True,
    "normalisation": "casefold",
    "raw_category_source": "category named by the source (D4-2 records where)",
    "raw_map": {
        "anger": "angry",
        "disgust": "disgust",
        "fear": "fearful",
        "happiness": "happy",
        "neutral": "neutral",
        "sadness": "sad",
    },
    "role": "test-only candidate",
}
HUMAN = "cy34mh68j9-5/Mexican Emotional Speech Database (MESD)"
REDUCED = "cy34mh68j9-5/MESD Speaker-embedded naturalness-reduced female voices/Level1"


def _canonical(obj: object) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _scored_entry(dataset: str, role: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "catalogue_policy": "open",
        "label_set": f"{dataset}-4-v1",
        "labels": list(LABELS),
        "language": "en" if role == "train/dev/test" else "es",
        "licence_id": "cc0-1.0",
        "may_train": True,
        "normalisation": "none",
        "raw_category_source": RAW_SOURCE,
        "raw_map": RAW,
        "role": role,
    }
    if role == "train/dev/test":
        entry["speaker_identity_verified"] = True
    return entry


def _policy_object() -> dict[str, Any]:
    return {
        "datasets": {
            "mesd": MESD_ENTRY,
            "synth-alpha": _scored_entry("synth-alpha", "train/dev/test"),
            "synth-gamma": _scored_entry("synth-gamma", "test-only candidate"),
            "synth-omega": {
                "catalogue_policy": "open",
                "exclusion": ["no_named_categories"],
                "language": "en",
                "licence_id": "cc0-1.0",
                "may_train": False,
                "role": "excluded",
            },
        },
        "may_train_unlisted": False,
        "nonce": "ab" * 32,
        "schema": "ser.bench.source-policy/v1",
    }


def _policy_file(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "policy.json"
    path.write_bytes(data)
    return path


@pytest.fixture
def policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SourcePolicy]:
    """The synthetic policy, pinned in its place for the builder and the loader."""
    data = _canonical(_policy_object())
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(bundle_module, "SOURCE_POLICY_SHA256", digest)
    yield load_source_policy(_policy_file(tmp_path, data), digest)


def _wav(samples: np.ndarray, rate: int = RATE) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def _tone(frequency: float, rate: int = RATE) -> bytes:
    t = np.arange(rate // 4, dtype=np.float64) / rate
    return _wav(0.25 * np.sin(2 * np.pi * frequency * t), rate)


def _write(root: Path, relative: str, data: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _source(root: Path, dataset: str = "synth-alpha", **changes: object) -> DatasetSource:
    """Files ``<speaker>/<speaker>_<RAW>_<take>.wav``; ``x`` as speaker means none."""
    fields: dict[str, object] = {
        "id": dataset,
        "root": root,
        "language": "en",
        "role": "train_dev_test",
        "label_set_id": f"{dataset}-4-v1",
        "labels": LABELS,
        "category_map": RAW,
        "raw_category_source": RAW_SOURCE,
        "normalisation": "none",
        "speaker_identity": True,
        "licence_id": "cc0-1.0",
        "catalogue_policy": "open",
        "source_url": f"https://example.invalid/{dataset}",
        "source_collection": dataset,
        "files": _wav_paths,
        "raw_category": lambda p: Path(p).stem.split("_")[1],
        "speaker": lambda p: None if Path(p).stem.startswith("x") else Path(p).stem.split("_")[0],
    }
    fields.update(changes)
    if "revision" not in fields:
        files = fields["files"]
        fields["revision"] = content_revision(root, files(root))  # type: ignore[operator]
    return DatasetSource(**fields)  # type: ignore[arg-type]


def _wav_paths(root: Path) -> Sequence[str]:
    return [os.fsdecode(p.relative_to(root)) for p in root.rglob("*.wav")]


def _gamma(root: Path, record: Path | None = None) -> DatasetSource:
    """``synth-gamma``, its record pinned to the digest the record file has now."""
    return _source(
        root,
        "synth-gamma",
        role="test_only",
        language="es",
        speaker_identity=False,
        qualification_record=record,
        qualification_record_sha256=None if record is None else _sha256(record),
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gamma_files(root: Path) -> None:
    for k, raw in enumerate(RAW):
        _write(root, f"c/x{k}_{raw}_0.wav", _tone(1500.0 + 100.0 * k))


def _five_speakers(root: Path) -> None:
    for s in range(1, 6):
        for k, raw in enumerate(RAW):
            _write(root, f"s{s}/s{s}_{raw}_{k}.wav", _tone(200.0 + 37.0 * s + 11.0 * k))


def _ledger(out: Path) -> dict[str, dict[str, object]]:
    return {
        e["sample_id"]: e
        for e in map(json.loads, (out / "split-ledger.jsonl").read_bytes().splitlines())
    }


def _build(
    tmp_path: Path, policy: SourcePolicy, *sources: DatasetSource, name: str = "bundle"
) -> Path:
    out = tmp_path / name
    build_bundle(hash_sources(sources), out, "synth-build-v1", policy)
    return out


def _record(tmp_path: Path, source: DatasetSource, **changes: object) -> Path:
    """A qualification record of ``source`` as it is on disk, with ``changes``."""
    data = qualification_record(hash_sources([source]), source.id, "the file name", False)
    record = json.loads(data) | changes
    path = tmp_path / f"record-{source.id}-{len(list(tmp_path.glob('record-*')))}.json"
    path.write_bytes(_canonical(record))
    return path


def test_a_built_bundle_loads_and_passes_the_audit(tmp_path: Path, policy: SourcePolicy) -> None:
    _five_speakers(tmp_path / "src")
    out = _build(tmp_path, policy, _source(tmp_path / "src"))
    result = run_audit(load_bundle(out), None)
    assert render_audit(result).splitlines()[-1] == "result=PASS"
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["source_policy_sha256"] == hashlib.sha256(policy.data).hexdigest()
    assert manifest["datasets"][0]["source_revision"] == content_revision(
        tmp_path / "src", _wav_paths(tmp_path / "src")
    )
    entries = _ledger(out)
    groups = [f"synth-alpha:speaker:s{s}" for s in range(1, 6)]
    counts = generated_split_counts(5)
    order = generated_split_order("synth-alpha", groups)
    expected = dict.fromkeys(order[: counts.train], "train")
    expected |= dict.fromkeys(order[counts.train : counts.train + counts.dev], "dev")
    expected |= dict.fromkeys(order[counts.train + counts.dev :], "test")
    for entry in entries.values():
        assert entry["reason"] == "assigned"
        assert entry["split"] == expected[str(entry["speaker_group"])]


def test_two_builds_give_the_same_bytes(tmp_path: Path, policy: SourcePolicy) -> None:
    _five_speakers(tmp_path / "src")
    first = _build(tmp_path, policy, _source(tmp_path / "src"), name="one")
    out = tmp_path / "two"
    build_bundle(
        hash_sources([_source(tmp_path / "src")]), out, "synth-build-v1", policy, workers=2
    )
    files = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    for relative in files:
        assert (first / relative).read_bytes() == (out / relative).read_bytes()


def test_zero_frames_and_a_non_finite_sample_are_decode_invalid(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    _write(src, "s1/s1_ANG_empty.wav", _wav(np.zeros(0)))
    buffer = io.BytesIO()
    soundfile.write(buffer, np.array([0.1, np.nan, 0.1] * 100), RATE, format="WAV", subtype="FLOAT")
    _write(src, "s1/s1_HAP_nan.wav", buffer.getvalue())
    out = _build(tmp_path, policy, _source(src))
    entries = _ledger(out)
    for sample_id in ("synth-alpha:s1/s1_ANG_empty.wav", "synth-alpha:s1/s1_HAP_nan.wav"):
        assert entries[sample_id]["reason"] == "decode_invalid"
        assert entries[sample_id]["audio_sha256"] is None
        assert not (out / "audio" / "synth-alpha" / sample_id.split(":", 1)[1]).exists()
    assert run_audit(load_bundle(out), None).passed


def test_a_row_the_ledger_cannot_place_is_excluded(tmp_path: Path, policy: SourcePolicy) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    _write(src, "x/x_SAD_0.wav", _tone(1234.0))
    _write(src, "s1/s1_BOR_9.wav", _tone(1345.0))
    out = _build(tmp_path, policy, _source(src))
    entries = _ledger(out)
    assert entries["synth-alpha:x/x_SAD_0.wav"]["reason"] == "no_speaker_identity"
    assert entries["synth-alpha:x/x_SAD_0.wav"]["speaker_group"] is None
    assert entries["synth-alpha:s1/s1_BOR_9.wav"]["reason"] == "label_not_scored"
    assert run_audit(load_bundle(out), None).passed


def test_fewer_than_three_speaker_groups_are_excluded(tmp_path: Path, policy: SourcePolicy) -> None:
    src = tmp_path / "src"
    for s in (1, 2):
        _write(src, f"s{s}/s{s}_ANG_0.wav", _tone(300.0 + s))
    out = _build(tmp_path, policy, _source(src))
    assert {e["reason"] for e in _ledger(out).values()} == {"too_few_speaker_groups"}


def test_a_duplicate_recording_across_partitions_is_excluded(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    order = generated_split_order("synth-alpha", [f"synth-alpha:speaker:s{s}" for s in range(1, 6)])
    train, test = order[0].rsplit(":", 1)[1], order[-1].rsplit(":", 1)[1]
    copy = (src / f"{train}/{train}_ANG_0.wav").read_bytes()
    _write(src, f"{test}/{test}_ANG_7.wav", copy)
    _write(src, f"{test}/{test}_SAD_8.wav", (src / f"{train}/{train}_HAP_1.wav").read_bytes())
    _write(src, f"{train}/{train}_ANG_9.wav", copy)
    out = _build(tmp_path, policy, _source(src))
    entries = _ledger(out)
    for sample_id in (
        f"synth-alpha:{train}/{train}_ANG_0.wav",
        f"synth-alpha:{train}/{train}_ANG_9.wav",
        f"synth-alpha:{test}/{test}_ANG_7.wav",
    ):
        assert entries[sample_id]["reason"] == "duplicate_identity_conflict"
    for sample_id in (
        f"synth-alpha:{train}/{train}_HAP_1.wav",
        f"synth-alpha:{test}/{test}_SAD_8.wav",
    ):
        assert entries[sample_id]["reason"] == "duplicate_conflicting_label"
    result = run_audit(load_bundle(out), None)
    assert result.passed
    assert result.shared_audio.train_test == 0


def test_a_duplicate_within_one_speaker_keeps_the_smallest_sample_id(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    _write(src, "s1/s1_ANG_9.wav", (src / "s1/s1_ANG_0.wav").read_bytes())
    entries = _ledger(_build(tmp_path, policy, _source(src)))
    assert entries["synth-alpha:s1/s1_ANG_0.wav"]["reason"] == "assigned"
    assert entries["synth-alpha:s1/s1_ANG_9.wav"]["reason"] == "duplicate_same_label"


def test_a_source_file_changed_after_hashing_is_refused(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    inventory = hash_sources([_source(src)])
    _write(src, "s3/s3_NEU_2.wav", _tone(999.0))
    with pytest.raises(SourceChangedError):
        build_bundle(inventory, tmp_path / "out", "synth-build-v1", policy)


def test_a_resampled_row_records_its_native_rate(tmp_path: Path, policy: SourcePolicy) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    _write(src, "s2/s2_SAD_9.wav", _tone(440.0, rate=48_000))
    out = _build(tmp_path, policy, _source(src))
    card = json.loads((out / "cards" / "synth-alpha.json").read_bytes())
    assert card["native_sample_rates_hz"] == [RATE, 48_000]
    assert run_audit(load_bundle(out), None).passed


# Source policy (protocol 3; round 1, R1).


def test_a_policy_with_another_digest_is_refused(tmp_path: Path) -> None:
    data = _canonical(_policy_object())
    with pytest.raises(BuildError, match="digest"):
        load_source_policy(_policy_file(tmp_path, data), "0" * 64)


def test_a_policy_whose_bytes_are_not_canonical_is_refused(tmp_path: Path) -> None:
    data = (json.dumps(_policy_object(), sort_keys=True, indent=1) + "\n").encode()
    with pytest.raises(BuildError, match="canonical"):
        load_source_policy(_policy_file(tmp_path, data), hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["datasets"]["synth-alpha"].pop("speaker_identity_verified"),
        lambda p: p["datasets"]["synth-gamma"].update(speaker_identity_verified=False),
        lambda p: p["datasets"]["synth-omega"].pop("exclusion"),
        lambda p: p.update(extra=1),
        lambda p: p.update(schema="ser.bench.source-policy/v2"),
        lambda p: p["datasets"]["synth-alpha"].update(role="other"),
    ],
    ids=["missing-key", "extra-key", "excluded-missing", "top-extra", "schema", "role"],
)
def test_a_policy_entry_without_exactly_its_roles_keys_is_refused(
    tmp_path: Path, change: Any
) -> None:
    obj = _policy_object()
    change(obj)
    data = _canonical(obj)
    with pytest.raises(BuildError):
        load_source_policy(_policy_file(tmp_path, data), hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize(
    "changes",
    [
        {"language": "es"},
        {"label_set_id": "synth-alpha-5-v1"},
        {"raw_category_source": "the name"},
        {"normalisation": "casefold"},
        {"category_map": {"ANG": "angry"}},
        {"licence_id": "cc-by-4.0"},
        {"catalogue_policy": "noncommercial"},
        {"role": "test_only", "speaker_identity": False},
        {"id": "synth-omega"},
        {"id": "synth-unlisted"},
    ],
    ids=lambda c: "-".join(c),
)
def test_a_dataset_the_policy_binds_otherwise_fails_the_build(
    tmp_path: Path, policy: SourcePolicy, changes: dict[str, Any]
) -> None:
    _five_speakers(tmp_path / "src")
    with pytest.raises(BuildError):
        _build(tmp_path, policy, _source(tmp_path / "src", **changes))


def test_another_source_policy_digest_in_a_built_manifest_is_refused(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    _five_speakers(tmp_path / "src")
    out = _build(tmp_path, policy, _source(tmp_path / "src"))
    manifest = json.loads((out / "manifest.json").read_bytes())
    manifest["source_policy_sha256"] = "1" * 64
    (out / "manifest.json").write_bytes(_document(manifest))
    with pytest.raises(BundleError) as caught:
        load_bundle(out)
    assert (caught.value.code, caught.value.check) == ("bundle_invalid", "L5")


# Admission of a candidate (protocol 3; round 1, R2).


def _document(obj: object) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def test_a_candidate_without_a_record_is_absent(tmp_path: Path, policy: SourcePolicy) -> None:
    _five_speakers(tmp_path / "a")
    _gamma_files(tmp_path / "g")
    out = tmp_path / "bundle"
    result = build_bundle(
        hash_sources([_source(tmp_path / "a"), _gamma(tmp_path / "g")]), out, "synth-v1", policy
    )
    assert result.not_admitted == ("synth-gamma",)
    assert [d["id"] for d in json.loads((out / "manifest.json").read_bytes())["datasets"]] == [
        "synth-alpha"
    ]
    assert not (out / "listings" / "synth-gamma.txt").exists()
    assert run_audit(load_bundle(out), None).passed


def test_a_qualified_candidate_is_test_only(tmp_path: Path, policy: SourcePolicy) -> None:
    _five_speakers(tmp_path / "a")
    _gamma_files(tmp_path / "g")
    gamma = _gamma(tmp_path / "g", _record(tmp_path, _gamma(tmp_path / "g")))
    out = tmp_path / "bundle"
    result = build_bundle(hash_sources([_source(tmp_path / "a"), gamma]), out, "synth-v1", policy)
    assert result.not_admitted == ()
    entry = _ledger(out)["synth-gamma:c/x0_ANG_0.wav"]
    assert (entry["split"], entry["reason"], entry["speaker_group"]) == (
        "test",
        "test_only_dataset",
        None,
    )
    manifest = json.loads((out / "manifest.json").read_bytes())
    gamma_entry = manifest["datasets"][1]
    record_bytes = (out / "records" / "synth-gamma.json").read_bytes()
    assert gamma_entry["qualification_record_sha256"] == hashlib.sha256(record_bytes).hexdigest()
    assert record_bytes == gamma.qualification_record.read_bytes()  # type: ignore[union-attr]
    assert run_audit(load_bundle(out), None).passed


@pytest.mark.parametrize(
    "changes",
    [
        {"source_revision": "sha256:" + "1" * 64},
        {"raw_category_inventory": {"ANG": 1, "BOR": 1, "HAP": 1, "NEU": 1}},
        {"raw_category_inventory": {"ANG": 1, "HAP": 2, "NEU": 1, "SAD": 1}},
        {"dataset": "synth-alpha"},
        {"listing_sha256": "0" * 64},
        {"files": 5},
        {"speaker_id_per_row": True},
        {"schema": "ser.bench.qualification-record/v2"},
    ],
    ids=[
        "another-revision",
        "inventory-not-the-map",
        "inventory-counts",
        "another-dataset",
        "another-listing",
        "file-count",
        "speaker-ids",
        "schema",
    ],
)
def test_a_record_that_fails_a_check_does_not_admit_the_candidate(
    tmp_path: Path, policy: SourcePolicy, changes: dict[str, object]
) -> None:
    _five_speakers(tmp_path / "a")
    _gamma_files(tmp_path / "g")
    gamma = _gamma(tmp_path / "g", _record(tmp_path, _gamma(tmp_path / "g"), **changes))
    result = build_bundle(
        hash_sources([_source(tmp_path / "a"), gamma]), tmp_path / "out", "synth-v1", policy
    )
    assert result.not_admitted == ("synth-gamma",)


def test_a_record_whose_bytes_are_not_canonical_does_not_admit(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    _five_speakers(tmp_path / "a")
    _gamma_files(tmp_path / "g")
    record = _record(tmp_path, _gamma(tmp_path / "g"))
    record.write_bytes(_document(json.loads(record.read_bytes())))
    gamma = _gamma(tmp_path / "g", record)
    result = build_bundle(
        hash_sources([_source(tmp_path / "a"), gamma]), tmp_path / "out", "synth-v1", policy
    )
    assert result.not_admitted == ("synth-gamma",)


# MESD (round 1, R2 to R4).


def _fake_mesd(root: Path) -> None:
    """One human recording per category plus a byte copy, and a reduced-naturalness file."""
    for k, name in enumerate(("Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness")):
        _write(root, f"{HUMAN}/{name}_F_A_dentro.wav", _tone(800.0 + 50.0 * k))
    _write(root, f"{HUMAN}/Happiness_F_A_lento_dentro.wav", _tone(950.0))
    _write(root, f"{REDUCED}/Anger_F_B_L1_abuso.wav", _tone(1100.0))
    _write(root, "cy34mh68j9-5/README.txt", b"readme\n")


def _fake_mesd_source(root: Path, record: Path | None) -> DatasetSource:
    """``mesd`` on a generated tree: a content revision, not the release's."""
    source = mesd(root, record)
    return replace(
        source,
        revision=content_revision(root, source.files(root)),
        qualification_record_sha256=None if record is None else _sha256(record),
    )


def _mesd_bundle(tmp_path: Path, policy: SourcePolicy, **record_changes: object) -> Path:
    root = tmp_path / "mesd"
    _fake_mesd(root)
    record = qualification_record(
        hash_sources([_fake_mesd_source(root, None)]), "mesd", "first '_'-separated field", False
    )
    path = tmp_path / "mesd-record.json"
    path.write_bytes(_canonical(json.loads(record) | record_changes))
    out = tmp_path / "bundle"
    result = build_bundle(hash_sources([_fake_mesd_source(root, path)]), out, "synth-v1", policy)
    assert result.not_admitted == (() if not record_changes else ("mesd",))
    return out


def test_mesd_rows_are_the_human_recordings_only(tmp_path: Path) -> None:
    root = tmp_path / "mesd"
    _fake_mesd(root)
    source = mesd(root, None)
    assert len(source.files(root)) == 7
    assert all(path.startswith(f"{HUMAN}/") for path in source.files(root))
    assert source.raw_category(f"{HUMAN}/Anger_F_A_dentro.wav") == "anger"


def test_a_qualified_mesd_builds_loads_and_keeps_one_of_two_copies(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    out = _mesd_bundle(tmp_path, policy)
    entries = _ledger(out)
    assert len(entries) == 7
    kept = entries[f"mesd:{HUMAN}/Happiness_F_A_dentro.wav"]
    copy = entries[f"mesd:{HUMAN}/Happiness_F_A_lento_dentro.wav"]
    assert (kept["split"], kept["reason"]) == ("test", "test_only_dataset")
    assert (copy["split"], copy["reason"]) == ("excluded", "duplicate_same_label")
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["datasets"][0]["role"] == "test_only"
    assert manifest["datasets"][0]["source_revision"].startswith("sha256:")
    assert run_audit(load_bundle(out), None).passed


def test_rows_without_a_group_sharing_audio_and_label_keep_the_smallest_id(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    _five_speakers(tmp_path / "a")
    _gamma_files(tmp_path / "g")
    _write(tmp_path / "g", "c/x9_ANG_1.wav", (tmp_path / "g/c/x0_ANG_0.wav").read_bytes())
    gamma = _gamma(tmp_path / "g", _record(tmp_path, _gamma(tmp_path / "g")))
    entries = _ledger(_build(tmp_path, policy, _source(tmp_path / "a"), gamma))
    assert entries["synth-gamma:c/x0_ANG_0.wav"]["reason"] == "test_only_dataset"
    assert entries["synth-gamma:c/x9_ANG_1.wav"]["reason"] == "duplicate_same_label"


def _replace_record(out: Path, change: Mapping[str, object]) -> None:
    path = out / "records" / "mesd.json"
    data = _canonical(json.loads(path.read_bytes()) | dict(change))
    path.write_bytes(data)
    manifest = json.loads((out / "manifest.json").read_bytes())
    manifest["datasets"][0]["qualification_record_sha256"] = hashlib.sha256(data).hexdigest()
    (out / "manifest.json").write_bytes(_document(manifest))


@pytest.mark.parametrize(
    "change",
    [
        {"source_revision": "10.17632/cy34mh68j9.4"},
        {"raw_category_inventory": {"anger": 1, "boredom": 1, "fear": 1, "happiness": 2}},
        {
            "raw_category_inventory": {
                "anger": 2,
                "disgust": 1,
                "fear": 1,
                "happiness": 1,
                "neutral": 1,
                "sadness": 1,
            }
        },
        {"dataset": "ravdess"},
        {"listing_sha256": "0" * 64},
        {"files": 8},
        {"speaker_id_per_row": True},
    ],
    ids=[
        "another-revision",
        "inventory-not-the-map",
        "inventory-counts",
        "another-dataset",
        "another-listing",
        "file-count",
        "speaker-ids",
    ],
)
def test_the_loader_refuses_a_record_that_fails_a_check(
    tmp_path: Path, policy: SourcePolicy, change: Mapping[str, object]
) -> None:
    out = _mesd_bundle(tmp_path, policy)
    _replace_record(out, change)
    with pytest.raises(BundleError) as caught:
        load_bundle(out)
    assert caught.value.code == "bundle_invalid"


def test_the_loader_refuses_a_record_other_than_the_pinned_one(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    out = _mesd_bundle(tmp_path, policy)
    path = out / "records" / "mesd.json"
    path.write_bytes(path.read_bytes().replace(b'"files":7', b'"files":8'))
    with pytest.raises(BundleError) as caught:
        load_bundle(out)
    assert caught.value.code == "bundle_invalid"


def test_the_committed_mesd_record_is_a_canonical_record_of_862_recordings() -> None:
    data = MESD_RECORD.read_bytes()
    record = json.loads(data)
    validate("ser.bench.qualification-record/v1", record)
    assert _canonical(record) == data
    assert mesd(Path("."), MESD_RECORD).qualification_record_sha256 == _sha256(MESD_RECORD)
    assert (record["dataset"], record["source_revision"], record["files"]) == (
        "mesd",
        MESD_DATASET_REVISION,
        862,
    )
    assert record["raw_category_inventory"].keys() == MESD_ENTRY["raw_map"].keys()
    assert sum(record["raw_category_inventory"].values()) == 862
    assert record["speaker_id_per_row"] is False


def test_a_truthful_record_of_a_category_outside_the_map_does_not_admit(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    _five_speakers(tmp_path / "a")
    _gamma_files(tmp_path / "g")
    _write(tmp_path / "g", "c/x8_BOR_0.wav", _tone(2900.0))
    gamma = _gamma(tmp_path / "g", _record(tmp_path, _gamma(tmp_path / "g")))
    result = build_bundle(
        hash_sources([_source(tmp_path / "a"), gamma]), tmp_path / "out", "synth-v1", policy
    )
    assert result.not_admitted == ("synth-gamma",)


def test_the_loader_refuses_a_record_whose_inventory_is_not_the_map(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    out = _mesd_bundle(tmp_path, policy)
    rows = [json.loads(line) for line in (out / "manifest-rows.jsonl").read_bytes().splitlines()]
    rows[0]["raw_category"] = "boredom"
    data = b"".join(_canonical(row) for row in rows)
    (out / "manifest-rows.jsonl").write_bytes(data)
    manifest = json.loads((out / "manifest.json").read_bytes())
    manifest["rows_sha256"] = hashlib.sha256(data).hexdigest()
    (out / "manifest.json").write_bytes(_document(manifest))
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["raw_category"]] = counts.get(row["raw_category"], 0) + 1
    _replace_record(out, {"raw_category_inventory": dict(sorted(counts.items()))})
    with pytest.raises(BundleError) as caught:
        load_bundle(out)
    assert (caught.value.code, caught.value.check) == ("bundle_invalid", "L5")


# Fix round 2.


@pytest.mark.parametrize("make", [ravdess, crema_d, lambda root: mesd(root, MESD_RECORD)])
def test_a_tree_other_than_the_pinned_release_is_refused(tmp_path: Path, make: Any) -> None:
    for relative in (
        "Actor_01/03-01-01-01-01-01-01.wav",
        "AudioWAV/1001_DFA_ANG_XX.wav",
        f"{HUMAN}/Anger_F_A_abajo.wav",
    ):
        _write(tmp_path / "src", relative, _tone(440.0))
    with pytest.raises(BuildError, match="release"):
        hash_sources([make(tmp_path / "src")])


def test_a_synthetic_revision_other_than_the_trees_is_refused(tmp_path: Path) -> None:
    _five_speakers(tmp_path / "src")
    with pytest.raises(BuildError, match="revision"):
        hash_sources([_source(tmp_path / "src", revision="sha256:" + "0" * 64)])
    source = _source(tmp_path / "src")
    _write(tmp_path / "src", "s1/s1_ANG_9.wav", _tone(1234.0))
    with pytest.raises(BuildError, match="revision"):
        hash_sources([source])


def test_an_unwritable_path_is_a_source_row_and_decode_invalid(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    _write(src, "s1/s1_ANG_#7.wav", _tone(1700.0))
    (src / "s1").joinpath(os.fsdecode(b"s1_HAP_\xff.wav")).write_bytes(_tone(1800.0))
    out = _build(tmp_path, policy, _source(src))
    listing = (out / "listings" / "synth-alpha.txt").read_bytes()
    assert b"\xff".hex().encode() in listing
    source_rows = {k: e for k, e in _ledger(out).items() if "!" in k}
    assert len(source_rows) == 2
    for entry in source_rows.values():
        assert (entry["split"], entry["reason"], entry["audio_sha256"]) == (
            "excluded",
            "decode_invalid",
            None,
        )
    rows = [json.loads(line) for line in (out / "manifest-rows.jsonl").read_bytes().splitlines()]
    for row in rows:
        if "!" in row["sample_id"]:
            assert (row["audio_path"], row["source_sha256"], row["native_sample_rate_hz"]) == (
                None,
                None,
                None,
            )
    assert not any("#" in p.name or not p.name.isascii() for p in (out / "audio").rglob("*"))
    assert run_audit(load_bundle(out), None).passed


def test_a_record_other_than_the_pinned_one_does_not_admit(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    _five_speakers(tmp_path / "a")
    _gamma_files(tmp_path / "g")
    record = _record(tmp_path, _gamma(tmp_path / "g"))
    gamma = _gamma(tmp_path / "g", record)
    changed = json.loads(record.read_bytes()) | {"source_url": "https://example.invalid/other"}
    record.write_bytes(_canonical(changed))
    result = build_bundle(
        hash_sources([_source(tmp_path / "a"), gamma]), tmp_path / "out", "synth-v1", policy
    )
    assert result.not_admitted == ("synth-gamma",)


def test_a_missing_record_file_does_not_admit(tmp_path: Path, policy: SourcePolicy) -> None:
    _five_speakers(tmp_path / "a")
    _gamma_files(tmp_path / "g")
    gamma = replace(
        _gamma(tmp_path / "g"),
        qualification_record=tmp_path / "absent.json",
        qualification_record_sha256="0" * 64,
    )
    result = build_bundle(
        hash_sources([_source(tmp_path / "a"), gamma]), tmp_path / "out", "synth-v1", policy
    )
    assert result.not_admitted == ("synth-gamma",)
    assert run_audit(load_bundle(tmp_path / "out"), None).passed


def test_a_build_that_admits_no_dataset_is_refused_before_writing(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    _gamma_files(tmp_path / "g")
    with pytest.raises(BuildError, match="no dataset"):
        build_bundle(hash_sources([_gamma(tmp_path / "g")]), tmp_path / "out", "synth-v1", policy)
    assert not (tmp_path / "out").exists()


def test_the_resampler_pin_names_its_axis(tmp_path: Path, policy: SourcePolicy) -> None:
    _five_speakers(tmp_path / "src")
    out = _build(tmp_path, policy, _source(tmp_path / "src"))
    resampler = json.loads((out / "manifest.json").read_bytes())["preprocessing"]["resampler"]
    assert resampler["options"] == {"axis": -1, "fix": True, "res_type": "soxr_hq", "scale": False}


def test_non_finite_resampled_audio_is_decode_invalid(tmp_path: Path, policy: SourcePolicy) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    buffer = io.BytesIO()
    soundfile.write(buffer, np.full(512, 1.6e308), 24_000, format="WAV", subtype="DOUBLE")
    _write(src, "s1/s1_SAD_big.wav", buffer.getvalue())
    out = _build(tmp_path, policy, _source(src))
    entry = _ledger(out)["synth-alpha:s1/s1_SAD_big.wav"]
    assert (entry["reason"], entry["audio_sha256"]) == ("decode_invalid", None)
    assert run_audit(load_bundle(out), None).passed


def _ravdess_tree(root: Path) -> list[str]:
    paths = []
    for actor in (1, 2):
        for k in (1, 2):
            relative = f"Actor_{actor:02d}/03-01-0{k}-01-01-01-{actor:02d}.wav"
            _write(root, relative, _tone(300.0 + 40.0 * actor + 7.0 * k))
            paths.append(relative)
    return paths


def _pin_ravdess_release(monkeypatch: pytest.MonkeyPatch, root: Path, paths: Sequence[str]) -> None:
    from ser._internal.data.adapters import ravdess as adapter
    from ser._internal.data.curation_ledger import git_blob_sha1, git_tree_sha1

    tree = git_tree_sha1({p: git_blob_sha1(root / p) for p in paths})
    monkeypatch.setattr(adapter, "RAVDESS_AUDIO_TREE_SHA1", tree)


def test_a_root_given_with_a_tilde_lists_its_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.data.adapters import crema_d as adapter
    from ser._internal.data.curation_ledger import git_lfs_pointer_sha1, git_tree_sha1

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "src"
    name = "1001_DFA_ANG_XX.wav"
    relative = f"AudioWAV/{name}"
    _write(root, relative, _tone(440.0))
    tree = git_tree_sha1({name: git_lfs_pointer_sha1(root / relative)})
    monkeypatch.setattr(adapter, "CREMA_D_AUDIO_TREE_SHA1", tree)

    inventory = hash_sources([crema_d(Path("~/src"))])

    assert inventory.datasets[0].root == root
    assert [(row.path, row.source_sha256) for row in inventory.rows] == [
        (relative, _sha256(root / relative))
    ]


def test_a_release_pin_is_checked_against_the_captured_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "src"
    paths = _ravdess_tree(root)
    _pin_ravdess_release(monkeypatch, root, paths)
    assert len(hash_sources([ravdess(root)]).rows) == 4
    short = replace(ravdess(root), files=lambda _: paths[1:])
    with pytest.raises(BuildError, match="release"):
        hash_sources([short])


def test_a_mesd_listing_short_of_the_release_inventory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.data.catalog import public_datasets

    root = tmp_path / "mesd"
    _fake_mesd(root)
    (root / ".extract-ok-cy34mh68j9-5.zip.json").write_bytes(b"{}\n")
    lines = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}\n"
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != ".extract-ok-cy34mh68j9-5.zip.json"
    )
    monkeypatch.setattr(
        public_datasets, "MESD_SOURCE_INVENTORY_SHA256", hashlib.sha256(lines.encode()).hexdigest()
    )
    source = mesd(root, MESD_RECORD)
    assert len(hash_sources([source]).rows) == 7
    listed = sorted(source.files(root))
    with pytest.raises(BuildError, match="release"):
        hash_sources([replace(source, files=lambda _: listed[1:])])

    def capture_before_another_row_appears(directory: Path) -> Sequence[str]:
        paths = source.files(directory)
        _write(directory, f"{HUMAN}/Anger_F_A_new.wav", _tone(1400.0))
        return paths

    inventory = hash_sources([replace(source, files=capture_before_another_row_appears)])
    assert sorted(row.path for row in inventory.rows) == listed


def test_a_valid_path_holding_an_exclamation_mark_is_read(
    tmp_path: Path, policy: SourcePolicy
) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    (src / "s1/s1_ANG_0.wav").rename(src / "!7.wav")
    source = _source(src)
    source_with_bang = replace(
        source,
        raw_category=lambda path: "ANG" if path == "!7.wav" else source.raw_category(path),
        speaker=lambda path: "s1" if path == "!7.wav" else source.speaker(path),
    )

    out = _build(tmp_path, policy, source_with_bang)
    entry = _ledger(out)["synth-alpha:!7.wav"]
    assert entry["reason"] == "assigned"
    assert entry["audio_sha256"] is not None
    assert run_audit(load_bundle(out), None).passed
