"""The bundle builder on generated tones (protocol 2.1, 3, 4.1, 5.1 to 5.5)."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile

from ser._internal.bench.audit import render_audit, run_audit
from ser._internal.bench.build import (
    BuildError,
    DatasetSource,
    SourceChangedError,
    build_bundle,
    hash_sources,
)
from ser._internal.bench.bundle import load_bundle
from ser._internal.bench.identity import generated_split_counts, generated_split_order

RATE = 16_000
LABELS = ("angry", "happy", "neutral", "sad")
RAW = {"ANG": "angry", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}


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
        "raw_category_source": "second '_'-separated field of the file name",
        "speaker_identity": True,
        "licence_id": "cc0-1.0",
        "catalogue_policy": "open",
        "source_url": f"https://example.invalid/{dataset}",
        "revision": "sha256:" + "0" * 64,
        "source_collection": dataset,
        "files": lambda r: [p.relative_to(r).as_posix() for p in r.rglob("*.wav")],
        "raw_category": lambda p: Path(p).stem.split("_")[1],
        "speaker": lambda p: None if Path(p).stem.startswith("x") else Path(p).stem.split("_")[0],
    }
    fields.update(changes)
    return DatasetSource(**fields)  # type: ignore[arg-type]


def _five_speakers(root: Path) -> None:
    for s in range(1, 6):
        for k, raw in enumerate(RAW):
            _write(root, f"s{s}/s{s}_{raw}_{k}.wav", _tone(200.0 + 37.0 * s + 11.0 * k))


def _ledger(out: Path) -> dict[str, dict[str, object]]:
    return {
        e["sample_id"]: e
        for e in map(json.loads, (out / "split-ledger.jsonl").read_bytes().splitlines())
    }


def _build(tmp_path: Path, *sources: DatasetSource, name: str = "bundle") -> Path:
    out = tmp_path / name
    build_bundle(hash_sources(sources), out, "synth-build-v1")
    return out


def test_a_built_bundle_loads_and_passes_the_audit(tmp_path: Path) -> None:
    _five_speakers(tmp_path / "src")
    out = _build(tmp_path, _source(tmp_path / "src"))
    result = run_audit(load_bundle(out), None)
    assert render_audit(result).splitlines()[-1] == "result=PASS"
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


def test_two_builds_give_the_same_bytes(tmp_path: Path) -> None:
    _five_speakers(tmp_path / "src")
    first = _build(tmp_path, _source(tmp_path / "src"), name="one")
    out = tmp_path / "two"
    build_bundle(hash_sources([_source(tmp_path / "src")]), out, "synth-build-v1", workers=2)
    files = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    for relative in files:
        assert (first / relative).read_bytes() == (out / relative).read_bytes()


def test_zero_frames_and_a_non_finite_sample_are_decode_invalid(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    _write(src, "s1/s1_ANG_empty.wav", _wav(np.zeros(0)))
    buffer = io.BytesIO()
    soundfile.write(buffer, np.array([0.1, np.nan, 0.1] * 100), RATE, format="WAV", subtype="FLOAT")
    _write(src, "s1/s1_HAP_nan.wav", buffer.getvalue())
    out = _build(tmp_path, _source(src))
    entries = _ledger(out)
    for sample_id in ("synth-alpha:s1/s1_ANG_empty.wav", "synth-alpha:s1/s1_HAP_nan.wav"):
        assert entries[sample_id]["reason"] == "decode_invalid"
        assert entries[sample_id]["audio_sha256"] is None
        assert not (out / "audio" / "synth-alpha" / sample_id.split(":", 1)[1]).exists()
    assert run_audit(load_bundle(out), None).passed


def test_a_row_the_ledger_cannot_place_is_excluded(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    _write(src, "x/x_SAD_0.wav", _tone(1234.0))
    _write(src, "s1/s1_BOR_9.wav", _tone(1345.0))
    out = _build(tmp_path, _source(src))
    entries = _ledger(out)
    assert entries["synth-alpha:x/x_SAD_0.wav"]["reason"] == "no_speaker_identity"
    assert entries["synth-alpha:x/x_SAD_0.wav"]["speaker_group"] is None
    assert entries["synth-alpha:s1/s1_BOR_9.wav"]["reason"] == "label_not_scored"
    assert run_audit(load_bundle(out), None).passed


def test_fewer_than_three_speaker_groups_are_excluded(tmp_path: Path) -> None:
    src = tmp_path / "src"
    for s in (1, 2):
        _write(src, f"s{s}/s{s}_ANG_0.wav", _tone(300.0 + s))
    out = _build(tmp_path, _source(src))
    assert {e["reason"] for e in _ledger(out).values()} == {"too_few_speaker_groups"}


def test_a_duplicate_recording_across_partitions_is_excluded(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    order = generated_split_order("synth-alpha", [f"synth-alpha:speaker:s{s}" for s in range(1, 6)])
    train, test = order[0].rsplit(":", 1)[1], order[-1].rsplit(":", 1)[1]
    copy = (src / f"{train}/{train}_ANG_0.wav").read_bytes()
    _write(src, f"{test}/{test}_ANG_7.wav", copy)
    _write(src, f"{test}/{test}_SAD_8.wav", (src / f"{train}/{train}_HAP_1.wav").read_bytes())
    _write(src, f"{train}/{train}_ANG_9.wav", copy)
    out = _build(tmp_path, _source(src))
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


def test_a_duplicate_within_one_speaker_keeps_the_smallest_sample_id(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    _write(src, "s1/s1_ANG_9.wav", (src / "s1/s1_ANG_0.wav").read_bytes())
    entries = _ledger(_build(tmp_path, _source(src)))
    assert entries["synth-alpha:s1/s1_ANG_0.wav"]["reason"] == "assigned"
    assert entries["synth-alpha:s1/s1_ANG_9.wav"]["reason"] == "duplicate_same_label"


def test_a_source_file_changed_after_hashing_is_refused(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    inventory = hash_sources([_source(src)])
    _write(src, "s3/s3_NEU_2.wav", _tone(999.0))
    with pytest.raises(SourceChangedError):
        build_bundle(inventory, tmp_path / "out", "synth-build-v1")


def test_a_test_only_dataset_needs_its_qualification_record(tmp_path: Path) -> None:
    _five_speakers(tmp_path / "a")
    _write(tmp_path / "g", "c/x0_ANG_0.wav", _tone(1500.0))
    gamma = _source(
        tmp_path / "g", "synth-gamma", role="test_only", language="es", speaker_identity=False
    )
    with pytest.raises(BuildError):
        _build(tmp_path, _source(tmp_path / "a"), gamma)
    record = tmp_path / "record.txt"
    record.write_bytes(b"qualified\n")
    out = _build(tmp_path, _source(tmp_path / "a"), _source_with(gamma, record), name="ok")
    entry = _ledger(out)["synth-gamma:c/x0_ANG_0.wav"]
    assert (entry["split"], entry["reason"], entry["speaker_group"]) == (
        "test",
        "test_only_dataset",
        None,
    )
    assert run_audit(load_bundle(out), None).passed


def _source_with(source: DatasetSource, record: Path) -> DatasetSource:
    from dataclasses import replace

    return replace(source, qualification_record=record)


def test_rows_without_a_group_sharing_audio_and_label_stop_the_build(tmp_path: Path) -> None:
    _five_speakers(tmp_path / "a")
    _write(tmp_path / "g", "c/x0_ANG_0.wav", _tone(1500.0))
    _write(tmp_path / "g", "c/x1_ANG_1.wav", _tone(1500.0))
    record = tmp_path / "record.txt"
    record.write_bytes(b"qualified\n")
    gamma = _source(
        tmp_path / "g",
        "synth-gamma",
        role="test_only",
        language="es",
        speaker_identity=False,
        qualification_record=record,
    )
    with pytest.raises(BuildError, match="5.1"):
        _build(tmp_path, _source(tmp_path / "a"), gamma)


def test_a_resampled_row_records_its_native_rate(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _five_speakers(src)
    _write(src, "s2/s2_SAD_9.wav", _tone(440.0, rate=48_000))
    out = _build(tmp_path, _source(src))
    card = json.loads((out / "cards" / "synth-alpha.json").read_bytes())
    assert card["native_sample_rates_hz"] == [RATE, 48_000]
    assert run_audit(load_bundle(out), None).passed
