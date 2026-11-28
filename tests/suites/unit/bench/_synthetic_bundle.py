"""Writes ``ser.bench.bundle/v1`` directories from generated tones, noise and silence.

Independent of ``ser._internal.bench``: every byte is produced here with the standard
library and numpy, so the fixtures exist before the harness does. Dataset ids, labels
and speakers are synthetic.
"""

from __future__ import annotations

import hashlib
import io
import json
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile

PROTOCOL = {
    "id": "ser-bench-protocol",
    "version": 1,
    "document_sha256": "6dd31b88cb51e59a03691f0d239fea8649cc11c722eec3337100944b6818b797",
}
CONTRACTS = {
    "audio_hash": "pcm16k-s16le-v1",
    "dataset_card": "ser.bench.dataset-card/v1",
    "identity_ledger": "ser.bench.identity-ledger/v1",
    "preprocessing": "ser-preproc-v1",
    "rows": "ser.bench.bundle-rows/v1",
    "split_ledger": "ser.bench.split-ledger/v1",
}
ANALYSIS_CONFIG = {
    "isolation": "worker",
    "max_duration_s": 120.0,
    "max_threads": 2,
    "min_duration_s": 0.3,
    "silence_rms_dbfs": -60.0,
    "timeout_floor_s": 120.0,
    "timeout_per_audio_second": 1.0,
    "worker_nice": 19,
    "worker_start_timeout_s": 60.0,
}
CALL = {"analysis_config": ANALYSIS_CONFIG, "language": None}
REFERENCE_LABELS = ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
SYNTH_LABELS = ["angry", "happy", "neutral", "sad"]
RATE = 16_000


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dumps_line(obj: object) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def dumps_document(obj: object) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def installed_preprocessing() -> dict[str, Any]:
    """The ``preprocessing`` block pinned to this environment's decoder and resampler."""
    return {
        "call": CALL,
        "contract": "ser-preproc-v1",
        "decoder": {
            "components": {"libsndfile": soundfile.__libsndfile_version__},
            "name": "soundfile",
            "version": metadata.version("soundfile"),
        },
        "resampler": {
            "components": {"soxr": metadata.version("soxr")},
            "name": "librosa",
            "options": {"fix": True, "res_type": "soxr_hq", "scale": False},
            "version": metadata.version("librosa"),
        },
        "target_sample_rate_hz": RATE,
        "timeout_seconds": 120,
    }


def tone(frequency_hz: float, seconds: float = 0.5, amplitude: float = 0.25) -> np.ndarray:
    t = np.arange(int(RATE * seconds), dtype=np.float64) / RATE
    samples: np.ndarray = amplitude * np.sin(2.0 * np.pi * frequency_hz * t)
    return samples


def noise(seed: int, seconds: float = 0.5, amplitude: float = 0.1) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    return amplitude * rng.uniform(-1.0, 1.0, int(RATE * seconds))


def silence(seconds: float = 0.5) -> np.ndarray:
    return np.zeros(int(RATE * seconds), dtype=np.float64)


def wav_bytes(channels: Sequence[np.ndarray]) -> bytes:
    """16-bit PCM WAV at 16 kHz with one column per channel."""
    frames = np.stack([np.rint(np.clip(c, -1.0, 1.0) * 32767.0) for c in channels], axis=1)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(len(channels))
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(frames.astype("<i2").tobytes())
    return buffer.getvalue()


def pcm16k_sha256(data: bytes) -> str:
    """Protocol 2.1 steps 1 to 3 and 2.3 for a 16 kHz 16-bit WAV (no resampling)."""
    with wave.open(io.BytesIO(data), "rb") as handle:
        channels = handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    mono = samples.reshape(-1, channels).mean(axis=1)
    quantised = np.rint(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    return sha256_hex(quantised.tobytes())


@dataclass
class Row:
    dataset: str
    path: str
    label: str
    speaker: str | None
    audio: bytes
    split: str = "test"
    reason: str = "test_only_dataset"

    @property
    def sample_id(self) -> str:
        return f"{self.dataset}:{self.path}"

    @property
    def nodes(self) -> list[str]:
        return [] if self.speaker is None else [f"{self.dataset}:speaker:{self.speaker}"]


@dataclass
class Dataset:
    id: str
    language: str
    role: str
    speaker_identity: bool
    source_collection: str


@dataclass
class BundleSpec:
    """Everything a bundle directory contains; ``tamper`` edits the files before writing."""

    bundle_id: str
    datasets: list[Dataset]
    rows: list[Row]
    tamper: list[Callable[[dict[str, bytes]], None]] = field(default_factory=list)


@dataclass(frozen=True)
class WrittenBundle:
    root: Path
    manifest_sha256: str
    split_ledger_sha256: str
    identity_ledger_sha256: str
    rows: tuple[Row, ...]
    files: Mapping[str, bytes]

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(self.files["manifest.json"])  # type: ignore[no-any-return]

    def row(self, sample_id: str) -> Row:
        return next(r for r in self.rows if r.sample_id == sample_id)


def generated_split(dataset: str, groups: Sequence[str]) -> dict[str, str]:
    """Protocol 5.3 rule 3 for ``n ≥ 3`` groups (an independent reference)."""
    n = len(groups)
    n_held = max(1, round(0.2 * n))
    ordered = sorted(groups, key=lambda g: sha256_hex(f"17:{dataset}:{g}".encode()))
    n_train = n - 2 * n_held
    return {
        g: "train" if i < n_train else "dev" if i < n_train + n_held else "test"
        for i, g in enumerate(ordered)
    }


def _alpha_rows() -> list[Row]:
    rows = []
    for s in range(1, 6):
        for take in (1, 2):
            index = 2 * (s - 1) + take
            if index == 3:
                audio = wav_bytes([noise(seed=index)])
            elif index == 4:
                audio = wav_bytes([silence()])
            elif index == 5:
                audio = wav_bytes([tone(220.0), noise(seed=index)])
            else:
                audio = wav_bytes([tone(110.0 * index)])
            label = SYNTH_LABELS[(index - 1) % len(SYNTH_LABELS)]
            rows.append(Row("synth-alpha", f"s{s:02d}/take-{take}.wav", label, f"s{s:02d}", audio))
    groups = generated_split(
        "synth-alpha", sorted({f"synth-alpha:speaker:{r.speaker}" for r in rows})
    )
    for r in rows:
        r.split = groups[r.nodes[0]]
        r.reason = "assigned"
    return rows


def _beta_rows() -> list[Row]:
    return [
        Row(
            "synth-beta",
            f"{speaker}/clip-{k}.wav",
            SYNTH_LABELS[(i + k) % len(SYNTH_LABELS)],
            speaker,
            wav_bytes([tone(97.0 + 31.0 * (2 * i + k))]),
        )
        for i, speaker in enumerate(["a", "b", "c"])
        for k in (1, 2)
    ]


def _gamma_rows() -> list[Row]:
    return [
        Row(
            "synth-gamma",
            f"c/{k:04d}.wav",
            SYNTH_LABELS[k % len(SYNTH_LABELS)],
            None,
            wav_bytes([tone(1500.0 + 70.0 * k) + noise(seed=100 + k, amplitude=0.02)]),
        )
        for k in range(1, 5)
    ]


ALPHA = Dataset("synth-alpha", "en", "train_dev_test", True, "synth-alpha-studio")
BETA = Dataset("synth-beta", "es", "test_only", True, "synth-beta-studio")
GAMMA = Dataset("synth-gamma", "es", "test_only", False, "synth-gamma-broadcast")


def clean_spec() -> BundleSpec:
    """Two datasets: ``synth-alpha`` (en, split 3/1/1 speakers) and ``synth-beta`` (es, test-only)."""
    return BundleSpec("synth-clean-v1", [ALPHA, BETA], _alpha_rows() + _beta_rows())


def no_speaker_spec() -> BundleSpec:
    """``synth-alpha`` plus ``synth-gamma``, a test-only dataset without speaker identity."""
    return BundleSpec("synth-nospk-v1", [ALPHA, GAMMA], _alpha_rows() + _gamma_rows())


def first_in(rows: Sequence[Row], split: str) -> Row:
    return next(r for r in rows if r.split == split)


def shared_speaker_spec() -> BundleSpec:
    """One train speaker's second take is placed in test: audit check A3 fails."""
    spec = clean_spec()
    speaker = first_in(spec.rows, "train").speaker
    moved = [r for r in spec.rows if r.speaker == speaker and r.dataset == "synth-alpha"][1]
    moved.split = "test"
    spec.bundle_id = "synth-shared-speaker-v1"
    return spec


def shared_audio_spec() -> BundleSpec:
    """A test row carries the same audio bytes as a train row: checks A4 and A5 fail."""
    spec = clean_spec()
    train = first_in(spec.rows, "train")
    test = first_in([r for r in spec.rows if r.dataset == "synth-alpha"], "test")
    test.audio = train.audio
    spec.bundle_id = "synth-shared-audio-v1"
    return spec


def wrong_ledger_digest_spec() -> BundleSpec:
    """The manifest records a split ledger digest the file does not have: A1 fails."""
    spec = clean_spec()
    spec.bundle_id = "synth-wrong-digest-v1"

    def tamper(files: dict[str, bytes]) -> None:
        manifest = json.loads(files["manifest.json"])
        manifest["split_ledger_sha256"] = sha256_hex(b"not the ledger")
        files["manifest.json"] = dumps_document(manifest)

    spec.tamper.append(tamper)
    return spec


MISSING_SAMPLE_ID = "synth-beta:b/clip-2.wav"


def row_missing_from_ledger_spec() -> BundleSpec:
    """``MISSING_SAMPLE_ID`` is in the rows file but not in the split ledger: A2 fails.

    The manifest records the digest of the shortened ledger, so A1 passes.
    """
    spec = clean_spec()
    spec.bundle_id = "synth-missing-row-v1"

    def tamper(files: dict[str, bytes]) -> None:
        lines = files["split-ledger.jsonl"].splitlines(keepends=True)
        kept = b"".join(
            line for line in lines if json.loads(line)["sample_id"] != MISSING_SAMPLE_ID
        )
        files["split-ledger.jsonl"] = kept
        manifest = json.loads(files["manifest.json"])
        manifest["split_ledger_sha256"] = sha256_hex(kept)
        files["manifest.json"] = dumps_document(manifest)

    spec.tamper.append(tamper)
    return spec


def _card(dataset: Dataset, rows: Sequence[Row]) -> dict[str, Any]:
    return {
        "catalogue_policy": "open",
        "dataset": dataset.id,
        "licence_id": "cc0-1.0",
        "may_share": [],
        "native_sample_rates_hz": [RATE],
        "official_split": {"exists": False, "speaker_disjoint": False},
        "revision": "sha256:" + sha256_hex(dataset.id.encode()),
        "row_count": sum(r.dataset == dataset.id for r in rows),
        "same_identity": [],
        "schema": "ser.bench.dataset-card/v1",
        "source_collections": [dataset.source_collection],
        "source_url": f"https://example.invalid/{dataset.id}",
        "speaker_identity": dataset.speaker_identity,
    }


def bundle_files(spec: BundleSpec) -> dict[str, bytes]:
    """Relative path to bytes for every file of the bundle directory."""
    rows = sorted(spec.rows, key=lambda r: (r.dataset, r.sample_id))
    files: dict[str, bytes] = {}
    for r in rows:
        files[f"audio/{r.dataset}/{r.path}"] = r.audio
    rows_file = b"".join(
        dumps_line(
            {
                "audio_path": r.path,
                "dataset": r.dataset,
                "native_sample_rate_hz": RATE,
                "official_split": None,
                "sample_id": r.sample_id,
                "segment": None,
                "source_sha256": sha256_hex(r.audio),
            }
        )
        for r in rows
    )
    ledger = b"".join(
        dumps_line(
            {
                "audio_sha256": pcm16k_sha256(r.audio),
                "dataset": r.dataset,
                "label": r.label,
                "language": next(d.language for d in spec.datasets if d.id == r.dataset),
                "reason": r.reason,
                "sample_id": r.sample_id,
                "speaker_group": r.nodes[0] if r.nodes else None,
                "split": r.split,
            }
        )
        for r in rows
    )
    identity = b"".join(
        sorted(
            dumps_line(
                {"dataset": r.dataset, "kind": "row", "nodes": r.nodes, "sample_id": r.sample_id}
            )
            for r in rows
        )
    )
    cards = {d.id: dumps_document(_card(d, rows)) for d in spec.datasets}
    for dataset_id, data in cards.items():
        files[f"cards/{dataset_id}.json"] = data
    manifest = {
        "bundle_id": spec.bundle_id,
        "contracts": CONTRACTS,
        "datasets": [
            {
                "card_sha256": sha256_hex(cards[d.id]),
                "id": d.id,
                "label_set_id": f"{d.id}-4-v1",
                "language": d.language,
                "qualification_record_sha256": None,
                "role": d.role,
                "speaker_identity": d.speaker_identity,
            }
            for d in sorted(spec.datasets, key=lambda d: d.id)
        ],
        "identity_ledger_sha256": sha256_hex(identity),
        "label_sets": {"ser-8-v1": REFERENCE_LABELS}
        | {f"{d.id}-4-v1": SYNTH_LABELS for d in spec.datasets},
        "preprocessing": installed_preprocessing(),
        "protocol": PROTOCOL,
        "rows_sha256": sha256_hex(rows_file),
        "schema": "ser.bench.bundle/v1",
        "split_ledger_sha256": sha256_hex(ledger),
        "split_seed": 17,
    }
    files["manifest.json"] = dumps_document(manifest)
    files["manifest-rows.jsonl"] = rows_file
    files["split-ledger.jsonl"] = ledger
    files["identity-ledger.jsonl"] = identity
    for edit in spec.tamper:
        edit(files)
    return files


def write_bundle(spec: BundleSpec, root: Path) -> WrittenBundle:
    files = bundle_files(spec)
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return WrittenBundle(
        root=root,
        manifest_sha256=sha256_hex(files["manifest.json"]),
        split_ledger_sha256=sha256_hex(files["split-ledger.jsonl"]),
        identity_ledger_sha256=sha256_hex(files["identity-ledger.jsonl"]),
        rows=tuple(sorted(spec.rows, key=lambda r: (r.dataset, r.sample_id))),
        files=files,
    )


def ledger_entries(root: Path) -> list[Mapping[str, Any]]:
    return [json.loads(line) for line in (root / "split-ledger.jsonl").read_bytes().splitlines()]
