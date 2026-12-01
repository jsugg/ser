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
from dataclasses import dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile

PROTOCOL = {
    "id": "ser-bench-protocol",
    "version": 1,
    "document_sha256": "1fbb1d1b0389f98ae308b680bdbf827f7ab2aac8872a98daa0c457582adee0e3",
}
SOURCE_POLICY_SHA256 = "676e3bb6fccd89373237e31d873057231584d254f1f6f1387f52e33fa1621f2e"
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
RAW_CATEGORIES = {"angry": "ANG", "happy": "HAP", "neutral": "NEU", "sad": "SAD"}
CATEGORY_MAP = {v: k for k, v in RAW_CATEGORIES.items()}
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
            "options": {"always_2d": True, "dtype": "float64"},
            "version": metadata.version("soundfile"),
        },
        "resampler": {
            "components": {"soxr": metadata.version("soxr")},
            "name": "librosa",
            "options": {"axis": -1, "fix": True, "res_type": "soxr_hq", "scale": False},
            "version": metadata.version("librosa"),
        },
        "target_sample_rate_hz": RATE,
        "timeout_seconds": 120,
    }


def tone(
    frequency_hz: float, seconds: float = 0.5, amplitude: float = 0.25, rate: int = RATE
) -> np.ndarray:
    t = np.arange(int(rate * seconds), dtype=np.float64) / rate
    samples: np.ndarray = amplitude * np.sin(2.0 * np.pi * frequency_hz * t)
    return samples


def noise(seed: int, seconds: float = 0.5, amplitude: float = 0.1) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    return amplitude * rng.uniform(-1.0, 1.0, int(RATE * seconds))


def silence(seconds: float = 0.5) -> np.ndarray:
    return np.zeros(int(RATE * seconds), dtype=np.float64)


def wav_bytes(channels: Sequence[np.ndarray], rate: int = RATE) -> bytes:
    """16-bit PCM WAV at ``rate`` with one column per channel."""
    frames = np.stack([np.rint(np.clip(c, -1.0, 1.0) * 32767.0) for c in channels], axis=1)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(len(channels))
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames.astype("<i2").tobytes())
    return buffer.getvalue()


def decode_mono(data: bytes, segment: tuple[int, int] | None = None) -> tuple[np.ndarray, int]:
    """Protocol 2.1 steps 1 to 3 with the pinned decoder options."""
    samples, rate = soundfile.read(io.BytesIO(data), always_2d=True, dtype="float64")
    if segment is not None:
        samples = samples[segment[0] : segment[1]]
    return samples.mean(axis=1), int(rate)


def pcm16k(data: bytes, segment: tuple[int, int] | None = None) -> np.ndarray:
    """Protocol 2.1 steps 1 to 4: float64 mono samples at 16 kHz."""
    mono, rate = decode_mono(data, segment)
    if rate == RATE:
        return mono
    resampled: np.ndarray = librosa.resample(
        mono, orig_sr=rate, target_sr=RATE, axis=-1, res_type="soxr_hq", fix=True, scale=False
    )
    return resampled


def pcm16k_sha256(data: bytes, segment: tuple[int, int] | None = None) -> str:
    """Protocol 2.3: the ``audio_sha256`` of a row (an independent reference)."""
    quantised = np.rint(np.clip(pcm16k(data, segment), -1.0, 1.0) * 32767.0).astype("<i2")
    return sha256_hex(quantised.tobytes())


@dataclass
class Row:
    dataset: str
    path: str
    label: str | None
    speaker: str | None
    audio: bytes
    split: str = "test"
    reason: str = "test_only_dataset"
    rate: int = RATE
    channels: int = 1
    segment: tuple[int, int] | None = None
    raw: str | None = None
    """Raw category when it is not ``RAW_CATEGORIES[label]`` (an unmapped one)."""
    extra_nodes: tuple[str, ...] = ()
    bounds_record: bytes | None = None
    """The source's bound record when it cannot be written as ``<start>-<end>``: the row
    is then ``<dataset>!<n>`` and ``decode_invalid``."""
    source_index: int | None = None
    """``<n>`` of a ``bounds_record`` row, set by ``bundle_files`` from the listing."""

    @property
    def sample_id(self) -> str:
        if self.bounds_record is not None:
            assert self.source_index is not None
            return f"{self.dataset}!{self.source_index}"
        suffix = "" if self.segment is None else f"#{self.segment[0]}-{self.segment[1]}"
        return f"{self.dataset}:{self.path}{suffix}"

    @property
    def listing_line(self) -> bytes:
        """This row's record in ``listings/<dataset>.txt``: hex path, TAB, bounds, LF."""
        if self.bounds_record is not None:
            bounds = self.bounds_record.hex()
        elif self.segment is not None:
            bounds = f"{self.segment[0]}-{self.segment[1]}".encode().hex()
        else:
            bounds = "-"
        return f"{self.path.encode().hex()}\t{bounds}\n".encode()

    @property
    def raw_category(self) -> str | None:
        if self.raw is not None:
            return self.raw
        return None if self.label is None else RAW_CATEGORIES[self.label]

    @property
    def audio_sha256(self) -> str | None:
        return None if self.reason == "decode_invalid" else pcm16k_sha256(self.audio, self.segment)

    @property
    def nodes(self) -> list[str]:
        speaker = [] if self.speaker is None else [f"{self.dataset}:speaker:{self.speaker}"]
        return sorted(speaker + list(self.extra_nodes))


@dataclass
class Dataset:
    id: str
    language: str
    role: str
    speaker_identity: bool
    source_collection: str
    may_share: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def label_set_id(self) -> str | None:
        return None if self.role == "training_only" else f"{self.id}-4-v1"


@dataclass
class BundleSpec:
    """Everything a bundle directory contains; ``tamper`` edits the files before writing."""

    bundle_id: str
    datasets: list[Dataset]
    rows: list[Row]
    tamper: list[Callable[[dict[str, bytes]], None]] = field(default_factory=list)
    pairs: list[dict[str, Any]] = field(default_factory=list)
    """``pair`` lines of the identity ledger, one per card-declared ``may_share``."""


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


STEREO_48K_SAMPLE_ID = "synth-beta:a/stereo-48k.wav"
SEGMENT_SAMPLE_ID = "synth-beta:b/long.wav#8000-16000"
UNDECODABLE_SAMPLE_ID = "synth-beta:c/broken.wav"


def _beta_rows() -> list[Row]:
    """Six 16 kHz mono clips, a 48 kHz stereo clip, a segment row and an undecodable file."""
    rows = [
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
    rows.append(
        Row(
            "synth-beta",
            "a/stereo-48k.wav",
            "happy",
            "a",
            wav_bytes([tone(330.0, rate=48_000), tone(440.0, rate=48_000)], rate=48_000),
            rate=48_000,
            channels=2,
        )
    )
    rows.append(
        Row(
            "synth-beta",
            "b/long.wav",
            "neutral",
            "b",
            wav_bytes([tone(523.0, seconds=1.5)]),
            segment=(8000, 16000),
        )
    )
    rows.append(
        Row(
            "synth-beta",
            "c/broken.wav",
            "sad",
            "c",
            b"not a wave file\n",
            split="excluded",
            reason="decode_invalid",
        )
    )
    return rows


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


UNSCORED_SAMPLE_ID = "synth-gamma:c/0005.wav"


def no_speaker_with_excluded_row_spec() -> BundleSpec:
    """``no_speaker_spec`` plus a ``synth-gamma`` row whose raw category has no label."""
    spec = no_speaker_spec()
    spec.bundle_id = "synth-nospk-excluded-v1"
    spec.rows.append(
        Row(
            "synth-gamma",
            "c/0005.wav",
            None,
            None,
            wav_bytes([tone(2100.0)]),
            split="excluded",
            reason="label_not_scored",
            raw="BOR",
        )
    )
    return spec


def source_nodes_spec() -> BundleSpec:
    """``no_speaker_spec`` whose ``synth-gamma`` rows each carry one source-recording node."""
    spec = no_speaker_spec()
    spec.bundle_id = "synth-nospk-sources-v1"
    for r in spec.rows:
        if r.dataset == "synth-gamma":
            r.extra_nodes = (f"source:{GAMMA.source_collection}/{r.path}",)
    return spec


MALFORMED_BOUNDS = (b"8000-", b"x-16000")


def malformed_bounds_spec() -> BundleSpec:
    """``clean_spec`` plus two ``synth-beta`` rows on the segment row's own file whose
    bound records cannot be written: ``synth-beta!<n>``, ``decode_invalid``."""
    spec = clean_spec()
    spec.bundle_id = "synth-malformed-bounds-v1"
    long_file = next(r for r in spec.rows if r.sample_id == SEGMENT_SAMPLE_ID)
    spec.rows += [
        Row(
            "synth-beta",
            long_file.path,
            "neutral",
            "b",
            long_file.audio,
            split="excluded",
            reason="decode_invalid",
            bounds_record=record,
        )
        for record in MALFORMED_BOUNDS
    ]
    return spec


EQUAL_MALFORMED_BOUNDS = b"8000-"


def equal_malformed_bounds_spec() -> BundleSpec:
    """``clean_spec`` plus two ``synth-beta`` rows with the same unwritable bound record on
    the segment row's file: two equal listing lines, two source rows ``synth-beta!<n>``."""
    spec = clean_spec()
    spec.bundle_id = "synth-equal-bounds-v1"
    long_file = next(r for r in spec.rows if r.sample_id == SEGMENT_SAMPLE_ID)
    spec.rows += [
        Row(
            "synth-beta",
            long_file.path,
            "neutral",
            "b",
            long_file.audio,
            split="excluded",
            reason="decode_invalid",
            bounds_record=EQUAL_MALFORMED_BOUNDS,
        )
        for _ in range(2)
    ]
    return spec


def three_dataset_spec() -> BundleSpec:
    """``synth-alpha`` (en) and two Spanish test-only datasets: ``es`` mixes units."""
    return BundleSpec(
        "synth-three-v1", [ALPHA, BETA, GAMMA], _alpha_rows() + _beta_rows() + _gamma_rows()
    )


DELTA = Dataset("synth-delta", "en", "train_dev_test", True, "synth-delta-studio")


def too_few_groups_spec() -> BundleSpec:
    """``clean_spec`` plus ``synth-delta``, two speakers only: every row is excluded."""
    spec = clean_spec()
    spec.bundle_id = "synth-two-groups-v1"
    spec.datasets.append(DELTA)
    spec.rows += [
        Row(
            "synth-delta",
            f"{speaker}/take-{take}.wav",
            SYNTH_LABELS[take],
            speaker,
            wav_bytes([tone(700.0 + 40.0 * take + (0.0 if speaker == "p" else 9.0))]),
            split="excluded",
            reason="too_few_speaker_groups",
        )
        for speaker in ("p", "q")
        for take in (1, 2)
    ]
    return spec


EPSILON = Dataset("synth-epsilon", "en", "training_only", False, "synth-epsilon-mirror")


def training_only_spec() -> BundleSpec:
    """``clean_spec`` plus ``synth-epsilon``, training-only, without speaker identity."""
    spec = clean_spec()
    spec.bundle_id = "synth-training-only-v1"
    spec.datasets.append(EPSILON)
    spec.rows += [
        Row(
            "synth-epsilon",
            f"m/{k:03d}.wav",
            None,
            None,
            wav_bytes([tone(2500.0 + 50.0 * k)]),
            split="train",
            reason="training_only_dataset",
        )
        for k in range(1, 3)
    ]
    return spec


def declared_pair_spec(status: str = "unresolved") -> BundleSpec:
    """``synth-alpha`` and ``synth-beta`` cards say they may share speakers."""
    spec = clean_spec()
    spec.bundle_id = f"synth-pair-{status}-v1"
    spec.datasets = [
        replace(ALPHA, may_share=(("synth-beta", ("speakers",)),)),
        replace(BETA, may_share=(("synth-alpha", ("speakers",)),)),
    ]
    spec.pairs.append(
        {
            "datasets": ["synth-alpha", "synth-beta"],
            "kind": "pair",
            "shares": ["speakers"],
            "status": status,
        }
    )
    return spec


def unsupported_label_spec() -> BundleSpec:
    """``clean_spec`` with ``synth-beta`` speaker ``c`` holding only ``sad`` rows."""
    spec = clean_spec()
    spec.bundle_id = "synth-unsupported-v1"
    for r in spec.rows:
        if r.dataset == "synth-beta" and r.speaker == "c":
            r.label = "sad"
    return spec


def rehash(files: dict[str, bytes]) -> None:
    """Rewrites every digest the manifest records, so only a semantic check can refuse."""
    manifest = json.loads(files["manifest.json"])
    manifest["rows_sha256"] = sha256_hex(files["manifest-rows.jsonl"])
    manifest["split_ledger_sha256"] = sha256_hex(files["split-ledger.jsonl"])
    manifest["identity_ledger_sha256"] = sha256_hex(files["identity-ledger.jsonl"])
    for d in manifest["datasets"]:
        d["card_sha256"] = sha256_hex(files[f"cards/{d['id']}.json"])
        d["source_listing_sha256"] = sha256_hex(files[f"listings/{d['id']}.txt"])
    files["manifest.json"] = dumps_document(manifest)


def edit_lines(
    name: str, change: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
) -> Callable[[dict[str, bytes]], None]:
    """A tamper that edits the JSON Lines file ``name``, re-sorts it as written, rehashes."""

    def tamper(files: dict[str, bytes]) -> None:
        lines = change([json.loads(line) for line in files[name].splitlines()])
        if name == "identity-ledger.jsonl":
            files[name] = b"".join(sorted(dumps_line(line) for line in lines))
        else:
            files[name] = b"".join(dumps_line(line) for line in lines)
        rehash(files)

    return tamper


def _card(dataset: Dataset, rows: Sequence[Row]) -> dict[str, Any]:
    own = [r for r in rows if r.dataset == dataset.id and r.reason != "decode_invalid"]
    return {
        "catalogue_policy": "open",
        "category_map": {} if dataset.label_set_id is None else CATEGORY_MAP,
        "dataset": dataset.id,
        "licence_id": "cc0-1.0",
        "may_share": [
            {"dataset": other, "shares": list(shares)} for other, shares in dataset.may_share
        ],
        "native_sample_rates_hz": sorted({r.rate for r in own}),
        "official_split": {"evidence_url": None, "exists": False, "speaker_disjoint": False},
        "raw_category_source": "file name prefix",
        "revision": revision(dataset.id),
        "row_count": sum(r.dataset == dataset.id for r in rows),
        "same_identity": [],
        "schema": "ser.bench.dataset-card/v1",
        "source_collections": [dataset.source_collection],
        "source_url": f"https://example.invalid/{dataset.id}",
        "speaker_identity": dataset.speaker_identity,
    }


def revision(dataset_id: str) -> str:
    return "sha256:" + sha256_hex(dataset_id.encode())


def _rows_line(r: Row) -> dict[str, Any]:
    """A ``decode_invalid`` row's file is left out, so its three audio fields are null."""
    kept = r.reason != "decode_invalid"
    return {
        "audio_path": r.path if kept else None,
        "dataset": r.dataset,
        "native_sample_rate_hz": r.rate if kept else None,
        "official_split": None,
        "raw_category": r.raw_category,
        "sample_id": r.sample_id,
        "segment": None if r.segment is None else {"end": r.segment[1], "start": r.segment[0]},
        "source_sha256": sha256_hex(r.audio) if kept else None,
    }


def listing(rows: Sequence[Row], dataset: str) -> bytes:
    """``listings/<dataset>.txt``: one record per source row, lines sorted by their bytes.

    Sets ``source_index`` of every ``bounds_record`` row to its line index; equal lines
    are distinct rows and keep their order in ``rows``.
    """
    ordered = sorted((r for r in rows if r.dataset == dataset), key=lambda r: r.listing_line)
    for n, r in enumerate(ordered):
        if r.bounds_record is not None:
            r.source_index = n
    return b"".join(r.listing_line for r in ordered)


def bundle_files(spec: BundleSpec) -> dict[str, bytes]:
    """Relative path to bytes for every file of the bundle directory."""
    listings = {d.id: listing(spec.rows, d.id) for d in spec.datasets}
    rows = sorted(spec.rows, key=lambda r: (r.dataset, r.sample_id))
    files: dict[str, bytes] = {}
    for r in rows:
        if r.reason != "decode_invalid":
            files[f"audio/{r.dataset}/{r.path}"] = r.audio
    for dataset_id, data in listings.items():
        files[f"listings/{dataset_id}.txt"] = data
    rows_file = b"".join(dumps_line(_rows_line(r)) for r in rows)
    ledger = b"".join(
        dumps_line(
            {
                "audio_sha256": r.audio_sha256,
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
            [
                dumps_line(
                    {
                        "dataset": r.dataset,
                        "kind": "row",
                        "nodes": r.nodes,
                        "sample_id": r.sample_id,
                    }
                )
                for r in rows
            ]
            + [dumps_line(pair) for pair in spec.pairs]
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
                "label_set_id": d.label_set_id,
                "language": d.language,
                "qualification_record_sha256": None,
                "role": d.role,
                "source_listing_sha256": sha256_hex(listings[d.id]),
                "source_revision": revision(d.id),
                "speaker_identity": d.speaker_identity,
            }
            for d in sorted(spec.datasets, key=lambda d: d.id)
        ],
        "identity_ledger_sha256": sha256_hex(identity),
        "label_sets": {"ser-8-v1": REFERENCE_LABELS}
        | {d.label_set_id: SYNTH_LABELS for d in spec.datasets if d.label_set_id is not None},
        "preprocessing": installed_preprocessing(),
        "protocol": PROTOCOL,
        "rows_sha256": sha256_hex(rows_file),
        "schema": "ser.bench.bundle/v1",
        "source_policy_sha256": SOURCE_POLICY_SHA256,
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
