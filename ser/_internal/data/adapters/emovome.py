"""Manifest builder for EMOVOME (natural Spanish WhatsApp voice messages, 100 speakers).

Note: Validated against synthetic fixtures only until institutional raw-audio access
from Zenodo 10694370 is granted and real recordings are held locally.
"""

from __future__ import annotations

import csv
from pathlib import Path

import soundfile as sf

from ser._internal.data.catalog.public_datasets import (
    EMOVOME_CORPUS_ID,
    EMOVOME_DATASET_LICENSE_ID,
    EMOVOME_DATASET_POLICY_ID,
    EMOVOME_DATASET_REVISION,
    EMOVOME_SOURCE_URL,
)
from ser._internal.data.curation_ledger import normalized_audio_sha256
from ser._internal.data.manifest import MANIFEST_SCHEMA_VERSION, SplitName, Utterance
from ser._internal.data.manifest_jsonl import write_manifest_jsonl
from ser._internal.data.ontology import LabelOntology

EMOVOME_EMOTION_MAP: dict[str, str] = {
    "anger": "angry",
    "angry": "angry",
    "ira": "angry",
    "enfado": "angry",
    "disgust": "disgust",
    "asco": "disgust",
    "fear": "fearful",
    "fearful": "fearful",
    "miedo": "fearful",
    "happiness": "happy",
    "happy": "happy",
    "joy": "happy",
    "alegria": "happy",
    "alegría": "happy",
    "neutral": "neutral",
    "neutro": "neutral",
    "sadness": "sad",
    "sad": "sad",
    "tristeza": "sad",
    "surprise": "surprised",
    "surprised": "surprised",
    "sorpresa": "surprised",
}

_SPLIT_MAP: dict[str, SplitName] = {
    "train": "train",
    "training": "train",
    "dev": "dev",
    "val": "dev",
    "validation": "dev",
    "test": "test",
}


def _normalized_pcm_sha256(path: Path) -> str:
    with sf.SoundFile(path) as handle:
        if handle.frames <= 0:
            raise ValueError(f"EMOVOME audio is empty: {path}")
    return normalized_audio_sha256(path)


def _contained_audio(path: Path, *, trusted_root: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(trusted_root):
        raise ValueError(f"EMOVOME audio path escapes trusted root {trusted_root}: {path}")
    return resolved


def _load_participant_speakers(root: Path) -> dict[str, str]:
    """Loads ``participants_ids.csv`` mapping release ``file_id``/filename keys to speakers."""
    mapping: dict[str, str] = {}
    csv_path = root / "participants_ids.csv"
    if not csv_path.is_file():
        return mapping
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            clip = (
                row.get("file_id")
                or row.get("audio")
                or row.get("file")
                or row.get("filename")
                or row.get("id")
                or ""
            ).strip()
            speaker = (
                row.get("participant")
                or row.get("participant_id")
                or row.get("speaker_id")
                or row.get("speaker")
                or ""
            ).strip()
            if clip and speaker:
                mapping[clip] = speaker
                mapping[Path(clip).stem] = speaker
    return mapping


def _resolve_emovome_audio(
    *,
    audio_base: Path,
    raw_audio: str,
    stem_index: dict[str, Path],
) -> Path | None:
    candidate = Path(raw_audio).expanduser()
    if not candidate.is_absolute():
        candidate = (audio_base / candidate).expanduser()
    if candidate.is_file():
        return _contained_audio(candidate, trusted_root=audio_base)
    if raw_audio in stem_index:
        return _contained_audio(stem_index[raw_audio], trusted_root=audio_base)
    stem = Path(raw_audio).stem
    found = stem_index.get(stem)
    return _contained_audio(found, trusted_root=audio_base) if found is not None else None


def build_emovome_manifest_jsonl(
    *,
    dataset_root: Path,
    ontology: LabelOntology,
    output_path: Path,
    labels_csv_path: Path | None = None,
    audio_base_dir: Path | None = None,
    default_language: str = "es",
) -> list[Utterance]:
    """Builds a speaker-attributed Manifest v2 JSONL for EMOVOME."""
    root = dataset_root.expanduser().resolve()
    audio_base = audio_base_dir.expanduser().resolve() if audio_base_dir is not None else root
    csv_path = labels_csv_path.expanduser() if labels_csv_path is not None else root / "labels.csv"
    if not csv_path.is_file():
        raise ValueError(
            f"EMOVOME labels CSV not found at {csv_path}. "
            "Provide --labels-csv-path or place labels.csv in the EMOVOME dataset root."
        )

    participant_speakers = _load_participant_speakers(root)
    stem_index: dict[str, Path] = {}
    for candidate_audio in sorted(audio_base.rglob("*")):
        if candidate_audio.is_file() and candidate_audio.suffix.lower() in {
            ".wav",
            ".ogg",
            ".opus",
            ".mp3",
            ".flac",
        }:
            stem_index.setdefault(candidate_audio.stem, candidate_audio)

    utterances: list[Utterance] = []
    seen_ids: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_label = (
                (
                    row.get("category_E")
                    or row.get("emotion")
                    or row.get("label")
                    or row.get("expert_label")
                    or ""
                )
                .strip()
                .lower()
            )
            label = EMOVOME_EMOTION_MAP.get(raw_label)
            if label is None:
                continue
            raw_audio = (
                row.get("file_id")
                or row.get("audio_path")
                or row.get("file_path")
                or row.get("filename")
                or row.get("audio")
                or ""
            ).strip()
            if not raw_audio:
                continue
            audio_path = _resolve_emovome_audio(
                audio_base=audio_base, raw_audio=raw_audio, stem_index=stem_index
            )
            if audio_path is None:
                continue

            raw_speaker = (
                row.get("participant")
                or row.get("speaker_id")
                or row.get("participant_id")
                or row.get("speaker")
                or participant_speakers.get(raw_audio)
                or participant_speakers.get(audio_path.stem)
                or ""
            ).strip()
            speaker_id = f"{EMOVOME_CORPUS_ID}:{raw_speaker}" if raw_speaker else None
            raw_split = (row.get("split") or "").strip().lower()
            split_value = _SPLIT_MAP.get(raw_split)

            relative = (
                audio_path.relative_to(root).as_posix()
                if audio_path.is_relative_to(root)
                else audio_path.name
            )
            sample_id = f"{EMOVOME_CORPUS_ID}:{relative}"
            if sample_id in seen_ids:
                continue
            seen_ids.add(sample_id)

            utterance = Utterance(
                schema_version=MANIFEST_SCHEMA_VERSION,
                sample_id=sample_id,
                corpus=EMOVOME_CORPUS_ID,
                audio_path=audio_path,
                label=label,
                raw_label=raw_label,
                speaker_id=speaker_id,
                language=default_language,
                split=split_value,
                native_split=split_value,
                normalized_audio_sha256=_normalized_pcm_sha256(audio_path),
                dataset_revision=EMOVOME_DATASET_REVISION,
                dataset_policy_id=EMOVOME_DATASET_POLICY_ID,
                dataset_license_id=EMOVOME_DATASET_LICENSE_ID,
                source_url=EMOVOME_SOURCE_URL,
            )
            utterance.validate(ontology=ontology)
            utterances.append(utterance)

    if not utterances:
        raise ValueError(f"No valid EMOVOME rows with matching audio files found under {root}.")
    write_manifest_jsonl(output_path, utterances, base_dir=root)
    return utterances


__all__ = ["EMOVOME_EMOTION_MAP", "build_emovome_manifest_jsonl"]
