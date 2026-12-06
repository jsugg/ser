"""Manifest builder for MELD (Multimodal EmotionLines Dataset, conversational English)."""

from __future__ import annotations

import csv
from pathlib import Path

import soundfile as sf

from ser._internal.data.catalog.public_datasets import (
    MELD_CORPUS_ID,
    MELD_DATASET_LICENSE_ID,
    MELD_DATASET_POLICY_ID,
    MELD_DATASET_REVISION,
    MELD_SOURCE_URL,
)
from ser._internal.data.curation_ledger import normalized_audio_sha256
from ser._internal.data.manifest import MANIFEST_SCHEMA_VERSION, SplitName, Utterance
from ser._internal.data.manifest_jsonl import write_manifest_jsonl
from ser._internal.data.ontology import LabelOntology

MELD_EMOTION_MAP: dict[str, str] = {
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fearful",
    "joy": "happy",
    "neutral": "neutral",
    "sadness": "sad",
    "surprise": "surprised",
}

_SPLIT_CSVS: tuple[tuple[SplitName, str, str], ...] = (
    ("train", "train_sent_emo.csv", "train_splits"),
    ("dev", "dev_sent_emo.csv", "dev_splits_complete"),
    ("test", "test_sent_emo.csv", "output_repeated_splits_test"),
)


def _normalized_pcm_sha256(path: Path) -> str:
    with sf.SoundFile(path) as handle:
        if handle.frames <= 0:
            raise ValueError(f"MELD audio is empty: {path}")
    return normalized_audio_sha256(path)


def _contained_audio(path: Path, *, trusted_root: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(trusted_root):
        raise ValueError(f"MELD audio path escapes trusted root {trusted_root}: {path}")
    return resolved


def _resolve_meld_audio(
    *,
    audio_base: Path,
    split_dir_name: str,
    split_name: str,
    dialogue_id: str,
    utterance_id: str,
) -> Path | None:
    stem = f"dia{dialogue_id}_utt{utterance_id}"
    candidates = (
        audio_base / split_dir_name / f"{stem}.wav",
        audio_base / split_name / f"{stem}.wav",
        audio_base / "audio" / split_name / f"{stem}.wav",
        audio_base / "audio" / f"{stem}.wav",
        audio_base / f"{stem}.wav",
    )
    for candidate in candidates:
        if candidate.is_file():
            return _contained_audio(candidate, trusted_root=audio_base)
    return None


def build_meld_manifest_jsonl(
    *,
    dataset_root: Path,
    ontology: LabelOntology,
    output_path: Path,
    labels_csv_path: Path | None = None,
    audio_base_dir: Path | None = None,
    default_language: str = "en",
) -> list[Utterance]:
    """Builds a Manifest v2 JSONL for MELD from split CSVs and extracted WAV files."""
    root = dataset_root.expanduser().resolve()
    audio_base = audio_base_dir.expanduser().resolve() if audio_base_dir is not None else root

    csv_sources: list[tuple[SplitName | None, Path, str]] = []
    if labels_csv_path is not None:
        csv_sources.append((None, labels_csv_path.expanduser(), ""))
    else:
        for split_name, csv_name, split_dir_name in _SPLIT_CSVS:
            csv_path = root / csv_name
            if csv_path.is_file():
                csv_sources.append((split_name, csv_path, split_dir_name))

    if not csv_sources:
        raise ValueError(
            f"No MELD CSV files (train_sent_emo.csv / dev_sent_emo.csv / test_sent_emo.csv) "
            f"found under {root}."
        )

    utterances: list[Utterance] = []
    seen_ids: set[str] = set()
    for default_split, csv_path, split_dir_name in csv_sources:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                raw_emotion = (row.get("Emotion") or row.get("emotion") or "").strip().lower()
                label = MELD_EMOTION_MAP.get(raw_emotion)
                if label is None:
                    continue
                dialogue_id = (row.get("Dialogue_ID") or row.get("dialogue_id") or "").strip()
                utterance_id = (row.get("Utterance_ID") or row.get("utterance_id") or "").strip()
                explicit_audio = (row.get("audio_path") or row.get("Audio_Path") or "").strip()
                if explicit_audio:
                    audio_path = Path(explicit_audio).expanduser()
                    if not audio_path.is_absolute():
                        audio_path = (audio_base / audio_path).expanduser()
                    audio_path = _contained_audio(audio_path, trusted_root=audio_base)
                    if not audio_path.is_file():
                        continue
                else:
                    if not dialogue_id or not utterance_id:
                        continue
                    resolved = _resolve_meld_audio(
                        audio_base=audio_base,
                        split_dir_name=split_dir_name,
                        split_name=default_split or "train",
                        dialogue_id=dialogue_id,
                        utterance_id=utterance_id,
                    )
                    if resolved is None:
                        continue
                    audio_path = resolved

                speaker_raw = (row.get("Speaker") or row.get("speaker") or "").strip()
                speaker_id = f"{MELD_CORPUS_ID}:{speaker_raw.lower()}" if speaker_raw else None
                split_tag = default_split or "train"
                # Scope dialogue IDs by source split because MELD reuses dialogue numbers
                # (0, 1, 2, ...) independently in train/dev/test CSVs. Do not populate
                # ``split`` or ``native_split`` because upstream MELD folds share 69 speakers
                # (the recipe auditor treats ``native_split`` as an official leak-free split).
                # Upstream fold provenance stays encoded in ``sample_id`` and ``session_id``.
                session_id = (
                    f"{MELD_CORPUS_ID}:{split_tag}:dia{dialogue_id}" if dialogue_id else None
                )
                transcript = (row.get("Utterance") or row.get("utterance") or "").strip() or None
                sample_id = (
                    f"{MELD_CORPUS_ID}:{split_tag}:dia{dialogue_id}_utt{utterance_id}"
                    if dialogue_id and utterance_id
                    else f"{MELD_CORPUS_ID}:{audio_path.stem}"
                )
                if sample_id in seen_ids:
                    continue
                seen_ids.add(sample_id)

                utterance = Utterance(
                    schema_version=MANIFEST_SCHEMA_VERSION,
                    sample_id=sample_id,
                    corpus=MELD_CORPUS_ID,
                    audio_path=audio_path,
                    label=label,
                    raw_label=raw_emotion,
                    speaker_id=speaker_id,
                    session_id=session_id,
                    language=default_language,
                    transcript=transcript,
                    split=None,
                    native_split=None,
                    normalized_audio_sha256=_normalized_pcm_sha256(audio_path),
                    dataset_revision=MELD_DATASET_REVISION,
                    dataset_policy_id=MELD_DATASET_POLICY_ID,
                    dataset_license_id=MELD_DATASET_LICENSE_ID,
                    source_url=MELD_SOURCE_URL,
                )
                utterance.validate(ontology=ontology)
                utterances.append(utterance)

    if not utterances:
        raise ValueError(f"No valid MELD utterances with matching WAV files found under {root}.")
    write_manifest_jsonl(output_path, utterances, base_dir=root)
    return utterances


__all__ = ["MELD_EMOTION_MAP", "build_meld_manifest_jsonl"]
