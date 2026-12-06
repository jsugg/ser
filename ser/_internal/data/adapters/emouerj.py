"""Manifest builder for the Brazilian Portuguese emoUERJ corpus (Zenodo 5427549)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from ser._internal.data.catalog.public_datasets import (
    EMOUERJ_CORPUS_ID,
    EMOUERJ_DATASET_LICENSE_ID,
    EMOUERJ_DATASET_POLICY_ID,
    EMOUERJ_DATASET_REVISION,
    EMOUERJ_SOURCE_URL,
)
from ser._internal.data.curation_ledger import normalized_audio_sha256
from ser._internal.data.manifest import MANIFEST_SCHEMA_VERSION, Utterance
from ser._internal.data.manifest_jsonl import write_manifest_jsonl
from ser._internal.data.ontology import LabelOntology

_EMOUERJ_FILENAME_RE = re.compile(r"^(?P<speaker>[mw]\d{2})(?P<emotion>[hasn])(?P<rec>\d+)$", re.I)

_EMOUERJ_EMOTION_MAP: dict[str, tuple[str, str]] = {
    "h": ("happy", "happiness"),
    "a": ("angry", "anger"),
    "s": ("sad", "sadness"),
    "n": ("neutral", "neutral"),
}


@dataclass(frozen=True, slots=True)
class EmoUerjFilename:
    """Parsed metadata from an emoUERJ filename such as ``w04a11.wav``."""

    speaker_id: str
    emotion_code: str
    raw_emotion: str
    label: str
    recording_id: str


def parse_emouerj_filename(path: Path) -> EmoUerjFilename | None:
    """Parses one emoUERJ WAV filename into speaker and canonical emotion metadata."""
    if path.suffix.lower() != ".wav":
        return None
    match = _EMOUERJ_FILENAME_RE.fullmatch(path.stem)
    if match is None:
        return None
    code = match.group("emotion").lower()
    mapped = _EMOUERJ_EMOTION_MAP.get(code)
    if mapped is None:
        return None
    label, raw_emotion = mapped
    return EmoUerjFilename(
        speaker_id=match.group("speaker").lower(),
        emotion_code=code,
        raw_emotion=raw_emotion,
        label=label,
        recording_id=match.group("rec"),
    )


def _normalized_pcm_sha256(path: Path) -> str:
    with sf.SoundFile(path) as handle:
        if handle.frames <= 0:
            raise ValueError(f"emoUERJ audio is empty: {path}")
    return normalized_audio_sha256(path)


def build_emouerj_manifest_jsonl(
    *,
    dataset_root: Path,
    ontology: LabelOntology,
    output_path: Path,
    default_language: str = "pt-BR",
) -> list[Utterance]:
    """Builds a speaker-attributed Manifest v2 JSONL for emoUERJ."""
    root = dataset_root.expanduser().resolve()
    utterances: list[Utterance] = []
    seen_ids: set[str] = set()
    for path in sorted(root.rglob("*.wav")):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"emoUERJ audio path escapes dataset root: {path}")
        parsed = parse_emouerj_filename(path)
        if parsed is None:
            continue
        relative = resolved.relative_to(root).as_posix()
        sample_id = f"{EMOUERJ_CORPUS_ID}:{relative}"
        if sample_id in seen_ids:
            continue
        seen_ids.add(sample_id)
        row = Utterance(
            schema_version=MANIFEST_SCHEMA_VERSION,
            sample_id=sample_id,
            corpus=EMOUERJ_CORPUS_ID,
            audio_path=resolved,
            label=parsed.label,
            raw_label=parsed.raw_emotion,
            speaker_id=f"{EMOUERJ_CORPUS_ID}:{parsed.speaker_id}",
            language=default_language,
            normalized_audio_sha256=_normalized_pcm_sha256(resolved),
            dataset_revision=EMOUERJ_DATASET_REVISION,
            dataset_policy_id=EMOUERJ_DATASET_POLICY_ID,
            dataset_license_id=EMOUERJ_DATASET_LICENSE_ID,
            source_url=EMOUERJ_SOURCE_URL,
        )
        row.validate(ontology=ontology)
        utterances.append(row)

    if not utterances:
        raise ValueError(f"No valid emoUERJ WAV files found under {root}.")
    write_manifest_jsonl(output_path, utterances, base_dir=root)
    return utterances


__all__ = ["EmoUerjFilename", "build_emouerj_manifest_jsonl", "parse_emouerj_filename"]
