"""Manifest builder for Basis Global Emotions (EN / ES / PT-BR / multilingual).

Note: Validated against synthetic fixtures only until access to the manually gated
Hugging Face repository is granted and real locale shards are held locally.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import soundfile as sf

from ser._internal.data.catalog.public_datasets import (
    BASIS_GLOBAL_EMOTIONS_CORPUS_ID,
    BASIS_GLOBAL_EMOTIONS_DATASET_LICENSE_ID,
    BASIS_GLOBAL_EMOTIONS_DATASET_POLICY_ID,
    BASIS_GLOBAL_EMOTIONS_DATASET_REVISION,
    BASIS_GLOBAL_EMOTIONS_SOURCE_URL,
)
from ser._internal.data.curation_ledger import normalized_audio_sha256
from ser._internal.data.manifest import MANIFEST_SCHEMA_VERSION, Utterance
from ser._internal.data.manifest_jsonl import write_manifest_jsonl
from ser._internal.data.ontology import LabelOntology

# Maps Basis `steer` (and neutral intensity) to SER's 8 canonical emotion classes.
BASIS_EMOTION_MAP: dict[str, str] = {
    "angry": "angry",
    "anger": "angry",
    "afraid": "fearful",
    "fear": "fearful",
    "fearful": "fearful",
    "disgusted": "disgust",
    "disgust": "disgust",
    "happy": "happy",
    "happiness": "happy",
    "sad": "sad",
    "sadness": "sad",
    "surprised": "surprised",
    "surprise": "surprised",
    "calm": "calm",
    "neutral": "neutral",
}


def map_basis_emotion(*, steer: str | None, intensity: str | None = None) -> tuple[str, str] | None:
    """Maps Basis ``steer`` and ``intensity`` fields to ``(canonical_label, raw_label)``."""
    normalized_intensity = (intensity or "").strip().lower()
    if normalized_intensity == "neutral":
        return ("neutral", "neutral")
    normalized_steer = (steer or "").strip().lower()
    if not normalized_steer:
        return None
    canonical = BASIS_EMOTION_MAP.get(normalized_steer)
    if canonical is None:
        return None
    return (canonical, normalized_steer)


def _normalized_pcm_sha256(path: Path) -> str:
    with sf.SoundFile(path) as handle:
        if handle.frames <= 0:
            raise ValueError(f"Basis Global Emotions audio is empty: {path}")
    return normalized_audio_sha256(path)


def _contained_path(path: Path, *, trusted_root: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(trusted_root):
        raise ValueError(
            f"Basis Global Emotions {label} escapes trusted root {trusted_root}: {path}"
        )
    return resolved


def _iter_csv_records(path: Path) -> Iterable[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def _iter_jsonl_records(path: Path) -> Iterable[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                yield payload


def _safe_path_component(raw: str, *, field_name: str) -> str:
    cleaned = raw.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or Path(cleaned).name != cleaned
    ):
        raise ValueError(f"Unsafe Basis Global Emotions {field_name} path component: {raw!r}.")
    return cleaned


def _extract_parquet_records(
    *,
    parquet_paths: Sequence[Path],
    audio_out_dir: Path,
    trusted_root: Path,
    allowed_locales: frozenset[str] | None,
) -> list[dict[str, Any]]:
    """Extracts audio bytes and metadata rows from Basis Hugging Face parquet shards."""
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as err:
        raise RuntimeError(
            "Reading Basis Global Emotions parquet shards requires 'pyarrow'."
        ) from err

    resolved_out_dir = _contained_path(
        audio_out_dir, trusted_root=trusted_root, label="audio output dir"
    )
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for shard in sorted(parquet_paths):
        resolved_shard = _contained_path(shard, trusted_root=trusted_root, label="parquet shard")
        table = pq.read_table(resolved_shard)
        rows = table.to_pylist()
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            locale = str(row.get("locale") or row.get("language") or "").strip()
            if allowed_locales and locale.lower() not in allowed_locales:
                continue
            audio_obj = row.get("audio")
            clip_id = str(row.get("recording_id") or row.get("id") or f"{shard.stem}_{idx}")
            safe_locale = _safe_path_component(locale or "und", field_name="locale")
            safe_clip = _safe_path_component(clip_id, field_name="recording_id")
            wav_path = (resolved_out_dir / safe_locale / f"{safe_clip}.wav").resolve()
            if not wav_path.is_relative_to(resolved_out_dir):
                raise ValueError(
                    f"Basis Global Emotions output path escapes audio directory: {wav_path}"
                )
            if isinstance(audio_obj, dict) and isinstance(
                audio_obj.get("bytes"), (bytes, bytearray)
            ):
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                if not wav_path.is_file():
                    wav_path.write_bytes(bytes(audio_obj["bytes"]))
                row_copy = dict(row)
                row_copy["audio_path"] = wav_path.as_posix()
                records.append(row_copy)
            elif isinstance(audio_obj, dict) and isinstance(audio_obj.get("path"), str):
                row_copy = dict(row)
                row_copy["audio_path"] = audio_obj["path"]
                records.append(row_copy)
            elif isinstance(row.get("audio_path"), str):
                records.append(dict(row))
    return records


def build_basis_global_emotions_manifest_jsonl(
    *,
    dataset_root: Path,
    ontology: LabelOntology,
    output_path: Path,
    labels_csv_path: Path | None = None,
    audio_base_dir: Path | None = None,
    locales: Sequence[str] | None = None,
    default_language: str = "und",
) -> list[Utterance]:
    """Builds a cross-locale speaker-attributed Manifest v2 JSONL for Basis Global Emotions."""
    root = dataset_root.expanduser().resolve()
    audio_root = audio_base_dir.expanduser().resolve() if audio_base_dir is not None else root
    allowed_locales = (
        frozenset(item.strip().lower() for item in locales if item.strip()) if locales else None
    )

    records: Iterable[Mapping[str, Any]]
    if labels_csv_path is not None:
        meta_path = labels_csv_path.expanduser()
        if meta_path.suffix.lower() == ".jsonl":
            records = _iter_jsonl_records(meta_path)
        else:
            records = _iter_csv_records(meta_path)
    elif (root / "metadata.jsonl").is_file():
        meta_path = _contained_path(
            root / "metadata.jsonl", trusted_root=root, label="metadata.jsonl"
        )
        records = _iter_jsonl_records(meta_path)
    elif (root / "labels.csv").is_file():
        meta_path = _contained_path(root / "labels.csv", trusted_root=root, label="labels.csv")
        records = _iter_csv_records(meta_path)
    else:
        parquet_paths = sorted(root.rglob("*.parquet"))
        if not parquet_paths:
            raise ValueError(
                f"No metadata.jsonl, labels.csv, or parquet shards found under {root}."
            )
        records = _extract_parquet_records(
            parquet_paths=parquet_paths,
            audio_out_dir=root / "audio",
            trusted_root=root,
            allowed_locales=allowed_locales,
        )

    utterances: list[Utterance] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(records):
        locale = str(row.get("locale") or row.get("language") or default_language).strip()
        if allowed_locales and locale.lower() not in allowed_locales:
            continue
        mapped = map_basis_emotion(
            steer=str(row.get("steer") or row.get("emotion") or row.get("label") or ""),
            intensity=str(row.get("intensity") or ""),
        )
        if mapped is None:
            continue
        label, raw_label = mapped
        raw_audio = str(
            row.get("audio_path") or row.get("file_path") or row.get("path") or ""
        ).strip()
        if not raw_audio:
            continue
        audio_path = Path(raw_audio).expanduser()
        if not audio_path.is_absolute():
            audio_path = (audio_root / audio_path).expanduser()
        audio_path = _contained_path(audio_path, trusted_root=audio_root, label="audio path")
        if not audio_path.is_file():
            continue

        raw_speaker = str(row.get("speaker_id") or "").strip()
        # Cross-locale stable speaker ID: never prefix with locale so speakers spanning
        # multiple locales stay grouped in the same split partition.
        speaker_id = f"{BASIS_GLOBAL_EMOTIONS_CORPUS_ID}:{raw_speaker}" if raw_speaker else None
        clip_key = str(row.get("recording_id") or row.get("sample_id") or f"{locale}:{index}")
        sample_id = f"{BASIS_GLOBAL_EMOTIONS_CORPUS_ID}:{clip_key}"
        if sample_id in seen_ids:
            continue
        seen_ids.add(sample_id)

        utterance = Utterance(
            schema_version=MANIFEST_SCHEMA_VERSION,
            sample_id=sample_id,
            corpus=BASIS_GLOBAL_EMOTIONS_CORPUS_ID,
            audio_path=audio_path,
            label=label,
            raw_label=raw_label,
            speaker_id=speaker_id,
            language=locale or default_language,
            normalized_audio_sha256=_normalized_pcm_sha256(audio_path),
            dataset_revision=BASIS_GLOBAL_EMOTIONS_DATASET_REVISION,
            dataset_policy_id=BASIS_GLOBAL_EMOTIONS_DATASET_POLICY_ID,
            dataset_license_id=BASIS_GLOBAL_EMOTIONS_DATASET_LICENSE_ID,
            source_url=BASIS_GLOBAL_EMOTIONS_SOURCE_URL,
        )
        utterance.validate(ontology=ontology)
        utterances.append(utterance)

    if not utterances:
        raise ValueError(f"No valid Basis Global Emotions rows found under {root}.")
    write_manifest_jsonl(output_path, utterances, base_dir=root)
    return utterances


__all__ = [
    "BASIS_EMOTION_MAP",
    "build_basis_global_emotions_manifest_jsonl",
    "map_basis_emotion",
]
