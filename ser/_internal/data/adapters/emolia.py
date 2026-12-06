"""Streaming/local manifest builder for VoiceNet/emolia & laion/Emolia (CC BY 4.0, ES/EN/etc.).

Reads paired WebDataset ``.tar`` shards (``<key>.flac`` + ``<key>.json``) or pre-extracted
audio/JSON sidecars, filters by language (default ``en`` and ``es``), DNSMOS quality floor,
and dominant EmoNet/MOSS emotion score confidence, and writes a speaker-attributed
Manifest v2 JSONL suitable for leak-free training.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ser._internal.data.catalog.public_datasets import (
    EMOLIA_CORPUS_ID,
    EMOLIA_DATASET_LICENSE_ID,
    EMOLIA_DATASET_POLICY_ID,
    EMOLIA_DATASET_REVISION,
    EMOLIA_SOURCE_URL,
)
from ser._internal.data.manifest import MANIFEST_SCHEMA_VERSION, TargetAnnotation, Utterance
from ser._internal.data.manifest_jsonl import write_manifest_jsonl
from ser._internal.data.ontology import LabelOntology

# Maps Emolia's 54 EmoNet scalar keys (with or without `_best` suffix) and MOSS `EMO` tags
# to SER's 8 canonical emotions.
EMOLIA_SCALAR_TO_CANONICAL: dict[str, str] = {
    "anger": "angry",
    "impatience_and_irritability": "angry",
    "disgust": "disgust",
    "fear": "fearful",
    "distress": "fearful",
    "elation": "happy",
    "amusement": "happy",
    "pleasure_ecstasy": "happy",
    "sadness": "sad",
    "astonishment_surprise": "surprised",
    "contentment": "calm",
    "relief": "calm",
    "emotional_numbness": "neutral",
}

EMOLIA_EMO_TAG_MAP: dict[str, str] = {
    "angry": "angry",
    "anger": "angry",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fear": "fearful",
    "fearful": "fearful",
    "afraid": "fearful",
    "happy": "happy",
    "happiness": "happy",
    "joy": "happy",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprised",
    "surprised": "surprised",
    "calm": "calm",
    "neutral": "neutral",
}


def map_emolia_record_label(
    record: Mapping[str, Any],
    *,
    min_score: float = 0.55,
    min_margin: float = 0.10,
) -> tuple[str, str] | None:
    """Resolves one Emolia JSON sidecar to ``(canonical_label, raw_label)``.

    Prefers an explicit MOSS ``emo.EMO`` categorical tag when present and canonical;
    otherwise picks the highest-scoring mapped scalar in ``emotion_annotation`` that
    clears ``min_score`` and beats the runner-up canonical class by ``min_margin``.
    """
    emo_block = record.get("emo")
    if isinstance(emo_block, Mapping):
        raw_tag = str(emo_block.get("EMO") or emo_block.get("emo") or "").strip().lower()
        if raw_tag in EMOLIA_EMO_TAG_MAP:
            return (EMOLIA_EMO_TAG_MAP[raw_tag], raw_tag)

    annotations = record.get("emotion_annotation")
    if not isinstance(annotations, Mapping):
        return None
    best_by_canonical: dict[str, tuple[float, str]] = {}
    for raw_key, raw_val in annotations.items():
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
            continue
        norm_key = str(raw_key).strip().lower()
        if norm_key.endswith("_best"):
            norm_key = norm_key[:-5]
        canonical = EMOLIA_SCALAR_TO_CANONICAL.get(norm_key)
        if canonical is None:
            continue
        score = float(raw_val)
        prev = best_by_canonical.get(canonical)
        if prev is None or score > prev[0]:
            best_by_canonical[canonical] = (score, str(raw_key))

    if not best_by_canonical:
        return None
    ranked = sorted(best_by_canonical.items(), key=lambda item: item[1][0], reverse=True)
    top_canonical, (top_score, top_raw) = ranked[0]
    if top_score < min_score:
        return None
    if len(ranked) > 1 and (top_score - ranked[1][1][0]) < min_margin:
        return None
    return (top_canonical, top_raw)


def _normalized_pcm_sha256(path: Path) -> str:
    frames, rate = sf.read(path, dtype="float32", always_2d=True)
    if not frames.size:
        raise ValueError(f"Emolia audio is empty: {path}")
    mono = frames.mean(axis=1, dtype=np.float32).astype("<f4", copy=False)
    digest = hashlib.sha256(str(rate).encode("ascii"))
    digest.update(mono.tobytes())
    return digest.hexdigest()


def _safe_stem(raw: str) -> str:
    cleaned = raw.strip().replace("/", "_").replace("\\", "_")
    if not cleaned or cleaned in {".", ".."} or "\x00" in cleaned:
        raise ValueError(f"Unsafe Emolia sample key: {raw!r}.")
    return cleaned


def _extract_tar_shards(
    *,
    tar_paths: Sequence[Path],
    audio_out_dir: Path,
    allowed_languages: frozenset[str] | None,
    min_dnsmos: float,
    min_score: float,
    min_margin: float,
    max_samples: int | None,
) -> list[tuple[Path, dict[str, Any]]]:
    """Streams paired ``.json`` + audio entries from WebDataset ``.tar`` shards."""
    resolved_out = audio_out_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    results: list[tuple[Path, dict[str, Any]]] = []
    for shard in sorted(tar_paths):
        if max_samples is not None and len(results) >= max_samples:
            break
        with tarfile.open(shard, "r:*") as tf:
            pending_json: dict[str, dict[str, Any]] = {}
            pending_audio: dict[str, tuple[str, bytes]] = {}
            for member in tf:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                suffix = Path(name).suffix.lower()
                stem = Path(name).stem
                if suffix == ".json":
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    payload = json.loads(extracted.read().decode("utf-8"))
                    if isinstance(payload, dict):
                        pending_json[stem] = payload
                elif suffix in {".flac", ".wav", ".mp3", ".ogg"}:
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    pending_audio[stem] = (suffix, extracted.read())

                if stem in pending_json and stem in pending_audio:
                    meta = pending_json.pop(stem)
                    ext, audio_bytes = pending_audio.pop(stem)
                    lang = str(meta.get("language") or "").strip().lower()
                    if allowed_languages and lang not in allowed_languages:
                        continue
                    dnsmos = meta.get("dnsmos")
                    if isinstance(dnsmos, (int, float)) and float(dnsmos) < min_dnsmos:
                        continue
                    if (
                        map_emolia_record_label(meta, min_score=min_score, min_margin=min_margin)
                        is None
                    ):
                        continue
                    safe_lang = _safe_stem(lang or "und")
                    safe_key = _safe_stem(f"{shard.stem}_{stem}")
                    out_path = (resolved_out / safe_lang / f"{safe_key}{ext}").resolve()
                    if not out_path.is_relative_to(resolved_out):
                        raise ValueError(f"Emolia output path escapes audio dir: {out_path}")
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    if not out_path.is_file():
                        out_path.write_bytes(audio_bytes)
                    results.append((out_path, meta))
                    if max_samples is not None and len(results) >= max_samples:
                        break
    return results


def _emolia_annotation_source(record: Mapping[str, Any]) -> tuple[str, float | None]:
    """Returns ``(annotation_source, confidence)`` marking Emolia labels as pseudo-labelled."""
    emo_block = record.get("emo")
    if isinstance(emo_block, Mapping):
        raw_tag = str(emo_block.get("EMO") or emo_block.get("emo") or "").strip().lower()
        if raw_tag in EMOLIA_EMO_TAG_MAP:
            return ("pseudo_label:moss_audio_8b_instruct", None)
    annotations = record.get("emotion_annotation")
    if isinstance(annotations, Mapping):
        scores = [
            float(v)
            for k, v in annotations.items()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and (str(k).strip().lower().removesuffix("_best") in EMOLIA_SCALAR_TO_CANONICAL)
        ]
        if scores:
            top = max(scores)
            clamped = max(0.0, min(1.0, top))
            return ("pseudo_label:laion_emonet", clamped)
    return ("pseudo_label:emolia_model_scores", None)


def build_emolia_manifest_jsonl(
    *,
    dataset_root: Path,
    ontology: LabelOntology,
    output_path: Path,
    languages: Sequence[str] | None = ("en", "es"),
    min_dnsmos: float = 2.5,
    min_score: float = 0.55,
    min_margin: float = 0.10,
    max_samples: int | None = None,
) -> list[Utterance]:
    """Builds a Manifest v2 JSONL from local Emolia WebDataset ``.tar`` shards or paired JSON/audio.

    Emolia emotion labels are model-generated pseudo-labels (MOSS-Audio-8B-Instruct ``emo.EMO``
    or LAION EmoNet ``emotion_annotation`` scalars). Every row is therefore pinned to
    ``split="train"`` and carries an explicit ``TargetAnnotation(target="emotion",
    source="pseudo_label:...")`` so pseudo-labelled data can never enter a validation or test split.
    """
    root = dataset_root.expanduser()
    allowed_languages = (
        frozenset(item.strip().lower() for item in languages if item.strip()) if languages else None
    )

    pairs: list[tuple[Path, dict[str, Any]]] = []
    tar_paths = sorted(root.rglob("*.tar"))
    if tar_paths:
        pairs = _extract_tar_shards(
            tar_paths=tar_paths,
            audio_out_dir=root / "audio",
            allowed_languages=allowed_languages,
            min_dnsmos=min_dnsmos,
            min_score=min_score,
            min_margin=min_margin,
            max_samples=max_samples,
        )
    else:
        for json_path in sorted(root.rglob("*.json")):
            if json_path.name == "source_manifest.json":
                continue
            audio_path: Path | None = None
            for ext in (".flac", ".wav", ".mp3", ".ogg"):
                candidate = json_path.with_suffix(ext)
                if candidate.is_file():
                    audio_path = candidate
                    break
            if audio_path is None:
                continue
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                pairs.append((audio_path, payload))

    utterances: list[Utterance] = []
    seen_ids: set[str] = set()
    for audio_path, meta in pairs:
        lang = str(meta.get("language") or "und").strip().lower()
        if allowed_languages and lang not in allowed_languages:
            continue
        dnsmos = meta.get("dnsmos")
        if isinstance(dnsmos, (int, float)) and float(dnsmos) < min_dnsmos:
            continue
        mapped = map_emolia_record_label(meta, min_score=min_score, min_margin=min_margin)
        if mapped is None:
            continue
        label, raw_label = mapped
        raw_speaker = str(meta.get("speaker") or meta.get("speaker_id") or "").strip()
        speaker_id = f"{EMOLIA_CORPUS_ID}:{raw_speaker}" if raw_speaker else None
        raw_id = str(meta.get("__emolia_id__") or meta.get("id") or audio_path.stem).strip()
        sample_id = f"{EMOLIA_CORPUS_ID}:{raw_id}"
        if sample_id in seen_ids:
            continue
        seen_ids.add(sample_id)

        transcript = str(meta.get("text") or "").strip() or None
        ann_source, ann_conf = _emolia_annotation_source(meta)
        utterance = Utterance(
            schema_version=MANIFEST_SCHEMA_VERSION,
            sample_id=sample_id,
            corpus=EMOLIA_CORPUS_ID,
            audio_path=audio_path,
            label=label,
            raw_label=raw_label,
            speaker_id=speaker_id,
            language=lang,
            transcript=transcript,
            annotations=(
                TargetAnnotation(target="emotion", source=ann_source, confidence=ann_conf),
            ),
            split="train",
            native_split=None,
            normalized_audio_sha256=_normalized_pcm_sha256(audio_path),
            dataset_revision=EMOLIA_DATASET_REVISION,
            dataset_policy_id=EMOLIA_DATASET_POLICY_ID,
            dataset_license_id=EMOLIA_DATASET_LICENSE_ID,
            source_url=EMOLIA_SOURCE_URL,
        )
        utterance.validate(ontology=ontology)
        utterances.append(utterance)
        if max_samples is not None and len(utterances) >= max_samples:
            break

    if not utterances:
        raise ValueError(f"No valid Emolia rows matching filters found under {root}.")
    write_manifest_jsonl(output_path, utterances, base_dir=root)
    return utterances


__all__ = [
    "EMOLIA_EMO_TAG_MAP",
    "EMOLIA_SCALAR_TO_CANONICAL",
    "build_emolia_manifest_jsonl",
    "map_emolia_record_label",
]
