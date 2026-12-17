"""MSP-Podcast adapter for building manifest-compatible utterances."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from ser._internal.data.manifest import SplitName, Utterance, VadTarget
from ser._internal.data.manifest_jsonl import write_manifest_jsonl
from ser._internal.data.ontology import LabelOntology, remap_label
from ser._internal.utils.logger import get_logger

logger = get_logger(__name__)

MSP_PODCAST_CORPUS_ID = "msp-podcast"
MSP_PODCAST_DATASET_POLICY_ID = "academic_only"
MSP_PODCAST_DATASET_LICENSE_ID = "msp-academic-license"
MSP_PODCAST_SOURCE_URL = "https://lab-msp.com/MSP/MSP-Podcast.html"


_EMO_CLASS_MAP: dict[str, str] = {
    # Categorical mapping used by MSP-Podcast challenge baselines and official single-letter codes.
    "0": "angry",
    "1": "sad",
    "2": "happy",
    "3": "surprised",
    "4": "fearful",
    "5": "disgust",
    "6": "contempt",
    "7": "neutral",
    "A": "angry",
    "S": "sad",
    "H": "happy",
    "U": "surprised",
    "F": "fearful",
    "D": "disgust",
    "C": "contempt",
    "N": "neutral",
    "O": "other",
    "X": "no_agreement",
}


def _normalize_split(value: str | None) -> SplitName | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized in {"train", "training"}:
        return "train"
    if normalized in {"dev", "valid", "validation", "development"}:
        return "dev"
    if normalized in {"test", "test1", "test2", "test3", "evaluation", "eval"}:
        return "test"
    return None


def _read_optional_float(row: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        raw = row.get(key)
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                continue
            try:
                return float(text)
            except ValueError:
                continue
    return None


_MSP_VAD_MIN = 1.0
_MSP_VAD_MAX = 7.0
_MSP_VAD_MIDPOINT = 4.0
_MSP_VAD_HALF_RANGE = 3.0


def _parse_msp_vad(row: dict[str, Any]) -> VadTarget | None:
    """Parses optional 1..7 MSP-Podcast VAD ratings into a ``[-1, 1]`` target.

    Missing, non-finite, or out-of-range ratings yield ``None`` so categorical-only
    rows are still emitted.
    """
    valence = _read_optional_float(row, "EmoVal", "valence", "Valence")
    arousal = _read_optional_float(row, "EmoAct", "arousal", "Arousal", "EmoAro")
    dominance = _read_optional_float(row, "EmoDom", "dominance", "Dominance")
    if valence is None or arousal is None or dominance is None:
        return None
    ratings = (valence, arousal, dominance)
    if not all(
        math.isfinite(rating) and _MSP_VAD_MIN <= rating <= _MSP_VAD_MAX for rating in ratings
    ):
        return None
    target = VadTarget(
        valence=(valence - _MSP_VAD_MIDPOINT) / _MSP_VAD_HALF_RANGE,
        arousal=(arousal - _MSP_VAD_MIDPOINT) / _MSP_VAD_HALF_RANGE,
        dominance=(dominance - _MSP_VAD_MIDPOINT) / _MSP_VAD_HALF_RANGE,
    )
    target.validate()
    return target


def _build_sample_id(
    *,
    file_name: str,
    start_seconds: float | None,
    duration_seconds: float | None,
) -> str:
    normalized = file_name.replace("\\", "/")
    base = f"{MSP_PODCAST_CORPUS_ID}:{normalized}"
    if start_seconds is None or duration_seconds is None:
        return base
    return f"{base}@{start_seconds:.3f}+{duration_seconds:.3f}"


def build_msp_podcast_utterances(
    *,
    dataset_root: Path,
    labels_csv_path: Path,
    audio_base_dir: Path | None,
    ontology: LabelOntology,
    default_language: str,
    max_failed_file_ratio: float,
    include_vad_only: bool = False,
) -> list[Utterance] | None:
    """Builds utterances from MSP-Podcast categorical label CSV.

    The adapter is intentionally permissive about field names to support common
    MSP-Podcast releases.

    Required columns (typical):
      - FileName
      - EmoClass
      - Split_Set (optional)

    Optional columns:
      - Speaker / Speaker_ID
      - Language
      - Start/End or Start/Duration
      - EmoVal/EmoAct/EmoDom (1..7 VAD ratings, mapped to ``[-1, 1]``)
    """

    if not labels_csv_path.is_file():
        logger.warning("MSP-Podcast labels CSV not found: %s", labels_csv_path)
        return None

    base_dir = audio_base_dir if audio_base_dir is not None else dataset_root
    utterances: list[Utterance] = []
    parse_errors: list[str] = []
    with labels_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            file_name = (row.get("FileName") or row.get("filename") or "").strip()
            if not file_name:
                parse_errors.append(f"Row {index}: missing FileName")
                continue
            raw_class = (row.get("EmoClass") or row.get("emotion") or "").strip()
            if not raw_class:
                parse_errors.append(f"Row {index}: missing EmoClass for {file_name}")
                continue
            mapped_raw = _EMO_CLASS_MAP.get(raw_class, raw_class)
            if mapped_raw == raw_class and len(raw_class) == 1:
                mapped_raw = _EMO_CLASS_MAP.get(raw_class.upper(), raw_class)
            mapped_label = remap_label(
                raw_label=mapped_raw,
                mapping={
                    "anger": "angry",
                    "angry": "angry",
                    "sad": "sad",
                    "sadness": "sad",
                    "happy": "happy",
                    "happiness": "happy",
                    "surprise": "surprised",
                    "surprised": "surprised",
                    "fear": "fearful",
                    "fearful": "fearful",
                    "disgust": "disgust",
                    "neutral": "neutral",
                    "contempt": "contempt",
                },
                ontology=ontology,
            )
            vad = _parse_msp_vad(row)
            if mapped_label is None and not (include_vad_only and vad is not None):
                continue

            split = _normalize_split(row.get("Split_Set") or row.get("split"))
            start_seconds = _read_optional_float(
                row,
                "start_seconds",
                "Start",
                "start",
                "start_time",
                "StartTime",
            )
            duration_seconds = _read_optional_float(
                row,
                "duration_seconds",
                "Duration",
                "duration",
            )
            end_seconds = _read_optional_float(
                row,
                "end_seconds",
                "End",
                "end",
                "end_time",
                "EndTime",
            )
            if duration_seconds is None and start_seconds is not None and end_seconds is not None:
                duration = end_seconds - start_seconds
                duration_seconds = duration if duration > 0.0 else None

            language = (
                row.get("Language") or row.get("language") or ""
            ).strip() or default_language
            speaker_raw = (
                row.get("Speaker") or row.get("Speaker_ID") or row.get("speaker") or ""
            ).strip()
            speaker_id = f"{MSP_PODCAST_CORPUS_ID}:{speaker_raw}" if speaker_raw else None
            audio_path = (base_dir / file_name).expanduser()
            sample_id = _build_sample_id(
                file_name=file_name,
                start_seconds=start_seconds,
                duration_seconds=duration_seconds,
            )
            utterances.append(
                Utterance(
                    schema_version=2 if mapped_label is None else 1,
                    sample_id=sample_id,
                    corpus=MSP_PODCAST_CORPUS_ID,
                    audio_path=audio_path,
                    label=mapped_label,
                    raw_label=mapped_raw,
                    speaker_id=speaker_id,
                    language=language,
                    split=split,
                    start_seconds=start_seconds,
                    duration_seconds=duration_seconds,
                    dataset_policy_id=MSP_PODCAST_DATASET_POLICY_ID,
                    dataset_license_id=MSP_PODCAST_DATASET_LICENSE_ID,
                    source_url=MSP_PODCAST_SOURCE_URL,
                    vad=vad,
                )
            )

    if parse_errors:
        logger.warning(
            "Skipped %s rows while parsing MSP-Podcast labels.",
            len(parse_errors),
        )
        for error in parse_errors[:5]:
            logger.warning("%s", error)

    total_rows = len(utterances) + len(parse_errors)
    if total_rows > 0:
        failure_ratio = float(len(parse_errors)) / float(total_rows)
        if failure_ratio > max_failed_file_ratio:
            raise RuntimeError(
                "Aborting data load: "
                f"{failure_ratio * 100.0:.1f}% label-row failures exceeded configured "
                "limit "
                f"{max_failed_file_ratio * 100.0:.1f}%."
            )

    if not utterances:
        logger.warning("No labeled audio samples matched configured emotions.")
        return None
    labels = [utterance.label for utterance in utterances if utterance.label is not None]
    if len(set(labels)) < 2 and not (
        include_vad_only and any(u.vad is not None for u in utterances)
    ):
        logger.warning("At least two emotion classes are required to train the model.")
        return None
    return utterances


def build_msp_podcast_manifest_jsonl(
    *,
    dataset_root: Path,
    labels_csv_path: Path,
    audio_base_dir: Path | None,
    ontology: LabelOntology,
    default_language: str,
    max_failed_file_ratio: float,
    output_path: Path,
    include_vad_only: bool = False,
) -> list[Utterance] | None:
    """Builds utterances and persists an MSP-Podcast JSONL manifest."""

    utterances = build_msp_podcast_utterances(
        dataset_root=dataset_root,
        labels_csv_path=labels_csv_path,
        audio_base_dir=audio_base_dir,
        ontology=ontology,
        default_language=default_language,
        max_failed_file_ratio=max_failed_file_ratio,
        include_vad_only=include_vad_only,
    )
    if utterances is None:
        return None
    write_manifest_jsonl(output_path, utterances, base_dir=dataset_root)
    return utterances
