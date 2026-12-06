"""Shared manifest builder for declarative CSV-labeled datasets."""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ser._internal.data.catalog.public_datasets import CsvManifestSpec
from ser._internal.data.manifest import (
    MANIFEST_SCHEMA_VERSION,
    SplitName,
    TargetAnnotation,
    Utterance,
    VadTarget,
)
from ser._internal.data.manifest_jsonl import write_manifest_jsonl
from ser._internal.data.ontology import LabelOntology, remap_label
from ser._internal.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class CsvAuxiliaryTargets:
    """Exact non-categorical targets one CSV row carries from its source.

    ``primary_label_allowed=False`` keeps auxiliary targets out of the primary ontology.
    """

    vad: VadTarget | None = None
    binary_affect: str | None = None
    primary_label_allowed: bool = True
    source: str | None = None


type CsvAuxiliaryTargetResolver = Callable[[str, str], CsvAuxiliaryTargets]
"""Maps ``(file_name, lower-cased raw label)`` to the row's exact auxiliary targets."""

_NO_AUXILIARY_TARGETS = CsvAuxiliaryTargets()


def _auxiliary_annotations(targets: CsvAuxiliaryTargets) -> tuple[TargetAnnotation, ...]:
    if targets.source is None:
        return ()
    annotations: list[TargetAnnotation] = []
    if targets.vad is not None:
        annotations.append(TargetAnnotation("vad", targets.source))
    if targets.binary_affect is not None:
        annotations.append(TargetAnnotation("binary_affect", targets.source))
    return tuple(annotations)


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
    if normalized in {"test", "evaluation", "eval"}:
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


def _build_sample_id(
    *,
    corpus_id: str,
    file_name: str,
    start_seconds: float | None,
    duration_seconds: float | None,
) -> str:
    normalized = file_name.replace("\\", "/")
    base = f"{corpus_id}:{normalized}"
    if start_seconds is None or duration_seconds is None:
        return base
    return f"{base}@{start_seconds:.3f}+{duration_seconds:.3f}"


def _build_csv_labeled_utterances(
    *,
    dataset_root: Path,
    labels_csv_path: Path,
    audio_base_dir: Path | None,
    ontology: LabelOntology,
    default_language: str,
    max_failed_file_ratio: float,
    spec: CsvManifestSpec,
    resolve_auxiliary_targets: CsvAuxiliaryTargetResolver | None = None,
) -> list[Utterance] | None:
    if not labels_csv_path.is_file():
        logger.warning("%s labels CSV not found: %s", spec.corpus_id, labels_csv_path)
        return None

    base_dir = audio_base_dir if audio_base_dir is not None else dataset_root
    utterances: list[Utterance] = []
    parse_errors: list[str] = []

    with labels_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            file_name = (
                row.get("FileName")
                or row.get("filename")
                or row.get("file")
                or row.get("path")
                or ""
            ).strip()
            if not file_name:
                parse_errors.append(f"Row {index}: missing FileName")
                continue
            raw_label = (
                row.get("emotion")
                or row.get("EmoClass")
                or row.get("label")
                or row.get("class")
                or ""
            ).strip()
            normalized_raw = raw_label.lower()
            auxiliary = (
                resolve_auxiliary_targets(file_name, normalized_raw)
                if resolve_auxiliary_targets is not None
                else _NO_AUXILIARY_TARGETS
            )
            has_auxiliary = auxiliary.vad is not None or auxiliary.binary_affect is not None
            if not raw_label and not has_auxiliary:
                parse_errors.append(f"Row {index}: missing emotion for {file_name}")
                continue
            mapped_raw = spec.label_mapping.get(normalized_raw, normalized_raw)
            mapped_label = (
                remap_label(raw_label=mapped_raw, mapping=None, ontology=ontology)
                if auxiliary.primary_label_allowed
                else None
            )
            if mapped_label is None and not has_auxiliary:
                continue

            split = _normalize_split(
                row.get("Split_Set")
                or row.get("split")
                or row.get("subset")
                or row.get("partition")
            )
            if split is None and has_auxiliary and mapped_label is None:
                split = "train"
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
                row.get("Language") or row.get("language") or row.get("lang") or ""
            ).strip() or default_language
            speaker_raw = (
                row.get("Speaker")
                or row.get("Speaker_ID")
                or row.get("speaker")
                or row.get("actor")
                or ""
            ).strip()
            speaker_id = f"{spec.corpus_id}:{speaker_raw}" if speaker_raw else None
            sample_id = _build_sample_id(
                corpus_id=spec.corpus_id,
                file_name=file_name,
                start_seconds=start_seconds,
                duration_seconds=duration_seconds,
            )
            utterances.append(
                Utterance(
                    schema_version=MANIFEST_SCHEMA_VERSION if has_auxiliary else 1,
                    sample_id=sample_id,
                    corpus=spec.corpus_id,
                    audio_path=(base_dir / file_name).expanduser(),
                    label=mapped_label,
                    raw_label=(raw_label or None) if auxiliary.vad is None else None,
                    vad=auxiliary.vad,
                    binary_affect=auxiliary.binary_affect,
                    annotations=_auxiliary_annotations(auxiliary),
                    speaker_id=speaker_id,
                    language=language,
                    split=split,
                    start_seconds=start_seconds,
                    duration_seconds=duration_seconds,
                    dataset_policy_id=spec.dataset_policy_id,
                    dataset_license_id=spec.dataset_license_id,
                    source_url=spec.source_url,
                )
            )

    if parse_errors:
        logger.warning(
            "Skipped %s rows while parsing %s labels.",
            len(parse_errors),
            spec.corpus_id,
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
    labels = {utterance.label for utterance in utterances if utterance.label is not None}
    has_auxiliary_rows = any(
        utterance.vad is not None or utterance.binary_affect is not None for utterance in utterances
    )
    if len(labels) < 2 and not has_auxiliary_rows:
        logger.warning("At least two emotion classes are required to train the model.")
        return None
    return utterances


def build_csv_labeled_manifest_jsonl(
    *,
    dataset_root: Path,
    labels_csv_path: Path,
    audio_base_dir: Path | None,
    ontology: LabelOntology,
    default_language: str,
    max_failed_file_ratio: float,
    output_path: Path,
    spec: CsvManifestSpec,
    resolve_auxiliary_targets: CsvAuxiliaryTargetResolver | None = None,
) -> list[Utterance] | None:
    """Build utterances and persist a JSONL manifest for a CSV-labeled dataset."""

    utterances = _build_csv_labeled_utterances(
        dataset_root=dataset_root,
        labels_csv_path=labels_csv_path,
        audio_base_dir=audio_base_dir,
        ontology=ontology,
        default_language=default_language,
        max_failed_file_ratio=max_failed_file_ratio,
        spec=spec,
        resolve_auxiliary_targets=resolve_auxiliary_targets,
    )
    if utterances is None:
        return None
    write_manifest_jsonl(output_path, utterances, base_dir=dataset_root)
    return utterances
