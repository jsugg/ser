"""Dataset loading and feature extraction helpers for model training."""

import glob
import logging
import multiprocessing as mp
import os
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

from ser._internal.data.adapters.ravdess import build_ravdess_utterances
from ser._internal.data.curation_ledger import load_builtin_curation_ledger
from ser._internal.data.dataset_audit import audit_dataset_recipe
from ser._internal.data.dataset_prepare import (
    prepare_from_registry_entry,
    validate_registered_dataset_integrity,
)
from ser._internal.data.dataset_registry import load_dataset_registry
from ser._internal.data.label_ontology import resolve_label_ontology
from ser._internal.data.manifest import (
    Utterance,
    partition_auxiliary_only_utterances,
)
from ser._internal.data.manifest_jsonl import load_manifest_jsonl
from ser._internal.data.recipe import load_dataset_recipe
from ser._internal.data.test_only_datasets import (
    TEST_ONLY_CORPUS_IDS,
    train_on_test_only_datasets,
)
from ser._internal.features.feature_extractor import (
    _extract_feature_for_settings,
    fast_training_vectors,
)
from ser._internal.utils.feature_version import CURRENT_FEATURE_VERSION
from ser._internal.utils.logger import get_logger
from ser.config import AppConfig, AudioReadConfig, FeatureFlags, reload_settings

logger: logging.Logger = get_logger(__name__)

type FeatureVector = NDArray[np.float64]
type FeatureMatrix = NDArray[np.float64]
type LabelList = list[str]
type DataSplit = tuple[FeatureMatrix, FeatureMatrix, LabelList, LabelList]
type LabeledAudioSample = tuple[str, str]


class CheckedFastData(NamedTuple):
    matrices: DataSplit
    train_sample_ids: list[str]
    test_sample_ids: list[str]


def _resolve_boundary_settings(settings: AppConfig | None) -> AppConfig:
    """Returns explicit settings or reloads a boundary-local settings snapshot."""
    return settings if settings is not None else reload_settings()


def _load_utterances_for_settings(
    settings: AppConfig,
    *,
    allow_prepare: bool = True,
    include_auxiliary_only: bool = False,
) -> list[Utterance] | None:
    """Loads utterances using one explicit settings snapshot.

    Auxiliary-only rows (no primary label, exact ``vad``/``binary_affect`` target) are dropped
    unless ``include_auxiliary_only`` is set; then only rows assigned to ``train`` (manifest split
    unset or ``train``, or the recipe ledger's ``train`` split) are appended after primary rows.
    """
    ontology = resolve_label_ontology(settings)
    dataset_recipe = getattr(settings.dataset, "recipe", None)
    strict_dataset_audit = bool(getattr(settings.dataset, "strict_audit", False))
    if strict_dataset_audit and not isinstance(dataset_recipe, str):
        raise RuntimeError("Strict dataset audit requires an explicit versioned dataset recipe.")

    def _validate_utterances(utterances: list[Utterance]) -> list[Utterance] | None:
        if train_on_test_only_datasets():
            training_rows = utterances
            logger.info(
                "Including %d test-only dataset rows in training (opted in).",
                sum(row.corpus in TEST_ONLY_CORPUS_IDS for row in utterances),
            )
        else:
            training_rows = [row for row in utterances if row.corpus not in TEST_ONLY_CORPUS_IDS]
        if len(training_rows) != len(utterances):
            logger.info(
                "Excluded %d test-only MESD rows from training.",
                len(utterances) - len(training_rows),
            )
        utterances = training_rows
        if not utterances:
            logger.warning("No manifest utterances loaded.")
            return None
        seen: set[str] = set()
        duplicates: set[str] = set()
        for utterance in utterances:
            if utterance.sample_id in seen:
                duplicates.add(utterance.sample_id)
            seen.add(utterance.sample_id)
        if duplicates:
            raise RuntimeError(
                "Duplicate sample_id values across manifests: " + ", ".join(sorted(duplicates))
            )
        from ser._internal.data.dataset_prepare import SUPPORTED_DATASETS

        for utterance in utterances:
            descriptor = SUPPORTED_DATASETS.get(utterance.corpus)
            if descriptor is None:
                continue
            row_policy = (utterance.dataset_policy_id or "").strip()
            row_license = (utterance.dataset_license_id or "").strip()
            if (row_policy and row_policy != descriptor.policy_id) or (
                row_license and row_license != descriptor.license_id
            ):
                raise ValueError(
                    f"Manifest row {utterance.sample_id!r} for corpus {utterance.corpus!r} "
                    f"carries stale policy/licence metadata ({row_policy!r}/{row_license!r}) "
                    f"that conflicts with the current catalog "
                    f"({descriptor.policy_id!r}/{descriptor.license_id!r}). "
                    f"Regenerate the manifest with: "
                    f"ser data download --dataset {utterance.corpus} --skip-download"
                )
        primary_rows, auxiliary_rows = partition_auxiliary_only_utterances(utterances)
        eligible_auxiliary = {
            row.sample_id: row
            for row in auxiliary_rows
            if include_auxiliary_only
            and row.split in {None, "train"}
            and row.native_split in {None, "train"}
        }
        admitted_auxiliary = [replace(row, split="train") for row in eligible_auxiliary.values()]
        if isinstance(dataset_recipe, str):
            recipe = load_dataset_recipe(dataset_recipe)
            report = audit_dataset_recipe(
                utterances,
                recipe=recipe,
                seed=settings.training.random_state,
                strict=strict_dataset_audit,
                curation=load_builtin_curation_ledger(),
            )
            if report.curation_excluded:
                logger.info(
                    "Curation ledger excluded %d row(s): %s",
                    len(report.curation_excluded),
                    "; ".join(
                        f"{item.sample_id} ({item.reason})" for item in report.curation_excluded
                    ),
                )
            by_sample_id = {utterance.sample_id: utterance for utterance in utterances}
            primary_rows = [
                replace(by_sample_id[entry.sample_id], split=entry.split)
                for entry in report.ledger
                if "primary_emotion" in entry.tasks
                and entry.split in {"train", "dev", "test"}
                and by_sample_id[entry.sample_id].label is not None
            ]
            admitted_auxiliary = [
                replace(eligible_auxiliary[entry.sample_id], split="train")
                for entry in report.ledger
                if entry.split == "train"
                and {"vad", "binary_affect"} & set(entry.tasks)
                and entry.sample_id in eligible_auxiliary
            ]
            utterances = primary_rows
            logger.info(
                "Dataset audit passed (recipe=%s@%s recipe_digest=%s ledger_digest=%s counters=%s).",
                report.recipe_id,
                report.recipe_revision,
                report.recipe_digest,
                report.split_ledger_digest,
                report.counters,
            )
            if not utterances:
                logger.warning("Dataset recipe produced zero primary-emotion training rows.")
                return None
        else:
            utterances = primary_rows
        labels = [utterance.label for utterance in utterances if utterance.label is not None]
        if len(set(labels)) < 2:
            logger.warning("At least two emotion classes are required to train the model.")
            return None
        if auxiliary_rows:
            logger.info(
                "AUX_ONLY_ROWS loaded=%d train_eligible=%d included=%s",
                len(auxiliary_rows),
                len(admitted_auxiliary),
                include_auxiliary_only,
            )
        return [*utterances, *admitted_auxiliary] if include_auxiliary_only else utterances

    def _load_manifest_paths(
        manifest_paths: list[Path],
        *,
        base_dirs: Mapping[Path, Path] | None = None,
    ) -> list[Utterance] | None:
        started_at = time.perf_counter()
        logger.info("MANIFEST_LOAD_START manifests=%d", len(manifest_paths))
        utterances: list[Utterance] = []
        for manifest_path in manifest_paths:
            manifest_started_at = time.perf_counter()
            resolved_manifest_path = manifest_path.expanduser()
            base_dir = base_dirs.get(resolved_manifest_path) if base_dirs is not None else None
            manifest_utterances = load_manifest_jsonl(
                resolved_manifest_path,
                ontology=ontology,
                base_dir=base_dir,
            )
            utterances.extend(manifest_utterances)
            logger.info(
                "MANIFEST_LOAD_DONE path=%s rows=%d elapsed=%.1fs",
                resolved_manifest_path,
                len(manifest_utterances),
                time.perf_counter() - manifest_started_at,
            )
        logger.info(
            "MANIFEST_LOAD_DONE total_rows=%d manifests=%d elapsed=%.1fs",
            len(utterances),
            len(manifest_paths),
            time.perf_counter() - started_at,
        )
        return _validate_utterances(utterances)

    if settings.dataset.manifest_paths:
        return _load_manifest_paths(list(settings.dataset.manifest_paths))

    registry = load_dataset_registry(settings=settings)
    if registry:
        logger.info("DATASET_REGISTRY_LOAD datasets=%d", len(registry))
        manifest_paths: list[Path] = []
        base_dirs: dict[Path, Path] = {}
        for entry in registry.values():
            manifest_path = entry.manifest_path.expanduser()
            dataset_root = entry.dataset_root.expanduser()
            validate_registered_dataset_integrity(entry)
            if manifest_path.is_file():
                manifest_paths.append(manifest_path)
                base_dirs[manifest_path] = dataset_root
                continue
            if not allow_prepare:
                raise RuntimeError(
                    f"Registered dataset {entry.dataset_id!r} is missing its manifest at "
                    f"{manifest_path}; run prepare-only with --repair to rebuild it."
                )
            try:
                built_paths = prepare_from_registry_entry(
                    settings=settings,
                    entry=entry,
                    ontology=ontology,
                )
            except Exception as err:
                logger.warning(
                    "Failed to build manifest for registered dataset %s: %s",
                    entry.dataset_id,
                    err,
                )
                continue
            for built_path in built_paths:
                resolved_built_path = built_path.expanduser()
                if not resolved_built_path.is_file():
                    continue
                manifest_paths.append(resolved_built_path)
                base_dirs[resolved_built_path] = dataset_root
        deduped_paths = sorted(set(manifest_paths))
        if not deduped_paths:
            raise RuntimeError(
                "Dataset registry is present but no manifests are ready. "
                "Run `ser data download --dataset <id>` to prepare manifests."
            )
        return _load_manifest_paths(deduped_paths, base_dirs=base_dirs)

    fallback = build_ravdess_utterances(
        dataset_root=settings.dataset.folder,
        dataset_glob_pattern=settings.dataset.glob_pattern,
        emotion_code_map=dict(settings.emotions),
        default_language=settings.default_language,
        ontology=ontology,
        max_failed_file_ratio=settings.data_loader.max_failed_file_ratio,
    )
    return _validate_utterances(fallback) if fallback is not None else None


def load_utterances(
    *,
    settings: AppConfig | None = None,
    allow_prepare: bool = True,
    include_auxiliary_only: bool = False,
) -> list[Utterance] | None:
    """Loads manifest utterances when configured, otherwise defaults to RAVDESS discovery."""
    return _load_utterances_for_settings(
        _resolve_boundary_settings(settings),
        allow_prepare=allow_prepare,
        include_auxiliary_only=include_auxiliary_only,
    )


class ProcessFileResult(NamedTuple):
    """Container for per-file extraction success or failure."""

    sample: tuple[FeatureVector, str] | None
    error: str | None


def _extract_emotion_code(file_name: str) -> str | None:
    """Extracts the RAVDESS emotion code from a dataset filename."""
    parts: list[str] = file_name.split("-")
    return None if len(parts) < 3 else parts[2]


def extract_ravdess_speaker_id_from_path(file_path: str) -> str | None:
    """Extracts actor ID from a RAVDESS-style file path when present."""
    file_name: str = os.path.basename(file_path)
    parts: list[str] = file_name.split("-")
    if len(parts) < 7:
        return None
    speaker_id: str = parts[6].split(".")[0].strip()
    return speaker_id or None


def _resolve_worker_count(max_cores: int, max_workers: int, file_count: int) -> int:
    """Returns a bounded worker count based on configured and runtime limits."""
    if file_count <= 0:
        return 1
    return max(1, min(max_cores, max_workers, file_count))


def process_file(
    file: str,
    observed_emotions: Collection[str],
    emotion_map: dict[str, str],
    *,
    settings: AppConfig | None = None,
    feature_flags: FeatureFlags | None = None,
    audio_read_config: AudioReadConfig | None = None,
) -> ProcessFileResult:
    """Extracts features for a file when its label is in the target emotion set.

    Args:
        file: Path to an audio file.
        observed_emotions: Emotion labels accepted for training.
        emotion_map: Mapping from dataset emotion codes to labels.
        settings: Optional full settings snapshot for direct callers.
        feature_flags: Explicit feature flag snapshot for worker-safe extraction.
        audio_read_config: Explicit audio-read settings for worker-safe extraction.

    Returns:
        A result object containing the extracted `(feature_vector, emotion_label)` or
        an error string for reporting.
    """
    try:
        file_name: str = os.path.basename(file)
        emotion_code: str | None = _extract_emotion_code(file_name)
        if emotion_code is None:
            return ProcessFileResult(
                sample=None,
                error=(
                    f"Skipping file with unexpected name format (missing emotion code): {file_name}"
                ),
            )

        emotion: str | None = emotion_map.get(emotion_code)

        if not emotion or emotion not in observed_emotions:
            return ProcessFileResult(sample=None, error=None)
        if settings is not None:
            feature_flags = settings.feature_flags
            audio_read_config = settings.audio_read
        if feature_flags is None or audio_read_config is None:
            raise ValueError(
                "process_file requires either settings or explicit feature extraction config."
            )
        features: FeatureVector = np.asarray(
            _extract_feature_for_settings(
                file,
                feature_flags=feature_flags,
                audio_read_config=audio_read_config,
            ),
            dtype=np.float64,
        )

        return ProcessFileResult(sample=(features, emotion), error=None)
    except Exception as err:
        return ProcessFileResult(sample=None, error=f"Failed to process file {file}: {err}")


def _load_labeled_audio_paths_for_settings(
    settings: AppConfig,
) -> list[LabeledAudioSample] | None:
    """Loads labeled audio paths using one explicit settings snapshot."""
    utterances = load_utterances(settings=settings)
    if utterances is None:
        return None

    samples: list[LabeledAudioSample] = [
        (str(utterance.audio_path), label)
        for utterance in utterances
        if (label := utterance.label) is not None
    ]
    labels: list[str] = [label for _, label in samples]
    if len(set(labels)) < 2:
        logger.warning("At least two emotion classes are required to train the model.")
        return None
    return samples


def load_labeled_audio_paths(
    *,
    settings: AppConfig | None = None,
) -> list[LabeledAudioSample] | None:
    """Loads dataset file paths paired with labels for backend-driven training.

    Returns:
        A list of ``(audio_path, label)`` tuples or ``None`` if no usable data exists.

    Raises:
        RuntimeError: If filename-format failures exceed configured threshold.
    """
    return _load_labeled_audio_paths_for_settings(_resolve_boundary_settings(settings))


def _load_data_for_settings(
    test_size: float | None = None,
    *,
    settings: AppConfig,
) -> DataSplit | None:
    """Loads dataset splits using one explicit settings snapshot.

    Args:
        test_size: Optional fraction of examples reserved for the test split.

    Returns:
        The `train_test_split` output `(x_train, x_test, y_train, y_test)` when
        data is available; otherwise `None`.
    """
    observed_emotions: set[str] = set(settings.emotions.values())
    resolved_test_size: float = settings.training.test_size if test_size is None else test_size
    if not 0.0 < resolved_test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")

    raw_data: list[ProcessFileResult]
    data_path_pattern: str = settings.dataset.glob_pattern
    files: list[str] = sorted(glob.glob(data_path_pattern))
    if not files:
        logger.warning("No dataset files found for pattern: %s", data_path_pattern)
        return None

    process_fn: partial[ProcessFileResult] = partial(
        process_file,
        observed_emotions=observed_emotions,
        emotion_map=dict(settings.emotions),
        feature_flags=settings.feature_flags,
        audio_read_config=settings.audio_read,
    )
    worker_count: int = _resolve_worker_count(
        max_cores=settings.models.num_cores,
        max_workers=settings.data_loader.max_workers,
        file_count=len(files),
    )

    if worker_count == 1:
        raw_data = [process_fn(file) for file in files]
    else:
        chunk_size: int = max(1, len(files) // (worker_count * 4))
        with mp.Pool(worker_count) as pool:
            raw_data = list(pool.imap_unordered(process_fn, files, chunksize=chunk_size))

    errors: list[str] = [item.error for item in raw_data if item.error is not None]
    if errors:
        logger.warning(
            "Skipped %s/%s files during feature extraction.",
            len(errors),
            len(files),
        )
        for error in errors[:5]:
            logger.warning("%s", error)

    failure_ratio: float = len(errors) / float(len(files))
    if failure_ratio > settings.data_loader.max_failed_file_ratio:
        raise RuntimeError(
            "Aborting data load: "
            f"{failure_ratio * 100.0:.1f}% file failures exceeded configured "
            "limit "
            f"{settings.data_loader.max_failed_file_ratio * 100.0:.1f}%. "
            "You can relax this limit by increasing the SER_MAX_FAILED_FILE_RATIO "
            "environment variable."
        )

    data: list[tuple[FeatureVector, str]] = [
        item.sample for item in raw_data if item.sample is not None
    ]
    if not data:
        logger.warning("No data found or processed.")
        return None

    features: tuple[FeatureVector, ...]
    labels: tuple[str, ...]
    features, labels = zip(*data, strict=False)
    labels_list: list[str] = list(labels)
    unique_labels: set[str] = set(labels_list)
    if len(unique_labels) < 2:
        logger.warning("At least two emotion classes are required to train the model.")
        return None

    stratify_labels: list[str] | None = labels_list if settings.training.stratify_split else None
    split: list[Any | list[Any]]
    try:
        split = train_test_split(
            np.asarray(features, dtype=np.float64),
            labels_list,
            test_size=resolved_test_size,
            random_state=settings.training.random_state,
            stratify=stratify_labels,
        )
    except ValueError as err:
        logger.warning(
            "Stratified split failed (%s). Falling back to non-stratified split.",
            err,
        )
        split = train_test_split(
            np.asarray(features, dtype=np.float64),
            labels_list,
            test_size=resolved_test_size,
            random_state=settings.training.random_state,
            stratify=None,
        )
    x_train: NDArray = np.asarray(split[0], dtype=np.float64)
    x_test: NDArray = np.asarray(split[1], dtype=np.float64)
    y_train: list[str] = [str(label) for label in split[2]]
    y_test: list[str] = [str(label) for label in split[3]]
    return x_train, x_test, y_train, y_test


def load_data(
    test_size: float | None = None,
    *,
    settings: AppConfig | None = None,
) -> DataSplit | None:
    """Loads the configured dataset, extracts features, and splits train/test sets.

    Args:
        test_size: Optional fraction of examples reserved for the test split.

    Returns:
        The `train_test_split` output `(x_train, x_test, y_train, y_test)` when
        data is available; otherwise `None`.
    """
    return _load_data_for_settings(
        test_size,
        settings=_resolve_boundary_settings(settings),
    )


def load_checked_fast_data(
    *,
    utterances: Sequence[Utterance],
    settings: AppConfig,
    handle_sample_failure: Callable[[Utterance, Exception], bool] | None = None,
    feature_version: int = CURRENT_FEATURE_VERSION,
) -> CheckedFastData | None:
    """Extracts fast features from exactly the readiness-checked utterance view."""
    from ser._internal.models.dataset_splitting import split_utterances
    from ser._internal.models.training_readiness import validated_cache_root

    if not utterances:
        return None
    train_utterances, test_utterances, _ = split_utterances(
        samples=list(utterances),
        settings=settings,
        logger=logger,
    )
    cache_dir = validated_cache_root(settings, "fast_features")

    def _extract_partition(
        partition: Sequence[Utterance],
    ) -> tuple[FeatureMatrix, LabelList, list[str]]:
        from ser._internal.models.training_orchestration import (  # noqa: TID251
            record_preparation_progress,
        )

        rows: list[FeatureVector] = []
        labels: LabelList = []
        sample_ids: list[str] = []
        total = len(partition)
        for processed, utterance in enumerate(partition, start=1):
            try:
                features = fast_training_vectors(
                    utterance,
                    feature_version=feature_version,
                    feature_flags=settings.feature_flags,
                    cache_dir=cache_dir,
                )
            except Exception as error:
                if handle_sample_failure is not None and handle_sample_failure(utterance, error):
                    record_preparation_progress(
                        processed=processed,
                        total=total,
                        sample_id=utterance.sample_id,
                    )
                    continue
                raise
            if features.ndim != 2 or features.size <= 0 or not np.all(np.isfinite(features)):
                raise ValueError(
                    f"Fast feature contract failed for sample {utterance.sample_id!r}."
                )
            rows.append(features)
            labels.extend([utterance.require_label()] * len(features))
            sample_ids.extend([utterance.sample_id] * len(features))
            record_preparation_progress(
                processed=processed,
                total=total,
                sample_id=utterance.sample_id,
            )
        if not rows:
            raise RuntimeError("Fast checked preparation produced an empty split partition.")
        return np.vstack(rows).astype(np.float64, copy=False), labels, sample_ids

    x_train, y_train, train_ids = _extract_partition(train_utterances)
    x_test, y_test, test_ids = _extract_partition(test_utterances)
    if len(set(y_train)) < 2:
        raise RuntimeError("Fast checked preparation left fewer than two training classes.")
    return CheckedFastData((x_train, x_test, y_train, y_test), train_ids, test_ids)
