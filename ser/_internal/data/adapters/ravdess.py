"""RAVDESS adapter for building manifest-compatible utterances."""

from __future__ import annotations

import errno
import glob
import os
import stat
from collections.abc import Mapping
from pathlib import Path

from ser._internal.data.curation_ledger import (
    CurationLedger,
    CurationLedgerError,
    git_blob_sha1,
    git_tree_sha1,
    stamp_manifest_provenance,
    write_curated_manifest,
)
from ser._internal.data.manifest import Utterance
from ser._internal.data.ontology import LabelOntology, remap_label
from ser._internal.utils.logger import get_logger

logger = get_logger(__name__)

RAVDESS_CORPUS_ID = "ravdess"
RAVDESS_DATASET_POLICY_ID = "noncommercial"
RAVDESS_DATASET_LICENSE_ID = "cc-by-nc-sa-4.0"
RAVDESS_SOURCE_URL = "https://zenodo.org/records/1188976"
RAVDESS_AUDIO_TREE_SHA1 = "54bfa7692eee656451c78063922e01633728d552"
RAVDESS_DATASET_REVISION = (
    f"10.5281/zenodo.1188976:Audio_Speech_Actors_01-24={RAVDESS_AUDIO_TREE_SHA1}"
)


def _extract_emotion_code(file_name: str) -> str | None:
    parts = file_name.split("-")
    return None if len(parts) < 3 else parts[2]


def _extract_speaker_id(file_name: str) -> str | None:
    parts = file_name.split("-")
    if len(parts) < 7:
        return None
    speaker_id = parts[6].split(".")[0].strip()
    return speaker_id or None


def build_ravdess_utterances(
    *,
    dataset_root: Path,
    dataset_glob_pattern: str,
    emotion_code_map: Mapping[str, str],
    default_language: str,
    ontology: LabelOntology,
    max_failed_file_ratio: float,
) -> list[Utterance] | None:
    """Builds utterances from a RAVDESS-style dataset folder layout.

    Args:
        dataset_root: Root folder used to create stable sample_id values.
        dataset_glob_pattern: Glob used to discover audio files.
        emotion_code_map: Mapping from RAVDESS emotion code to canonical label.
        default_language: Language tag for created utterances.
        ontology: Canonical label ontology.
        max_failed_file_ratio: Maximum fraction of filename parse failures.

    Returns:
        A list of utterances or ``None`` when no usable samples exist.

    Raises:
        RuntimeError: When parse failures exceed the configured threshold.
    """
    files = sorted(glob.glob(dataset_glob_pattern))
    if not files:
        logger.warning("No dataset files found for pattern: %s", dataset_glob_pattern)
        return None

    utterances: list[Utterance] = []
    parse_errors: list[str] = []
    root = dataset_root.expanduser()
    for file_path in files:
        file_name = os.path.basename(file_path)
        emotion_code = _extract_emotion_code(file_name)
        if emotion_code is None:
            parse_errors.append(
                "Skipping file with unexpected name format " f"(missing emotion code): {file_name}"
            )
            continue
        mapped_label = remap_label(
            raw_label=emotion_code,
            mapping=emotion_code_map,
            ontology=ontology,
        )
        if mapped_label is None:
            continue

        audio_path = Path(file_path).expanduser()
        speaker_raw = _extract_speaker_id(file_name)
        speaker_id = f"{RAVDESS_CORPUS_ID}:{speaker_raw}" if speaker_raw is not None else None
        try:
            rel = audio_path.relative_to(root)
            sample_id = f"{RAVDESS_CORPUS_ID}:{rel.as_posix()}"
        except Exception:
            sample_id = f"{RAVDESS_CORPUS_ID}:{audio_path.name}"
        utterances.append(
            Utterance(
                schema_version=1,
                sample_id=sample_id,
                corpus=RAVDESS_CORPUS_ID,
                audio_path=audio_path,
                label=mapped_label,
                raw_label=emotion_code,
                speaker_id=speaker_id,
                language=default_language,
                split=None,
                dataset_policy_id=RAVDESS_DATASET_POLICY_ID,
                dataset_license_id=RAVDESS_DATASET_LICENSE_ID,
                source_url=RAVDESS_SOURCE_URL,
            )
        )

    if parse_errors:
        logger.warning(
            "Skipped %s/%s files while resolving labels.",
            len(parse_errors),
            len(files),
        )
        for error in parse_errors[:5]:
            logger.warning("%s", error)

    failure_ratio = float(len(parse_errors)) / float(len(files))
    if failure_ratio > max_failed_file_ratio:
        raise RuntimeError(
            "Aborting data load: "
            f"{failure_ratio * 100.0:.1f}% file failures exceeded configured "
            "limit "
            f"{max_failed_file_ratio * 100.0:.1f}%."
        )
    if not utterances:
        logger.warning("No labeled audio samples matched configured emotions.")
        return None
    labels = [utterance.label for utterance in utterances]
    if len(set(labels)) < 2:
        logger.warning("At least two emotion classes are required to train the model.")
        return None
    return utterances


def _verified_ravdess_revision(
    dataset_root: Path, dataset_glob_pattern: str, *, required: bool
) -> str | None:
    """Returns the pinned revision when the audio tree matches the Zenodo speech archive.

    When ``required``, a mismatch raises instead.
    """
    root = dataset_root.expanduser()
    unreadable: OSError | None = None
    try:
        tree: str | None = git_tree_sha1(
            {
                Path(path).relative_to(root).as_posix(): _regular_file_blob_sha1(Path(path))
                for path in glob.glob(dataset_glob_pattern)
            }
        )
    except ValueError:
        tree = None
    except OSError as error:
        tree, unreadable = None, error
    if tree == RAVDESS_AUDIO_TREE_SHA1:
        return RAVDESS_DATASET_REVISION
    if unreadable is None:
        mismatch = f"RAVDESS audio tree {tree} under {root} does not match"
    else:
        mismatch = (
            f"RAVDESS audio tree under {root} could not be read ({unreadable}) and does not match"
        )
    mismatch = f"{mismatch} Zenodo record 1188976 ({RAVDESS_AUDIO_TREE_SHA1})"
    if required:
        raise CurationLedgerError(
            f"{mismatch}, so the curation ledger cannot be applied; no manifest was written. "
            "Restore the Audio_Speech_Actors_01-24 WAV files (remove added ones, restore "
            "missing or changed ones) and rerun the build, or download a fresh copy with "
            "`ser data download --dataset ravdess --dataset-root <new directory>`; "
            f"downloading again into {root} may reuse the existing extraction and leave "
            "these files unchanged."
        ) from unreadable
    logger.warning("%s; dataset_revision is left unset.", mismatch)
    return None


def _regular_file_blob_sha1(path: Path) -> bytes:
    mode = path.stat().st_mode
    if stat.S_ISDIR(mode):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
    if not stat.S_ISREG(mode):
        raise OSError(f"Not a regular file: '{path}'")
    return git_blob_sha1(path)


def build_ravdess_manifest_jsonl(
    *,
    dataset_root: Path,
    dataset_glob_pattern: str,
    emotion_code_map: Mapping[str, str],
    default_language: str,
    ontology: LabelOntology,
    max_failed_file_ratio: float,
    output_path: Path,
    curation_ledger: CurationLedger | None = None,
) -> list[Utterance] | None:
    """Builds utterances with content hashes and verified revision, then writes them.

    With a curation ledger the curated rows go to ``output_path`` and the source rows to
    its ``.source.jsonl`` sibling; a tree that is not the pinned release then fails
    before anything is written.
    """

    utterances = build_ravdess_utterances(
        dataset_root=dataset_root,
        dataset_glob_pattern=dataset_glob_pattern,
        emotion_code_map=emotion_code_map,
        default_language=default_language,
        ontology=ontology,
        max_failed_file_ratio=max_failed_file_ratio,
    )
    if utterances is None:
        if curation_ledger is not None and glob.glob(dataset_glob_pattern):
            _verified_ravdess_revision(dataset_root, dataset_glob_pattern, required=True)
        return None
    revision = _verified_ravdess_revision(
        dataset_root, dataset_glob_pattern, required=curation_ledger is not None
    )
    stamped = stamp_manifest_provenance(utterances, dataset_revision=revision)
    return write_curated_manifest(
        stamped,
        output_path=output_path,
        base_dir=dataset_root,
        curation_ledger=curation_ledger,
    )
