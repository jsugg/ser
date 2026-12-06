"""Auto-generated-label dataset strategies."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ser._internal.data.adapters.basis_global_emotions import (
    build_basis_global_emotions_manifest_jsonl,
)
from ser._internal.data.adapters.emolia import build_emolia_manifest_jsonl
from ser._internal.data.adapters.emouerj import build_emouerj_manifest_jsonl
from ser._internal.data.adapters.emovome import build_emovome_manifest_jsonl
from ser._internal.data.adapters.meld import build_meld_manifest_jsonl
from ser._internal.data.adapters.mesd import build_mesd_manifest_jsonl
from ser._internal.data.adapters.public_csv_datasets import (
    build_asvp_esd_manifest_jsonl,
    build_att_hack_manifest_jsonl,
    build_cafe_manifest_jsonl,
    build_coraa_ser_manifest_jsonl,
    build_emodb_2_manifest_jsonl,
    build_emov_db_manifest_jsonl,
    build_escorpus_pe_manifest_jsonl,
    build_jl_corpus_manifest_jsonl,
    build_oreau_french_esd_manifest_jsonl,
    build_pavoque_manifest_jsonl,
    build_spanish_meacorpus_2023_manifest_jsonl,
)
from ser._internal.data.ontology import LabelOntology
from ser._internal.data.public_dataset_downloads import (
    DEFAULT_LABELS_FILE_NAME,
    AutoDownloadArtifacts,
    prepare_asvp_esd_from_zenodo,
    prepare_att_hack_from_openslr,
    prepare_cafe_from_zenodo,
    prepare_coraa_ser_from_google_drive,
    prepare_emodb_2_from_zenodo,
    prepare_emouerj_from_zenodo,
    prepare_emov_db_from_openslr,
    prepare_escorpus_pe_from_zenodo,
    prepare_jl_corpus_from_kaggle,
    prepare_mesd_from_mendeley,
    prepare_oreau_french_esd_from_zenodo,
    prepare_pavoque_from_github_release,
    prepare_spanish_meacorpus_2023_from_zenodo,
)
from ser._internal.utils.logger import get_logger
from ser.config import AppConfig

from .base import PreparedManifestResult

if TYPE_CHECKING:
    from ser._internal.data.dataset_prepare import DatasetDescriptor
    from ser._internal.data.manifest import Utterance

logger = get_logger(__name__)

type _DownloadPreparer = Callable[..., AutoDownloadArtifacts]
type _CsvManifestBuilder = Callable[..., list[Utterance] | None]


def _resolve_generated_labels_and_audio_defaults(
    *,
    dataset_label: str,
    dataset_root: Path,
    labels_csv_path: Path | None,
    audio_base_dir: Path | None,
) -> tuple[Path, Path]:
    resolved_labels_csv_path = labels_csv_path
    if resolved_labels_csv_path is None:
        generated_labels_path = dataset_root / DEFAULT_LABELS_FILE_NAME
        if generated_labels_path.is_file():
            resolved_labels_csv_path = generated_labels_path
    if resolved_labels_csv_path is None:
        raise ValueError(
            f"{dataset_label} manifest build requires labels CSV. "
            "Provide --labels-csv-path, or run `ser data download --dataset <dataset-id>` "
            "to generate dataset_root/labels.csv first."
        )
    resolved_audio_base_dir = audio_base_dir if audio_base_dir is not None else dataset_root
    return resolved_labels_csv_path, resolved_audio_base_dir


class _AutoCsvLabelsDatasetStrategy:
    """Base strategy for datasets that auto-generate labels.csv during download."""

    supports_source_overrides = False

    def __init__(
        self,
        *,
        dataset_label: str,
        download_preparer: _DownloadPreparer,
        manifest_builder: _CsvManifestBuilder,
    ) -> None:
        self._dataset_label = dataset_label
        self._download_preparer = download_preparer
        self._manifest_builder = manifest_builder

    def download(
        self,
        *,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        source_repo_id: str | None,
        source_revision: str | None,
    ) -> tuple[str | None, str | None]:
        del descriptor, source_repo_id, source_revision
        artifacts = self._download_preparer(dataset_root=dataset_root)
        logger.info(
            "%s prepared at %s (files_seen=%s labels_written=%s labels=%s source_manifest=%s)",
            self._dataset_label,
            artifacts.dataset_root,
            artifacts.files_seen,
            artifacts.labels_written,
            artifacts.labels_csv_path,
            artifacts.source_manifest_path,
        )
        return (None, None)

    def prepare_manifest(
        self,
        *,
        settings: AppConfig,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        ontology: LabelOntology,
        manifest_path: Path,
        language: str,
        labels_csv_path: Path | None,
        audio_base_dir: Path | None,
        options: dict[str, str],
    ) -> PreparedManifestResult:
        del descriptor
        resolved_labels_csv_path, resolved_audio_base_dir = (
            _resolve_generated_labels_and_audio_defaults(
                dataset_label=self._dataset_label,
                dataset_root=dataset_root,
                labels_csv_path=labels_csv_path,
                audio_base_dir=audio_base_dir,
            )
        )
        options["labels_csv_path"] = str(resolved_labels_csv_path)
        options["audio_base_dir"] = str(resolved_audio_base_dir)
        utterances = self._manifest_builder(
            dataset_root=dataset_root,
            labels_csv_path=resolved_labels_csv_path,
            audio_base_dir=resolved_audio_base_dir,
            ontology=ontology,
            default_language=language,
            max_failed_file_ratio=settings.data_loader.max_failed_file_ratio,
            output_path=manifest_path,
        )
        if utterances is None:
            return PreparedManifestResult(manifest_paths=(), options=options)
        return PreparedManifestResult(manifest_paths=(manifest_path,), options=options)


class Emodb2DatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for EmoDB 2.0 dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="EmoDB 2.0",
            download_preparer=prepare_emodb_2_from_zenodo,
            manifest_builder=build_emodb_2_manifest_jsonl,
        )


class EscorpusPeDatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for ESCorpus-PE dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="ESCorpus-PE",
            download_preparer=prepare_escorpus_pe_from_zenodo,
            manifest_builder=build_escorpus_pe_manifest_jsonl,
        )


class MesdDatasetStrategy:
    """Strategy for MESD dataset operations."""

    supports_source_overrides = False

    def download(
        self,
        *,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        source_repo_id: str | None,
        source_revision: str | None,
    ) -> tuple[str | None, str | None]:
        artifacts = prepare_mesd_from_mendeley(dataset_root=dataset_root)
        logger.info(
            "MESD source prepared (wav_files=%d human_labels=%d source_manifest=%s)",
            artifacts.files_seen,
            artifacts.labels_written,
            artifacts.source_manifest_path,
        )
        return (None, None)

    def prepare_manifest(
        self,
        *,
        settings: AppConfig,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        ontology: LabelOntology,
        manifest_path: Path,
        language: str,
        labels_csv_path: Path | None,
        audio_base_dir: Path | None,
        options: dict[str, str],
    ) -> PreparedManifestResult:
        if labels_csv_path is not None or audio_base_dir is not None:
            raise ValueError("MESD does not accept external labels or audio paths.")
        rows = build_mesd_manifest_jsonl(
            dataset_root=dataset_root, ontology=ontology, output_path=manifest_path
        )
        logger.info(
            "Prepared %d MESD test rows; see mesd-dispositions.csv for exclusions.", len(rows)
        )
        return PreparedManifestResult(manifest_paths=(manifest_path,), options=options)


class OreauFrenchEsdDatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for Oreau French ESD dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="Oreau French ESD",
            download_preparer=prepare_oreau_french_esd_from_zenodo,
            manifest_builder=build_oreau_french_esd_manifest_jsonl,
        )


class JlCorpusDatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for JL-Corpus dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="JL-Corpus",
            download_preparer=prepare_jl_corpus_from_kaggle,
            manifest_builder=build_jl_corpus_manifest_jsonl,
        )


class CafeDatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for CaFE dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="CaFE",
            download_preparer=prepare_cafe_from_zenodo,
            manifest_builder=build_cafe_manifest_jsonl,
        )


class AsvpEsdDatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for ASVP-ESD dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="ASVP-ESD",
            download_preparer=prepare_asvp_esd_from_zenodo,
            manifest_builder=build_asvp_esd_manifest_jsonl,
        )


class EmovDbDatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for EmoV-DB dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="EmoV-DB",
            download_preparer=prepare_emov_db_from_openslr,
            manifest_builder=build_emov_db_manifest_jsonl,
        )


class PavoqueDatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for PAVOQUE dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="PAVOQUE",
            download_preparer=prepare_pavoque_from_github_release,
            manifest_builder=build_pavoque_manifest_jsonl,
        )


class AttHackDatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for Att-HACK dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="Att-HACK",
            download_preparer=prepare_att_hack_from_openslr,
            manifest_builder=build_att_hack_manifest_jsonl,
        )


class CoraaSerDatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for CORAA SER dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="CORAA SER",
            download_preparer=prepare_coraa_ser_from_google_drive,
            manifest_builder=build_coraa_ser_manifest_jsonl,
        )


class SpanishMeacorpus2023DatasetStrategy(_AutoCsvLabelsDatasetStrategy):
    """Strategy for Spanish MEACorpus 2023 dataset operations."""

    def __init__(self) -> None:
        super().__init__(
            dataset_label="Spanish MEACorpus 2023",
            download_preparer=prepare_spanish_meacorpus_2023_from_zenodo,
            manifest_builder=build_spanish_meacorpus_2023_manifest_jsonl,
        )


class EmoUerjDatasetStrategy:
    """Strategy for Brazilian Portuguese emoUERJ dataset operations."""

    supports_source_overrides = False

    def download(
        self,
        *,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        source_repo_id: str | None,
        source_revision: str | None,
    ) -> tuple[str | None, str | None]:
        del descriptor, source_repo_id, source_revision
        artifacts = prepare_emouerj_from_zenodo(dataset_root=dataset_root)
        logger.info(
            "emoUERJ source prepared (wav_files=%d source_manifest=%s)",
            artifacts.files_seen,
            artifacts.source_manifest_path,
        )
        return (None, None)

    def prepare_manifest(
        self,
        *,
        settings: AppConfig,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        ontology: LabelOntology,
        manifest_path: Path,
        language: str,
        labels_csv_path: Path | None,
        audio_base_dir: Path | None,
        options: dict[str, str],
    ) -> PreparedManifestResult:
        del settings, descriptor, labels_csv_path, audio_base_dir
        rows = build_emouerj_manifest_jsonl(
            dataset_root=dataset_root,
            ontology=ontology,
            output_path=manifest_path,
            default_language="pt-BR",
        )
        logger.info("Prepared %d emoUERJ rows.", len(rows))
        return PreparedManifestResult(manifest_paths=(manifest_path,), options=options)


class BasisGlobalEmotionsDatasetStrategy:
    """Strategy for Basis Global Emotions (EN / ES / PT-BR / multilingual)."""

    supports_source_overrides = True

    def download(
        self,
        *,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        source_repo_id: str | None,
        source_revision: str | None,
    ) -> tuple[str | None, str | None]:
        del descriptor, dataset_root
        raise RuntimeError(
            "Basis Global Emotions is manually gated on Hugging Face. "
            "Request access at https://huggingface.co/datasets/basis-ai/basis-global-emotions, "
            "download the desired locale parquet shards (e.g. en-*, es-*, pt-BR) into "
            "--dataset-root, and re-run with --skip-download."
        )

    def prepare_manifest(
        self,
        *,
        settings: AppConfig,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        ontology: LabelOntology,
        manifest_path: Path,
        language: str,
        labels_csv_path: Path | None,
        audio_base_dir: Path | None,
        options: dict[str, str],
    ) -> PreparedManifestResult:
        del settings, descriptor
        rows = build_basis_global_emotions_manifest_jsonl(
            dataset_root=dataset_root,
            ontology=ontology,
            output_path=manifest_path,
            labels_csv_path=labels_csv_path,
            audio_base_dir=audio_base_dir,
            default_language=language or "und",
        )
        logger.info("Prepared %d Basis Global Emotions rows.", len(rows))
        return PreparedManifestResult(manifest_paths=(manifest_path,), options=options)


class MeldDatasetStrategy:
    """Strategy for MELD conversational English emotion dataset."""

    supports_source_overrides = False

    def download(
        self,
        *,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        source_repo_id: str | None,
        source_revision: str | None,
    ) -> tuple[str | None, str | None]:
        del descriptor, dataset_root, source_repo_id, source_revision
        raise RuntimeError(
            "MELD requires manual download from https://affective-meld.github.io/ "
            "(extract WAV audio from MELD.Raw into --dataset-root with train/dev/test CSVs) "
            "and re-running with --skip-download."
        )

    def prepare_manifest(
        self,
        *,
        settings: AppConfig,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        ontology: LabelOntology,
        manifest_path: Path,
        language: str,
        labels_csv_path: Path | None,
        audio_base_dir: Path | None,
        options: dict[str, str],
    ) -> PreparedManifestResult:
        del settings, descriptor
        rows = build_meld_manifest_jsonl(
            dataset_root=dataset_root,
            ontology=ontology,
            output_path=manifest_path,
            labels_csv_path=labels_csv_path,
            audio_base_dir=audio_base_dir,
            default_language=language or "en",
        )
        logger.info("Prepared %d MELD rows.", len(rows))
        return PreparedManifestResult(manifest_paths=(manifest_path,), options=options)


class EmovomeDatasetStrategy:
    """Strategy for EMOVOME natural Spanish voice-message emotion dataset."""

    supports_source_overrides = False

    def download(
        self,
        *,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        source_repo_id: str | None,
        source_revision: str | None,
    ) -> tuple[str | None, str | None]:
        del descriptor, dataset_root, source_repo_id, source_revision
        raise RuntimeError(
            "EMOVOME raw audio requires institutional access via "
            "https://zenodo.org/records/10694370. Extract the archive into --dataset-root "
            "and re-run with --skip-download."
        )

    def prepare_manifest(
        self,
        *,
        settings: AppConfig,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        ontology: LabelOntology,
        manifest_path: Path,
        language: str,
        labels_csv_path: Path | None,
        audio_base_dir: Path | None,
        options: dict[str, str],
    ) -> PreparedManifestResult:
        del settings, descriptor
        rows = build_emovome_manifest_jsonl(
            dataset_root=dataset_root,
            ontology=ontology,
            output_path=manifest_path,
            labels_csv_path=labels_csv_path,
            audio_base_dir=audio_base_dir,
            default_language="es",
        )
        logger.info("Prepared %d EMOVOME rows.", len(rows))
        return PreparedManifestResult(manifest_paths=(manifest_path,), options=options)


class EmoliaDatasetStrategy:
    """Strategy for Emolia (VoiceNet/emolia & laion/Emolia, ungated CC BY 4.0 WebDataset)."""

    supports_source_overrides = True

    def download(
        self,
        *,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        source_repo_id: str | None,
        source_revision: str | None,
    ) -> tuple[str | None, str | None]:
        del descriptor, source_repo_id, source_revision
        raise RuntimeError(
            "Emolia is a ~1.6 TB sharded WebDataset on Hugging Face "
            "(https://huggingface.co/datasets/VoiceNet/emolia, ungated CC BY 4.0). "
            f"Download the desired .tar shard(s) into {dataset_root} and re-run with "
            "`--skip-download` to extract and filter EN/ES clips into a manifest."
        )

    def prepare_manifest(
        self,
        *,
        settings: AppConfig,
        descriptor: DatasetDescriptor,
        dataset_root: Path,
        ontology: LabelOntology,
        manifest_path: Path,
        language: str,
        labels_csv_path: Path | None,
        audio_base_dir: Path | None,
        options: dict[str, str],
    ) -> PreparedManifestResult:
        del settings, descriptor, language, labels_csv_path, audio_base_dir
        import os

        raw_langs = os.getenv("SER_EMOLIA_LANGUAGES", "en,es").strip()
        languages = tuple(item.strip().lower() for item in raw_langs.split(",") if item.strip())
        min_dnsmos = float(os.getenv("SER_EMOLIA_MIN_DNSMOS", "2.5"))
        min_score = float(os.getenv("SER_EMOLIA_MIN_SCORE", "0.55"))
        min_margin = float(os.getenv("SER_EMOLIA_MIN_MARGIN", "0.10"))
        raw_max = os.getenv("SER_EMOLIA_MAX_SAMPLES", "").strip()
        max_samples = int(raw_max) if raw_max else None
        rows = build_emolia_manifest_jsonl(
            dataset_root=dataset_root,
            ontology=ontology,
            output_path=manifest_path,
            languages=languages or ("en", "es"),
            min_dnsmos=min_dnsmos,
            min_score=min_score,
            min_margin=min_margin,
            max_samples=max_samples,
        )
        logger.info("Prepared %d Emolia pseudo-labelled training rows.", len(rows))
        return PreparedManifestResult(manifest_paths=(manifest_path,), options=options)


__all__ = [
    "AsvpEsdDatasetStrategy",
    "AttHackDatasetStrategy",
    "BasisGlobalEmotionsDatasetStrategy",
    "CafeDatasetStrategy",
    "CoraaSerDatasetStrategy",
    "EmoUerjDatasetStrategy",
    "Emodb2DatasetStrategy",
    "EmoliaDatasetStrategy",
    "EmovDbDatasetStrategy",
    "EmovomeDatasetStrategy",
    "EscorpusPeDatasetStrategy",
    "JlCorpusDatasetStrategy",
    "MeldDatasetStrategy",
    "MesdDatasetStrategy",
    "OreauFrenchEsdDatasetStrategy",
    "PavoqueDatasetStrategy",
    "SpanishMeacorpus2023DatasetStrategy",
]
