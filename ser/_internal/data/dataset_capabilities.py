"""Dataset capability catalog for pipeline-planning workflows."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DatasetCapabilityProfile:
    """Static capability profile for one supported dataset."""

    dataset_id: str
    summary: str
    modalities: tuple[str, ...]
    label_schema: str
    has_label_mapping: bool
    supervised_ser_candidate: bool
    ssl_candidate: bool
    multimodal_candidate: bool
    mergeable_with_emotion_ontology: bool
    recommended_uses: tuple[str, ...]
    notes: tuple[str, ...]


_PROFILES: dict[str, DatasetCapabilityProfile] = {
    "ravdess": DatasetCapabilityProfile(
        dataset_id="ravdess",
        summary="North American acted emotional speech (24 actors).",
        modalities=("audio",),
        label_schema="emotion_8_class",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_corpus_emotion_merge",
            "ssl_pretraining",
        ),
        notes=("Acted speech; no transcript channel in current pipeline.",),
    ),
    "crema-d": DatasetCapabilityProfile(
        dataset_id="crema-d",
        summary="Acted emotional speech with canonical emotion categories.",
        modalities=("audio",),
        label_schema="emotion_6_class",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_corpus_emotion_merge",
            "ssl_pretraining",
        ),
        notes=("Acted speech; no transcript channel in current pipeline.",),
    ),
    "msp-podcast": DatasetCapabilityProfile(
        dataset_id="msp-podcast",
        summary="Conversational segments with challenge-style categorical emotion labels.",
        modalities=("audio", "label_csv"),
        label_schema="emotion_8_class",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_corpus_emotion_merge",
            "ssl_pretraining",
        ),
        notes=("Academic-license constraints apply.",),
    ),
    "emodb-2.0": DatasetCapabilityProfile(
        dataset_id="emodb-2.0",
        summary="German emotional speech corpus with provided metadata labels.",
        modalities=("audio", "metadata_csv"),
        label_schema="emotion_mapped_to_canonical",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_lingual_emotion_transfer",
            "ssl_pretraining",
        ),
        notes=("Label mapping normalizes boredom into neutral.",),
    ),
    "escorpus-pe": DatasetCapabilityProfile(
        dataset_id="escorpus-pe",
        summary="Peruvian Spanish speech corpus with filename-encoded VAD dimensions.",
        modalities=("audio", "dimensional_annotations"),
        label_schema="vad_only",
        has_label_mapping=False,
        supervised_ser_candidate=False,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=False,
        recommended_uses=(
            "ssl_pretraining",
            "domain_adaptation",
            "representation_learning",
        ),
        notes=(
            "The source provides only VAD; SER's legacy categorical labels are heuristic proxies.",
            "The authors restrict use to research purposes despite the Zenodo CC BY 4.0 tag.",
        ),
    ),
    "mesd": DatasetCapabilityProfile(
        dataset_id="mesd",
        summary="Mexican Spanish emotional speech dataset.",
        modalities=("audio", "metadata"),
        label_schema="emotion_mapped_to_canonical",
        has_label_mapping=True,
        supervised_ser_candidate=False,
        ssl_candidate=False,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=("test_only",),
        notes=("Human clips only; F/M/C voice type is not speaker identity.",),
    ),
    "oreau-french-esd": DatasetCapabilityProfile(
        dataset_id="oreau-french-esd",
        summary="French expressive speech dataset distributed as multi-part RAR.",
        modalities=("audio",),
        label_schema="emotion_inferred_from_paths",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_lingual_emotion_transfer",
            "ssl_pretraining",
        ),
        notes=("Requires external RAR extraction backend in runtime environment.",),
    ),
    "jl-corpus": DatasetCapabilityProfile(
        dataset_id="jl-corpus",
        summary="English emotional speech corpus with anxious label variant.",
        modalities=("audio",),
        label_schema="emotion_mapped_to_canonical",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_corpus_emotion_merge",
            "ssl_pretraining",
        ),
        notes=(
            "Primary source is Kaggle; automation falls back to Hugging Face rows API when Kaggle credentials are unavailable.",
        ),
    ),
    "cafe": DatasetCapabilityProfile(
        dataset_id="cafe",
        summary="Canadian French emotional speech corpus (CaFE).",
        modalities=("audio",),
        label_schema="emotion_mapped_to_canonical",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_lingual_emotion_transfer",
            "ssl_pretraining",
        ),
        notes=("Noncommercial license constraints apply.",),
    ),
    "asvp-esd": DatasetCapabilityProfile(
        dataset_id="asvp-esd",
        summary=(
            "Multilingual emotional speech dataset packaged on Zenodo "
            "(Chinese, English, French, Russian/Other; no dedicated Spanish code)."
        ),
        modalities=("audio",),
        label_schema="emotion_inferred_from_paths",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_lingual_emotion_transfer",
            "ssl_pretraining",
        ),
        notes=("Label extraction is filename/path-driven in current automation.",),
    ),
    "emov-db": DatasetCapabilityProfile(
        dataset_id="emov-db",
        summary="OpenSLR SLR115 emotional voice database.",
        modalities=("audio",),
        label_schema="emotion_mapped_to_canonical",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_corpus_emotion_merge",
            "ssl_pretraining",
        ),
        notes=("Noncommercial license constraints apply.",),
    ),
    "pavoque": DatasetCapabilityProfile(
        dataset_id="pavoque",
        summary="PAVOQUE expressive corpus from GitHub release assets.",
        modalities=("audio", "timing_metadata"),
        label_schema="emotion_mapped_to_canonical",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_corpus_emotion_merge",
            "ssl_pretraining",
        ),
        notes=("Current pipeline uses filename-driven labels; YAML segmentation is pending.",),
    ),
    "att-hack": DatasetCapabilityProfile(
        dataset_id="att-hack",
        summary="French social-attitude corpus (friendly/distant/dominant/seductive).",
        modalities=("audio", "text"),
        label_schema="social_attitude_classes",
        has_label_mapping=True,
        supervised_ser_candidate=False,
        ssl_candidate=True,
        multimodal_candidate=True,
        mergeable_with_emotion_ontology=False,
        recommended_uses=(
            "ssl_pretraining",
            "paralinguistic_style_modeling",
            "audio_text_representation_learning",
        ),
        notes=("Labels are not canonical SER emotions; suitable for auxiliary tasks and SSL.",),
    ),
    "coraa-ser": DatasetCapabilityProfile(
        dataset_id="coraa-ser",
        summary="Brazilian Portuguese challenge corpus with neutral/non-neutral labels.",
        modalities=("audio",),
        label_schema="binary_plus_gender_non_neutral",
        has_label_mapping=True,
        supervised_ser_candidate=False,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=False,
        recommended_uses=(
            "ssl_pretraining",
            "binary_affect_detection",
            "domain_adaptation",
        ),
        notes=("Labels are challenge-specific; not canonical emotion classes.",),
    ),
    "spanish-meacorpus-2023": DatasetCapabilityProfile(
        dataset_id="spanish-meacorpus-2023",
        summary="Spanish multimodal emotion metadata corpus from YouTube.",
        modalities=("audio", "text", "metadata"),
        label_schema="emotion_mapped_to_canonical",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=True,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "audio_text_emotion_fusion",
            "ssl_pretraining",
        ),
        notes=(
            "Zenodo v2 (18606423) omits the YouTube IDs and time bounds in v1 (18246241); "
            "the upstream rehydration script works with neither CSV alone. Neither version "
            "supplies speaker IDs, and v1 video IDs overlap across the published train/test split.",
            "The authors' CC BY-NC 4.0 terms apply to annotations, transcriptions and metadata, "
            "not YouTube audio.",
        ),
    ),
    "biic-podcast": DatasetCapabilityProfile(
        dataset_id="biic-podcast",
        summary="BIIC podcast corpus with access and labeling workflow managed externally.",
        modalities=("audio", "external_labels"),
        label_schema="externally_managed",
        has_label_mapping=False,
        supervised_ser_candidate=False,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=False,
        recommended_uses=("ssl_pretraining", "domain_adaptation"),
        notes=("Manual access and custom label pipeline are required.",),
    ),
    "emouerj": DatasetCapabilityProfile(
        dataset_id="emouerj",
        summary="Brazilian Portuguese acted emotional speech corpus (8 actors, 377 clips, CC BY 4.0).",
        modalities=("audio",),
        label_schema="emotion_4_class",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_lingual_emotion_transfer",
            "ssl_pretraining",
        ),
        notes=(
            "Per-clip speaker IDs (m01-m04, w01-w04) encoded in filenames.",
            "Covers 4 classes: happy, angry, sad, neutral.",
        ),
    ),
    "basis-global-emotions": DatasetCapabilityProfile(
        dataset_id="basis-global-emotions",
        summary=(
            "Multilingual steered emotional speech corpus (108 locales including EN, "
            "9 Spanish locales, pt-BR, and pt-PT; cross-locale speaker IDs)."
        ),
        modalities=("audio", "metadata"),
        label_schema="emotion_8_class_plus_styles",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_lingual_emotion_transfer",
            "cross_corpus_emotion_merge",
        ),
        notes=(
            "Manually gated on Hugging Face under basis-data-license-1.0 (permissive for trained models).",
            "Group splits by cross-locale speaker_id; filter delivery styles outside the 8-class ontology.",
        ),
    ),
    "meld": DatasetCapabilityProfile(
        dataset_id="meld",
        summary="Natural conversational English multi-party dialogue emotion corpus (~13k utterances).",
        modalities=("audio", "text", "metadata"),
        label_schema="emotion_7_class",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=True,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_corpus_emotion_merge",
            "audio_text_emotion_fusion",
        ),
        notes=(
            "Includes official train/dev/test splits, speaker names, dialogue IDs, and transcripts.",
        ),
    ),
    "emovome": DatasetCapabilityProfile(
        dataset_id="emovome",
        summary="Natural Spanish WhatsApp voice-message emotion corpus (100 speakers, 7 expert emotions).",
        modalities=("audio", "metadata"),
        label_schema="emotion_7_class",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=False,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_lingual_emotion_transfer",
            "domain_adaptation",
        ),
        notes=("Raw audio requires academic-only institutional agreement via Zenodo 10694370.",),
    ),
    "emolia": DatasetCapabilityProfile(
        dataset_id="emolia",
        summary=(
            "Ungated CC BY 4.0 natural in-the-wild multilingual emotional speech "
            "(VoiceNet/emolia & laion/Emolia; EN, ES, DE, FR, ZH; WebDataset FLAC + JSON)."
        ),
        modalities=("audio", "text", "metadata"),
        label_schema="emotion_8_class_plus_scalars",
        has_label_mapping=True,
        supervised_ser_candidate=True,
        ssl_candidate=True,
        multimodal_candidate=True,
        mergeable_with_emotion_ontology=True,
        recommended_uses=(
            "supervised_ser_training",
            "cross_lingual_emotion_transfer",
            "domain_adaptation",
            "ssl_pretraining",
        ),
        notes=(
            "Ungated direct download from Hugging Face (CC BY 4.0); filter selected "
            "WebDataset shards by language (e.g. es, en), DNSMOS, and emotion score confidence.",
            "PSEUDO-LABELLED: emotion labels come from MOSS-Audio-8B-Instruct / LAION EmoNet "
            "model scores; pinned to split='train' only and never valid as a benchmark test set.",
        ),
    ),
}


def resolve_dataset_capability_profile(dataset_id: str) -> DatasetCapabilityProfile:
    """Resolves one static capability profile for a supported dataset id."""

    profile = _PROFILES.get(dataset_id)
    if profile is None:
        raise ValueError(f"No capability profile registered for dataset {dataset_id!r}.")
    return profile


def list_dataset_capability_profiles() -> tuple[DatasetCapabilityProfile, ...]:
    """Returns all capability profiles ordered by dataset id."""

    return tuple(_PROFILES[key] for key in sorted(_PROFILES))
