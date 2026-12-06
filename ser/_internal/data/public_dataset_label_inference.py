"""Dataset-specific label inference helpers for public SER corpora."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ser._internal.data.catalog.public_datasets import MESD_MANIFEST_SPEC
from ser._internal.data.manifest import VadTarget

_TOKEN_LABEL_MAP: dict[str, str] = {
    "anger": "angry",
    "angry": "angry",
    "enojado": "angry",
    "enojo": "angry",
    "ira": "angry",
    "rabia": "angry",
    "furieux": "angry",
    "colere": "angry",
    "sad": "sad",
    "sadness": "sad",
    "triste": "sad",
    "tristeza": "sad",
    "happy": "happy",
    "happiness": "happy",
    "feliz": "happy",
    "alegre": "happy",
    "alegria": "happy",
    "joie": "happy",
    "fear": "fearful",
    "fearful": "fearful",
    "anxious": "fearful",
    "anxiety": "fearful",
    "miedo": "fearful",
    "temor": "fearful",
    "peur": "fearful",
    "disgust": "disgust",
    "disgusted": "disgust",
    "asco": "disgust",
    "degout": "disgust",
    "surprise": "surprised",
    "surprised": "surprised",
    "sorpresa": "surprised",
    "neutral": "neutral",
    "neutro": "neutral",
    "neutre": "neutral",
    "calm": "neutral",
    "calme": "neutral",
    "boredom": "neutral",
    "sleepy": "neutral",
    "sleepiness": "neutral",
    "amused": "happy",
    "tristesse": "sad",
    "contempt": "contempt",
    "desprecio": "contempt",
    "mepris": "contempt",
}

_MESD_NAME = re.compile(
    r"(Anger|Disgust|Fear|Happiness|Neutral|Sadness)_([FMC])_([AB])_(?:(L[12])_)?(.+)"
)

_ESCORPUS_PE_VAD_PATTERN = re.compile(r"-(\d{2})-(\d{2})-(\d{2})$")
_ESCORPUS_PE_MIN_RATING = 1
_ESCORPUS_PE_MAX_RATING = 5

type BinaryAffect = Literal["neutral", "non_neutral"]
_CORAA_BINARY_AFFECT: dict[str, BinaryAffect] = {
    "neutral": "neutral",
    "non_neutral_female": "non_neutral",
    "non_neutral_male": "non_neutral",
}
_CORAA_SOURCE_LABEL = re.compile(
    r"_(non[-_]?neutral(?:[-_]?(?:female|male))?|neutral)(?:_[0-9]+)?$"
)


def infer_label_from_path_tokens(path: Path) -> str | None:
    """Infers one canonical label from filename/parent-folder token hints."""
    joined = " ".join([path.stem.lower(), *[part.lower() for part in path.parent.parts if part]])
    tokens = [token for token in re.split(r"[^a-z0-9]+", joined) if token]
    for token in tokens:
        mapped = _TOKEN_LABEL_MAP.get(token)
        if mapped is not None:
            return mapped
    return None


def parse_escorpus_pe_vad(path: Path) -> VadTarget | None:
    """Parses the exact filename-encoded ESCorpus-PE ``-VV-AA-DD`` ratings as a ``VadTarget``.

    Ratings are integers on the corpus' 1..5 scale, mapped linearly to ``[-1, 1]`` via
    ``(rating - 3) / 2``. Returns ``None`` when the suffix is absent or any rating is out of range;
    no categorical emotion is derived.
    """
    match = _ESCORPUS_PE_VAD_PATTERN.search(path.stem)
    if match is None:
        return None
    ratings = [int(token) for token in match.groups()]
    if any(not _ESCORPUS_PE_MIN_RATING <= rating <= _ESCORPUS_PE_MAX_RATING for rating in ratings):
        return None
    valence, arousal, dominance = ((rating - 3) / 2.0 for rating in ratings)
    target = VadTarget(valence=valence, arousal=arousal, dominance=dominance)
    target.validate()
    return target


def has_escorpus_pe_vad_suffix(path: Path) -> bool:
    """True when the filename carries the ESCorpus-PE ``-VV-AA-DD`` rating suffix."""
    return _ESCORPUS_PE_VAD_PATTERN.search(path.stem) is not None


def coraa_ser_binary_affect(raw_label: str) -> BinaryAffect | None:
    """Maps an exact CORAA-SER source label to ``neutral`` / ``non_neutral``; else ``None``."""
    return _CORAA_BINARY_AFFECT.get(raw_label.strip().lower().replace("-", "_"))


def infer_escorpus_pe_label(path: Path) -> str | None:
    """Infers ESCorpus-PE labels from VAD suffixes using a conservative heuristic."""
    match = _ESCORPUS_PE_VAD_PATTERN.search(path.stem)
    if match is None:
        return infer_label_from_path_tokens(path)
    valence_str, arousal_str, dominance_str = match.groups()
    valence = int(valence_str)
    arousal = int(arousal_str)
    dominance = int(dominance_str)
    if valence >= 4 and arousal >= 4:
        return "happy"
    if valence <= 2 and arousal >= 4:
        return "angry" if dominance >= 3 else "fearful"
    if valence <= 2 and arousal <= 2:
        return "sad"
    if arousal >= 4 and valence == 3:
        return "surprised"
    if valence <= 2 and arousal == 3:
        return "disgust"
    return "neutral"


@dataclass(frozen=True)
class MesdFilename:
    """Source metadata encoded in a MESD v5 WAV filename."""

    emotion: str
    voice_type: str
    reduction_level: str | None

    @property
    def label(self) -> str:
        return MESD_MANIFEST_SPEC.label_mapping[self.emotion.lower()]


def parse_mesd_filename(path: Path) -> MesdFilename | None:
    """Parses the documented human and naturalness-reduced filename formats."""
    match = _MESD_NAME.fullmatch(path.stem) if path.suffix == ".wav" else None
    if match is None:
        return None
    emotion, voice_type, corpus, reduction_level, word = match.groups()
    if not all(token.isalpha() and token.islower() for token in word.split("_")):
        return None
    if reduction_level is not None and (voice_type, corpus) != ("F", "B"):
        return None
    return MesdFilename(emotion, voice_type, reduction_level)


def infer_mesd_label(path: Path) -> str | None:
    """Returns an exact categorical label for a human MESD clip only."""
    parsed = parse_mesd_filename(path)
    return parsed.label if parsed is not None and parsed.reduction_level is None else None


def infer_att_hack_label(path: Path) -> str | None:
    """Infers one ATT-HACK label from known keyword tokens."""
    joined = " ".join([path.stem.lower(), *[part.lower() for part in path.parent.parts if part]])
    tokens = [token for token in re.split(r"[^a-z0-9]+", joined) if token]
    known_labels = {"friendly", "distant", "dominant", "seductive"}
    for token in tokens:
        if token in known_labels:
            return token
    return None


def infer_coraa_ser_label(path: Path) -> str | None:
    """Reads the source label at the end of a CORAA-SER training filename."""
    match = _CORAA_SOURCE_LABEL.search(path.stem.lower())
    if match is None:
        return None
    return {
        "neutral": "neutral",
        "nonneutralfemale": "non_neutral_female",
        "nonneutralmale": "non_neutral_male",
    }.get(match[1].replace("-", "").replace("_", ""))


__all__ = [
    "BinaryAffect",
    "coraa_ser_binary_affect",
    "has_escorpus_pe_vad_suffix",
    "infer_att_hack_label",
    "infer_coraa_ser_label",
    "infer_escorpus_pe_label",
    "infer_label_from_path_tokens",
    "infer_mesd_label",
    "parse_escorpus_pe_vad",
]
