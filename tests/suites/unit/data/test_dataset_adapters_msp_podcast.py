"""Tests for MSP-Podcast dataset adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from ser._internal.data.adapters.msp_podcast import (
    MSP_PODCAST_CORPUS_ID,
    MSP_PODCAST_DATASET_LICENSE_ID,
    MSP_PODCAST_DATASET_POLICY_ID,
    build_msp_podcast_utterances,
)
from ser._internal.data.manifest import Utterance, VadTarget
from ser._internal.data.ontology import LabelOntology


def _ontology() -> LabelOntology:
    return LabelOntology(
        ontology_id="default_v1",
        allowed_labels=frozenset({"happy", "sad"}),
    )


def test_build_msp_podcast_utterances_parses_csv_and_metadata(tmp_path: Path) -> None:
    """MSP adapter should parse label CSV and emit enriched utterances."""
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(
        "FileName,EmoClass,Split_Set,Speaker,Start,Duration\n"
        "a.wav,2,Train,spk1,0.5,1.0\n"
        "b.wav,1,Test,spk2,1.0,1.5\n",
        encoding="utf-8",
    )

    utterances = build_msp_podcast_utterances(
        dataset_root=tmp_path,
        labels_csv_path=labels_csv,
        audio_base_dir=tmp_path,
        ontology=_ontology(),
        default_language="en",
        max_failed_file_ratio=0.5,
    )

    assert utterances is not None
    assert len(utterances) == 2
    assert {item.corpus for item in utterances} == {MSP_PODCAST_CORPUS_ID}
    assert {item.dataset_policy_id for item in utterances} == {MSP_PODCAST_DATASET_POLICY_ID}
    assert {item.dataset_license_id for item in utterances} == {MSP_PODCAST_DATASET_LICENSE_ID}


def _build_from_csv(tmp_path: Path, content: str) -> list[Utterance]:
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(content, encoding="utf-8")
    utterances = build_msp_podcast_utterances(
        dataset_root=tmp_path,
        labels_csv_path=labels_csv,
        audio_base_dir=tmp_path,
        ontology=_ontology(),
        default_language="en",
        max_failed_file_ratio=0.5,
    )
    assert utterances is not None
    return utterances


def test_build_msp_podcast_utterances_maps_vad_ratings_to_unit_range(tmp_path: Path) -> None:
    """MSP 1..7 VAD ratings should map linearly onto ``[-1, 1]``."""
    utterances = _build_from_csv(
        tmp_path,
        "FileName,EmoClass,EmoVal,EmoAct,EmoDom\na.wav,2,7.0,4.0,1.0\nb.wav,1,4.0,4.0,4.0\n",
    )

    assert utterances[0].vad == VadTarget(valence=1.0, arousal=0.0, dominance=-1.0)
    assert utterances[1].vad == VadTarget(valence=0.0, arousal=0.0, dominance=0.0)


def test_build_msp_podcast_utterances_parses_lowercase_vad_columns(tmp_path: Path) -> None:
    """Lowercase VAD column names should also be accepted."""
    utterances = _build_from_csv(
        tmp_path,
        "FileName,EmoClass,valence,arousal,dominance\na.wav,2,1.0,7.0,4.0\nb.wav,1,4.0,4.0,4.0\n",
    )

    assert utterances[0].vad == VadTarget(valence=-1.0, arousal=1.0, dominance=0.0)


@pytest.mark.parametrize(
    ("header", "values"),
    [
        ("EmoVal,EmoAct", "4.0,4.0"),
        ("EmoVal,EmoAct,EmoDom", "4.0,4.0,"),
        ("EmoVal,EmoAct,EmoDom", "0.5,4.0,4.0"),
        ("EmoVal,EmoAct,EmoDom", "4.0,7.5,4.0"),
        ("EmoVal,EmoAct,EmoDom", "4.0,4.0,nan"),
    ],
)
def test_build_msp_podcast_utterances_drops_missing_or_invalid_vad(
    tmp_path: Path,
    header: str,
    values: str,
) -> None:
    """Missing or invalid VAD ratings should yield ``vad=None`` but keep the row."""
    utterances = _build_from_csv(
        tmp_path,
        f"FileName,EmoClass,{header}\na.wav,2,{values}\nb.wav,1,{values}\n",
    )

    assert [item.label for item in utterances] == ["happy", "sad"]
    assert all(item.vad is None for item in utterances)


def test_build_msp_podcast_utterances_without_vad_columns_has_no_vad(tmp_path: Path) -> None:
    """Categorical-only CSVs should remain backward compatible."""
    utterances = _build_from_csv(tmp_path, "FileName,EmoClass\na.wav,2\nb.wav,1\n")

    assert all(item.vad is None for item in utterances)


def test_build_msp_podcast_utterances_single_letter_test_splits_and_vad_only(
    tmp_path: Path,
) -> None:
    """Adapter maps single-letter EmoClass, Test1/2/3 splits, and optional O/X VAD-only rows."""
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(
        "FileName,EmoClass,Split_Set,EmoVal,EmoAct,EmoDom\n"
        "a.wav,H,Test1,7.0,4.0,4.0\n"
        "b.wav,S,Test2,1.0,4.0,4.0\n"
        "c.wav,O,Test3,4.0,5.5,2.5\n"
        "d.wav,X,Train,5.5,4.0,4.0\n"
        "e.wav,X,Train,,,\n",
        encoding="utf-8",
    )
    utterances = build_msp_podcast_utterances(
        dataset_root=tmp_path,
        labels_csv_path=labels_csv,
        audio_base_dir=tmp_path,
        ontology=_ontology(),
        default_language="en",
        max_failed_file_ratio=0.5,
        include_vad_only=True,
    )
    assert utterances is not None
    assert len(utterances) == 4
    by_name = {u.audio_path.name: u for u in utterances}
    assert by_name["a.wav"].label == "happy" and by_name["a.wav"].split == "test"
    assert by_name["b.wav"].label == "sad" and by_name["b.wav"].split == "test"
    assert by_name["c.wav"].label is None and by_name["c.wav"].schema_version == 2
    assert by_name["c.wav"].raw_label == "other" and by_name["c.wav"].split == "test"
    assert by_name["d.wav"].label is None and by_name["d.wav"].raw_label == "no_agreement"
