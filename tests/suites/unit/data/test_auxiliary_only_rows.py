"""Exact auxiliary targets for ESCorpus-PE / CORAA-SER and train-only loader admission."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import ser._internal.data.data_loader as dl
import ser.config as config
from ser._internal.data.adapters.public_csv_datasets import (
    build_coraa_ser_manifest_jsonl,
    build_escorpus_pe_manifest_jsonl,
)
from ser._internal.data.manifest import (
    VadTarget,
    is_auxiliary_only_utterance,
    partition_auxiliary_only_utterances,
)
from ser._internal.data.manifest_jsonl import load_manifest_jsonl
from ser._internal.data.ontology import LabelOntology
from ser._internal.data.public_dataset_label_inference import (
    coraa_ser_binary_affect,
    infer_escorpus_pe_label,
    parse_escorpus_pe_vad,
)
from ser.config import AppConfig

_EIGHT = frozenset({"neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"})


def _ontology() -> LabelOntology:
    return LabelOntology(ontology_id="canonical_eight", allowed_labels=_EIGHT)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Audio7_36-05-05-04.wav", VadTarget(1.0, 1.0, 0.5)),
        ("Audio7_36-01-03-02.wav", VadTarget(-1.0, 0.0, -0.5)),
        ("Audio7_36-03-03-03.wav", VadTarget(0.0, 0.0, 0.0)),
    ],
)
def test_escorpus_pe_vad_is_exact_linear_map_of_filename_ratings(
    name: str, expected: VadTarget
) -> None:
    assert parse_escorpus_pe_vad(Path(name)) == expected


@pytest.mark.parametrize("name", ["speaker_angry.wav", "Audio7_36-06-03-03.wav", "x-00-01-01.wav"])
def test_escorpus_pe_vad_rejects_missing_or_out_of_range_ratings(name: str) -> None:
    assert parse_escorpus_pe_vad(Path(name)) is None


def test_coraa_binary_affect_maps_exact_source_labels_only() -> None:
    assert coraa_ser_binary_affect("neutral") == "neutral"
    assert coraa_ser_binary_affect("non-neutral-female") == "non_neutral"
    assert coraa_ser_binary_affect("Non_Neutral_Male") == "non_neutral"
    assert coraa_ser_binary_affect("happy") is None


def test_escorpus_pe_manifest_emits_vad_only_rows_without_categorical_labels(
    tmp_path: Path,
) -> None:
    files = ["Audio7_36-05-05-04.wav", "Audio7_40-01-01-03.wav", "Audio7_41-07-01-03.wav"]
    rows = [f"raw/escorpus-pe/{name},{infer_escorpus_pe_label(Path(name))}" for name in files]
    rows.append("raw/escorpus-pe/Audio8_12-02-05-04.wav,")
    rows.append("raw/escorpus-pe/legacy_angry_take.wav,angry")
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text("FileName,emotion\n" + "\n".join(rows) + "\n", encoding="utf-8")
    output = tmp_path / "manifest.jsonl"

    utterances = build_escorpus_pe_manifest_jsonl(
        dataset_root=tmp_path,
        labels_csv_path=labels_csv,
        audio_base_dir=tmp_path,
        ontology=_ontology(),
        default_language="es",
        max_failed_file_ratio=0.5,
        output_path=output,
    )

    assert utterances is not None
    by_name = {Path(item.sample_id.split(":", 1)[1]).name: item for item in utterances}
    # Out-of-range ratings yield no target and never fall back to the heuristic CSV label.
    assert set(by_name) == {
        "Audio7_36-05-05-04.wav",
        "Audio7_40-01-01-03.wav",
        "Audio8_12-02-05-04.wav",
        "legacy_angry_take.wav",
    }
    happy_vad = by_name["Audio7_36-05-05-04.wav"]
    assert happy_vad.label is None and happy_vad.raw_label is None
    assert happy_vad.vad == VadTarget(1.0, 1.0, 0.5)
    assert [(a.target, a.source) for a in happy_vad.annotations] == [
        ("vad", "escorpus-pe:filename_vad")
    ]
    assert by_name["Audio7_40-01-01-03.wav"].vad == VadTarget(-1.0, -1.0, 0.0)
    assert by_name["Audio8_12-02-05-04.wav"].vad == VadTarget(-0.5, 1.0, 0.5)
    assert all(row.split == "train" for row in utterances if row.vad is not None)
    assert is_auxiliary_only_utterance(happy_vad)
    legacy = by_name["legacy_angry_take.wav"]
    assert legacy.label == "angry" and legacy.vad is None and legacy.schema_version == 1

    reloaded = load_manifest_jsonl(output, ontology=_ontology(), base_dir=tmp_path)
    assert [(row.sample_id, row.label, row.vad) for row in reloaded] == [
        (row.sample_id, row.label, row.vad) for row in utterances
    ]


def test_coraa_manifest_populates_binary_affect_only(tmp_path: Path) -> None:
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(
        "FileName,emotion\n"
        "raw/coraa-ser/a_neutral.wav,neutral\n"
        "raw/coraa-ser/b_nonneutralfemale.wav,non_neutral_female\n"
        "raw/coraa-ser/c_non-neutral-male.wav,non-neutral-male\n"
        "raw/coraa-ser/d_neutral.wav,happy\n",
        encoding="utf-8",
    )
    output = tmp_path / "manifest.jsonl"

    utterances = build_coraa_ser_manifest_jsonl(
        dataset_root=tmp_path,
        labels_csv_path=labels_csv,
        audio_base_dir=tmp_path,
        ontology=_ontology(),
        default_language="pt",
        max_failed_file_ratio=0.5,
        output_path=output,
    )

    assert utterances is not None
    assert [(row.label, row.binary_affect) for row in utterances] == [
        (None, "neutral"),
        (None, "non_neutral"),
        (None, "non_neutral"),
    ]
    assert all(is_auxiliary_only_utterance(row) and row.split == "train" for row in utterances)
    assert [row.raw_label for row in utterances] == [
        "neutral",
        "non_neutral_female",
        "non-neutral-male",
    ]
    reloaded = load_manifest_jsonl(output, ontology=_ontology(), base_dir=tmp_path)
    assert [row.binary_affect for row in reloaded] == ["neutral", "non_neutral", "non_neutral"]


def _loader_settings(*manifests: Path, recipe: str | None = None) -> AppConfig:
    return cast(
        AppConfig,
        SimpleNamespace(
            emotions={"01": "neutral", "03": "happy", "04": "sad"},
            feature_flags=config.FeatureFlags(),
            audio_read=config.AudioReadConfig(),
            dataset=SimpleNamespace(
                glob_pattern="unused",
                folder=Path("unused"),
                manifest_paths=manifests,
                recipe=recipe,
            ),
            models=SimpleNamespace(num_cores=1, folder=Path("unused/models")),
            data_loader=SimpleNamespace(max_workers=1, max_failed_file_ratio=0.5),
            training=SimpleNamespace(test_size=0.5, random_state=42, stratify_split=True),
            default_language="en",
        ),
    )


def _write_manifest(path: Path) -> Path:
    vad = {"valence": 0.5, "arousal": -0.5, "dominance": 0.0}
    rows: list[dict[str, object]] = [
        {"sample_id": "ravdess:a", "corpus": "ravdess", "audio_path": "a.wav", "label": "happy"},
        {"sample_id": "ravdess:b", "corpus": "ravdess", "audio_path": "b.wav", "label": "sad"},
        {"schema_version": 2, "sample_id": "escorpus-pe:v1", "corpus": "escorpus-pe",
         "audio_path": "v1.wav", "vad": vad},
        {"schema_version": 2, "sample_id": "escorpus-pe:v2", "corpus": "escorpus-pe",
         "audio_path": "v2.wav", "vad": vad, "split": "train"},
        {"schema_version": 2, "sample_id": "coraa-ser:c1", "corpus": "coraa-ser",
         "audio_path": "c1.wav", "binary_affect": "non_neutral"},
        {"schema_version": 2, "sample_id": "coraa-ser:c-test", "corpus": "coraa-ser",
         "audio_path": "c2.wav", "binary_affect": "neutral", "split": "test"},
        {"schema_version": 2, "sample_id": "coraa-ser:c-dev", "corpus": "coraa-ser",
         "audio_path": "c3.wav", "binary_affect": "neutral", "split": "dev"},
        {"schema_version": 2, "sample_id": "coraa-ser:c-native-test", "corpus": "coraa-ser",
         "audio_path": "c4.wav", "binary_affect": "neutral", "native_split": "test"},
    ]  # fmt: skip
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_loader_drops_auxiliary_only_rows_by_default(tmp_path: Path) -> None:
    settings = _loader_settings(_write_manifest(tmp_path / "m.jsonl"))
    rows = dl.load_utterances(settings=settings, allow_prepare=False)
    assert rows is not None
    assert [row.sample_id for row in rows] == ["ravdess:a", "ravdess:b"]


def test_loader_admits_auxiliary_only_rows_for_train_split_only(tmp_path: Path) -> None:
    settings = _loader_settings(_write_manifest(tmp_path / "m.jsonl"))
    rows = dl.load_utterances(settings=settings, allow_prepare=False, include_auxiliary_only=True)
    assert rows is not None
    primary, auxiliary = partition_auxiliary_only_utterances(rows)
    assert [row.sample_id for row in primary] == ["ravdess:a", "ravdess:b"]
    assert [row.sample_id for row in auxiliary] == [
        "escorpus-pe:v1",
        "escorpus-pe:v2",
        "coraa-ser:c1",
    ]
    assert all(row.split == "train" for row in auxiliary)


def test_source_manifests_admit_ungrouped_aux_rows_with_multilingual_recipe(tmp_path: Path) -> None:
    primary = tmp_path / "primary.jsonl"
    primary.write_text(
        "\n".join(
            json.dumps(
                dict(
                    sample_id=f"ravdess:{label}",
                    corpus="ravdess",
                    audio_path=f"{label}.wav",
                    label=label,
                    split="train",
                )
            )
            for label in ("happy", "sad")
        ),
        encoding="utf-8",
    )
    paths = [primary]
    for builder, filename, label in (
        (build_escorpus_pe_manifest_jsonl, "Audio7_36-05-05-04.wav", ""),
        (build_coraa_ser_manifest_jsonl, "id_neutral.wav", "neutral"),
    ):
        csv_path = tmp_path / "labels.csv"
        csv_path.write_text(f"FileName,emotion\n{filename},{label}\n", encoding="utf-8")
        path = tmp_path / f"{filename}.jsonl"
        builder(
            dataset_root=tmp_path,
            labels_csv_path=csv_path,
            audio_base_dir=tmp_path,
            ontology=_ontology(),
            default_language="und",
            max_failed_file_ratio=0.5,
            output_path=path,
        )
        paths.append(path)
    settings = _loader_settings(*paths, recipe="en-es-pt-v1")
    rows = dl.load_utterances(settings=settings, allow_prepare=False, include_auxiliary_only=True)
    assert rows is not None
    assert {row.corpus for row in rows if row.label is None and row.split == "train"} == {
        "escorpus-pe",
        "coraa-ser",
    }
