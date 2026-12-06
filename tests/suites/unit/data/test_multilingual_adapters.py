"""Unit tests for EN/ES/pt-BR dataset adapters and the en-es-pt-v1 recipe.

Note: ``basis-global-emotions`` and ``emovome`` are validated on synthetic fixtures only
because raw audio from those gated/institutional sources is not held in this repository.
"""

from __future__ import annotations

import csv
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

from ser._internal.data.adapters.basis_global_emotions import (
    build_basis_global_emotions_manifest_jsonl,
    map_basis_emotion,
)
from ser._internal.data.adapters.emolia import build_emolia_manifest_jsonl, map_emolia_record_label
from ser._internal.data.adapters.emouerj import (
    build_emouerj_manifest_jsonl,
    parse_emouerj_filename,
)
from ser._internal.data.adapters.emovome import build_emovome_manifest_jsonl
from ser._internal.data.adapters.meld import build_meld_manifest_jsonl
from ser._internal.data.ontology import LabelOntology
from ser._internal.data.recipe import load_dataset_recipe


def _write_wav(path: Path, *, sample_rate: int = 16000, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    audio = rng.uniform(-0.2, 0.2, size=sample_rate // 4).astype(np.float32)
    sf.write(path, audio, sample_rate)


def _ontology() -> LabelOntology:
    return LabelOntology(
        ontology_id="canonical_8",
        allowed_labels=frozenset(
            {"neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"}
        ),
    )


def test_emouerj_adapter_parses_speakers_and_labels(tmp_path: Path) -> None:
    _write_wav(tmp_path / "m01h01.wav", seed=1)
    _write_wav(tmp_path / "w04a11.wav", seed=2)
    _write_wav(tmp_path / "m02s03.wav", seed=3)
    _write_wav(tmp_path / "w01n05.wav", seed=4)
    _write_wav(tmp_path / "ignored.wav", seed=5)

    assert parse_emouerj_filename(Path("w04a11.wav")) is not None
    assert parse_emouerj_filename(Path("ignored.wav")) is None

    out = tmp_path / "emouerj.jsonl"
    rows = build_emouerj_manifest_jsonl(
        dataset_root=tmp_path, ontology=_ontology(), output_path=out
    )
    assert len(rows) == 4
    assert {r.label for r in rows} == {"happy", "angry", "sad", "neutral"}
    assert {r.speaker_id for r in rows} == {
        "emouerj:m01",
        "emouerj:w04",
        "emouerj:m02",
        "emouerj:w01",
    }
    assert all(r.language == "pt-BR" for r in rows)
    assert all(r.normalized_audio_sha256 for r in rows)


def test_basis_global_emotions_adapter_maps_and_preserves_cross_locale_speakers(
    tmp_path: Path,
) -> None:
    assert map_basis_emotion(steer="afraid", intensity="full") == ("fearful", "afraid")
    assert map_basis_emotion(steer="angry", intensity="neutral") == ("neutral", "neutral")
    assert map_basis_emotion(steer="whispering", intensity="full") is None

    _write_wav(tmp_path / "audio/pt-BR/r1.wav", seed=10)
    _write_wav(tmp_path / "audio/es-AR/r2.wav", seed=11)
    _write_wav(tmp_path / "audio/es-MX/r3.wav", seed=12)

    meta = tmp_path / "metadata.jsonl"
    records = [
        {
            "recording_id": "r1",
            "locale": "pt-BR",
            "steer": "happy",
            "intensity": "full",
            "speaker_id": "spk_42",
            "audio_path": "audio/pt-BR/r1.wav",
        },
        {
            "recording_id": "r2",
            "locale": "es-AR",
            "steer": "angry",
            "intensity": "neutral",
            "speaker_id": "spk_42",
            "audio_path": "audio/es-AR/r2.wav",
        },
        {
            "recording_id": "r3",
            "locale": "es-MX",
            "steer": "whispering",
            "intensity": "full",
            "speaker_id": "spk_99",
            "audio_path": "audio/es-MX/r3.wav",
        },
    ]
    meta.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    rows = build_basis_global_emotions_manifest_jsonl(
        dataset_root=tmp_path,
        ontology=_ontology(),
        output_path=tmp_path / "basis.jsonl",
    )
    assert len(rows) == 2
    assert [r.label for r in rows] == ["happy", "neutral"]
    # Same speaker across pt-BR and es-AR keeps identical speaker_id for leak-free splitting.
    assert rows[0].speaker_id == rows[1].speaker_id == "basis-global-emotions:spk_42"


def test_meld_adapter_loads_splits_speakers_and_transcripts(tmp_path: Path) -> None:
    _write_wav(tmp_path / "train_splits/dia0_utt0.wav", seed=20)
    _write_wav(tmp_path / "dev_splits_complete/dia1_utt2.wav", seed=21)

    with (tmp_path / "train_sent_emo.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["Dialogue_ID", "Utterance_ID", "Speaker", "Emotion", "Utterance"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "Dialogue_ID": "0",
                "Utterance_ID": "0",
                "Speaker": "Rachel",
                "Emotion": "joy",
                "Utterance": "That is great!",
            }
        )
    with (tmp_path / "dev_sent_emo.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["Dialogue_ID", "Utterance_ID", "Speaker", "Emotion", "Utterance"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "Dialogue_ID": "1",
                "Utterance_ID": "2",
                "Speaker": "Ross",
                "Emotion": "anger",
                "Utterance": "We were on a break!",
            }
        )

    rows = build_meld_manifest_jsonl(
        dataset_root=tmp_path,
        ontology=_ontology(),
        output_path=tmp_path / "meld.jsonl",
    )
    assert len(rows) == 2
    assert [(r.split, r.native_split, r.label, r.speaker_id, r.session_id) for r in rows] == [
        (None, "train", "happy", "meld:rachel", "meld:train:dia0"),
        (None, "dev", "angry", "meld:ross", "meld:dev:dia1"),
    ]
    assert rows[0].transcript == "That is great!"


def test_emovome_adapter_maps_release_headers_and_participants(tmp_path: Path) -> None:
    _write_wav(tmp_path / "audios/msg_001.wav", seed=30)
    _write_wav(tmp_path / "audios/msg_002.wav", seed=31)

    with (tmp_path / "participants_ids.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_id", "participant"])
        writer.writeheader()
        writer.writerow({"file_id": "msg_001", "participant": "p001"})
        writer.writerow({"file_id": "msg_002", "participant": "p002"})

    with (tmp_path / "labels.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_id", "category_E", "split"])
        writer.writeheader()
        writer.writerow({"file_id": "msg_001", "category_E": "alegría", "split": "train"})
        writer.writerow({"file_id": "msg_002", "category_E": "tristeza", "split": "test"})

    rows = build_emovome_manifest_jsonl(
        dataset_root=tmp_path,
        ontology=_ontology(),
        output_path=tmp_path / "emovome.jsonl",
    )
    assert len(rows) == 2
    assert [(r.label, r.speaker_id, r.split) for r in rows] == [
        ("happy", "emovome:p001", "train"),
        ("sad", "emovome:p002", "test"),
    ]


def test_emolia_adapter_extracts_webdataset_tar_and_filters_languages(tmp_path: Path) -> None:
    assert map_emolia_record_label({"emo": {"EMO": "joy"}}) == ("happy", "joy")
    assert map_emolia_record_label(
        {"emotion_annotation": {"Anger_best": 0.82, "Sadness_best": 0.15}}
    ) == ("angry", "Anger_best")
    assert (
        map_emolia_record_label({"emotion_annotation": {"Anger_best": 0.60, "Sadness_best": 0.58}})
        is None
    )

    wav_src = tmp_path / "src.wav"
    _write_wav(wav_src, seed=40)
    wav_bytes = wav_src.read_bytes()

    tar_path = tmp_path / "emolia-000000.tar"
    entries = [
        (
            "000001",
            {
                "id": "es_1",
                "language": "es",
                "speaker": "spk_es_1",
                "text": "Qué alegría verte",
                "dnsmos": 3.4,
                "emo": {"EMO": "happy"},
            },
        ),
        (
            "000002",
            {
                "id": "fr_skip",
                "language": "fr",
                "speaker": "spk_fr_1",
                "dnsmos": 3.5,
                "emo": {"EMO": "happy"},
            },
        ),
        (
            "000003",
            {
                "id": "en_low_mos",
                "language": "en",
                "speaker": "spk_en_1",
                "dnsmos": 1.2,
                "emo": {"EMO": "angry"},
            },
        ),
    ]
    with tarfile.open(tar_path, "w") as tf:
        for stem, meta in entries:
            meta_bytes = json.dumps(meta).encode("utf-8")
            j_info = tarfile.TarInfo(name=f"{stem}.json")
            j_info.size = len(meta_bytes)
            tf.addfile(j_info, io.BytesIO(meta_bytes))

            a_info = tarfile.TarInfo(name=f"{stem}.wav")
            a_info.size = len(wav_bytes)
            tf.addfile(a_info, io.BytesIO(wav_bytes))

    rows = build_emolia_manifest_jsonl(
        dataset_root=tmp_path,
        ontology=_ontology(),
        output_path=tmp_path / "emolia.jsonl",
        languages=("en", "es"),
    )
    assert len(rows) == 1
    assert rows[0].sample_id == "emolia:es_1"
    assert rows[0].label == "happy"
    assert rows[0].language == "es"
    assert rows[0].speaker_id == "emolia:spk_es_1"
    assert rows[0].transcript == "Qué alegría verte"
    assert rows[0].split == "train"
    assert rows[0].annotations[0].target == "emotion"
    assert rows[0].annotations[0].source == "pseudo_label:moss_audio_8b_instruct"


def test_en_es_pt_v1_recipe_loads_and_validates() -> None:
    recipe = load_dataset_recipe("en-es-pt-v1")
    recipe.validate()
    corpus_ids = {c.corpus for c in recipe.corpora}
    assert {
        "ravdess",
        "crema-d",
        "meld",
        "basis-global-emotions",
        "emovome",
        "emouerj",
        "emolia",
    }.issubset(corpus_ids)
    assert {"escorpus-pe", "coraa-ser"}.issubset(corpus_ids)
