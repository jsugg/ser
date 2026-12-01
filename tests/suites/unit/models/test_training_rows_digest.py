"""A fast model records the SHA-256 of the rows it was fitted on when training is asked to."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from ser._internal.data import Utterance
from ser._internal.models import fast_training
from ser._internal.models.artifact_safe import (
    ReadingPolicy,
    declare_reading_policy,
    encode_model,
    training_inventory_bytes,
    verify_artifact,
)
from ser.api import UtteranceAnalyzer
from ser.config import FeatureFlags

VARIABLE = "SER_TRAINING_INVENTORY_FILE"
IDS = ("ravdess:Actor_02/b.wav", "ravdess:Actor_01/a.wav", "ravdess:Actor_02/b.wav")


def _model() -> MLPClassifier:
    model = MLPClassifier(hidden_layer_sizes=(3,), max_iter=5, random_state=0)
    with pytest.warns(ConvergenceWarning):
        model.fit(np.random.default_rng(0).normal(size=(6, 193)), ["calm", "sad"] * 3)
    return model


def _fit_rows(sample_ids: Sequence[str]) -> list[Utterance]:
    return [
        Utterance(
            1,
            sample_id,
            "generated",
            Path(f"{index}.wav"),
            "calm",
            dataset_policy_id="open",
            dataset_license_id="CC0-1.0",
            source_url="https://example.org/generated",
        )
        for index, sample_id in enumerate(sample_ids)
    ]


def _persist(path: Path) -> dict[str, object]:
    return fast_training.persist_fast_model(
        _model(),
        path=path,
        model_revision="revision",
        feature_version=2,
        feature_flags=FeatureFlags(),
        fit_utterances=_fit_rows(IDS),
        split_ledger_digest="d" * 64,
    )


def _expected_inventory(sample_ids: Sequence[str]) -> bytes:
    return b"".join(
        json.dumps(
            {"stage": "fit", "sample_id": sample_id, "audio_sha256": None},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
        for sample_id in sorted(set(sample_ids))
    )


@pytest.mark.parametrize("value", [None, "", "   "])
def test_without_the_variable_training_records_no_rows_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(VARIABLE, raising=False)
    else:
        monkeypatch.setenv(VARIABLE, value)
    path = tmp_path / "ser_model.ser"
    manifest = _persist(path)
    provenance = manifest["provenance"]
    assert isinstance(provenance, dict)
    assert "training_rows_sha256" not in provenance
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ser_model.ser"]
    inspected = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)
    assert inspected.provenance is not None
    assert inspected.provenance.training_rows_sha256 is None


def test_with_the_variable_training_writes_its_inventory_and_records_its_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inventory = tmp_path / "rows.jsonl"
    monkeypatch.setenv(VARIABLE, str(inventory))
    path = tmp_path / "ser_model.ser"
    manifest = _persist(path)

    written = inventory.read_bytes()
    assert written == _expected_inventory(IDS)
    assert b"\r" not in written
    digest = hashlib.sha256(written).hexdigest()
    provenance = manifest["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["training_rows_sha256"] == digest
    inspected = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)
    assert inspected.provenance is not None
    assert inspected.provenance.training_rows_sha256 == digest


def test_the_inventory_is_one_canonical_line_per_distinct_row_in_code_point_order() -> None:
    assert training_inventory_bytes(IDS) == _expected_inventory(IDS)
    assert training_inventory_bytes(reversed(IDS)) == training_inventory_bytes(IDS)
    assert training_inventory_bytes(["mesd:é.wav"]) == (
        '{"audio_sha256":null,"sample_id":"mesd:é.wav","stage":"fit"}\n'.encode()
    )


def test_a_rows_digest_that_is_not_a_digest_is_refused() -> None:
    with pytest.raises(ValueError, match="training rows digest"):
        encode_model(_model(), model_id="m", feature_version=2, training_rows_sha256="A" * 64)


def test_declaring_a_reading_policy_keeps_the_rows_digest() -> None:
    data = encode_model(
        _model(),
        model_id="m",
        feature_version=2,
        enabled_features=("mfcc", "chroma", "mel", "contrast", "tonnetz"),
        training_rows_sha256="a" * 64,
    )
    declared = verify_artifact(
        declare_reading_policy(verify_artifact(data), ReadingPolicy(confidence_floor=0.5))
    )
    assert declared.training_rows_sha256 == "a" * 64
    assert verify_artifact(data).training_rows_sha256 == "a" * 64
