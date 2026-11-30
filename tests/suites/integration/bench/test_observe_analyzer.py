"""``open_observer`` and ``default_comparator`` against the real public analyser.

The model is a small generated safe model (``tests/suites/contract/_safe_model.py``);
each open starts one analyser worker.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.suites.contract._safe_model import SafeModel, write_safe_model
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench import predictions
from ser._internal.bench.contracts import CallOptions, PredictionRow
from ser._internal.bench.errors import ModelCardError
from ser._internal.bench.observe import open_observer
from ser._internal.bench.provenance import LoadedModelCard, load_model_card
from ser._internal.bench.run import default_comparator, probe_native_rates
from ser.config import AppConfig, reload_settings

CALL: CallOptions = synth.CALL  # type: ignore[assignment]


@pytest.fixture(autouse=True)
def rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for ``predictions.row_from_record`` and ``row_from_exception``."""

    def from_record(dataset: str, sample_id: str, record: Any) -> PredictionRow:
        labels = record["labels"]
        return {
            "dataset": dataset,
            "sample_id": sample_id,
            "outcome": "returned",
            "status": record["status"],
            "error": None,
            "probabilities": None if labels is None else {k: repr(v) for k, v in labels.items()},
        }

    def from_exception(dataset: str, sample_id: str, error: BaseException) -> PredictionRow:
        return {
            "dataset": dataset,
            "sample_id": sample_id,
            "outcome": "raised",
            "status": None,
            "error": type(error).__name__,
            "probabilities": None,
        }

    monkeypatch.setattr(predictions, "row_from_record", from_record)
    monkeypatch.setattr(predictions, "row_from_exception", from_exception)


def _card(model: SafeModel, directory: Path, **changes: Any) -> LoadedModelCard:
    labels = list(model.manifest["labels"])  # type: ignore[call-overload]
    public_id = str(model.manifest["label_set_id"])
    digest = public_id.removeprefix("labels:")
    card = _runs.model_card(
        str(model.manifest["model_id"]),
        model.path.read_bytes(),
        profile="fast",
        label_set_id=f"labels-{digest}-{len(labels)}-v1",
        labels=labels,
    )
    card["artifact"].update(path=model.path.name, allow_legacy_baseline=False)
    card["label_set"]["public_id"] = public_id
    for key, value in changes.items():
        section, _, field = key.partition(".")
        if field:
            card[section][field] = value
        else:
            card[section] = value
    path = directory / "model.card.json"
    path.write_bytes(synth.dumps_document(card))
    return load_model_card(path)


def test_a_safe_model_is_observed_at_16k_and_at_a_native_rate(tmp_path: Path) -> None:
    model = write_safe_model(tmp_path / "model.ser")
    card = _card(model, tmp_path)
    tone = synth.tone(440.0, seconds=1.0).astype(np.float32)
    with open_observer(card, CALL, reload_settings()) as observer:
        row = observer.observe("synth-alpha", "synth-alpha:a.wav", tone, 16_000)
        refused = probe_native_rates(observer, (22_050, 48_000), card.card["label_set"]["labels"])
        float64: Any = tone.astype(np.float64)
        bad = observer.observe("synth-alpha", "synth-alpha:b.wav", float64, 16_000)
    assert (row["outcome"], row["status"]) == ("returned", "ok")
    assert sorted(row["probabilities"] or {}) == sorted(card.card["label_set"]["labels"])
    assert refused == ()
    assert (bad["outcome"], bad["error"]) == ("raised", "AnalysisUsageError")


def test_an_artifact_that_differs_from_the_card_fails_to_load(tmp_path: Path) -> None:
    model = write_safe_model(tmp_path / "model.ser")
    card = _card(model, tmp_path)
    write_safe_model(model.path, seed=1)
    with pytest.raises(ModelCardError) as caught, open_observer(card, CALL, reload_settings()):
        pytest.fail("a changed artifact was loaded")
    assert caught.value.code == "model_load_failed"


def test_a_card_that_misdescribes_the_artifact_is_a_mismatch(tmp_path: Path) -> None:
    model = write_safe_model(tmp_path / "model.ser")
    card = _card(model, tmp_path, model_id="another-model")
    with pytest.raises(ModelCardError) as caught, open_observer(card, CALL, reload_settings()):
        pytest.fail("a misdescribed artifact was handed out")
    assert caught.value.code == "model_mismatch"


@pytest.mark.parametrize(
    "policy",
    [{"confidence_floor": 0.5}, {"proven_languages": ("en",)}],
    ids=["floor", "proven-languages"],
)
def test_a_model_that_declares_a_reading_policy_is_refused(
    tmp_path: Path, policy: dict[str, Any]
) -> None:
    model = write_safe_model(tmp_path / "model.ser", **policy)
    card = _card(model, tmp_path)
    with pytest.raises(ModelCardError) as caught, open_observer(card, CALL, reload_settings()):
        pytest.fail("a policy model was handed out")
    assert caught.value.code == "model_reading_policy"


def test_the_default_safe_fast_model_is_not_the_legacy_comparator(tmp_path: Path) -> None:
    settings: AppConfig = reload_settings()
    assert settings.models.model_file_name == "ser_model.ser"
    models = dataclasses.replace(settings.models, folder=tmp_path)
    write_safe_model(tmp_path / "ser_model.ser")
    with pytest.raises(ModelCardError) as caught:
        default_comparator(dataclasses.replace(settings, models=models))
    assert caught.value.code == "comparator_invalid"
