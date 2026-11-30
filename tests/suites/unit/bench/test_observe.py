"""``open_observer`` against a stand-in ``UtteranceAnalyzer`` (ADR 0003, decision 8).

The analyser-backed checks are in ``tests/suites/integration/bench/test_observe_analyzer.py``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

import ser.api
from ser._internal.bench import predictions
from ser._internal.bench.contracts import CallOptions, PredictionRow
from ser._internal.bench.errors import ModelCardError
from ser._internal.bench.observe import inspect_fast_model, open_observer
from ser._internal.bench.provenance import LoadedModelCard, load_model_card
from ser.api import (
    AnalysisConfig,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    AnalysisModelUnavailableError,
    AnalysisUsageError,
)
from ser.config import AppConfig, reload_settings
from ser.runtime.contracts import ModelIdentity, ModelManifest

CALL: CallOptions = synth.CALL  # type: ignore[assignment]


def _manifest(card: LoadedModelCard, **changes: Any) -> ModelManifest:
    described = card.card
    manifest = ModelManifest(
        identity=ModelIdentity(
            described["artifact"]["profile"],
            described["model_id"],
            described["artifact"]["sha256"],
            described["label_set"]["public_id"],
            tuple(described["label_set"]["labels"]),
        ),
        artifact_format="safe",
        training_audio=None,
        provenance=None,
        baseline=described["artifact"]["allow_legacy_baseline"],
    )
    return dataclasses.replace(manifest, **changes)


class FakeAnalyzer:
    """Records ``load``, ``analyze`` and ``close``; answers with ``records`` or raises."""

    loads: list[dict[str, Any]]
    manifest: ModelManifest
    instance: FakeAnalyzer
    load_error: Exception | None = None
    answer: Any = None

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.closed = 0

    @classmethod
    def load(cls, **kwargs: Any) -> FakeAnalyzer:
        cls.loads.append(kwargs)
        if cls.load_error is not None:
            raise cls.load_error
        cls.instance = cls()
        return cls.instance

    @property
    def model_manifest(self) -> ModelManifest:
        return type(self).manifest

    def analyze(self, audio: Any, *, sample_rate_hz: int, language: Any) -> dict[str, Any]:
        self.calls.append((audio, sample_rate_hz, language))
        if isinstance(self.answer, Exception):
            raise self.answer
        return {"status": "ok", "labels": {"angry": 1.0}}

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def card(tmp_path: Path) -> LoadedModelCard:
    return load_model_card(_runs.write_model(tmp_path, "synth-candidate"))


@pytest.fixture
def analyzer(
    monkeypatch: pytest.MonkeyPatch, card: LoadedModelCard
) -> Iterator[type[FakeAnalyzer]]:
    fake = type("Fake", (FakeAnalyzer,), {"loads": [], "manifest": _manifest(card)})
    monkeypatch.setattr(ser.api, "UtteranceAnalyzer", fake)
    yield fake


@pytest.fixture(autouse=True)
def rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for ``predictions.row_from_record`` and ``row_from_exception``."""

    def from_record(dataset: str, sample_id: str, record: Any) -> PredictionRow:
        return {
            "dataset": dataset,
            "sample_id": sample_id,
            "outcome": "returned",
            "status": record["status"],
            "error": None,
            "probabilities": {k: repr(v) for k, v in record["labels"].items()},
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


def test_load_gets_the_cards_artifact_digest_and_the_runs_settings(
    card: LoadedModelCard, analyzer: type[FakeAnalyzer]
) -> None:
    card.artifact_path.unlink()
    settings = reload_settings()
    with open_observer(card, CALL, settings):
        pass
    assert analyzer.loads == [
        {
            "profile": "medium",
            "model_path": card.artifact_path,
            "expected_sha256": card.card["artifact"]["sha256"],
            "allow_legacy_baseline": False,
            "config": analyzer.loads[0]["config"],
            "settings": settings,
        }
    ]
    assert analyzer.loads[0]["settings"] is settings
    config = analyzer.loads[0]["config"]
    assert isinstance(config, AnalysisConfig)
    assert config.targets == AnalysisConfig().targets
    assert {k: v for k, v in dataclasses.asdict(config).items() if k != "targets"} == (
        synth.ANALYSIS_CONFIG
    )


def test_a_row_is_observed_with_the_pinned_call_and_archived_from_the_record(
    card: LoadedModelCard, analyzer: type[FakeAnalyzer]
) -> None:
    samples = np.zeros(16_000, dtype=np.float32)
    with open_observer(card, CALL, reload_settings()) as observer:
        row = observer.observe("synth-alpha", "synth-alpha:x.wav", samples, 22_050)
    assert analyzer.instance.calls == [(samples, 22_050, None)]
    assert analyzer.instance.calls[0][0] is samples
    assert row == {
        "dataset": "synth-alpha",
        "sample_id": "synth-alpha:x.wav",
        "outcome": "returned",
        "status": "ok",
        "error": None,
        "probabilities": {"angry": "1.0"},
    }


def test_a_raising_call_is_archived_not_raised(
    card: LoadedModelCard, analyzer: type[FakeAnalyzer]
) -> None:
    analyzer.answer = AnalysisUsageError("bad rate")
    with open_observer(card, CALL, reload_settings()) as observer:
        row = observer.observe("probe", "probe!7", np.zeros(7, dtype=np.float32), 7)
    assert (row["outcome"], row["error"]) == ("raised", "AnalysisUsageError")


@pytest.mark.parametrize(
    "error",
    [
        AnalysisModelLoadError("digest"),
        AnalysisModelUnavailableError("absent"),
        AnalysisModelNotConformingError("baseline"),
        AnalysisUsageError("config"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_a_load_that_raises_is_a_failed_load(
    card: LoadedModelCard, analyzer: type[FakeAnalyzer], error: Exception
) -> None:
    analyzer.load_error = error
    with pytest.raises(ModelCardError) as caught, open_observer(card, CALL, reload_settings()):
        pass
    assert caught.value.code == "model_load_failed"


@pytest.mark.parametrize(
    "changes",
    [
        {"baseline": True},
        {"identity": ModelIdentity("medium", "other", "0" * 64, "synth-4-v1", ())},
    ],
    ids=["baseline", "identity"],
)
def test_a_loaded_manifest_other_than_the_card_is_a_mismatch_and_closes_the_analyser(
    card: LoadedModelCard, analyzer: type[FakeAnalyzer], changes: dict[str, Any]
) -> None:
    analyzer.manifest = _manifest(card, **changes)
    with pytest.raises(ModelCardError) as caught, open_observer(card, CALL, reload_settings()):
        pytest.fail("a mismatched analyser was handed out")
    assert caught.value.code == "model_mismatch"
    assert analyzer.instance.closed == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"confidence_floor": 0.9},
        {"proven_language_set_id": "set/v1", "proven_languages": ("en",)},
    ],
    ids=["floor", "proven-languages"],
)
def test_a_model_that_declares_a_reading_policy_is_refused(
    card: LoadedModelCard, analyzer: type[FakeAnalyzer], changes: dict[str, Any]
) -> None:
    analyzer.manifest = _manifest(card, **changes)
    with pytest.raises(ModelCardError) as caught, open_observer(card, CALL, reload_settings()):
        pytest.fail("a policy model was handed out")
    assert caught.value.code == "model_reading_policy"
    assert analyzer.instance.closed == 1


def test_the_analyser_is_closed_when_the_run_stops_inside(
    card: LoadedModelCard, analyzer: type[FakeAnalyzer]
) -> None:
    with pytest.raises(RuntimeError), open_observer(card, CALL, reload_settings()):
        raise RuntimeError("the run stopped")
    assert analyzer.instance.closed == 1
    with open_observer(card, CALL, reload_settings()):
        pass
    assert analyzer.instance.closed == 1
    assert len(analyzer.loads) == 2


def test_the_installed_fast_model_is_inspected_where_load_would_find_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    settings = reload_settings()
    manifest: Any = object()

    class Inspecting:
        @staticmethod
        def inspect_model(**kwargs: Any) -> object:
            seen.append(kwargs)
            return manifest

    monkeypatch.setattr(ser.api, "UtteranceAnalyzer", Inspecting)
    assert inspect_fast_model(settings, "a" * 64) == (manifest, settings.models.model_file)
    assert seen == [
        {
            "profile": "fast",
            "model_path": settings.models.model_file,
            "allow_legacy_baseline": True,
            "settings": settings,
            "expected_sha256": "a" * 64,
        }
    ]


def test_an_unreadable_installed_fast_model_is_an_invalid_comparator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings: AppConfig = reload_settings()
    models = dataclasses.replace(settings.models, folder=tmp_path, model_file_name="absent.pkl")
    with pytest.raises(ModelCardError) as caught:
        inspect_fast_model(dataclasses.replace(settings, models=models), "a" * 64)
    assert caught.value.code == "comparator_invalid"
