"""U3, model policy: a model may declare a confidence floor and a proven-language set
(ADR 0004), and a valid scoring then gives no reading when the caller's hint is not in
the set, or is missing, (``language_unproven``) or when the confidence is below the floor
(``low_confidence``); language is checked first (ADR 0001, D9 and the decision rule).

Such a record has no labels, top label, confidence or frames; it carries the withheld
``unaccepted_model_output``. Every record names the policy, ``null`` when the model
declares none. The stand-ins score every clip with ``known_scores()``, whose highest
score, 8/36, is above the low floor and below the high one.

At the floor's boundary (ADR 0001, decision rule 7: ``low_confidence`` only strictly below
it): a stand-in whose declared floor is the very confidence it emits gives ``ok``; one whose
floor is the next float above that confidence gives ``low_confidence``. The floor is taken
from the model's own output and checked bit for bit after the file is written and read back.
A hint is a member only as exactly ``en``, ``es`` or ``pt`` (D8): a different case or
surrounding space is a usage error, never a reading or ``language_unproven``, and a manifest
set naming such a code is refused.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from tests.suites.contract._safe_model import (
    LABELS,
    known_scores,
    read_safe_model,
    write_safe_model,
)
from tests.suites.contract._support import SCHEMA_V2, samples_of, schema_errors
from tests.suites.contract.conftest import Models

from ser.api import (
    AnalysisConfig,
    AnalysisError,
    AnalysisUsageError,
    LanguageHint,
    UtteranceAnalyzer,
    UtteranceRecord,
)

SUM_TOLERANCE = 1e-6
SCORE_TOLERANCE = 1e-6
HIGH_FLOOR = 0.5
LOW_FLOOR = 0.2
SET_ID = "contract-set/v1"
HINTS: tuple[LanguageHint | None, ...] = ("en", "es", "pt", None)
POLICIES: Mapping[str, tuple[float | None, tuple[str, ...] | None]] = {
    "floor": (HIGH_FLOOR, None),
    "proven": (None, ("en", "es")),
    "both": (HIGH_FLOOR, ("en",)),
    "passable": (LOW_FLOOR, ("en", "es")),
}


WARM_UP = AnalysisConfig(isolation="inline", timeout_floor_s=600.0)


@pytest.fixture(scope="module")
def warm_feature_path(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Compile the feature path once, under a deadline that a cold compile cache cannot reach.

    The first analysis of a process with a cold compile cache takes tens of seconds and returns
    ``timeout`` under the default deadline. The tests below are about the reading policy, so
    they must not depend on which test compiled the feature path first.
    """
    model = write_safe_model(tmp_path_factory.mktemp("warm-up") / "warm-up.ser", known=True)
    with UtteranceAnalyzer.load(profile="fast", model_path=model.path, config=WARM_UP) as analyzer:
        record = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)
    assert record["status"] == "ok"


@pytest.fixture(scope="module")
def policy_analyzers(
    warm_feature_path: None,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[dict[str, UtteranceAnalyzer]]:
    directory = tmp_path_factory.mktemp("policy-models")
    analyzers: dict[str, UtteranceAnalyzer] = {}
    try:
        for name, (floor, languages) in POLICIES.items():
            model = write_safe_model(
                directory / f"{name}.ser",
                known=True,
                confidence_floor=floor,
                proven_languages=languages,
                proven_language_set_id=SET_ID,
            )
            analyzers[name] = UtteranceAnalyzer.load(
                profile="fast", model_path=model.path, config=AnalysisConfig(isolation="inline")
            )
        yield analyzers
    finally:
        for analyzer in analyzers.values():
            analyzer.close()


def _analyse(analyzer: UtteranceAnalyzer, hint: LanguageHint | None) -> UtteranceRecord:
    return analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000, language=hint)


def _assert_policy(record: UtteranceRecord, name: str) -> None:
    floor, languages = POLICIES[name]
    assert schema_errors(record) == []
    assert record["schema_version"] == SCHEMA_V2
    assert record["confidence_floor"] == floor
    assert record["proven_language_set_id"] == (None if languages is None else SET_ID)


def _assert_no_reading(
    record: UtteranceRecord, name: str, status: str, hint: LanguageHint | None
) -> None:
    _assert_policy(record, name)
    assert record["status"] == status
    verdict = (record["labels"], record["top_label"], record["confidence"], record["frames"])
    assert verdict == (None, None, None, None)
    assert record["audio"]["duration_s"] == 1.0
    withheld = record.get("unaccepted_model_output")
    assert withheld is not None and set(withheld) == {"scores", "confidence", "language"}
    scores = withheld["scores"]
    assert set(scores) == set(LABELS)
    assert math.isclose(math.fsum(scores.values()), 1.0, abs_tol=SUM_TOLERANCE)
    assert scores == pytest.approx(known_scores(), abs=SCORE_TOLERANCE)
    assert withheld["confidence"] == max(scores.values())
    assert withheld["language"] == hint


def _assert_reading(record: UtteranceRecord) -> None:
    assert record["status"] == "ok"
    assert "unaccepted_model_output" not in record
    labels, frames = record["labels"], record["frames"]
    assert labels == pytest.approx(known_scores(), abs=SCORE_TOLERANCE)
    assert labels is not None and frames is not None and len(frames) >= 1
    assert record["confidence"] == max(labels.values())
    assert record["top_label"] == max(labels, key=labels.__getitem__)


def test_inspection_reports_the_declared_floor_and_language_set(
    policy_analyzers: dict[str, UtteranceAnalyzer],
) -> None:
    for name, (floor, languages) in POLICIES.items():
        manifest = policy_analyzers[name].model_manifest
        assert manifest.confidence_floor == floor
        assert manifest.proven_language_set_id == (None if languages is None else SET_ID)
        assert manifest.proven_languages == languages


@pytest.mark.parametrize("hint", HINTS, ids=lambda hint: str(hint))
def test_confidence_below_the_floor_gives_low_confidence_and_withholds_the_scores(
    policy_analyzers: dict[str, UtteranceAnalyzer], hint: LanguageHint | None
) -> None:
    record = _analyse(policy_analyzers["floor"], hint)
    _assert_no_reading(record, "floor", "low_confidence", hint)


@pytest.mark.parametrize("hint", ["pt", None], ids=lambda hint: str(hint))
def test_a_hint_outside_the_proven_set_or_none_gives_language_unproven(
    policy_analyzers: dict[str, UtteranceAnalyzer], hint: LanguageHint | None
) -> None:
    record = _analyse(policy_analyzers["proven"], hint)
    _assert_no_reading(record, "proven", "language_unproven", hint)


@pytest.mark.parametrize("hint", ["en", "es"])
def test_a_hint_inside_the_proven_set_with_no_floor_gives_a_reading(
    policy_analyzers: dict[str, UtteranceAnalyzer], hint: LanguageHint
) -> None:
    record = _analyse(policy_analyzers["proven"], hint)
    _assert_policy(record, "proven")
    _assert_reading(record)


@pytest.mark.parametrize("hint", ["pt", None], ids=lambda hint: str(hint))
def test_when_both_rules_withhold_the_language_rule_decides(
    policy_analyzers: dict[str, UtteranceAnalyzer], hint: LanguageHint | None
) -> None:
    record = _analyse(policy_analyzers["both"], hint)
    _assert_no_reading(record, "both", "language_unproven", hint)


def test_a_proven_hint_below_the_floor_gives_low_confidence(
    policy_analyzers: dict[str, UtteranceAnalyzer],
) -> None:
    record = _analyse(policy_analyzers["both"], "en")
    _assert_no_reading(record, "both", "low_confidence", "en")


@pytest.mark.parametrize("hint", ["en", "es"])
def test_a_proven_hint_above_the_floor_gives_ok(
    policy_analyzers: dict[str, UtteranceAnalyzer], hint: LanguageHint
) -> None:
    record = _analyse(policy_analyzers["passable"], hint)
    _assert_policy(record, "passable")
    _assert_reading(record)
    assert record["confidence"] is not None and record["confidence"] > LOW_FLOOR


def test_a_failed_input_keeps_its_status_and_withholds_nothing(
    policy_analyzers: dict[str, UtteranceAnalyzer], tmp_path: Path
) -> None:
    empty = tmp_path / "empty.wav"
    empty.touch()
    analyzer = policy_analyzers["both"]
    records = [
        analyzer.analyze(np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000, language="pt"),
        analyzer.analyze(samples_of(0.1), sample_rate_hz=16_000, language="pt"),
        analyzer.analyze(empty, language="en"),
    ]
    assert [record["status"] for record in records] == ["silent", "too_short", "unreadable"]
    for record in records:
        _assert_policy(record, "both")
        assert "unaccepted_model_output" not in record


@pytest.mark.parametrize("legacy", [False, True], ids=["data-only", "legacy"])
def test_a_model_that_declares_no_policy_gives_a_reading_under_every_hint(
    legacy: bool, models: Models
) -> None:
    path = models.legacy_known if legacy else models.known.path
    manifest = UtteranceAnalyzer.inspect_model(
        profile="fast",
        model_path=path,
        allow_legacy_baseline=legacy,
        settings=models.settings if legacy else None,
    )
    assert (manifest.confidence_floor, manifest.proven_language_set_id) == (None, None)
    assert manifest.proven_languages is None
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=path,
        allow_legacy_baseline=legacy,
        config=AnalysisConfig(isolation="inline"),
        settings=models.settings if legacy else None,
    ) as analyzer:
        records = [_analyse(analyzer, hint) for hint in HINTS]

    for record in records:
        assert schema_errors(record) == []
        assert (record["confidence_floor"], record["proven_language_set_id"]) == (None, None)
        _assert_reading(record)


INLINE = AnalysisConfig(isolation="inline")


@pytest.fixture(scope="module")
def boundary(
    warm_feature_path: None, models: Models, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[float, dict[str, UtteranceAnalyzer]]]:
    """The confidence the ``known`` stand-in emits on the test clip, and analysers of the
    same weights whose floor is that confidence (``at``) and the next float above it
    (``above``)."""
    with UtteranceAnalyzer.load(
        profile="fast", model_path=models.known.path, config=INLINE
    ) as plain:
        emitted = _analyse(plain, "en")["confidence"]
    assert isinstance(emitted, float)
    directory = tmp_path_factory.mktemp("boundary-models")
    analyzers: dict[str, UtteranceAnalyzer] = {}
    try:
        for name, floor in (("at", emitted), ("above", math.nextafter(emitted, math.inf))):
            model = write_safe_model(directory / f"{name}.ser", known=True, confidence_floor=floor)
            manifest, _ = read_safe_model(model.path.read_bytes())
            stored = manifest["confidence_floor"]
            assert isinstance(stored, float) and stored.hex() == floor.hex()
            inspected = UtteranceAnalyzer.inspect_model(profile="fast", model_path=model.path)
            assert inspected.confidence_floor is not None
            assert inspected.confidence_floor.hex() == floor.hex()
            analyzers[name] = UtteranceAnalyzer.load(
                profile="fast", model_path=model.path, config=INLINE
            )
        yield emitted, analyzers
    finally:
        for analyzer in analyzers.values():
            analyzer.close()


def test_a_confidence_equal_to_the_floor_gives_ok(
    boundary: tuple[float, dict[str, UtteranceAnalyzer]],
) -> None:
    emitted, analyzers = boundary
    record = _analyse(analyzers["at"], "en")
    assert schema_errors(record) == []
    confidence, floor = record["confidence"], record["confidence_floor"]
    assert confidence is not None and floor is not None
    assert confidence.hex() == emitted.hex() == floor.hex()
    _assert_reading(record)


def test_a_confidence_one_float_below_the_floor_gives_low_confidence(
    boundary: tuple[float, dict[str, UtteranceAnalyzer]],
) -> None:
    emitted, analyzers = boundary
    record = _analyse(analyzers["above"], "en")
    assert schema_errors(record) == []
    assert record["status"] == "low_confidence"
    assert record["confidence_floor"] == math.nextafter(emitted, math.inf)
    withheld = record.get("unaccepted_model_output")
    assert withheld is not None and withheld["confidence"].hex() == emitted.hex()
    assert (record["labels"], record["top_label"], record["confidence"]) == (None, None, None)


@pytest.mark.parametrize("hint", ["EN", "En", " en", "en ", "es\n", "PT"])
def test_a_hint_that_differs_from_a_member_by_case_or_space_is_a_usage_error(
    policy_analyzers: dict[str, UtteranceAnalyzer], hint: str
) -> None:
    for name in ("proven", "passable"):
        with pytest.raises(AnalysisUsageError):
            policy_analyzers[name].analyze(
                samples_of(1.0), sample_rate_hz=16_000, language=cast(LanguageHint, hint)
            )


@pytest.mark.parametrize("member", ["EN", " en", "en "])
def test_a_proven_set_naming_a_code_by_another_case_or_with_space_is_refused(
    member: str, tmp_path: Path
) -> None:
    model = write_safe_model(tmp_path / "set.ser", known=True, proven_languages=(member,))
    with pytest.raises(AnalysisError):
        UtteranceAnalyzer.inspect_model(profile="fast", model_path=model.path)
    with pytest.raises(AnalysisError):
        UtteranceAnalyzer.load(profile="fast", model_path=model.path, config=INLINE)
