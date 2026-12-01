"""The single seam where the harness calls the analyser, through ``ser.api`` only.

No internal model class, no window aggregation: one ``UtteranceAnalyzer`` per
configuration, loaded once with the pinned ``AnalysisConfig`` and reused for every row.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from ser._internal.bench import predictions
from ser._internal.bench.contracts import CallOptions, PredictionRow
from ser._internal.bench.errors import ModelCardError
from ser._internal.bench.provenance import LoadedModelCard, check_against_manifest
from ser.config import AppConfig

if TYPE_CHECKING:
    from ser.api import UtteranceAnalyzer
    from ser.runtime.contracts import ModelManifest


class Observer(Protocol):
    """Observes one row; never raises for a row-level failure (it archives it)."""

    def observe(
        self, dataset: str, sample_id: str, samples: NDArray[np.float32], sample_rate_hz: int
    ) -> PredictionRow: ...


class _AnalyzerObserver:
    def __init__(self, analyzer: UtteranceAnalyzer, call: CallOptions) -> None:
        self._analyzer = analyzer
        self._language = call["language"]

    def observe(
        self, dataset: str, sample_id: str, samples: NDArray[np.float32], sample_rate_hz: int
    ) -> PredictionRow:
        try:
            record = self._analyzer.analyze(
                samples, sample_rate_hz=sample_rate_hz, language=self._language
            )
        except Exception as error:
            return predictions.row_from_exception(dataset, sample_id, error)
        return predictions.row_from_record(dataset, sample_id, record)


def refuse_reading_policy(manifest: ModelManifest) -> None:
    """O-1: a model that declares a confidence floor or a proven-language set is refused.

    Under ``call.language = null`` a proven-language set withholds every row
    (``language_unproven``) and a floor withholds the rows below it
    (``low_confidence``), so the score would measure the policy, not the classifier;
    the policy-free copy of the same weights is what a benchmark scores.

    Raises:
        ModelCardError: ``model_reading_policy``.
    """
    if (
        manifest.confidence_floor is not None
        or manifest.proven_language_set_id is not None
        or manifest.proven_languages is not None
    ):
        raise ModelCardError("model_reading_policy")


def inspect_fast_model(settings: AppConfig, expected_sha256: str) -> tuple[ModelManifest, Path]:
    """The manifest and path of the installed ``fast`` model, located as ``load`` would.

    A file whose bytes do not hash to ``expected_sha256`` is refused before anything in
    it is deserialised.

    Raises:
        ModelCardError: ``comparator_invalid`` if the analyser cannot read or verify it.
    """
    from ser.api import AnalysisError, UtteranceAnalyzer

    path = settings.models.model_file
    try:
        manifest = UtteranceAnalyzer.inspect_model(
            profile="fast",
            model_path=path,
            allow_legacy_baseline=True,
            settings=settings,
            expected_sha256=expected_sha256,
        )
    except AnalysisError:
        raise ModelCardError("comparator_invalid") from None
    return manifest, path


def bind_training_rows(card: LoadedModelCard, settings: AppConfig) -> LoadedModelCard:
    """``card`` with ``artifact_training_rows_sha256`` read from the artifact it pins.

    Only a card that claims ``verified`` and has an inventory is inspected, through
    ``UtteranceAnalyzer.inspect_model`` with the card's ``artifact.sha256``, so the
    digest is that of the file the card pins. A file that cannot be inspected or is
    not that file gives no digest; the observer's load refuses it later.
    """
    from ser.api import AnalysisError, UtteranceAnalyzer

    artifact = card.card["artifact"]
    if card.card["provenance"]["level"] != "verified" or card.inventory is None:
        return card
    try:
        manifest = UtteranceAnalyzer.inspect_model(
            profile=artifact["profile"],
            model_path=card.artifact_path,
            allow_legacy_baseline=artifact["allow_legacy_baseline"],
            settings=settings,
            expected_sha256=artifact["sha256"],
        )
    except AnalysisError:
        return card
    if manifest.provenance is None:
        return card
    return replace(card, artifact_training_rows_sha256=manifest.provenance.training_rows_sha256)


@contextmanager
def open_observer(
    card: LoadedModelCard, call: CallOptions, settings: AppConfig
) -> Iterator[Observer]:
    """Loads the card's artifact with ``expected_sha256`` and ``call.analysis_config``.

    ``settings`` is the one ``reload_settings()`` value the run read at its start; it is
    passed to ``load`` explicitly so no environment change during a run reaches the
    analyser. ``allow_legacy_baseline`` is the card's.

    ``analyze`` gets ``language=call.language`` (``None`` in bench-v1). The analyser's
    own deadline enforces the pinned timeout: the bundle pins ``timeout_floor_s`` equal
    to ``timeout_seconds`` and ``timeout_per_audio_second × max_duration_s ≤
    timeout_seconds``, so no row's deadline exceeds it.

    Raises:
        ModelCardError: ``model_load_failed`` if ``load`` raises; ``model_mismatch`` if
            the loaded manifest differs from the card; ``model_reading_policy`` if it
            declares a reading policy (``refuse_reading_policy``).
    """
    from ser.api import AnalysisConfig, AnalysisError, UtteranceAnalyzer

    artifact = card.card["artifact"]
    try:
        analyzer = UtteranceAnalyzer.load(
            profile=artifact["profile"],
            model_path=card.artifact_path,
            expected_sha256=artifact["sha256"],
            allow_legacy_baseline=artifact["allow_legacy_baseline"],
            config=AnalysisConfig(**call["analysis_config"]),
            settings=settings,
        )
    except AnalysisError:
        raise ModelCardError("model_load_failed") from None
    try:
        check_against_manifest(card, analyzer.model_manifest)
        refuse_reading_policy(analyzer.model_manifest)
        yield _AnalyzerObserver(analyzer, call)
    finally:
        analyzer.close()


__all__ = [
    "Observer",
    "bind_training_rows",
    "inspect_fast_model",
    "open_observer",
    "refuse_reading_policy",
]
