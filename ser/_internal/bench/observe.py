"""The single seam where the harness calls the analyser, through ``ser.api`` only.

No internal model class, no window aggregation: one ``UtteranceAnalyzer`` per
configuration, loaded once with the pinned ``AnalysisConfig`` and reused for every row.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ser._internal.bench.contracts import CallOptions, PredictionRow
from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser._internal.bench.provenance import LoadedModelCard
from ser.config import AppConfig


class Observer(Protocol):
    """Observes one row; never raises for a row-level failure (it archives it)."""

    def observe(
        self, dataset: str, sample_id: str, samples: NDArray[np.float32], sample_rate_hz: int
    ) -> PredictionRow: ...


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
            the loaded manifest differs from the card.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)
    yield  # pragma: no cover


__all__ = ["Observer", "open_observer"]
