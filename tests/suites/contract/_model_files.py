"""The one module of the suite that uses private SER code: it writes stand-in model files.

No public name gives the feature width a model must match, and SER documents no model
file format yet, so the stand-ins are legacy ``fast`` pickles in SER's private
envelope. Every import here is on main, and any import error propagates. Tests only
receive the files; their assertions go through ``ser.api`` and the ``ser`` command.

Once a documented model file format is on main, this module writes the fixture from
the documented bytes instead and no longer imports SER at all.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.neural_network import MLPClassifier
from tests.suites.contract._audio import CANONICAL_RATE_HZ, tone
from tests.suites.contract._support import SCORING_AUDIT_EVENT
from tests.suites.unit.analysis._stand_ins import write_model

from ser._internal.features.feature_extractor import extract_feature_from_signal
from ser.api import AppConfig

_BLOCK_S = 60.0


_FEATURE_SIZES: dict[object, int] = {}


def _feature_size(settings: AppConfig | None) -> int:
    key = None if settings is None else settings.feature_flags
    if key not in _FEATURE_SIZES:
        signal = tone(3.0)
        features = extract_feature_from_signal(signal, CANONICAL_RATE_HZ, settings=settings)
        _FEATURE_SIZES[key] = int(features.shape[0])
    return _FEATURE_SIZES[key]


def write_stand_in_model(path: Path, *, seed: int = 0, settings: AppConfig | None = None) -> Path:
    """A tiny legacy ``fast`` model for the handcrafted features of ``settings``."""
    return write_model(path, feature_size=_feature_size(settings), seed=seed)


class BlockingClassifier(MLPClassifier):
    """Scores one window normally (the worker's warm-up); for more, raises the audit
    event ``SCORING_AUDIT_EVENT`` and then blocks for a minute."""

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if len(X) > 1:
            sys.audit(SCORING_AUDIT_EVENT)
            threading.Event().wait(_BLOCK_S)
        return np.asarray(super().predict_proba(X), dtype=np.float64)


def write_blocking_model(path: Path, *, settings: AppConfig) -> Path:
    """A stand-in whose scoring of any clip longer than one window never ends in time."""
    return write_model(
        path, feature_size=_feature_size(settings), classifier_type=BlockingClassifier
    )
