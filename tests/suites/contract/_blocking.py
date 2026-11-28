"""The stand-in classifier whose scoring blocks, pickled into a legacy model file.

A worker that loads that file imports this module to unpickle the class, so it
imports nothing from SER or from the rest of the suite.
"""

from __future__ import annotations

import sys
import threading

import numpy as np
from numpy.typing import NDArray
from sklearn.neural_network import MLPClassifier

SCORING_AUDIT_EVENT = "ser.contract.scoring"
_BLOCK_S = 60.0


class BlockingClassifier(MLPClassifier):
    """Scores one window normally (the worker's warm-up, a clip of up to 3 s); for more,
    raises the audit event ``SCORING_AUDIT_EVENT`` and then blocks for a minute."""

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if len(X) > 1:
            sys.audit(SCORING_AUDIT_EVENT)
            threading.Event().wait(_BLOCK_S)
        return np.asarray(super().predict_proba(X), dtype=np.float64)
