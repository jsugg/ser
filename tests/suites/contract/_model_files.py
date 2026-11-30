"""Legacy ``fast`` pickles: the one module of the suite that uses private SER code.

The legacy envelope is SER's private pickle format and has no public writer, so the
unit suite's writer builds it. The suite needs legacy files for what only they show:
the refusal without the baseline opt-in, a baseline's identity, conversion by
``ser models convert``, a classifier whose scoring blocks (executable code cannot be
data-only), and the legacy branch of loading, scoring and memory. Every other model
the suite uses is written by ``_safe_model.py`` without SER.

Only the ``models`` fixture imports this module, inside the fixture; the private
import happens inside the function, so nothing that unpickles a model imports it.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from pathlib import Path

from sklearn.neural_network import MLPClassifier
from tests.suites.contract._safe_model import LIGHT_FEATURES, dimension, fix_output


def write_legacy_model(
    path: Path,
    *,
    features: Sequence[str] = LIGHT_FEATURES,
    seed: int = 0,
    classifier_type: type[MLPClassifier] = MLPClassifier,
    known: bool = False,
) -> Path:
    """A legacy envelope like ``ser --train`` writes, for the given feature groups; with
    ``known``, its classifier scores every input as ``_safe_model.known_scores()``."""
    from tests.suites.unit.analysis._stand_ins import write_model

    written = write_model(
        path, feature_size=dimension(features), seed=seed, classifier_type=classifier_type
    )
    if known:
        envelope = pickle.loads(written.read_bytes())
        fix_output(envelope["model"])
        written.write_bytes(pickle.dumps(envelope, protocol=pickle.HIGHEST_PROTOCOL))
    return written
