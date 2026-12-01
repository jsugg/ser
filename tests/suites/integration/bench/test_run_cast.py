"""The float32 cast of protocol 2.2 against the real public analyser."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from tests.suites.contract._safe_model import write_safe_model
from tests.suites.integration.bench.test_observe_analyzer import CALL, _card

from ser._internal.bench.observe import open_observer
from ser._internal.bench.run import call_samples
from ser.config import reload_settings


def test_samples_beyond_float32_reach_the_call_as_infinities_and_return_unreadable(
    tmp_path: Path,
) -> None:
    card = _card(write_safe_model(tmp_path / "model.ser"), tmp_path)
    samples = np.tile([1e100, -1e100], 8000)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("error")
        cast = call_samples(samples)
    assert shown == []
    assert cast.dtype == np.float32
    assert np.isinf(cast).all()
    with open_observer(card, CALL, reload_settings()) as observer:
        row = observer.observe("synth-alpha", "synth-alpha:a.wav", cast, 16_000)
    assert (row["outcome"], row["status"], row["probabilities"]) == ("returned", "unreadable", None)
