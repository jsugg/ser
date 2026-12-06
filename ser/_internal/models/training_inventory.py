"""Collect the stages and audio identities bound to an exported training inventory."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import copy
from typing import Any, cast

import numpy as np
import soundfile
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from ser._internal.bench.canonical_json import dumps_lines
from ser._internal.bench.contracts import (
    SCHEMA_STAGED_TRAINING_INVENTORY,
    Segment,
    TrainingInventoryEntry,
)
from ser._internal.data.manifest import Utterance

TRAINING_INVENTORY_ENV = "SER_TRAINING_INVENTORY_FILE"


def _classifier(model: object) -> object:
    return model.steps[-1][1] if isinstance(model, Pipeline) and model.steps else model


@contextmanager
def capture_early_stopping(model: object) -> Iterator[None]:
    """Record sklearn's validation indices without advancing the fitter's RNG."""
    classifier = _classifier(model)
    if not isinstance(classifier, MLPClassifier):
        yield
        return
    state = vars(classifier)
    state.pop("_inventory_validation_indices", None)
    if not classifier.early_stopping or not os.environ.get(TRAINING_INVENTORY_ENV, "").strip():
        yield
        return

    from sklearn.model_selection import train_test_split

    fitter: Any = classifier
    stochastic_fit = fitter._fit_stochastic
    previous_override = state.get("_fit_stochastic")

    def capture(x: np.ndarray, y: np.ndarray, *args: Any, **kwargs: Any) -> None:
        # Sklearn has initialized the weights at this point. Reuse a copy of its RNG
        # and the encoded targets it uses to stratify binary classification.
        _, validation = train_test_split(
            np.arange(len(x)),
            random_state=copy(fitter._random_state),
            test_size=classifier.validation_fraction,
            stratify=y if fitter.n_outputs_ == 1 else None,
        )
        stochastic_fit(x, y, *args, **kwargs)
        state["_inventory_validation_indices"] = tuple(map(int, validation))

    state["_fit_stochastic"] = capture
    try:
        yield
    finally:
        if previous_override is None:
            del state["_fit_stochastic"]
        else:
            state["_fit_stochastic"] = previous_override


def _audio_sha256(sample: Utterance) -> str | None:
    from ser._internal.bench.preprocess import decode_mono, pcm16k_sha256, resample_16k

    segment: Segment | None = None
    try:
        if sample.start_seconds is not None or sample.duration_seconds is not None:
            info = soundfile.info(sample.audio_path)
            start = round((sample.start_seconds or 0) * info.samplerate)
            stop = (
                info.frames
                if sample.duration_seconds is None
                else min(info.frames, start + round(sample.duration_seconds * info.samplerate))
            )
            segment = {"start": start, "end": stop}
        audio = resample_16k(decode_mono(sample.audio_path, segment))
    except (OSError, RuntimeError, ValueError):
        return None
    return pcm16k_sha256(audio) if np.isfinite(audio).all() else None


def staged_inventory_bytes(
    model: object,
    train_windows: Sequence[str],
    fitted: Sequence[Utterance],
    calibration: Sequence[Utterance],
) -> bytes:
    """Write one identity per utterance and stage in deterministic order."""
    fit_samples = {sample.sample_id: sample for sample in fitted}
    fit_hashes = {sample_id: _audio_sha256(sample) for sample_id, sample in fit_samples.items()}
    calibration_samples = {sample.sample_id: sample for sample in calibration}
    holdout = set(cast(Sequence[str], getattr(model, "_inventory_holdout_ids", ())))
    sklearn_indices = cast(
        Sequence[int], getattr(_classifier(model), "_inventory_validation_indices", ())
    )
    validation = holdout | {train_windows[index] for index in sklearn_indices}
    stages = {
        "fit": {
            sample_id: audio for sample_id, audio in fit_hashes.items() if sample_id not in holdout
        },
        "early_stop": {sample_id: fit_hashes.get(sample_id) for sample_id in validation},
        "calibrate": {
            sample_id: _audio_sha256(sample) for sample_id, sample in calibration_samples.items()
        },
    }
    return dumps_lines(
        TrainingInventoryEntry(
            schema=SCHEMA_STAGED_TRAINING_INVENTORY,
            stage=stage,
            sample_id=sample_id,
            audio_sha256=rows[sample_id],
        )
        for stage, rows in stages.items()
        for sample_id in sorted(rows)
    )
