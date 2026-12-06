"""Collect the stages and audio identities bound to an exported training inventory."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from threading import Lock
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

type _Split = Callable[..., list[Any]]

_VALIDATION_SPLITS: ContextVar[list[tuple[int, ...]] | None] = ContextVar(
    "_VALIDATION_SPLITS", default=None
)
_SPLIT_LOCK = Lock()
_split_users = 0
_original_split: _Split | None = None


def _classifier(model: object) -> object:
    return model.steps[-1][1] if isinstance(model, Pipeline) and model.steps else model


def _split_with_indices(split: _Split) -> _Split:
    def capture(*arrays: Any, **kwargs: Any) -> list[Any]:
        observed = _VALIDATION_SPLITS.get()
        if observed is None or not arrays:
            return split(*arrays, **kwargs)
        shape = getattr(arrays[0], "shape", ())
        if not shape:
            return split(*arrays, **kwargs)
        # sklearn draws one set of indices and applies it to every supplied array.
        result = split(*arrays, np.arange(shape[0]), **kwargs)
        observed.append(tuple(map(int, result[-1])))
        return result[:-2]

    return capture


@contextmanager
def _observe_validation_splits() -> Iterator[list[tuple[int, ...]]]:
    global _original_split, _split_users

    observed: list[tuple[int, ...]] = []
    try:
        namespace = import_module("sklearn.neural_network._multilayer_perceptron").__dict__
    except ImportError:
        yield observed
        return

    with _SPLIT_LOCK:
        if _split_users == 0:
            split = cast(_Split | None, namespace.get("train_test_split"))
            if callable(split):
                _original_split = split
                namespace["train_test_split"] = _split_with_indices(split)
        _split_users += 1

    # Concurrent fits share the wrapper but only an active context records its rows.
    token = _VALIDATION_SPLITS.set(observed)
    try:
        yield observed
    finally:
        _VALIDATION_SPLITS.reset(token)
        with _SPLIT_LOCK:
            _split_users -= 1
            if _split_users == 0 and _original_split is not None:
                namespace["train_test_split"] = _original_split
                _original_split = None


@contextmanager
def capture_early_stopping(model: object) -> Iterator[None]:
    """Record the validation rows sklearn actually uses."""
    classifier = _classifier(model)
    if not isinstance(classifier, MLPClassifier):
        yield
        return
    state = vars(classifier)
    state.pop("_inventory_validation_indices", None)
    if not classifier.early_stopping or not os.environ.get(TRAINING_INVENTORY_ENV, "").strip():
        yield
        return

    with _observe_validation_splits() as observed:
        yield
    if len(observed) == 1:
        state["_inventory_validation_indices"] = observed[0]
    else:
        state["_inventory_validation_indices"] = None
        logging.getLogger(__name__).warning(
            "Could not observe the early-stopping split. Recording rows as fit_or_early_stop."
        )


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
        Sequence[int] | None, getattr(_classifier(model), "_inventory_validation_indices", ())
    )
    validation = holdout | {train_windows[index] for index in sklearn_indices or ()}
    fit_stage = "fit_or_early_stop" if sklearn_indices is None else "fit"
    stages = {
        fit_stage: {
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
