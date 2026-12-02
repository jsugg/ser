"""Fast training gives the same model whatever the caller's native thread pools."""

from __future__ import annotations

import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from ser._internal.data import Utterance
from ser._internal.data.data_loader import CheckedFastData
from ser._internal.models import fast_training, training_support
from ser._internal.models.training_orchestration import (
    TrainingOperation,
    training_operation_scope,
)
from ser.config import AppConfig

_LABELS = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")


class _Evaluation:
    accuracy = macro_f1 = uar = 1.0
    ser_metrics: dict[str, object] = {}


class _Run:
    def __init__(self) -> None:
        self.models: list[fast_training.EmotionClassifier] = []
        self.predictions: list[list[str]] = []
        self.reports: list[dict[str, object]] = []


def _hooks(
    tmp_path: Path,
    run: _Run,
    create_classifier: object,
    rows: tuple[np.ndarray, np.ndarray, list[str], list[str]],
) -> fast_training.FastTrainingHooks:
    settings = AppConfig(emotions={}, tmp_folder=tmp_path / "tmp")
    utterances = tuple(
        Utterance(
            1,
            f"clip-{index}",
            "generated",
            tmp_path / f"{index}.wav",
            _LABELS[index % len(_LABELS)],
            speaker_id=f"speaker-{index // 2}",
        )
        for index in range(32)
    )
    _, x_test, y_train, _ = rows

    def _evaluate(*, y_true: list[str], y_pred: list[str]) -> _Evaluation:
        run.predictions.append(y_pred)
        return _Evaluation()

    def _persist(model: fast_training.EmotionClassifier, **_kwargs: object) -> dict[str, object]:
        run.models.append(model)
        return {}

    def _report(**kwargs: object) -> dict[str, object]:
        run.reports.append(kwargs)
        return dict(kwargs)

    return fast_training.FastTrainingHooks(
        logger=logging.getLogger(__name__),
        settings=settings,
        load_utterances=lambda: utterances,
        ensure_dataset_consents_for_training=lambda *, utterances: None,
        load_checked_data=lambda _utterances: CheckedFastData(
            rows,
            [
                f"clip-{8 * (index % 4) + _LABELS.index(label)}"
                for index, label in enumerate(y_train)
            ],
            [f"clip-{index % 32}" for index in range(len(x_test))],
        ),
        create_classifier=create_classifier,  # type: ignore[arg-type]
        evaluate_training_predictions=_evaluate,
        build_provenance_metadata=lambda **_kwargs: {},
        persist_fast_model=_persist,
        build_training_report=_report,
        persist_training_report=lambda report, path: None,
        default_backend_id="handcrafted",
        default_profile_id="fast",
    )


def _generated_rows() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    rng = np.random.default_rng(7)
    count = 3000
    classes = rng.integers(0, len(_LABELS), size=count)
    centres = rng.normal(size=(len(_LABELS), 193))
    scales = np.exp(rng.normal(0.0, 2.0, size=193))
    x = (0.6 * centres[classes] + rng.normal(size=(count, 193))) * scales
    y = [_LABELS[item] for item in classes]
    split = 2400
    return x[:split], x[split:], y[:split], y[split:]


def _thread_counts() -> set[int]:
    return {pool["num_threads"] for pool in threadpool_info()}


def _train(hooks: fast_training.FastTrainingHooks) -> None:
    with training_operation_scope(TrainingOperation()), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fast_training.train_fast_model(hooks=hooks)


def test_fast_fit_is_identical_at_one_two_and_four_native_threads(tmp_path: Path) -> None:
    run = _Run()
    settings = AppConfig(emotions={})
    hooks = _hooks(
        tmp_path, run, lambda: training_support.create_classifier(settings), _generated_rows()
    )
    for threads in (1, 2, 4):
        with threadpool_limits(limits=threads):
            assert _thread_counts() == {threads}
            _train(hooks)

    first, *others = (pickle.dumps(model) for model in run.models)
    assert len(others) == 2
    assert all(other == first for other in others)
    assert run.predictions[1] == run.predictions[0] == run.predictions[2]
    model = run.models[0]
    assert isinstance(model, Pipeline)
    _, classifier = model.steps[-1]
    assert isinstance(classifier, MLPClassifier)
    assert classifier.hidden_layer_sizes == (256,)
    assert classifier.alpha == 1.0
    assert classifier.early_stopping is True
    assert classifier.n_iter_no_change == 10
    assert classifier.random_state == 42
    assert classifier.batch_size == 256
    assert classifier.solver == "adam"


@pytest.mark.parametrize("long_windows", [1, 3, 7])
def test_fast_weights_balance_classes_and_utterances(long_windows: int) -> None:
    sample_ids = ["a", "b", "c", *(["d"] * long_windows)]
    labels = ["happy", "happy", "happy", *(["sad"] * long_windows)]
    weights = fast_training._utterance_balanced_weights(sample_ids, labels)
    assert weights.mean() == pytest.approx(1.0)
    assert weights[:3].sum() == pytest.approx(weights[3:].sum())
    np.testing.assert_allclose(
        weights / len(weights), [1 / 6] * 3 + [1 / (2 * long_windows)] * long_windows
    )


@pytest.mark.parametrize(
    "labels",
    [
        ["happy", "sad"] * 3,
        ["happy"] * 29 + ["sad"],
        list(_LABELS) * 3,
    ],
)
def test_fast_fit_disables_early_stopping_when_validation_cannot_stratify(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, labels: list[str]
) -> None:
    run = _Run()
    settings = AppConfig(emotions={})
    rng = np.random.default_rng(3)
    y_test: list[str] = list(_LABELS[:4])
    rows = (rng.normal(size=(len(labels), 3)), rng.normal(size=(4, 3)), labels, y_test)
    hooks = _hooks(tmp_path, run, lambda: training_support.create_classifier(settings), rows)
    with caplog.at_level(logging.INFO):
        _train(hooks)
    [model] = run.models
    assert isinstance(model, Pipeline)
    _, classifier = model.steps[-1]
    assert isinstance(classifier, MLPClassifier)
    assert classifier.early_stopping is False
    assert "Skipping fast MLP early stopping" in caplog.text


class _ThreadRecorder:
    def __init__(self, seen: list[set[int]], *, fail: bool = False) -> None:
        self.seen = seen
        self.fail = fail

    def fit(self, x_rows: np.ndarray, labels: list[str]) -> None:
        self.seen.append(_thread_counts())
        if self.fail:
            raise RuntimeError("fit failed")

    def predict(self, x_rows: np.ndarray) -> np.ndarray:
        self.seen.append(_thread_counts())
        return np.asarray([_LABELS[0]] * len(x_rows))


def _small_rows() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    return np.zeros((8, 3)), np.zeros((4, 3)), list(_LABELS), list(_LABELS[:4])


@pytest.mark.parametrize("fail", [False, True])
def test_fast_training_limits_its_fit_and_restores_the_callers_pools(
    tmp_path: Path, fail: bool
) -> None:
    seen: list[set[int]] = []
    run = _Run()
    hooks = _hooks(tmp_path, run, lambda: _ThreadRecorder(seen, fail=fail), _small_rows())
    with threadpool_limits(limits=3):
        if fail:
            with pytest.raises(RuntimeError, match="fit failed"):
                _train(hooks)
        else:
            _train(hooks)
        assert _thread_counts() == {3}

    expected = [{fast_training.FIT_THREAD_LIMIT}] * (1 if fail else 2)
    assert seen == expected


class _RecordingScaler(StandardScaler):
    seen: list[set[int]] = []

    def fit(self, X: object, y: object = None, sample_weight: object = None) -> _RecordingScaler:
        assert sample_weight is None
        type(self).seen.append(_thread_counts())
        fitted: _RecordingScaler = super().fit(X, y, sample_weight)
        return fitted


def test_the_scaler_is_fitted_inside_the_limit_too(tmp_path: Path) -> None:
    _RecordingScaler.seen = []
    run = _Run()
    settings = AppConfig(emotions={})

    def _pipeline() -> Pipeline:
        pipeline = training_support.create_classifier(settings)
        assert isinstance(pipeline, Pipeline)
        assert isinstance(pipeline.steps[0][1], StandardScaler)
        pipeline.steps[0] = ("scaler", _RecordingScaler())
        return pipeline

    rng = np.random.default_rng(3)
    y_train: list[str] = [*_LABELS, *_LABELS]
    y_test: list[str] = list(_LABELS[:4])
    rows = (rng.normal(size=(16, 3)), rng.normal(size=(4, 3)), y_train, y_test)
    hooks = _hooks(tmp_path, run, _pipeline, rows)
    with threadpool_limits(limits=3):
        _train(hooks)

    assert _RecordingScaler.seen == [{fast_training.FIT_THREAD_LIMIT}]


def test_fast_training_report_records_the_fit_thread_limit(tmp_path: Path) -> None:
    run = _Run()
    hooks = _hooks(tmp_path, run, lambda: _ThreadRecorder([]), _small_rows())
    _train(hooks)

    [report] = run.reports
    controls = report["data_controls"]
    assert isinstance(controls, dict)
    assert controls["fit_thread_limit"] == fast_training.FIT_THREAD_LIMIT == 1
