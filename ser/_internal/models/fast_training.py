"""Fast-profile training workflow helpers extracted from emotion_model."""

from __future__ import annotations

import errno
import hashlib
import logging
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from ser import __version__
from ser._internal.analysis.fast import fast_window_spans, pool_fast_scores
from ser._internal.analysis.pipeline import validated_scores
from ser._internal.data import Utterance
from ser._internal.data.data_loader import CheckedFastData
from ser._internal.data.dataset_prepare import SUPPORTED_DATASETS
from ser._internal.data.test_only_datasets import test_only_marker
from ser._internal.features.feature_extractor import (
    decode_fast_training_audio,
    fast_feature_contract,
)
from ser._internal.models.artifact_persistence import atomic_write_bytes
from ser._internal.models.artifact_safe import (
    Calibration,
    VerifiedArtifact,
    declare_calibration,
    encode_model,
    model_created_at,
    scaled_probabilities,
    verify_artifact,
)
from ser._internal.models.dataset_splitting import (
    fast_split_digest,
    split_utterances,
    split_utterances_three_way,
)
from ser._internal.models.training_inventory import (
    TRAINING_INVENTORY_ENV,
    capture_early_stopping,
    staged_inventory_bytes,
)
from ser._internal.models.training_orchestration import (
    build_training_robustness_provenance,
    canonical_train_partition,
    current_training_state,
    prepare_until_quarantine_stable,
    publish_prepared_features,
    read_prepared_feature_payload,
    training_meta_sample_ids,
    validate_operation_plan,
)
from ser._internal.models.training_preparation import can_early_stop
from ser._internal.models.training_readiness import TrainingMode
from ser._internal.utils.audio_utils import CANONICAL_SAMPLE_RATE
from ser._internal.utils.feature_version import CURRENT_FEATURE_VERSION
from ser.config import AppConfig, FeatureFlags, NeuralNetConfig
from ser.runtime.contracts import LicenceClass, LicenceRecord, TrainingAudioForm

type EmotionClassifier = MLPClassifier | Pipeline
type _CalibrationExample = tuple[Utterance, NDArray[np.float64]]


# The fit's matrix products sum in an order set by the native thread count.
FIT_THREAD_LIMIT = 1


def validate_fast_feature_contract(
    metadata: Mapping[str, object] | None,
    flags: FeatureFlags,
    *,
    feature_version: int = CURRENT_FEATURE_VERSION,
) -> None:
    expected = fast_feature_contract(flags, feature_version=feature_version)
    if metadata is None or metadata.get("model_revision") != expected:
        raise ValueError(
            f"Incompatible fast feature contract: expected {expected!r}; retrain or prepare again."
        )


class TrainingEvaluationLike(Protocol):
    """Minimal training-evaluation payload used by report generation."""

    @property
    def accuracy(self) -> float: ...

    @property
    def macro_f1(self) -> float: ...

    @property
    def uar(self) -> float: ...

    @property
    def ser_metrics(self) -> dict[str, object]: ...


class EvaluateTrainingPredictionsFn(Protocol):
    """Callable contract for training evaluation from true/pred labels."""

    def __call__(
        self,
        *,
        y_true: list[str],
        y_pred: list[str],
    ) -> TrainingEvaluationLike: ...


class EnsureDatasetConsentsFn(Protocol):
    """Callable contract for dataset consent enforcement."""

    def __call__(self, *, utterances: list[Utterance]) -> None: ...


class PersistTrainingReportFn(Protocol):
    """Callable contract for training-report persistence."""

    def __call__(self, report: dict[str, object], path: Path) -> None: ...


class PersistFastModelFn(Protocol):
    def __call__(
        self,
        model: EmotionClassifier,
        /,
        *,
        path: Path,
        model_revision: str,
        feature_version: int,
        feature_flags: FeatureFlags,
        fit_utterances: Sequence[Utterance],
        split_ledger_digest: str,
        calibration_examples: Sequence[_CalibrationExample] = (),
        train_windows: Sequence[str] = (),
    ) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class FastTrainingHooks:
    """Dependency hooks required by the extracted fast training workflow."""

    logger: logging.Logger
    settings: AppConfig
    load_utterances: Callable[[], Sequence[Utterance] | None]
    ensure_dataset_consents_for_training: EnsureDatasetConsentsFn
    create_classifier: Callable[[], EmotionClassifier]
    evaluate_training_predictions: EvaluateTrainingPredictionsFn
    build_provenance_metadata: Callable[..., dict[str, object]]
    persist_fast_model: PersistFastModelFn
    build_training_report: Callable[..., dict[str, object]]
    persist_training_report: PersistTrainingReportFn
    default_backend_id: str
    default_profile_id: str
    load_checked_data: Callable[[Sequence[Utterance]], CheckedFastData | None] | None = None


_DATASET_LICENCE_CLASSES: dict[str, LicenceClass] = {
    "open": "open",
    "share_alike": "share-alike",
    "noncommercial": "non-commercial",
    "research_only": "research-only",
    "academic_only": "academic-only",
}


def _training_licences(utterances: Sequence[Utterance]) -> tuple[LicenceRecord, ...]:
    licences: dict[str, LicenceRecord] = {}
    for sample in utterances:
        descriptor = SUPPORTED_DATASETS.get(sample.corpus)
        licence = sample.dataset_license_id
        source = sample.source_url
        policy = sample.dataset_policy_id
        if descriptor is not None:
            if (licence and licence.casefold() != descriptor.license_id.casefold()) or (
                policy and policy != descriptor.policy_id
            ):
                raise ValueError("Fast training dataset licence conflicts with the catalogue.")
            licence = licence or descriptor.license_id
            source = source or descriptor.source_url
            policy = policy or descriptor.policy_id
        licence_class = _DATASET_LICENCE_CLASSES.get(policy or "")
        if not (licence and source and licence_class):
            raise ValueError(
                "Fast training requires a licence, policy and source for each dataset."
            )
        record = LicenceRecord(sample.corpus, licence, licence_class, source)
        if licences.setdefault(sample.corpus, record) != record:
            raise ValueError("Fast training dataset licence records conflict.")
    if not licences:
        raise ValueError("Fast training requires dataset licence records.")
    return tuple(licences[name] for name in sorted(licences))


def training_inventory_destination(
    *outputs: Path, settings: AppConfig | None = None
) -> Path | None:
    """The path ``SER_TRAINING_INVENTORY_FILE`` names, or ``None`` when it is unset or blank.

    Raises:
        ValueError: The path is a directory or, with its parent resolved, matches an output.
    """
    named = os.environ.get(TRAINING_INVENTORY_ENV, "").strip()
    if not named:
        return None
    destination = Path(named)
    if settings is not None:
        outputs = (*outputs, settings.models.model_file, settings.models.training_report_file)

    def resolved(path: Path) -> Path:
        return Path(os.path.realpath(path.parent)) / path.name

    if resolved(destination) in {resolved(output) for output in outputs}:
        raise ValueError(
            f"{TRAINING_INVENTORY_ENV} names a file training also writes; choose another path."
        )
    if destination.is_dir():
        raise ValueError(f"{TRAINING_INVENTORY_ENV} names a directory. Choose a file path.")
    return destination


def prepared_window_ids(window_ledger: Sequence[Mapping[str, object]], partition: str) -> list[str]:
    """Sample ids of a prepared partition's included windows, in payload order."""
    return training_meta_sample_ids(
        [
            row
            for row in window_ledger
            if row.get("partition") == partition and row.get("disposition") == "included"
        ]
    )


def check_fitted_rows(
    train_ids: Sequence[str], fitted_windows: int, fit_utterances: Sequence[Utterance]
) -> None:
    """The fitted windows are exactly the windows of ``fit_utterances``.

    Raises:
        ValueError: The window ids do not number the fitted windows, or name a sample
            that is not among ``fit_utterances``.
    """
    if len(train_ids) != fitted_windows or set(train_ids) != {
        item.sample_id for item in fit_utterances
    }:
        raise ValueError("The fitted windows do not match the fitted samples.")


def _publish(path: Path, data: bytes, inventory_path: Path | None, inventory: bytes | None) -> None:
    """Publishes the model, then the inventory; a failed model write leaves the old inventory."""
    if inventory_path is None or inventory is None:
        atomic_write_bytes(path, data)
        return
    descriptor, staged_name = tempfile.mkstemp(
        prefix=f".{inventory_path.name}.", suffix=".partial", dir=inventory_path.parent
    )
    staged = Path(staged_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(inventory)
            handle.flush()
            os.fsync(handle.fileno())
        if inventory_path.is_dir():
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(inventory_path))
        atomic_write_bytes(path, data)
        os.replace(staged, inventory_path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def expected_calibration_error(
    probabilities: NDArray[np.float64], targets: NDArray[np.intp]
) -> float:
    """Top-label ECE with the benchmark's ten equal-width confidence bins."""
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities[np.arange(len(targets)), predicted]
    bins = np.searchsorted(np.arange(1, 10) / 10, confidence, side="right")
    gap = np.bincount(bins, weights=(predicted == targets) - confidence, minlength=10)
    return float(np.abs(gap).sum() / len(targets))


def fit_temperature(
    probabilities_at: Callable[[float], NDArray[np.float64]], targets: NDArray[np.intp]
) -> Calibration:
    """Minimize mean utterance NLL and report ECE at the fitted temperature."""
    from scipy.optimize import minimize_scalar

    rows = np.arange(len(targets))

    def loss(probabilities: NDArray[np.float64]) -> float:
        true_probs = np.clip(probabilities[rows, targets], np.finfo(np.float64).tiny, 1.0)
        return float(-np.log(true_probs).mean())

    def objective(log_temperature: float) -> float:
        return loss(probabilities_at(math.exp(log_temperature)))

    # Pooling probabilities can make the loss nonconvex across multi-window utterances.
    # Locate a bracket on the log-temperature scale before refining the best candidate.
    grid = sorted({*np.linspace(math.log(0.05), math.log(50.0), 17).tolist(), 0.0})
    losses = [objective(point) for point in grid]
    best = min(range(len(grid)), key=lambda index: (losses[index], abs(grid[index])))
    result = cast(
        Mapping[str, float | bool],
        minimize_scalar(
            objective,
            bounds=(grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]),
            method="bounded",
        ),
    )
    log_temperature = (
        float(result["x"]) if result["success"] and result["fun"] < losses[best] else grid[best]
    )
    temperature = math.exp(log_temperature)
    return Calibration(
        temperature,
        len(targets),
        expected_calibration_error(probabilities_at(1.0), targets),
        expected_calibration_error(probabilities_at(temperature), targets),
    )


def _calibration_dev(
    samples: Sequence[Utterance], *, train_labels: Sequence[str], logger: logging.Logger
) -> Sequence[Utterance]:
    if os.getenv("SER_FAST_CALIBRATE", "").strip().lower() in {"0", "false", "no", "off"}:
        return ()
    labels = {sample.require_label() for sample in samples}
    if len(samples) < 10 or len(labels) < 2:
        logger.warning(
            "Skipping fast calibration. Need at least 10 dev utterances and two classes."
        )
        return ()
    if not labels.issubset(train_labels):
        logger.warning("Skipping fast calibration. Dev contains labels absent from training.")
        return ()
    return samples


def _group_dev_windows(
    samples: Sequence[Utterance], vectors: NDArray[np.float64], row_ids: Sequence[str]
) -> tuple[_CalibrationExample, ...]:
    if len(row_ids) != len(vectors):
        raise ValueError("Fast calibration rows lack exact per-window sample identities.")
    indices: dict[str, list[int]] = {sample.sample_id: [] for sample in samples}
    for index, sample_id in enumerate(row_ids):
        if sample_id in indices:
            indices[sample_id].append(index)
    if not all(indices.values()):
        raise ValueError("Fast calibration is missing dev windows.")
    return tuple((sample, vectors[indices[sample.sample_id]]) for sample in samples)


def _fit_dev_calibration(
    verified: VerifiedArtifact, examples: Sequence[_CalibrationExample]
) -> Calibration:
    classifier = verified.classifier
    spans = []
    logits = []
    for sample, vectors in examples:
        audio = decode_fast_training_audio(sample, feature_version=verified.feature_version)
        clip = fast_window_spans(audio.duration_seconds)
        if len(clip) != len(vectors):
            raise ValueError("Fast calibration dev windows do not match the utterance duration.")
        spans.append(clip)
        logits.append(classifier.logits(vectors))
    frame_logits = np.concatenate(logits)
    boundaries = np.cumsum([len(clip) for clip in spans[:-1]])
    targets = np.array(
        [verified.labels.index(sample.require_label()) for sample, _ in examples], dtype=np.intp
    )

    def probabilities_at(temperature: float) -> NDArray[np.float64]:
        frame_scores = np.split(scaled_probabilities(frame_logits, temperature), boundaries)
        probabilities: list[list[float]] = []
        for clip, values in zip(spans, frame_scores, strict=True):
            scores = pool_fast_scores(clip, verified.labels, values)
            normalized = validated_scores(scores, verified.labels, clip[-1][1])
            if normalized is None:
                raise ValueError("Invalid fast dev scores for calibration.")
            probabilities.append(list(normalized.labels.values()))
        return np.asarray(probabilities, dtype=np.float64)

    return fit_temperature(probabilities_at, targets)


def persist_fast_model(
    model: EmotionClassifier,
    *,
    path: Path,
    model_revision: str,
    feature_version: int,
    feature_flags: FeatureFlags,
    fit_utterances: Sequence[Utterance],
    split_ledger_digest: str,
    calibration_examples: Sequence[_CalibrationExample] = (),
    train_windows: Sequence[str] = (),
) -> dict[str, object]:
    """Write fitted fast weights and the training feature and data contract.

    With ``SER_TRAINING_INVENTORY_FILE`` set, publish the model with the staged
    inventory's SHA-256 before replacing the inventory file.
    """
    created_at = model_created_at()
    inventory_path = training_inventory_destination(path)
    inventory = (
        staged_inventory_bytes(
            model, train_windows, fit_utterances, [sample for sample, _ in calibration_examples]
        )
        if inventory_path
        else None
    )
    data = encode_model(
        model,
        model_id=model_revision,
        feature_version=feature_version,
        training_audio=TrainingAudioForm(CANONICAL_SAMPLE_RATE, 1, True),
        enabled_features=tuple(name for name, enabled in asdict(feature_flags).items() if enabled),
        datasets=_training_licences(
            (*fit_utterances, *(sample for sample, _ in calibration_examples))
        ),
        split_ledger_digest=split_ledger_digest,
        ser_version=__version__,
        created_at=created_at,
        training_rows_sha256=(
            hashlib.sha256(inventory).hexdigest() if inventory is not None else None
        ),
    )
    verified = verify_artifact(data)
    if calibration_examples:
        with threadpool_limits(limits=FIT_THREAD_LIMIT):
            calibration = _fit_dev_calibration(verified, calibration_examples)
        data = declare_calibration(verified, calibration)
        verified = verify_artifact(data)
    _publish(path, data, inventory_path, inventory)
    return verified.manifest


def _utterance_balanced_weights(
    sample_ids: Sequence[str], labels: Sequence[str]
) -> NDArray[np.float64]:
    """Divide each class's weight among its utterances, then among their windows."""
    window_counts = Counter(sample_ids)
    labels_by_sample = dict(zip(sample_ids, labels, strict=True))
    class_counts = Counter(labels_by_sample.values())
    weights: NDArray[np.float64] = np.array(
        [
            1.0 / (class_counts[labels_by_sample[sample_id]] * window_counts[sample_id])
            for sample_id in sample_ids
        ],
        dtype=np.float64,
    )
    weights /= float(weights.mean())
    return weights


def _fit_fast_classifier(
    model: EmotionClassifier,
    x_train: NDArray[np.float64],
    labels: list[str],
    sample_ids: Sequence[str],
    *,
    logger: logging.Logger,
) -> dict[str, object]:
    pipeline = model if isinstance(model, Pipeline) else None
    step, classifier = pipeline.steps[-1] if pipeline is not None else ("", model)
    if not isinstance(classifier, MLPClassifier):
        model.fit(x_train, labels)
        return {}

    if step == "classifier":
        defaults = NeuralNetConfig()
        classifier.set_params(early_stopping=True, n_iter_no_change=10)
        if classifier.hidden_layer_sizes == defaults.hidden_layer_sizes:
            classifier.set_params(hidden_layer_sizes=(256,))
        if classifier.alpha == defaults.alpha:
            classifier.set_params(alpha=1.0)
    if classifier.early_stopping and not can_early_stop(labels, classifier.validation_fraction):
        classifier.set_params(early_stopping=False)
        logger.info(
            "Skipping fast MLP early stopping: too few training windows per class for validation."
        )

    weights = _utterance_balanced_weights(sample_ids, labels)
    with capture_early_stopping(model):
        if pipeline is None:
            classifier.fit(x_train, labels, sample_weight=weights)
        else:
            pipeline.fit(x_train, labels, **{f"{step}__sample_weight": weights})

    return {
        "classifier": {
            "hidden_layer_sizes": classifier.hidden_layer_sizes,
            "alpha": classifier.alpha,
            "early_stopping": classifier.early_stopping,
            "n_iter_no_change": classifier.n_iter_no_change,
            "sample_weighting": "utterance_balanced",
        }
    }


def train_fast_model(*, hooks: FastTrainingHooks) -> None:
    """Runs the fast-profile training workflow via injected dependencies."""
    settings = hooks.settings
    model_created_at()
    inventory_requested = training_inventory_destination(settings=settings) is not None
    utterances_for_consent = hooks.load_utterances()
    if not utterances_for_consent:
        raise RuntimeError(
            "Dataset not loaded: fast training requires labeled utterances with speaker identity."
        )
    hooks.ensure_dataset_consents_for_training(utterances=list(utterances_for_consent))
    state = current_training_state()
    feature_version = state.operation.fast_feature_version
    revision = fast_feature_contract(settings.feature_flags, feature_version=feature_version)
    plan = None
    if state.operation.prepared_plan is not None:
        plan = validate_operation_plan(
            settings=settings,
            backend_id=hooks.default_backend_id,
            model_id="builtin",
            device="cpu",
            dtype="float64",
        )
    train_ids: list[str] = []
    test_ids: list[str] = []
    if plan is not None:
        payload = read_prepared_feature_payload(plan)
        validate_fast_feature_contract(
            payload.metadata, settings.feature_flags, feature_version=feature_version
        )
        x_train, x_test = payload.x_train, payload.x_test
        y_train, y_test = payload.y_train, payload.y_test
        train_ids = prepared_window_ids(plan.window_ledger, "train")
        test_ids = prepared_window_ids(plan.window_ledger, "test")
        calibration_vectors = payload.x_dev
        calibration_row_ids = prepared_window_ids(plan.window_ledger, "dev")
    else:
        checked_loader = hooks.load_checked_data
        if checked_loader is None:
            raise RuntimeError("Fast training requires the speaker-checked feature loader.")
        data = prepare_until_quarantine_stable(
            settings=settings,
            prepare=lambda: checked_loader(
                current_training_state().utterances or utterances_for_consent
            ),
        )
        if data is None:
            hooks.logger.error("Dataset not loaded. Please load the dataset first.")
            raise RuntimeError("Dataset not loaded. Please load the dataset first.")
        (x_train, x_test, y_train, y_test), train_ids, test_ids = data
        calibration_vectors = x_train
        calibration_row_ids = train_ids
    excluded = {record.sample_id for record in state.quarantine_records}
    inventory = [
        item
        for item in (state.utterances or utterances_for_consent)
        if item.sample_id not in excluded
    ]
    partitions: dict[str, list[Utterance]]
    if state.readiness is not None:
        train, dev, test, _ = split_utterances_three_way(
            samples=inventory, settings=settings, logger=hooks.logger
        )
        partitions = {"train": train, "dev": dev, "test": test}
    else:
        train, test, _ = split_utterances(samples=inventory, settings=settings, logger=hooks.logger)
        partitions = {"train": train, "test": test}
    split_digest = fast_split_digest(partitions)
    if state.operation.mode is TrainingMode.PREPARE_ONLY:
        readiness_utterances = list(state.utterances)
        publish_prepared_features(
            settings=settings,
            backend_id=hooks.default_backend_id,
            model_id="builtin",
            device="cpu",
            dtype="float64",
            utterances=readiness_utterances,
            x_train=np.asarray(x_train, dtype=np.float64),
            x_test=np.asarray(x_test, dtype=np.float64),
            y_train=y_train,
            y_test=y_test,
            metadata={
                "model_revision": revision,
                "split_digest": split_digest,
                "train_meta": [{"sample_id": i} for i in train_ids],
                "test_meta": [{"sample_id": i} for i in test_ids],
            },
            cache_namespace="fast_features",
            windowing_policy={"strategy": "analysis_windows", "feature_contract": revision},
            noise_statistics={},
        )
        return
    if plan is None and state.readiness is not None and state.utterances:
        x_train, y_train, train_ids, _ = canonical_train_partition(
            settings=settings,
            x_train=np.asarray(x_train, dtype=np.float64),
            y_train=y_train,
            train_metadata=train_ids,
            sample_id=lambda sample_id: sample_id,
        )
    model = hooks.create_classifier()
    hooks.logger.info(msg="Dataset loaded successfully.")

    with threadpool_limits(limits=FIT_THREAD_LIMIT):
        classifier_controls = _fit_fast_classifier(
            model, x_train, y_train, train_ids, logger=hooks.logger
        )
        hooks.logger.info(msg=f"Model trained with {len(x_train)} samples")
        y_pred = [str(item) for item in model.predict(x_test)]
    evaluation = hooks.evaluate_training_predictions(y_true=y_test, y_pred=y_pred)
    hooks.logger.info(msg=f"Accuracy: {evaluation.accuracy * 100:.2f}%")
    hooks.logger.info(msg=f"Macro F1 score: {evaluation.macro_f1:.4f}")
    hooks.logger.info(msg=f"UAR: {evaluation.uar:.4f}")

    provenance = hooks.build_provenance_metadata(
        settings=settings,
        backend_id=hooks.default_backend_id,
        profile=hooks.default_profile_id,
    )
    provenance = {
        **provenance,
        "training_robustness": build_training_robustness_provenance(),
    }
    model_path = settings.models.model_file
    fitted_ids = set(train_ids)
    fit_utterances = [item for item in partitions["train"] if item.sample_id in fitted_ids]
    calibration_utterances = _calibration_dev(
        partitions.get("dev", ()), train_labels=y_train, logger=hooks.logger
    )
    if inventory_requested or calibration_utterances:
        check_fitted_rows(train_ids, int(np.asarray(x_train).shape[0]), fit_utterances)
    if calibration_utterances and fitted_ids.union(test_ids).intersection(
        item.sample_id for item in calibration_utterances
    ):
        raise ValueError("Fast calibration dev utterances overlap fitted or test rows.")
    calibration_examples = (
        _group_dev_windows(calibration_utterances, calibration_vectors, calibration_row_ids)
        if calibration_utterances
        else ()
    )
    artifact_metadata = hooks.persist_fast_model(
        model,
        path=model_path,
        model_revision=revision,
        feature_version=feature_version,
        feature_flags=settings.feature_flags,
        fit_utterances=fit_utterances,
        split_ledger_digest=split_digest,
        calibration_examples=calibration_examples,
        train_windows=train_ids,
    )
    hooks.logger.info("Model saved (safe).")

    report_provenance = {
        **provenance,
        "training_robustness": build_training_robustness_provenance(),
        "dataset_ids": sorted({item.corpus for item in inventory}),
    }
    report_provenance.pop("dataset_glob_pattern", None)
    report = hooks.build_training_report(
        accuracy=evaluation.accuracy,
        macro_f1=evaluation.macro_f1,
        ser_metrics=evaluation.ser_metrics,
        train_samples=int(x_train.shape[0]),
        test_samples=int(x_test.shape[0]),
        feature_vector_size=int(x_train.shape[1]),
        labels=[*y_train, *y_test],
        artifacts=model_path,
        artifact_metadata=artifact_metadata,
        provenance=report_provenance,
        data_controls={
            "feature_contract": revision,
            "feature_version": feature_version,
            "split_digest": split_digest,
            "speaker_overlap_count": 0,
            "clip_counts": {name: len(clips) for name, clips in partitions.items()},
            "evaluation_unit": "window",
            "fit_thread_limit": FIT_THREAD_LIMIT,
            **classifier_controls,
            **test_only_marker(
                item.corpus
                for item in (*fit_utterances, *(sample for sample, _ in calibration_examples))
            ),
        },
    )
    skipped_clips = len(state.quarantine_records)
    report.pop("dataset_glob_pattern", None)
    report.update(
        dataset_corpus_samples=len(inventory) + skipped_clips,
        dataset_effective_samples=len(inventory),
        dataset_skipped_samples=skipped_clips,
    )
    hooks.persist_training_report(report, settings.models.training_report_file)
    hooks.logger.info(msg=f"Training report saved to {settings.models.training_report_file}")
