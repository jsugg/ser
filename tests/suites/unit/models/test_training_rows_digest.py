"""A fast model records the SHA-256 of the rows it was fitted on when training is asked to."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

import ser.__main__ as cli
from ser._internal.data import Utterance, data_loader
from ser._internal.models import artifact_persistence, fast_training, training_entrypoints
from ser._internal.models.artifact_safe import (
    ReadingPolicy,
    _frame,
    declare_reading_policy,
    encode_model,
    training_inventory_bytes,
    verify_artifact,
)
from ser.api import UtteranceAnalyzer
from ser.config import AppConfig, FeatureFlags, ModelsConfig

VARIABLE = "SER_TRAINING_INVENTORY_FILE"
IDS = ("ravdess:Actor_02/b.wav", "ravdess:Actor_01/a.wav", "ravdess:Actor_02/b.wav")


def _model() -> MLPClassifier:
    model = MLPClassifier(hidden_layer_sizes=(3,), max_iter=5, random_state=0)
    with pytest.warns(ConvergenceWarning):
        model.fit(np.random.default_rng(0).normal(size=(6, 193)), ["calm", "sad"] * 3)
    return model


def _fit_rows(sample_ids: Sequence[str]) -> list[Utterance]:
    return [
        Utterance(
            1,
            sample_id,
            "generated",
            Path(f"{index}.wav"),
            "calm",
            dataset_policy_id="open",
            dataset_license_id="CC0-1.0",
            source_url="https://example.org/generated",
        )
        for index, sample_id in enumerate(sample_ids)
    ]


def _persist(path: Path) -> dict[str, object]:
    return fast_training.persist_fast_model(
        _model(),
        path=path,
        model_revision="revision",
        feature_version=2,
        feature_flags=FeatureFlags(),
        fit_utterances=_fit_rows(IDS),
        split_ledger_digest="d" * 64,
    )


def _expected_inventory(sample_ids: Sequence[str]) -> bytes:
    return b"".join(
        json.dumps(
            {"stage": "fit", "sample_id": sample_id, "audio_sha256": None},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
        for sample_id in sorted(set(sample_ids))
    )


@pytest.mark.parametrize("value", [None, "", "   "])
def test_without_the_variable_training_records_no_rows_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(VARIABLE, raising=False)
    else:
        monkeypatch.setenv(VARIABLE, value)
    path = tmp_path / "ser_model.ser"
    manifest = _persist(path)
    provenance = manifest["provenance"]
    assert isinstance(provenance, dict)
    assert "training_rows_sha256" not in provenance
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ser_model.ser"]
    inspected = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)
    assert inspected.provenance is not None
    assert inspected.provenance.training_rows_sha256 is None


def test_with_the_variable_training_writes_its_inventory_and_records_its_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inventory = tmp_path / "rows.jsonl"
    monkeypatch.setenv(VARIABLE, str(inventory))
    path = tmp_path / "ser_model.ser"
    manifest = _persist(path)

    written = inventory.read_bytes()
    assert [json.loads(line) for line in written.splitlines()] == [
        {
            "schema": "ser.bench.training-inventory/v2",
            "stage": "fit",
            "sample_id": sample_id,
            "audio_sha256": None,
        }
        for sample_id in sorted(set(IDS))
    ]
    assert b"\r" not in written
    digest = hashlib.sha256(written).hexdigest()
    provenance = manifest["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["training_rows_sha256"] == digest
    inspected = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)
    assert inspected.provenance is not None
    assert inspected.provenance.training_rows_sha256 == digest


def test_the_inventory_is_one_canonical_line_per_distinct_row_in_code_point_order() -> None:
    assert training_inventory_bytes(IDS) == _expected_inventory(IDS)
    assert training_inventory_bytes(reversed(IDS)) == training_inventory_bytes(IDS)
    assert training_inventory_bytes(["mesd:é.wav"]) == (
        '{"audio_sha256":null,"sample_id":"mesd:é.wav","stage":"fit"}\n'.encode()
    )


def test_a_rows_digest_that_is_not_a_digest_is_refused() -> None:
    with pytest.raises(ValueError, match="training rows digest"):
        encode_model(_model(), model_id="m", feature_version=2, training_rows_sha256="A" * 64)


def test_declaring_a_reading_policy_keeps_the_rows_digest() -> None:
    data = encode_model(
        _model(),
        model_id="m",
        feature_version=2,
        enabled_features=("mfcc", "chroma", "mel", "contrast", "tonnetz"),
        training_rows_sha256="a" * 64,
    )
    declared = verify_artifact(
        declare_reading_policy(verify_artifact(data), ReadingPolicy(confidence_floor=0.5))
    )
    assert declared.training_rows_sha256 == "a" * 64
    assert verify_artifact(data).training_rows_sha256 == "a" * 64


def test_an_inventory_that_names_the_model_file_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    path = real / "ser_model.ser"
    path.write_bytes(b"previous model")
    for named in (path, tmp_path / "link" / "ser_model.ser"):
        monkeypatch.setenv(VARIABLE, str(named))
        with pytest.raises(ValueError, match=VARIABLE):
            _persist(path)
        assert path.read_bytes() == b"previous model"
        assert sorted(p.name for p in real.iterdir()) == ["ser_model.ser"]


def test_an_inventory_that_names_the_training_report_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    report = real / "training_report.json"
    monkeypatch.setenv(VARIABLE, str(tmp_path / "link" / "training_report.json"))
    with pytest.raises(ValueError, match=VARIABLE):
        fast_training.training_inventory_destination(real / "ser_model.ser", report)
    monkeypatch.setenv(VARIABLE, str(real / "rows.jsonl"))
    assert fast_training.training_inventory_destination(real / "ser_model.ser", report) == (
        real / "rows.jsonl"
    )
    monkeypatch.delenv(VARIABLE)
    assert fast_training.training_inventory_destination(real / "ser_model.ser", report) is None


def test_training_refuses_a_colliding_inventory_before_it_loads_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = AppConfig(
        emotions={"01": "calm"},
        models=ModelsConfig(folder=tmp_path, model_cache_dir=tmp_path / "c"),
    )
    monkeypatch.setenv(VARIABLE, str(settings.models.training_report_file))

    def _unexpected(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("training went ahead")

    hooks = fast_training.FastTrainingHooks(
        logger=logging.getLogger("test"),
        settings=settings,
        load_utterances=_unexpected,
        ensure_dataset_consents_for_training=_unexpected,
        create_classifier=_unexpected,
        evaluate_training_predictions=_unexpected,
        build_provenance_metadata=_unexpected,
        persist_fast_model=_unexpected,
        build_training_report=_unexpected,
        persist_training_report=_unexpected,
        default_backend_id="handcrafted",
        default_profile_id="fast",
    )
    with pytest.raises(ValueError, match=VARIABLE):
        fast_training.train_fast_model(hooks=hooks)


@pytest.mark.parametrize("failure", ["replace", "directory"])
def test_a_failed_model_publication_keeps_the_previous_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    inventory = tmp_path / "rows.jsonl"
    inventory.write_bytes(b"previous inventory\n")
    monkeypatch.setenv(VARIABLE, str(inventory))
    path = tmp_path / "ser_model.ser"
    if failure == "directory":
        path.mkdir()
        expected: type[BaseException] = OSError
    else:

        def interrupted(_source: object, _target: object) -> None:
            raise OSError("interrupted")

        monkeypatch.setattr(artifact_persistence.os, "replace", interrupted)
        expected = OSError
    with pytest.raises(expected):
        _persist(path)
    monkeypatch.undo()
    assert inventory.read_bytes() == b"previous inventory\n"
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == (["rows.jsonl", "ser_model.ser"] if failure == "directory" else ["rows.jsonl"])


def test_a_prepared_plan_fits_only_its_included_train_windows() -> None:
    ledger = [
        {
            "window_id": "train:0",
            "sample_id": "a:1.wav",
            "partition": "train",
            "class": "calm",
            "disposition": "included",
        },
        {
            "window_id": "train:1",
            "sample_id": "a:2.wav",
            "partition": "train",
            "class": "sad",
            "disposition": "dropped",
        },
        {
            "window_id": "dev:0",
            "sample_id": "a:3.wav",
            "partition": "dev",
            "class": "calm",
            "disposition": "included",
        },
    ]
    assert fast_training.prepared_window_ids(ledger, "train") == ["a:1.wav"]
    assert fast_training.prepared_window_ids(ledger, "dev") == ["a:3.wav"]


@pytest.mark.parametrize("case", ["count", "outside"])
def test_opted_in_training_refuses_fitted_rows_that_do_not_match_its_samples(
    case: str,
) -> None:
    rows = _fit_rows(["a:1.wav", "a:2.wav"])
    train_ids = ["a:1.wav", "a:1.wav", "a:2.wav"]
    windows = 3
    if case == "count":
        windows = 2
    else:
        train_ids = [*train_ids, "a:9.wav"]
        windows = 4
    with pytest.raises(ValueError, match="fitted"):
        fast_training.check_fitted_rows(train_ids, windows, rows)
    fast_training.check_fitted_rows(["a:1.wav", "a:1.wav", "a:2.wav"], 3, rows)


def test_inventory_directory_preserves_the_previous_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inventory = tmp_path / "rows.jsonl"
    inventory.mkdir()
    monkeypatch.setenv(VARIABLE, str(inventory))
    path = tmp_path / "ser_model.ser"
    path.write_bytes(b"previous model")

    with pytest.raises((ValueError, OSError)) as error:
        _persist(path)

    assert path.read_bytes() == b"previous model"
    assert inventory.is_dir()
    assert VARIABLE in str(error.value)


def test_publication_refuses_an_inventory_directory_before_replacing_the_model(
    tmp_path: Path,
) -> None:
    inventory = tmp_path / "rows.jsonl"
    inventory.mkdir()
    path = tmp_path / "ser_model.ser"
    path.write_bytes(b"previous model")

    with pytest.raises(IsADirectoryError):
        fast_training._publish(path, b"new model", inventory, b"new inventory")

    assert path.read_bytes() == b"previous model"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["rows.jsonl", "ser_model.ser"]


def _invalid_inventory_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination: str
) -> AppConfig:
    settings = AppConfig(
        emotions={"01": "calm"},
        models=ModelsConfig(folder=tmp_path / "models", model_cache_dir=tmp_path / "c"),
    )
    settings.models.folder.mkdir()
    alias = tmp_path / "link"
    alias.symlink_to(settings.models.folder, target_is_directory=True)
    paths = {
        "model": settings.models.model_file,
        "report": settings.models.training_report_file,
        "directory": settings.models.folder / "rows.jsonl",
    }
    paths["directory"].mkdir()
    monkeypatch.setenv(VARIABLE, str(alias / paths[destination].name))
    return settings


@pytest.mark.parametrize("destination", ["model", "report", "directory"])
def test_fast_entrypoint_refuses_invalid_inventory_before_manifest_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination: str
) -> None:
    settings = _invalid_inventory_settings(tmp_path, monkeypatch, destination)

    def unexpected_manifest_load(**_kwargs: object) -> None:
        pytest.fail("Fast readiness loaded the manifest with an invalid inventory destination")

    monkeypatch.setattr(data_loader, "load_utterances", unexpected_manifest_load)
    with pytest.raises(ValueError, match=VARIABLE):
        training_entrypoints.train_model(settings=settings)


@pytest.mark.parametrize("destination", ["model", "report", "directory"])
def test_cli_refuses_invalid_fast_inventory_before_training_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    destination: str,
) -> None:
    settings = _invalid_inventory_settings(tmp_path, monkeypatch, destination)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--train", "--preflight", "strict"])
    monkeypatch.setattr(cli, "run_restricted_backend_cli_gate", lambda **_kwargs: ((), None))

    def unexpected_preflight(**_kwargs: object) -> None:
        pytest.fail("Startup preflight ran with an invalid inventory destination")

    monkeypatch.setattr(cli, "run_startup_preflight_cli_gate", unexpected_preflight)
    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert VARIABLE in caplog.text


def _record_validation_indices(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    from sklearn.neural_network import _multilayer_perceptron as sklearn_mlp

    held: list[tuple[int, ...]] = []
    real_split = sklearn_mlp.train_test_split

    def record_split(x: np.ndarray, *args: Any, **kwargs: Any) -> list[Any]:
        result = cast(list[Any], real_split(x, *args, **kwargs))
        held.append(tuple(map(int, result[1][:, 0])))
        return result

    # MLPClassifier._fit_stochastic uses this module's train_test_split after _initialize
    # advances _random_state. Column zero gives the original row index in X_val.
    monkeypatch.setattr(sklearn_mlp, "train_test_split", record_split)
    return held


@pytest.mark.parametrize("n_rows", [40, 67])
@pytest.mark.parametrize("seed", [0, 17])
@pytest.mark.parametrize("n_classes", [2, 3, 4])
@pytest.mark.parametrize("weighted", [False, True])
def test_inventory_matches_estimator_validation_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n_rows: int,
    seed: int,
    n_classes: int,
    weighted: bool,
) -> None:
    from ser._internal.models.training_inventory import capture_early_stopping

    monkeypatch.setenv(VARIABLE, str(tmp_path / "rows.jsonl"))
    held = _record_validation_indices(monkeypatch)
    vectors = np.random.default_rng(3).normal(size=(n_rows, 6))
    vectors[:, 0] = np.arange(n_rows)
    labels = [f"class-{index % n_classes}" for index in range(n_rows)]
    model = MLPClassifier(
        hidden_layer_sizes=(3,), max_iter=1, random_state=seed, early_stopping=True
    )
    weights = np.linspace(0.5, 1.5, n_rows) if weighted else None
    with capture_early_stopping(model), pytest.warns(ConvergenceWarning):
        model.fit(vectors, labels, sample_weight=weights)

    assert len(held) == 1
    assert vars(model)["_inventory_validation_indices"] == held[0]


def test_early_stopping_inventory_keeps_the_seeded_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vectors = np.random.default_rng(15).normal(size=(40, 193))
    vectors[:, 0] = np.arange(len(vectors))
    labels = ["calm", "sad"] * 20
    ids = [f"ravdess:{index}.wav" for index in range(len(vectors))]
    samples = _fit_rows(ids)
    held = _record_validation_indices(monkeypatch)
    monkeypatch.setenv("SER_MODEL_CREATED_AT", "2026-12-01T00:00:00+00:00")
    inventory = tmp_path / "rows.jsonl"

    def train_and_export(path: Path) -> bytes:
        model = MLPClassifier(
            hidden_layer_sizes=(3,), max_iter=5, random_state=0, early_stopping=True
        )
        with pytest.warns(ConvergenceWarning):
            fast_training._fit_fast_classifier(
                model, vectors, labels, ids, logger=logging.getLogger(__name__)
            )
        fast_training.persist_fast_model(
            model,
            path=path,
            model_revision="revision",
            feature_version=2,
            feature_flags=FeatureFlags(),
            fit_utterances=samples,
            train_windows=ids,
            split_ledger_digest="d" * 64,
        )
        return path.read_bytes()

    monkeypatch.delenv(VARIABLE, raising=False)
    without_inventory = train_and_export(tmp_path / "without.ser")
    assert len(held[0]) == 4
    expected = {ids[index] for index in held[0]}
    monkeypatch.setenv(VARIABLE, str(inventory))
    with_inventory = verify_artifact(train_and_export(tmp_path / "with.ser"))
    provenance = with_inventory.manifest["provenance"]
    assert isinstance(provenance, dict)
    assert (
        provenance.pop("training_rows_sha256") == hashlib.sha256(inventory.read_bytes()).hexdigest()
    )
    assert _frame(with_inventory.manifest, with_inventory.payload) == without_inventory
    records = [json.loads(line) for line in inventory.read_bytes().splitlines()]
    assert {row["sample_id"] for row in records if row["stage"] == "early_stop"} == expected
    assert {row["sample_id"] for row in records if row["stage"] == "fit"} == set(ids)


def test_inventory_capture_keeps_rng_state_and_restores_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sklearn.neural_network import _multilayer_perceptron as sklearn_mlp

    from ser._internal.models.training_inventory import capture_early_stopping

    original = sklearn_mlp.train_test_split
    vectors = np.random.default_rng(3).normal(size=(40, 6))
    labels = ["calm", "sad"] * 20
    baseline = MLPClassifier(
        hidden_layer_sizes=(3,), max_iter=3, random_state=7, early_stopping=True
    )
    model = MLPClassifier(hidden_layer_sizes=(3,), max_iter=3, random_state=7, early_stopping=True)
    monkeypatch.delenv(VARIABLE, raising=False)
    with capture_early_stopping(baseline), pytest.warns(ConvergenceWarning):
        baseline.fit(vectors, labels)
    assert sklearn_mlp.train_test_split is original

    monkeypatch.setenv(VARIABLE, str(tmp_path / "rows.jsonl"))
    with capture_early_stopping(model), pytest.warns(ConvergenceWarning):
        assert sklearn_mlp.train_test_split is not original
        model.fit(vectors, labels)
    assert sklearn_mlp.train_test_split is original
    np.testing.assert_equal(
        vars(model)["_random_state"].get_state(), vars(baseline)["_random_state"].get_state()
    )

    with pytest.raises(RuntimeError, match="fit interrupted"), capture_early_stopping(model):
        raise RuntimeError("fit interrupted")
    assert sklearn_mlp.train_test_split is original


@pytest.mark.filterwarnings("ignore:Stochastic Optimizer")
def test_overlapping_fits_observe_only_their_own_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from sklearn.neural_network import _multilayer_perceptron as sklearn_mlp

    from ser._internal.models.training_inventory import capture_early_stopping

    monkeypatch.setenv(VARIABLE, str(tmp_path / "rows.jsonl"))
    held = _record_validation_indices(monkeypatch)
    original = sklearn_mlp.train_test_split
    vectors = np.random.default_rng(3).normal(size=(60, 6))
    vectors[:, 0] = np.arange(len(vectors))
    labels = ["calm", "sad"] * 30
    first = MLPClassifier(hidden_layer_sizes=(3,), max_iter=1, early_stopping=True, random_state=2)
    second = MLPClassifier(hidden_layer_sizes=(3,), max_iter=1, early_stopping=True, random_state=8)
    second_ready = Event()
    first_finished = Event()

    def fit_second() -> None:
        with capture_early_stopping(second):
            second_ready.set()
            assert first_finished.wait(timeout=10)
            second.fit(vectors, labels)

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            with capture_early_stopping(first):
                other = executor.submit(fit_second)
                assert second_ready.wait(timeout=10)
                first.fit(vectors[:40], labels[:40])
            assert sklearn_mlp.train_test_split is not original
        finally:
            first_finished.set()
        other.result(timeout=10)

    assert sklearn_mlp.train_test_split is original
    assert [vars(model)["_inventory_validation_indices"] for model in (first, second)] == held


@pytest.mark.parametrize("hook_present", [False, True], ids=["missing-hook", "no-call"])
def test_unobserved_validation_records_ambiguous_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hook_present: bool,
) -> None:
    from sklearn.neural_network import _multilayer_perceptron as sklearn_mlp

    from ser._internal.models.training_inventory import (
        capture_early_stopping,
        staged_inventory_bytes,
    )

    monkeypatch.setenv(VARIABLE, str(tmp_path / "rows.jsonl"))
    if not hook_present:
        monkeypatch.delattr(sklearn_mlp, "train_test_split")
    vectors = np.random.default_rng(3).normal(size=(40, 6))
    labels = ["calm", "sad"] * 20
    # The solver fits the estimator without calling the stochastic validation hook.
    model = MLPClassifier(
        hidden_layer_sizes=(3,), max_iter=1, solver="lbfgs", random_state=2, early_stopping=True
    )
    with capture_early_stopping(model), pytest.warns(ConvergenceWarning):
        model.fit(vectors, labels)

    ids = [f"ravdess:{index}.wav" for index in range(len(vectors))]
    inventory = staged_inventory_bytes(model, ids, _fit_rows(ids), ())
    rows = [json.loads(line) for line in inventory.splitlines()]
    assert len(rows) == len(ids)
    assert {row["sample_id"] for row in rows} == set(ids)
    assert {row["stage"] for row in rows} == {"fit_or_early_stop"}
    assert sum("fit_or_early_stop" in record.message for record in caplog.records) == 1
    if not hook_present:
        assert not hasattr(sklearn_mlp, "train_test_split")


def test_torch_validation_rows_keep_their_own_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.heads.torch_trainer import TorchHeadTrainConfig
    from ser._internal.models.medium_training_preparation import persist_encoder_model
    from ser._internal.models.training_execution import execute_default_profile_training
    from ser._internal.models.training_support import create_classifier
    from ser._internal.models.training_types import TrainingEvaluation

    monkeypatch.setenv("SER_HEAD_TRAINER", "torch")
    inventory = tmp_path / "rows.jsonl"
    monkeypatch.setenv(VARIABLE, str(inventory))
    settings = AppConfig(
        emotions={"01": "calm", "02": "sad"},
        models=ModelsConfig(folder=tmp_path, model_cache_dir=tmp_path / "cache"),
    )
    vectors = np.random.default_rng(3).normal(size=(12, 16))
    ids = [f"ravdess:{index}.wav" for index in range(10)]

    def persist(model: object, _metadata: dict[str, object]) -> Path:
        path, _ = persist_encoder_model(
            model,
            settings=settings,
            encoder_model_id=default_profile_model_id("accurate"),
            train_windows=ids,
            fitted_count=len(ids),
            train_utterances=_fit_rows(ids),
            split_digest="a" * 64,
            profile="accurate",
        )
        return path

    execute_default_profile_training(
        create_classifier=lambda: create_classifier(settings),
        x_train=vectors[:8],
        y_train=["calm", "sad"] * 4,
        x_test=vectors[-2:],
        y_test=["calm", "sad"],
        test_meta=[],
        min_support=1,
        evaluate_predictions=lambda **_kwargs: TrainingEvaluation(1.0, 1.0, 1.0, {}),
        attach_grouped_metrics=lambda **kwargs: kwargs["ser_metrics"],
        build_model_artifact=lambda _model: {},
        extract_artifact_metadata=lambda _artifact: {},
        persist_model_artifacts=persist,
        torch_head_config=TorchHeadTrainConfig(hidden_dims=(3,), max_epochs=2),
        x_dev=vectors[8:10],
        y_dev=["calm", "sad"],
        dev_sample_ids=ids[-2:],
    )
    records = [json.loads(line) for line in inventory.read_bytes().splitlines()]
    assert {row["sample_id"] for row in records if row["stage"] == "fit"} == set(ids[:8])
    assert {row["sample_id"] for row in records if row["stage"] == "early_stop"} == set(ids[-2:])
