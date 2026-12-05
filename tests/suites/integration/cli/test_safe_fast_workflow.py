"""Train and score a fast model using generated audio."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import soundfile as sf
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import ser
from ser._internal.analysis.audio_input import DecodedAudio, canonicalize, decode_file
from ser._internal.analysis.fast import extract_fast_windows
from ser._internal.data import Utterance
from ser._internal.data.manifest import SplitName
from ser._internal.features.feature_extractor import fast_feature_contract
from ser._internal.models.artifact_envelope import build_model_artifact
from ser._internal.models.artifact_safe import ReadingPolicy, encode_model, verify_artifact
from ser._internal.models.emotion_model import predict_emotions_detailed
from ser._internal.models.fast_model import FastArtifactLoadError
from ser._internal.repr import HandcraftedBackend
from ser._internal.runtime.profile_quality_gate import _build_fast_predictor
from ser._internal.utils.dsp import extract_feature_from_signal
from ser.api import AnalysisConfig, UtteranceAnalyzer, infer
from ser.config import FeatureFlags, reload_settings
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

_REFUSAL = (
    "Legacy fast pickle models load only with --allow-legacy-baseline or "
    "SER_ALLOW_LEGACY_BASELINE=true. Retrain with `ser --train` to move to the safe model format."
)
_WARNING = "Loading a legacy pickle analysis model is deprecated; use a safe model artifact."
_UNSCORABLE = (
    "This command scores only safe fast models trained on canonical 16 kHz audio. "
    "Retrain with `ser --train` to replace this one."
)
_CONVERT = (
    "This fast pickle records a feature contract. Convert it with matching training provenance "
    "into the models directory: `ser models convert --trust-pickle --provenance FILE OLD.pkl "
)
_CONVERT_ELSEWHERE = (
    "This fast pickle records a feature contract. The models directory cannot be written: "
    "convert it with matching training provenance into a writable directory you choose, "
    "`ser models convert --trust-pickle --provenance FILE OLD.pkl DIR/converted.ser`, then set "
    "SER_MODEL_FILE_NAME to the full path of DIR/converted.ser."
)


def _cli(
    root: Path, *args: str, use_worker: bool = False, **options: str
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SER_")}
    env.update(
        SER_DATA_DIR=str(root),
        SER_TMP_DIR=str(root / "tmp"),
        SER_ENABLE_PROFILE_PIPELINE=str(use_worker).lower(),
        SER_FAST_PROCESS_ISOLATION=str(use_worker).lower(),
        SER_DATASET_MANIFESTS=str(root / "samples.jsonl"),
        SER_MAX_WORKERS="1",
        PYTHONPATH=str(root),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        **options,
    )
    result = subprocess.run(
        [sys.executable, "-m", "ser", *args],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    printable = [os.path.relpath(arg, root) if arg.startswith(str(root)) else arg for arg in args]
    print(f"$ ser {' '.join(printable)} (worker={use_worker})")
    print(result.stdout.replace(str(root), "."))
    print(result.stderr.replace(str(root), "."))
    print(f"exit={result.returncode}")
    return result


def _tone(path: Path, frequency: int = 400, rate: int = 24_000, seconds: float = 0.65) -> None:
    t = np.arange(round(rate * seconds)) / rate
    sf.write(path, 0.2 * np.sin(2 * np.pi * frequency * t), rate)


def _generated_corpus(root: Path, *, extra_dev_speakers: int = 0) -> Path:
    manifest = []
    splits: tuple[SplitName, ...] = ("train", "train", "dev", "test") + (
        "dev",
    ) * extra_dev_speakers
    for speaker, split in enumerate(splits):
        for index, label in enumerate(("happy", "sad")):
            path = root / f"{speaker}-{label}.wav"
            _tone(path, 280 + 130 * index + 10 * speaker)
            row = Utterance(
                1,
                path.stem,
                "generated",
                path,
                label,
                speaker_id=f"generated:{speaker}",
                split=split,
                dataset_policy_id="open",
                dataset_license_id="CC0-1.0",
                source_url="https://example.org/generated",
            )
            manifest.append(json.dumps(row.to_record(base_dir=root)))
    (root / "samples.jsonl").write_text("\n".join(manifest) + "\n")
    return root / "3-sad.wav"


def test_train_publishes_conforming_model_and_predicts_without_model_unpickling(
    tmp_path: Path,
) -> None:
    sample = _generated_corpus(tmp_path)
    events = tmp_path / "pickle-events"
    (tmp_path / "sitecustomize.py").write_text(
        "import sys\n"
        "def audit(event, args):\n"
        "    if event == 'pickle.find_class':\n"
        f"        with open({str(events)!r}, 'a') as stream:\n"
        "            print(*args, file=stream)\n"
        "sys.addaudithook(audit)\n"
    )
    trained = _cli(tmp_path, "--train", "--preflight", "off")
    assert trained.returncode == 0, trained.stderr
    path = tmp_path / "models" / "ser_model.ser"
    assert path.is_file(), trained.stderr
    assert not list(path.parent.glob("*.pkl"))
    assert not list(path.parent.glob("*.skops"))

    shown = _cli(tmp_path, "models", "show", str(path))
    assert shown.returncode == 0, shown.stderr
    manifest = json.loads(shown.stdout)["manifest"]
    assert manifest["provenance"]["datasets"] == [
        {
            "name": "generated",
            "licence": "CC0-1.0",
            "licence_class": "open",
            "source": "https://example.org/generated",
        }
    ]
    assert manifest["provenance"]["encoder"] == "none"
    assert manifest["provenance"]["ser_version"]
    report = json.loads((path.parent / "training_report.json").read_text())
    assert manifest["provenance"]["split_ledger_digest"] == report["data_controls"]["split_digest"]
    assert report["model_artifacts"] == {"safe": "ser_model.ser"}
    assert "dataset_glob_pattern" not in report
    assert "dataset_glob_pattern" not in report["provenance"]
    assert report["provenance"]["dataset_ids"] == ["generated"]
    lock = Path(ser.__file__).resolve().parents[1] / "uv.lock"
    assert report["provenance"]["dependency_manifest_fingerprint"] == (
        hashlib.sha256(lock.read_bytes()).hexdigest()
    )
    assert manifest["features"]["training_audio"] == {
        "sample_rate_hz": 16_000,
        "channels": 1,
        "canonical_conversion": True,
    }
    assert manifest["features"]["enabled"] == [
        "mfcc",
        "chroma",
        "mel",
        "contrast",
        "tonnetz",
    ]
    assert manifest["features"]["dimension"] == 193
    assert manifest["features"]["version"] == report["data_controls"]["feature_version"] == 3
    assert manifest["required"] == []
    with UtteranceAnalyzer.load(
        profile="fast", model_path=path, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        record = analyzer.analyze(sample)

    assert record["status"] == "ok"
    assert record["frames"] is not None and len(record["frames"]) == 1
    decoded = decode_file(sample, max_duration_s=3.0, feature_version=3)
    assert isinstance(decoded, DecodedAudio)
    canonical = canonicalize(decoded, feature_version=3)
    features = extract_feature_from_signal(
        canonical.samples,
        canonical.sample_rate,
        feature_version=3,
    )
    verified = verify_artifact(path.read_bytes())
    expected = verified.classifier.predict_proba(features[np.newaxis, :])[0]
    assert record["frames"][0]["labels"] == pytest.approx(
        dict(zip(verified.labels, expected, strict=True)), abs=1e-12, rel=0
    )

    for worker in (False, True):
        predicted = _cli(
            tmp_path,
            "--file",
            str(sample),
            "--no-transcript",
            "--preflight",
            "off",
            use_worker=worker,
        )
        assert predicted.returncode == 0, predicted.stderr
        assert any(label in predicted.stdout.lower() for label in ("happy", "sad")), predicted
    pickle_events = events.read_text().splitlines() if events.exists() else []
    model_events = [event for event in pickle_events if event.startswith("sklearn.")]
    print(f"model unpickle events={len(model_events)}")
    other_events = [event for event in pickle_events if event not in model_events]
    print(f"other pickle audit events={len(other_events)}")
    print(f"other pickle audit classes={sorted(set(other_events))}")
    assert model_events == []
    assert "ser._internal.runtime.fast_public_boundary FastProcessPayload" in pickle_events


def test_fast_training_calibrates_only_on_dev_and_delivers_calibrated_scores(
    tmp_path: Path,
) -> None:
    sample = _generated_corpus(tmp_path, extra_dev_speakers=4)
    _tone(tmp_path / "2-sad.wav", frequency=430, seconds=4.25)
    _tone(sample, frequency=440, seconds=4.25)
    enabled = _cli(tmp_path, "--train", "--preflight", "off")
    assert enabled.returncode == 0, enabled.stderr
    path = tmp_path / "models" / "ser_model.ser"
    verified = verify_artifact(path.read_bytes())
    shown = _cli(tmp_path, "models", "show", str(path))
    assert shown.returncode == 0, shown.stderr
    manifest = json.loads(shown.stdout)["manifest"]
    assert manifest["required"] == ["calibration"]
    calibration = manifest["calibration"]
    assert calibration["method"] == "temperature_scaling"
    assert calibration["fitted_on"] == "dev"
    assert calibration["n_samples"] == 10
    report = json.loads((path.parent / "training_report.json").read_text())
    assert report["artifact_metadata"]["calibration"] == calibration
    assert report["data_controls"]["classifier"] == {
        "hidden_layer_sizes": [256],
        "alpha": 1.0,
        "early_stopping": False,
        "n_iter_no_change": 10,
        "sample_weighting": "utterance_balanced",
    }
    assert report["data_controls"]["clip_counts"] == {"train": 4, "dev": 10, "test": 2}
    assert set(calibration) == {
        "method",
        "fitted_on",
        "n_samples",
        "temperature",
        "pre_ece",
        "post_ece",
    }

    decoded = decode_file(sample, max_duration_s=5.0, feature_version=3)
    assert isinstance(decoded, DecodedAudio)
    canonical = canonicalize(decoded, feature_version=3)
    windows = extract_fast_windows(
        canonical,
        HandcraftedBackend(feature_version=3),
        deadline_monotonic_s=float("inf"),
    )
    assert windows.spans == ((0.0, 3.0), (1.0, 4.0), (2.0, 4.25))
    calibrated = verified.classifier.predict_proba(windows.vectors)
    pooled = np.average(calibrated, axis=0, weights=[22, 16, 13])
    for isolation in ("inline", "worker"):
        with UtteranceAnalyzer.load(
            profile="fast", model_path=path, config=AnalysisConfig(isolation=isolation)
        ) as analyzer:
            record = analyzer.analyze(sample)
        assert record["status"] == "ok"
        assert record["labels"] == pytest.approx(
            dict(zip(verified.labels, pooled, strict=True)), abs=1e-12, rel=0
        )
        assert record["frames"] is not None
        for frame, scores in zip(record["frames"], calibrated, strict=True):
            assert frame["labels"] == pytest.approx(
                dict(zip(verified.labels, scores, strict=True)), abs=1e-12, rel=0
            )

    disabled = _cli(tmp_path, "--train", "--preflight", "off", SER_FAST_CALIBRATE="false")
    assert disabled.returncode == 0, disabled.stderr
    uncalibrated = verify_artifact(path.read_bytes())
    assert uncalibrated.manifest["required"] == []
    assert "calibration" not in uncalibrated.manifest
    assert uncalibrated.payload == verified.payload
    baseline = uncalibrated.classifier.predict_proba(windows.vectors)
    assert not np.allclose(calibrated, baseline, rtol=1e-5, atol=1e-8)


def test_fast_calibration_reuses_prepared_dev_windows(tmp_path: Path) -> None:
    _generated_corpus(tmp_path, extra_dev_speakers=4)
    _tone(tmp_path / "2-sad.wav", frequency=430, seconds=4.25)
    prepared = _cli(tmp_path, "--train", "--prepare-only", "--preflight", "off")
    assert prepared.returncode == 0, prepared.stderr
    plan = tmp_path / "tmp" / "prepared-training-fast.json"
    (tmp_path / "sitecustomize.py").write_text(
        "from unittest.mock import patch\n"
        "from ser._internal.models import fast_training\n"
        "from ser._internal.repr import HandcraftedBackend\n"
        "persist = fast_training.persist_fast_model\n"
        "def without_extraction(*args, **kwargs):\n"
        "    with patch.object(HandcraftedBackend, 'extract_vector',\n"
        "                      side_effect=AssertionError('Re-extracted a prepared window')):\n"
        "        return persist(*args, **kwargs)\n"
        "fast_training.persist_fast_model = without_extraction\n"
    )

    trained = _cli(tmp_path, "--train", "--prepared-plan", str(plan), "--preflight", "off")
    assert trained.returncode == 0, trained.stderr
    verified = verify_artifact((tmp_path / "models" / "ser_model.ser").read_bytes())
    assert verified.calibration is not None
    assert verified.calibration.n_samples == 10


@pytest.fixture
def legacy_model(tmp_path: Path) -> tuple[Path, Path]:
    sample = tmp_path / "sample.wav"
    _tone(sample, seconds=3.25)
    model_folder = tmp_path / "models"
    model_folder.mkdir()
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(3,), random_state=42)
    x = np.random.default_rng(42).normal(size=(12, 193))
    y = ["happy", "sad"] * 6
    model.fit(x, y)
    path = model_folder / "ser_model.pkl"
    path.write_bytes(pickle.dumps(build_model_artifact(model, 193, len(y), y)))
    return path, sample


@pytest.mark.parametrize("worker", [False, True], ids=["default", "worker"])
def test_pickle_requires_explicit_trust(legacy_model: tuple[Path, Path], worker: bool) -> None:
    legacy, sample = legacy_model
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    refused = _cli(legacy.parent.parent, *args, use_worker=worker)
    assert refused.returncode == 2, refused
    assert _REFUSAL in refused.stderr
    assert str(legacy) not in refused.stderr
    for options, flags in (
        ({}, ("--allow-legacy-baseline", "--log-level", "DEBUG")),
        ({"SER_ALLOW_LEGACY_BASELINE": "true"}, ()),
    ):
        accepted = _cli(legacy.parent.parent, *args, *flags, use_worker=worker, **options)
        assert accepted.returncode == 0, accepted.stderr
        assert accepted.stderr.count(_WARNING) == 1
        assert str(legacy) not in accepted.stderr
        assert str(sample) not in accepted.stderr
        assert accepted.stdout.splitlines() == [
            "Time EmotionSpeech",
            "0.00s Happy         ",
            "3.25s Happy         ",
        ]


def test_library_infer_refuses_pickle_before_deserialization(
    legacy_model: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy, sample = legacy_model
    settings = reload_settings()
    settings = replace(settings, models=replace(settings.models, folder=legacy.parent))
    monkeypatch.setattr(pickle, "load", lambda *_: pytest.fail("unpickled the legacy model"))
    monkeypatch.setattr(pickle, "loads", lambda *_: pytest.fail("unpickled the legacy model"))
    with pytest.raises(RuntimeError) as refused:
        infer(str(sample), include_transcript=False, settings=settings)
    assert str(refused.value) == _REFUSAL


def _interior_pickle(path: Path) -> None:
    rate = 16_000
    t = np.arange(rate * 2) / rate
    extractor = HandcraftedBackend()
    rows = [
        extractor.extract_vector((0.2 * np.sin(2 * np.pi * frequency * t)).astype(np.float32), rate)
        for frequency in (200, 260, 320, 900, 1100, 1300)
    ]
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(solver="lbfgs", alpha=10.0, hidden_layer_sizes=(3,), random_state=0),
            ),
        ]
    )
    labels = ["happy"] * 3 + ["sad"] * 3
    model.fit(np.stack(rows), labels)
    path.write_bytes(pickle.dumps(build_model_artifact(model, 193, len(labels), labels)))


@pytest.fixture
def converted_model(legacy_model: tuple[Path, Path]) -> tuple[Path, Path]:
    legacy, sample = legacy_model
    _interior_pickle(legacy)
    safe = legacy.with_suffix(".ser")
    provenance = legacy.parent / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "name": "generated",
                        "licence": "CC0-1.0",
                        "licence_class": "open",
                        "source": "generated",
                    }
                ],
                "training_audio": {
                    "sample_rate_hz": 16_000,
                    "channels": 1,
                    "canonical_conversion": True,
                },
            }
        )
    )
    converted = _cli(
        legacy.parent.parent,
        "models",
        "convert",
        "--trust-pickle",
        "--provenance",
        str(provenance),
        str(legacy),
        str(safe),
    )
    assert converted.returncode == 0, converted.stderr
    legacy.unlink()
    return safe, sample


@pytest.mark.parametrize("discovered", [True, False], ids=["discovered", "configured"])
def test_old_prediction_uses_same_exact_frame_scores_as_analyzer(
    converted_model: tuple[Path, Path],
    discovered: bool,
) -> None:
    safe, sample = converted_model
    selected = safe.with_name("ser_model_converted.ser" if discovered else "configured.pkl")
    safe.rename(selected)
    base = reload_settings()
    model_file_name = base.models.model_file_name if discovered else selected.name
    settings = replace(
        base, models=replace(base.models, folder=safe.parent, model_file_name=model_file_name)
    )
    with UtteranceAnalyzer.load(
        profile="fast", model_path=selected, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        record = analyzer.analyze(sample)
    assert record["frames"]
    assert any(
        0.0 < value < 1.0 and value != round(value, 6)
        for frame in record["frames"]
        for value in frame["labels"].values()
    )
    result = predict_emotions_detailed(str(sample), settings=settings)
    assert [frame.probabilities for frame in result.frames] == [
        frame["labels"] for frame in record["frames"]
    ]


def test_release_gate_uses_the_analyzers_utterance_label(
    converted_model: tuple[Path, Path],
) -> None:
    safe, sample = converted_model
    base = reload_settings()
    settings = replace(base, models=replace(base.models, folder=safe.parent))
    predict = _build_fast_predictor(
        model_file_name=safe.name,
        secure_model_file_name=settings.models.secure_model_file_name,
        training_report_file_name=settings.models.training_report_file_name,
        settings=settings,
    )
    with UtteranceAnalyzer.load(
        profile="fast", model_path=safe, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        record = analyzer.analyze(sample)
    segments = predict(str(sample))
    assert record["status"] == "ok"
    assert [segment.emotion for segment in segments] == [record["top_label"]]
    assert segments[0].start_seconds == 0
    assert segments[0].end_seconds == record["audio"]["duration_s"]


def test_safe_slot_rejects_pickle_even_with_legacy_opt_in(
    legacy_model: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy, sample = legacy_model
    base = reload_settings()
    settings = replace(base, models=replace(base.models, folder=legacy.parent))
    settings.models.model_file.write_bytes(legacy.read_bytes())
    settings = replace(settings, models=replace(settings.models, allow_legacy_baseline=True))
    monkeypatch.setattr(pickle, "load", lambda *_: pytest.fail("unpickled from the safe slot"))
    with pytest.raises(RuntimeError, match="safe model format"):
        predict_emotions_detailed(str(sample), settings=settings)


@pytest.fixture
def one_hot_model(tmp_path: Path) -> tuple[Path, Path]:
    sample = tmp_path / "confident.wav"
    _tone(sample, rate=16_000, seconds=5.9)
    model = MLPClassifier(hidden_layer_sizes=(4,), max_iter=5, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(np.random.default_rng(0).normal(size=(6, 193)), ["angry", "happy", "sad"] * 2)
    model.coefs_[-1][:] = 0.0
    model.intercepts_[-1][:] = [1000.0, 0.0, 0.0]
    path = tmp_path / "models" / "ser_model.ser"
    path.parent.mkdir()
    path.write_bytes(
        encode_model(
            model,
            feature_version=1,
            model_id="one-hot",
            training_audio=TrainingAudioForm(16_000, 1, True),
            enabled_features=("mfcc", "chroma", "mel", "contrast", "tonnetz"),
            datasets=(LicenceRecord("generated", "CC0-1.0", "open", "generated"),),
        )
    )
    return path, sample


def test_fully_confident_model_scores_on_every_path(one_hot_model: tuple[Path, Path]) -> None:
    path, sample = one_hot_model
    with UtteranceAnalyzer.load(
        profile="fast", model_path=path, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        record = analyzer.analyze(sample)
    assert record["status"] == "ok"
    assert record["confidence"] == 1.0
    for worker in (False, True):
        predicted = _cli(
            path.parent.parent,
            "--file",
            str(sample),
            "--no-transcript",
            "--preflight",
            "off",
            use_worker=worker,
        )
        assert predicted.returncode == 0, predicted.stderr
        assert predicted.stdout.split()[:3] == ["Time", "EmotionSpeech", "0.00s"]
        assert "Angry" in predicted.stdout
    base = reload_settings()
    settings = replace(base, models=replace(base.models, folder=path.parent))
    predict = _build_fast_predictor(
        model_file_name=path.name,
        secure_model_file_name=settings.models.secure_model_file_name,
        training_report_file_name=settings.models.training_report_file_name,
        settings=settings,
    )
    assert [segment.emotion for segment in predict(str(sample))] == ["angry"]


_ENCODER_STAND_INS = """
import numpy as np


def _encode_chunk(self, audio, sample_rate):
    hop = max(1, sample_rate // 50)
    rows = [np.log1p(np.abs(np.fft.rfft(audio[i : i + hop], n=64))[:8]) for i in range(0, audio.size, hop)]
    return np.asarray(rows, dtype=np.float32)


def _patch(module_name, class_name):
    import importlib

    cls = getattr(importlib.import_module(module_name), class_name)
    cls._encode_chunk = _encode_chunk
    cls.feature_dim = property(lambda self: 8)
    cls.model_revision = property(lambda self: getattr(self, "_requested_revision", None) or "0" * 40)
    cls.prepare_runtime = lambda self: None


_patch("ser._internal.repr.hf_xlsr", "XLSRBackend")
_patch("ser._internal.repr.hf_whisper", "WhisperBackend")
"""


@pytest.mark.parametrize("secure", ["installed", "absent"])
@pytest.mark.parametrize("profile", ["medium", "accurate"])
def test_profiles_train_and_predict_without_opt_in(
    tmp_path: Path, profile: Literal["medium", "accurate"], secure: str
) -> None:
    if secure == "installed":
        pytest.importorskip("skops.io")
    sample = _generated_corpus(tmp_path)
    hide = "import sys\nsys.modules['skops'] = None\n" if secure == "absent" else ""
    (tmp_path / "sitecustomize.py").write_text(hide + _ENCODER_STAND_INS)
    offline = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    trained = _cli(
        tmp_path,
        "--train",
        "--profile",
        profile,
        "--preflight",
        "off",
        use_worker=False,
        SER_TRAINING_INVENTORY_FILE=str(tmp_path / "inventory"),
        **offline,
    )
    assert trained.returncode == 0, trained.stderr
    suffixes = sorted(path.suffix for path in (tmp_path / "models").glob("ser_model*"))
    assert suffixes == [".ser"]
    (model_path,) = (tmp_path / "models").glob("ser_model*.ser")
    manifest = UtteranceAnalyzer.inspect_model(profile=profile, model_path=model_path)
    assert manifest.baseline is False
    assert manifest.provenance is not None
    assert [record.name for record in manifest.provenance.datasets] == ["generated"]
    assert (
        manifest.provenance.training_rows_sha256
        == hashlib.sha256((tmp_path / "inventory").read_bytes()).hexdigest()
    )
    if profile == "medium":
        probe = tmp_path / "probe.wav"
        _tone(probe, rate=16000)
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
from ser._internal.analysis import medium
from ser.api import AnalysisConfig, UtteranceAnalyzer

medium._require_medium_dependencies = lambda: None
medium.build_offline_xlsr_encoder = lambda model_id, **kwargs: medium.XLSRBackend(model_id=model_id)
with UtteranceAnalyzer.load(profile="medium", model_path=sys.argv[1],
                            config=AnalysisConfig(isolation="inline", timeout_floor_s=60)) as analyser:
    status = analyser.analyze(sys.argv[2])["status"]
    assert status == "ok", status

from dataclasses import replace
from pathlib import Path
from ser.config import FeatureFlags, reload_settings
from ser._internal.runtime.profile_quality_gate import _build_medium_predictor

path = Path(sys.argv[1])
settings = reload_settings()
predict = _build_medium_predictor(model_file_name=path.name, secure_model_file_name="unused.skops",
    training_report_file_name="unused.json", language=None,
    settings=replace(settings, models=replace(settings.models, folder=path.parent)))
assert predict(sys.argv[2])

""",
                str(model_path),
                str(probe),
            ],
            check=True,
            timeout=90,
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(tmp_path), **offline},
        )
    isolation = f"SER_{profile.upper()}_PROCESS_ISOLATION"
    for isolated in ("true", "false"):
        predicted = _cli(
            tmp_path,
            "--file",
            str(sample),
            "--profile",
            profile,
            "--no-transcript",
            "--preflight",
            "off",
            use_worker=False,
            **{isolation: isolated, **offline},
        )
        assert predicted.returncode == 0, predicted.stderr
        assert predicted.stdout.split()[:2] == ["Time", "EmotionSpeech"]
        assert "Legacy" not in predicted.stderr
        assert "FutureWarning" not in predicted.stderr


@pytest.mark.parametrize("mesd_split", ["test", "dev"])
@pytest.mark.parametrize("profile", ["fast", "medium", "accurate"])
def test_opted_in_test_only_rows_are_fitted_on_every_profile(
    tmp_path: Path, profile: Literal["fast", "medium", "accurate"], mesd_split: SplitName
) -> None:
    """Rows carrying the dataset's own ``test`` split train; rows marked ``dev`` are a holdout,
    here too few to calibrate on, so the model, its licences and its report never name them."""
    _generated_corpus(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "samples.jsonl").read_text().splitlines()]
    for index, label in enumerate(("happy", "sad", "happy", "sad")):
        path = tmp_path / f"mesd-{index}.wav"
        _tone(path, 520 + 40 * index)
        row = Utterance(
            1,
            f"mesd:{index}",
            "mesd",
            path,
            label,
            split=mesd_split,
            language="es",
            dataset_policy_id="open",
            dataset_license_id="cc-by-4.0",
            source_url="https://data.mendeley.com/datasets/cy34mh68j9/5",
        )
        rows.append(row.to_record(base_dir=tmp_path))
    (tmp_path / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "sitecustomize.py").write_text(_ENCODER_STAND_INS)
    offline = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}

    trained = _cli(
        tmp_path,
        "--train",
        "--profile",
        profile,
        "--preflight",
        "off",
        use_worker=False,
        SER_TRAINING_INVENTORY_FILE=str(tmp_path / "inventory"),
        SER_TRAIN_ON_TEST_ONLY_DATASETS="true",
        **offline,
    )

    assert trained.returncode == 0, trained.stderr
    inventory = [json.loads(line) for line in (tmp_path / "inventory").read_text().splitlines()]
    fitted = {entry["sample_id"] for entry in inventory if entry["stage"] == "fit"}
    mesd_rows = {f"mesd:{index}" for index in range(4)}
    assert (mesd_rows <= fitted) if mesd_split == "test" else not (mesd_rows & fitted)
    (model_path,) = (tmp_path / "models").glob("ser_model*.ser")
    manifest = UtteranceAnalyzer.inspect_model(profile=profile, model_path=model_path)
    assert manifest.provenance is not None
    corpus_of = {row["sample_id"]: row["corpus"] for row in rows}
    fitted_corpora = {corpus_of[sample_id] for sample_id in fitted}
    assert {record.name for record in manifest.provenance.datasets} == fitted_corpora
    (report_path,) = (tmp_path / "models").glob("training_report*.json")
    controls = json.loads(report_path.read_text())["data_controls"]
    controls = controls.get("dataset", controls)
    expected = ["mesd"] if mesd_split == "test" else []
    assert controls.get("test_only_datasets_in_training", []) == expected


def _one_hot_bytes(winner: int, audio: TrainingAudioForm) -> bytes:
    model = MLPClassifier(hidden_layer_sizes=(4,), max_iter=5, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(np.random.default_rng(0).normal(size=(6, 193)), ["angry", "happy", "sad"] * 2)
    model.coefs_[-1][:] = 0.0
    model.intercepts_[-1][:] = [1000.0 if index == winner else 0.0 for index in range(3)]
    return encode_model(
        model,
        feature_version=1,
        model_id=f"one-hot-{winner}",
        training_audio=audio,
        enabled_features=("mfcc", "chroma", "mel", "contrast", "tonnetz"),
        datasets=(LicenceRecord("generated", "CC0-1.0", "open", "generated"),),
    )


_NATIVE = TrainingAudioForm(48_000, 1, False)
_CANONICAL = TrainingAudioForm(16_000, 1, True)


def _discovered(name: str) -> str:
    return (
        f"Using the discovered safe fast model {name}; set SER_MODEL_FILE_NAME to choose another."
    )


def _choose(names: str) -> str:
    return (
        f"Several safe fast models could be used: {names}. "
        "Set SER_MODEL_FILE_NAME to the file name of the one to use."
    )


def _discovery(tmp_path: Path, **models: tuple[int, TrainingAudioForm]) -> tuple[Path, Path]:
    sample = tmp_path / "sample.wav"
    _tone(sample, rate=16_000, seconds=3.0)
    folder = tmp_path / "models"
    folder.mkdir()
    for name, (winner, audio) in models.items():
        (folder / name).write_bytes(_one_hot_bytes(winner, audio))
    return folder, sample


def _predict(folder: Path, sample: Path, model_file_name: str | None = None) -> set[str]:
    base = reload_settings()
    models = replace(base.models, folder=folder)
    if model_file_name is not None:
        models = replace(models, model_file_name=model_file_name)
    result = predict_emotions_detailed(str(sample), settings=replace(base, models=models))
    return {frame.emotion for frame in result.frames}


@pytest.mark.parametrize("worker", [False, True], ids=["default", "worker"])
def test_stale_backup_never_wins_over_the_intended_model(tmp_path: Path, worker: bool) -> None:
    folder, sample = _discovery(
        tmp_path,
        **{
            "ser_model.ser": (2, _NATIVE),
            "ser_model_backup.ser": (0, _CANONICAL),
            "ser_model_new.ser": (1, _CANONICAL),
        },
    )
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    refused = _cli(tmp_path, *args, use_worker=worker)
    assert refused.returncode == 2
    assert _choose("ser_model_backup.ser, ser_model_new.ser") in refused.stderr
    assert str(folder) not in refused.stderr
    assert "Angry" not in refused.stdout

    chosen = _cli(tmp_path, *args, use_worker=worker, SER_MODEL_FILE_NAME="ser_model_new.ser")
    assert chosen.returncode == 0, chosen.stderr
    assert chosen.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]


def test_a_lone_backup_is_used_and_named(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    folder, sample = _discovery(
        tmp_path, **{"ser_model.a.ser": (0, _NATIVE), "ser_model_backup.ser": (1, _CANONICAL)}
    )
    with caplog.at_level(logging.INFO):
        assert _predict(folder, sample) == {"happy"}
    assert _discovered("ser_model_backup.ser") in caplog.messages
    assert not any(str(folder) in message for message in caplog.messages)


def test_the_default_wins_over_a_newer_backup(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder, sample = _discovery(
        tmp_path, **{"ser_model.ser": (2, _CANONICAL), "ser_model.backup.ser": (0, _CANONICAL)}
    )
    os.utime(folder / "ser_model.ser", (1_000_000_000, 1_000_000_000))
    with caplog.at_level(logging.INFO):
        assert _predict(folder, sample) == {"sad"}
    assert not any("discovered" in message for message in caplog.messages)


def test_an_explicit_name_wins_over_the_default(tmp_path: Path) -> None:
    folder, sample = _discovery(
        tmp_path, **{"ser_model.ser": (2, _CANONICAL), "mine.ser": (1, _CANONICAL)}
    )
    assert _predict(folder, sample, "mine.ser") == {"happy"}


def test_an_unscorable_default_gives_way_only_to_a_single_candidate(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder, sample = _discovery(
        tmp_path,
        **{
            "ser_model.ser": (0, TrainingAudioForm(24_000, 1, False)),
            "ser_model_new.ser": (1, _CANONICAL),
        },
    )
    with caplog.at_level(logging.INFO):
        assert _predict(folder, sample) == {"happy"}
    assert _passed_over("ser_model_new.ser", _UNSCORABLE) in caplog.messages


def test_two_unrelated_candidates_are_refused_and_listed(tmp_path: Path) -> None:
    folder, sample = _discovery(
        tmp_path,
        **{
            "ser_model.a.ser": (0, _NATIVE),
            "ser_model.b.ser": (1, _CANONICAL),
            "ser_model_other_run.ser": (2, _CANONICAL),
        },
    )
    with pytest.raises(FastArtifactLoadError) as refused:
        _predict(folder, sample)
    assert str(refused.value) == _choose("ser_model.b.ser, ser_model_other_run.ser")
    assert _predict(folder, sample, "ser_model.b.ser") == {"happy"}
    assert _predict(folder, sample, "ser_model_other_run.ser") == {"sad"}


def test_a_candidate_that_fails_verification_is_never_passed_over_silently(
    tmp_path: Path,
) -> None:
    folder, sample = _discovery(
        tmp_path,
        **{"ser_model_good.ser": (1, _CANONICAL), "ser_model_partial.ser": (2, _CANONICAL)},
    )
    partial = folder / "ser_model_partial.ser"
    partial.write_bytes(partial.read_bytes()[:-1])
    with pytest.raises(FastArtifactLoadError) as refused:
        _predict(folder, sample)
    assert str(refused.value) == (
        "These safe fast models cannot be verified: ser_model_partial.ser "
        "(The safe model digest does not match.). "
        "Set SER_MODEL_FILE_NAME to the file name of the one to use: ser_model_good.ser."
    )
    assert _predict(folder, sample, "ser_model_good.ser") == {"happy"}

    (folder / "ser_model.ser").write_bytes(_one_hot_bytes(0, _CANONICAL))
    assert _predict(folder, sample) == {"angry"}


def _legacy_pickle_bytes() -> bytes:
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(3,), random_state=42)
    x = np.random.default_rng(42).normal(size=(12, 193))
    model.fit(x, ["happy", "sad"] * 6)
    return pickle.dumps(build_model_artifact(model, 193, 12, ["happy", "sad"] * 6))


_NAMED_FAILURES = {
    "missing": ("mine.ser", "The model file does not exist."),
    "default-name-missing": ("ser_model.ser", "The model file does not exist."),
    "unreadable": ("mine.ser", "The model file could not be read."),
    "not-safe-format": ("mine.ser", "The configured model does not use the safe model format."),
    "fails-verification": ("mine.ser", "The safe model digest does not match."),
    "unscorable": ("mine.ser", _UNSCORABLE),
    "legacy-without-opt-in": ("mine.pkl", _REFUSAL),
}


@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
@pytest.mark.parametrize("way", list(_NAMED_FAILURES))
def test_a_named_model_is_used_or_refused_never_replaced(
    tmp_path: Path, way: str, worker: bool
) -> None:
    name, reason = _NAMED_FAILURES[way]
    others = {"ser_model_backup.ser": (0, _CANONICAL)}
    if way != "default-name-missing":
        others["ser_model.ser"] = (2, _CANONICAL)
    folder, sample = _discovery(tmp_path, **others)
    named = folder / name
    if way == "unreadable":
        if os.geteuid() == 0:
            pytest.skip("root reads any file")
        named.write_bytes(_one_hot_bytes(1, _CANONICAL))
        named.chmod(0)
    elif way == "not-safe-format":
        named.write_bytes(b"sentinel content")
    elif way == "fails-verification":
        named.write_bytes(_one_hot_bytes(1, _CANONICAL)[:-1])
    elif way == "unscorable":
        named.write_bytes(_one_hot_bytes(1, _NATIVE))
    elif way == "legacy-without-opt-in":
        named.write_bytes(_legacy_pickle_bytes())
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    try:
        refused = _cli(tmp_path, *args, use_worker=worker, SER_MODEL_FILE_NAME=name)
    finally:
        if named.exists():
            named.chmod(0o644)
    assert refused.returncode == 2
    assert refused.stdout == ""
    assert f"{name}: {reason}" in refused.stderr
    assert str(folder) not in refused.stderr
    assert "sentinel" not in refused.stderr
    for label in ("Angry", "Happy", "Sad", "ser_model_backup.ser"):
        assert label not in refused.stderr


@pytest.mark.parametrize(
    ("worker", "flags"),
    [(False, ()), (True, ()), (False, ("--log-level", "WARNING"))],
    ids=["inline", "worker", "warning-level"],
)
def test_a_discovered_model_is_announced_in_every_mode(
    tmp_path: Path, worker: bool, flags: tuple[str, ...]
) -> None:
    folder, sample = _discovery(tmp_path, **{"ser_model_good.ser": (1, _CANONICAL)})
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off", *flags)
    used = _cli(tmp_path, *args, use_worker=worker)
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]
    assert used.stderr.count(_discovered("ser_model_good.ser")) == 1
    assert str(folder) not in used.stderr


def _legacy_one_hot_bytes(winner: int) -> bytes:
    labels = ["angry", "happy", "sad"] * 2
    model = MLPClassifier(hidden_layer_sizes=(4,), max_iter=5, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(np.random.default_rng(0).normal(size=(6, 193)), labels)
    model.coefs_[-1][:] = 0.0
    model.intercepts_[-1][:] = [1000.0 if index == winner else 0.0 for index in range(3)]
    return pickle.dumps(build_model_artifact(model, 193, len(labels), labels))


_NAMED_PICKLE_FAILURES = {
    "will-not-unpickle": (b"sentinel content", "The legacy pickle could not be unpickled."),
    "truncated": (None, "The legacy pickle could not be unpickled."),
    "wrong-content": (
        pickle.dumps({"sentinel": "content"}),
        "The legacy pickle does not hold a fast model artifact.",
    ),
    "unreadable": (b"", "The model file could not be read."),
}


@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
@pytest.mark.parametrize("way", list(_NAMED_PICKLE_FAILURES))
def test_a_named_pickle_that_cannot_be_loaded_is_refused_with_the_opt_in(
    tmp_path: Path, way: str, worker: bool
) -> None:
    content, reason = _NAMED_PICKLE_FAILURES[way]
    folder, sample = _discovery(tmp_path)
    (folder / "ser_model.pkl").write_bytes(_legacy_one_hot_bytes(2))
    (folder / "ser_model_backup.pkl").write_bytes(_legacy_one_hot_bytes(0))
    named = folder / "mine.pkl"
    named.write_bytes(content if content is not None else _legacy_one_hot_bytes(1)[:-40])
    if way == "unreadable":
        if os.geteuid() == 0:
            pytest.skip("root reads any file")
        named.write_bytes(_legacy_one_hot_bytes(1))
        named.chmod(0)
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    try:
        refused = _cli(
            tmp_path,
            *args,
            "--allow-legacy-baseline",
            use_worker=worker,
            SER_MODEL_FILE_NAME="mine.pkl",
        )
    finally:
        named.chmod(0o644)
    assert refused.returncode == 2
    assert refused.stdout == ""
    assert f"mine.pkl: {reason}" in refused.stderr
    assert str(folder) not in refused.stderr
    assert "sentinel" not in refused.stderr
    for other in ("Angry", "Happy", "Sad", "ser_model.pkl", "ser_model_backup.pkl"):
        assert other not in refused.stderr


@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
def test_a_named_pickle_that_loads_is_scored_with_its_notice(tmp_path: Path, worker: bool) -> None:
    folder, sample = _discovery(tmp_path)
    (folder / "ser_model.pkl").write_bytes(_legacy_one_hot_bytes(2))
    (folder / "mine.pkl").write_bytes(_legacy_one_hot_bytes(1))
    args = (
        "--file",
        str(sample),
        "--no-transcript",
        "--preflight",
        "off",
        "--allow-legacy-baseline",
    )
    used = _cli(tmp_path, *args, use_worker=worker, SER_MODEL_FILE_NAME="mine.pkl")
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]
    assert used.stderr.count(_WARNING) == 1


def test_an_unnamed_pickle_still_gives_way_to_a_loadable_one(tmp_path: Path) -> None:
    folder, sample = _discovery(tmp_path)
    (folder / "ser_model.pkl").write_bytes(b"sentinel content")
    (folder / "ser_model_backup.pkl").write_bytes(_legacy_one_hot_bytes(0))
    args = (
        "--file",
        str(sample),
        "--no-transcript",
        "--preflight",
        "off",
        "--allow-legacy-baseline",
    )
    used = _cli(tmp_path, *args)
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[2:] == ["0.00s", "Angry", "3.00s", "Angry"]


def _passed_over(name: str, reason: str) -> str:
    return f"{_discovered(name)} ser_model.ser was not used: {reason}"


@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
def test_a_passed_over_default_is_named_with_its_reason(tmp_path: Path, worker: bool) -> None:
    folder, sample = _discovery(
        tmp_path, **{"ser_model.ser": (2, _NATIVE), "ser_model_new.ser": (1, _CANONICAL)}
    )
    args = (
        "--file",
        str(sample),
        "--no-transcript",
        "--preflight",
        "off",
        "--log-level",
        "WARNING",
    )
    used = _cli(tmp_path, *args, use_worker=worker)
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]
    assert used.stderr.count(_passed_over("ser_model_new.ser", _UNSCORABLE)) == 1
    assert str(folder) not in used.stderr


@pytest.mark.parametrize(
    ("way", "reason"),
    [
        ("fails-verification", "The safe model digest does not match."),
        ("not-safe-format", "The configured model does not use the safe model format."),
    ],
)
@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
def test_a_default_that_fails_verification_is_refused_not_passed_over(
    tmp_path: Path, way: str, reason: str, worker: bool
) -> None:
    folder, sample = _discovery(tmp_path, **{"ser_model_new.ser": (1, _CANONICAL)})
    default = folder / "ser_model.ser"
    if way == "fails-verification":
        default.write_bytes(_one_hot_bytes(2, _CANONICAL)[:-1])
    else:
        default.write_bytes(b"sentinel content")
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    refused = _cli(tmp_path, *args, use_worker=worker)
    assert refused.returncode == 2
    assert refused.stdout == ""
    assert f"ser_model.ser: {reason}" in refused.stderr
    assert "ser_model_new.ser" not in refused.stderr
    assert "sentinel" not in refused.stderr


_POLICY = {"confidence_floor": 0.5, "proven_language_set": {"id": "en-only", "languages": ["en"]}}


def test_a_model_declaring_reading_policy_is_selected_and_converted_unchanged(
    tmp_path: Path,
) -> None:
    folder, sample = _discovery(tmp_path)
    (folder / "ser_model_policy.ser").write_bytes(
        encode_model(
            pickle.loads(_one_hot_pickle_model()),
            feature_version=1,
            model_id="one-hot-policy",
            training_audio=_CANONICAL,
            enabled_features=("mfcc", "chroma", "mel", "contrast", "tonnetz"),
            datasets=(LicenceRecord("generated", "CC0-1.0", "open", "generated"),),
            reading_policy=ReadingPolicy(0.5, "en-only", ("en",)),
        )
    )
    shown = _cli(tmp_path, "models", "show", str(folder / "ser_model_policy.ser"))
    assert shown.returncode == 0, shown.stderr
    assert sorted(json.loads(shown.stdout)["manifest"]["required"]) == sorted(_POLICY)
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    for worker in (False, True):
        discovered = _cli(tmp_path, *args, use_worker=worker)
        assert discovered.returncode == 0, discovered.stderr
        assert discovered.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]
        assert discovered.stderr.count(_discovered("ser_model_policy.ser")) == 1
        named = _cli(tmp_path, *args, use_worker=worker, SER_MODEL_FILE_NAME="ser_model_policy.ser")
        assert named.returncode == 0, named.stderr
        assert named.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]

    root = tmp_path / "convert"
    root.mkdir()
    sample = _generated_corpus(root)
    models = root / "models"
    models.mkdir()
    flags = reload_settings().feature_flags
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(3,), random_state=42)
    model.fit(np.random.default_rng(42).normal(size=(12, 193)), ["happy", "sad"] * 6)
    legacy = models / "ser_model.pkl"
    legacy.write_bytes(
        pickle.dumps(
            build_model_artifact(
                model, 193, 12, ["happy", "sad"] * 6, model_revision=fast_feature_contract(flags)
            )
        )
    )
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    advised = _cli(root, *args, "--allow-legacy-baseline")
    assert advised.returncode == 2
    assert f"{_CONVERT}ser_model.ser`." in advised.stderr
    _convert(
        root,
        legacy,
        models / "ser_model.ser",
        {"sample_rate_hz": 16_000, "channels": 1, "canonical_conversion": True},
        _POLICY,
    )
    shown = _cli(root, "models", "show", str(models / "ser_model.ser"))
    manifest = json.loads(shown.stdout)["manifest"]
    assert sorted(manifest["required"]) == sorted(_POLICY)
    for worker in (False, True):
        converted = _cli(root, *args, use_worker=worker)
        assert converted.returncode == 0, converted.stderr
        assert converted.stdout.split()[:2] == ["Time", "EmotionSpeech"]
        assert _WARNING not in converted.stderr


def _one_hot_pickle_model() -> bytes:
    model = MLPClassifier(hidden_layer_sizes=(4,), max_iter=5, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(np.random.default_rng(0).normal(size=(6, 193)), ["angry", "happy", "sad"] * 2)
    model.coefs_[-1][:] = 0.0
    model.intercepts_[-1][:] = [0.0, 1000.0, 0.0]
    return pickle.dumps(model)


_HANDOFF_HOOK = """
from pathlib import Path
from ser._internal.runtime import fast_public_boundary as boundary

name = "choose_fast_model" if hasattr(boundary, "choose_fast_model") else "pin_discovered_fast_model"
original = getattr(boundary, name)


def choose_then_change(settings):
    chosen = original(settings)
    target = Path({target!r})
    replacement = Path({replacement!r})
    if replacement.is_file():
        target.write_bytes(replacement.read_bytes())
    else:
        target.unlink()
    return chosen


setattr(boundary, name, choose_then_change)
"""


@pytest.mark.parametrize(
    ("change", "named"),
    [("removed", None), ("replaced", None), ("replaced", "mine.ser")],
    ids=["default-removed", "default-replaced", "named-replaced"],
)
def test_the_worker_loads_exactly_the_file_chosen_before_it_starts(
    tmp_path: Path, change: str, named: str | None
) -> None:
    folder, sample = _discovery(
        tmp_path,
        **{"ser_model.ser": (2, _CANONICAL), "ser_model_good.ser": (1, _CANONICAL)},
    )
    chosen = folder / (named or "ser_model.ser")
    if named:
        chosen.write_bytes(_one_hot_bytes(2, _CANONICAL))
    replacement = tmp_path / "replacement.ser"
    if change == "replaced":
        replacement.write_bytes(_one_hot_bytes(0, _CANONICAL))
    (tmp_path / "sitecustomize.py").write_text(
        _HANDOFF_HOOK.format(target=str(chosen), replacement=str(replacement))
    )
    options = {"SER_MODEL_FILE_NAME": named} if named else {}
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    refused = _cli(tmp_path, *args, use_worker=True, **options)
    reason = {
        "removed": "The model file does not exist.",
        "replaced": "The model file changed after it was selected.",
    }[change]
    assert refused.returncode == 2
    assert refused.stdout == ""
    assert f"{chosen.name}: {reason}" in refused.stderr
    assert str(folder) not in refused.stderr
    assert "ser_model_good.ser" not in refused.stderr


@pytest.mark.parametrize("value", ["", "   "], ids=["empty", "whitespace"])
@pytest.mark.parametrize("worker", [False, True], ids=["inline", "worker"])
def test_an_empty_model_file_name_is_not_a_name(tmp_path: Path, value: str, worker: bool) -> None:
    folder, sample = _discovery(tmp_path, **{"ser_model_good.ser": (1, _CANONICAL)})
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    used = _cli(tmp_path, *args, use_worker=worker, SER_MODEL_FILE_NAME=value)
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]
    assert used.stderr.count(_discovered("ser_model_good.ser")) == 1
    assert str(folder) not in used.stderr


def test_a_named_skops_model_is_loaded_as_skops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skops_io = pytest.importorskip("skops.io")
    monkeypatch.delenv("SER_MODEL_FILE_NAME", raising=False)
    folder, sample = _discovery(tmp_path)
    model = pickle.loads(_legacy_one_hot_bytes(1))["model"]
    del model._optimizer
    skops_io.dump(model, folder / "ser_model.skops")
    assert skops_io.get_untrusted_types(file=folder / "ser_model.skops") == []
    (folder / "ser_model.pkl").write_bytes(_legacy_one_hot_bytes(2))
    assert _predict(folder, sample, "ser_model.skops") == {"happy"}


def _legacy_passed_over(name: str) -> str:
    return (
        f"Using the discovered legacy model {name}; set SER_MODEL_FILE_NAME to choose another. "
        f"ser_model.ser was not used: {_UNSCORABLE}"
    )


@pytest.mark.parametrize(
    ("worker", "flags"),
    [(False, ()), (True, ()), (False, ("--log-level", "WARNING"))],
    ids=["inline", "worker", "warning-level"],
)
def test_a_default_passed_over_for_a_pickle_is_named_with_its_reason(
    tmp_path: Path, worker: bool, flags: tuple[str, ...]
) -> None:
    folder, sample = _discovery(tmp_path, **{"ser_model.ser": (2, _NATIVE)})
    (folder / "ser_model.pkl").write_bytes(_legacy_one_hot_bytes(1))
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off", *flags)
    used = _cli(tmp_path, *args, "--allow-legacy-baseline", use_worker=worker)
    assert used.returncode == 0, used.stderr
    assert used.stdout.split()[2:] == ["0.00s", "Happy", "3.00s", "Happy"]
    assert used.stderr.count(_legacy_passed_over("ser_model.pkl")) == 1
    assert str(folder) not in used.stderr


def _convert(
    root: Path,
    legacy: Path,
    target: Path,
    audio: dict[str, object],
    policy: dict[str, object] | None = None,
) -> None:
    provenance = root / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "name": "generated",
                        "licence": "CC0-1.0",
                        "licence_class": "open",
                        "source": "generated",
                    }
                ],
                "training_audio": audio,
                **(policy or {}),
            }
        )
    )
    converted = _cli(
        root,
        "models",
        "convert",
        "--trust-pickle",
        "--provenance",
        str(provenance),
        str(legacy),
        str(target),
    )
    assert converted.returncode == 0, converted.stderr


def test_native_rate_pickle_upgrade_advice_leads_to_a_working_state(
    legacy_model: tuple[Path, Path],
) -> None:
    legacy, sample = legacy_model
    root = legacy.parent.parent
    _generated_corpus(root)
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    trusted: dict[bool, str] = {}
    for worker in (False, True):
        refused = _cli(root, *args, use_worker=worker)
        assert refused.returncode == 2
        assert _REFUSAL in refused.stderr
        assert "convert" not in refused.stderr
        accepted = _cli(root, *args, "--allow-legacy-baseline", use_worker=worker)
        assert accepted.returncode == 0, accepted.stderr
        trusted[worker] = accepted.stdout

    _convert(
        root,
        legacy,
        legacy.with_suffix(".ser"),
        {"sample_rate_hz": 24_000, "channels": 1, "canonical_conversion": False},
    )
    assert legacy.with_suffix(".ser") == root / "models" / "ser_model.ser"
    for worker in (False, True):
        still_refused = _cli(root, *args, use_worker=worker)
        assert still_refused.returncode == 2
        assert _REFUSAL in still_refused.stderr
        still_trusted = _cli(root, *args, "--allow-legacy-baseline", use_worker=worker)
        assert still_trusted.returncode == 0, still_trusted.stderr
        assert still_trusted.stdout == trusted[worker]

    legacy.unlink()
    for flags in ((), ("--allow-legacy-baseline",)):
        unscorable = _cli(root, *args, *flags)
        assert unscorable.returncode == 2
        assert _UNSCORABLE in unscorable.stderr
    retrained = _cli(root, "--train", "--preflight", "off")
    assert retrained.returncode == 0, retrained.stderr
    for worker in (False, True):
        predicted = _cli(root, *args, use_worker=worker)
        assert predicted.returncode == 0, predicted.stderr
        assert predicted.stdout.split()[:2] == ["Time", "EmotionSpeech"]


@pytest.mark.parametrize(
    "state",
    [
        "free",
        "custom-setting",
        "taken",
        "read-only",
        "dangling-default",
        "dangling-converted",
        "dangling-both",
    ],
)
def test_canonical_pickle_upgrade_advice_leads_to_a_working_state(
    tmp_path: Path, state: str
) -> None:
    sample = _generated_corpus(tmp_path)
    flags = reload_settings().feature_flags
    model = MLPClassifier(solver="lbfgs", hidden_layer_sizes=(3,), random_state=42)
    model.fit(np.random.default_rng(42).normal(size=(12, 193)), ["happy", "sad"] * 6)
    models = tmp_path / "models"
    custom_name = "custom.pkl" if state == "custom-setting" else None
    legacy = models / (custom_name or "ser_model.pkl")
    models.mkdir()
    artifact = build_model_artifact(
        model, 193, 12, ["happy", "sad"] * 6, model_revision=fast_feature_contract(flags)
    )
    legacy.write_bytes(pickle.dumps(artifact))
    advice, target = {
        "free": (f"{_CONVERT}ser_model.ser`.", models / "ser_model.ser"),
        "custom-setting": (
            f"{_CONVERT}converted.ser`, then set SER_MODEL_FILE_NAME=converted.ser.",
            models / "converted.ser",
        ),
        "taken": (
            f"{_CONVERT}converted-2.ser`, then set SER_MODEL_FILE_NAME=converted-2.ser.",
            models / "converted-2.ser",
        ),
        "read-only": (_CONVERT_ELSEWHERE, tmp_path / "writable" / "converted.ser"),
        "dangling-default": (
            f"{_CONVERT}converted.ser`, then set SER_MODEL_FILE_NAME=converted.ser.",
            models / "converted.ser",
        ),
        "dangling-converted": (
            f"{_CONVERT}converted-2.ser`, then set SER_MODEL_FILE_NAME=converted-2.ser.",
            models / "converted-2.ser",
        ),
        "dangling-both": (
            f"{_CONVERT}converted-2.ser`, then set SER_MODEL_FILE_NAME=converted-2.ser.",
            models / "converted-2.ser",
        ),
    }[state]
    if state in ("taken", "dangling-converted"):
        (models / "ser_model.ser").write_bytes(
            _one_hot_bytes(0, TrainingAudioForm(24_000, 1, False))
        )
    if state == "taken":
        (models / "converted.ser").write_bytes(b"left over")
    if state in ("dangling-default", "dangling-both"):
        (models / "ser_model.ser").symlink_to(tmp_path / "gone.ser")
    if state in ("dangling-converted", "dangling-both"):
        (models / "converted.ser").symlink_to(tmp_path / "gone.ser")
    setting = {"SER_MODEL_FILE_NAME": custom_name} if custom_name else {}
    args = ("--file", str(sample), "--no-transcript", "--preflight", "off")
    if state == "read-only":
        target.parent.mkdir()
        models.chmod(0o555)
    try:
        for worker in (False, True):
            refused = _cli(tmp_path, *args, use_worker=worker, **setting)
            assert refused.returncode == 2
            assert _REFUSAL in refused.stderr
            trusted = _cli(tmp_path, *args, "--allow-legacy-baseline", use_worker=worker, **setting)
            assert trusted.returncode == 2
            assert advice in trusted.stderr

        _convert(
            tmp_path,
            legacy,
            target,
            {"sample_rate_hz": 16_000, "channels": 1, "canonical_conversion": True},
        )
        selected = {
            "free": {},
            "read-only": {"SER_MODEL_FILE_NAME": str(target)},
        }.get(state, {"SER_MODEL_FILE_NAME": target.name})
        for worker in (False, True):
            for opt_in in ((), ("--allow-legacy-baseline",)):
                converted = _cli(tmp_path, *args, *opt_in, use_worker=worker, **selected)
                assert converted.returncode == 0, converted.stderr
                assert converted.stdout.split()[:2] == ["Time", "EmotionSpeech"]
                assert _WARNING not in converted.stderr
    finally:
        models.chmod(0o755)


def test_v3_single_file_and_quality_gate_use_the_analyzers_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.suites.unit.analysis.test_analyzer_inputs import (
        contrast_model,
        direct_contrast_scores,
    )

    folder = tmp_path / "models"
    folder.mkdir()
    model = contrast_model(folder / "ser_model.ser", 3)
    audio = tmp_path / "clip.wav"
    _tone(audio, rate=8000)
    pcm, rate = sf.read(audio, dtype="int16")
    expected = direct_contrast_scores(model, pcm, rate, 3)[0]

    with UtteranceAnalyzer.load(
        profile="fast", model_path=model, config=AnalysisConfig(isolation="inline")
    ) as analyzer:
        record = analyzer.analyze(audio)
    assert record["status"] == "ok"

    for worker in (False, True):
        cli = _cli(
            tmp_path,
            "--file",
            str(audio),
            "--no-transcript",
            "--preflight",
            "off",
            use_worker=worker,
        )
        assert cli.returncode == 0, cli.stderr
        assert str(record["top_label"]).capitalize() in cli.stdout
        monkeypatch.setenv("SER_ENABLE_PROFILE_PIPELINE", str(worker).lower())
        monkeypatch.setenv("SER_FAST_PROCESS_ISOLATION", str(worker).lower())
        base = reload_settings()
        settings = replace(base, models=replace(base.models, folder=folder))
        execution = infer(audio, include_transcript=False, settings=settings)
        assert execution.detailed_result is not None
        [frame] = execution.detailed_result.frames
        assert frame.probabilities == record["labels"]

    predict = _build_fast_predictor(
        model_file_name=model.name,
        secure_model_file_name=settings.models.secure_model_file_name,
        training_report_file_name=settings.models.training_report_file_name,
        settings=settings,
    )
    assert [segment.emotion for segment in predict(str(audio))] == [record["top_label"]]
    assert record["labels"] == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize(
    ("opts", "version", "mfcc_stats"),
    [
        ((), 3, None),
        (("--fast-feature-version", "2"), 2, None),
        (("--fast-feature-version", "3"), 3, None),
        ((), 3, False),
        ((), 3, True),
    ],
    ids=["default", "explicit-2", "explicit-3", "stats-off", "stats-on"],
)
def test_fast_training_v3_evaluation_and_manifest_share_the_selected_contract(
    tmp_path: Path,
    opts: tuple[str, ...],
    version: int,
    mfcc_stats: bool | None,
) -> None:
    from ser._internal.models.training_orchestration import training_operation_scope
    from ser._internal.models.training_readiness import TrainingOperation

    sample = _generated_corpus(tmp_path)
    override = ""
    if mfcc_stats is not None:
        override = (
            "from dataclasses import replace\n"
            "from ser._internal.models import training_entrypoints\n"
            "train = training_entrypoints.train_model\n"
            "def train_with_stats(*, settings):\n"
            f"    flags = replace(settings.feature_flags, mfcc_stats={mfcc_stats!r})\n"
            "    train(settings=replace(settings, feature_flags=flags))\n"
            "training_entrypoints.train_model = train_with_stats\n"
        )
    (tmp_path / "sitecustomize.py").write_text(
        "import numpy as np\n"
        "from sklearn.pipeline import Pipeline\n"
        "fit = Pipeline.fit\n"
        "predict = Pipeline.predict\n"
        "def observe_fit(self, rows, labels, **kwargs):\n"
        "    np.save('train-rows.npy', rows, allow_pickle=False)\n"
        "    return fit(self, rows, labels, **kwargs)\n"
        "def observe_predict(self, rows, **kwargs):\n"
        "    np.save('test-rows.npy', rows, allow_pickle=False)\n"
        "    return predict(self, rows, **kwargs)\n"
        "Pipeline.fit = observe_fit\n"
        "Pipeline.predict = observe_predict\n" + override
    )
    trained = _cli(tmp_path, "--train", "--preflight", "off", *opts)
    assert trained.returncode == 0, trained.stderr
    path = tmp_path / "models" / "ser_model.ser"
    verified = verify_artifact(path.read_bytes())
    report = json.loads(path.with_name("training_report.json").read_text())
    controls = report["data_controls"]
    use_stats = mfcc_stats is True
    expected_width = 223 if use_stats else 193
    assert verified.classifier.n_features_in_ == expected_width
    flags = FeatureFlags(mfcc_stats=use_stats)
    revision = fast_feature_contract(flags, feature_version=version)
    assert verified.feature_version == controls["feature_version"] == version
    assert controls["feature_contract"] == revision
    assert report["artifact_metadata"]["model_id"] == revision

    def direct(file: Path) -> np.ndarray:
        decoded = decode_file(file, max_duration_s=3, feature_version=version)
        assert isinstance(decoded, DecodedAudio)
        audio = canonicalize(decoded, feature_version=version)
        return extract_feature_from_signal(
            audio.samples, audio.sample_rate, feature_flags=flags, feature_version=version
        )

    train = sorted(tmp_path.glob("[01]-*.wav"))
    test = sorted(tmp_path.glob("3-*.wav"))
    for partition, files in (("train", train), ("test", test)):
        expected = np.stack([direct(file) for file in files])
        actual = np.load(tmp_path / f"{partition}-rows.npy", allow_pickle=False)
        assert actual.shape == expected.shape
        np.testing.assert_allclose(
            actual[np.argsort(actual[:, 0])],
            expected[np.argsort(expected[:, 0])],
            atol=1e-9,
            rtol=0,
        )

    with training_operation_scope(TrainingOperation(fast_feature_version=5 - version)):
        with UtteranceAnalyzer.load(
            profile="fast", model_path=path, config=AnalysisConfig(isolation="inline")
        ) as analyzer:
            record = analyzer.analyze(sample)
    assert record["status"] == "ok"
    expected = verified.classifier.predict_proba(direct(sample)[np.newaxis, :])[0]
    assert record["labels"] == pytest.approx(
        dict(zip(verified.labels, expected, strict=True)), abs=1e-9, rel=0
    )
