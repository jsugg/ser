"""`ser --train --profile medium --encoder-runtime onnx_int8` with a stand-in ONNX Runtime."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ser._internal.config.schema import default_profile_model_id
from ser._internal.data import Utterance
from ser._internal.data.manifest import SplitName
from ser._internal.models.artifact_safe import EncoderRuntime, verify_artifact
from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256

GRAPH = b"stand-in int8 xls-r graph " * 64
MODEL_ID = default_profile_model_id("medium")
REPO_ID, _, REVISION = MODEL_ID.rpartition("@")
PINNED = PINNED_FILE_SHA256[(REPO_ID, REVISION)]
QUANTIZATION = {
    "op_types_to_quantize": ["MatMul", "Gemm"],
    "per_channel": False,
    "reduce_range": False,
    "use_external_data_format": False,
    "weight_type": "QInt8",
}

# Stand-in ORT whose hidden states follow each frame's zero-crossing rate, so the two tone
# classes separate. Torch and Transformers look uninstalled; importing them fails and is logged.
# SER_TEST_ONNX_PIN replaces the project's graph pin with the stand-in graph's digest and size.
_SITECUSTOMIZE = """
import atexit, importlib.abc, importlib.machinery, importlib.util, os, sys, types
import numpy as np

_LOG = os.environ["SER_TEST_IMPORT_LOG"]
_FORBIDDEN = ("torch", "transformers")


class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in _FORBIDDEN:
            with open(_LOG, "a") as stream:
                print("import", fullname, file=stream)
            raise ImportError(fullname + " is blocked on the ONNX training path.")
        return None


sys.meta_path.insert(0, _Blocker())
_find_spec = importlib.util.find_spec


def _absent_find_spec(name, package=None):
    if name.split(".")[0] in _FORBIDDEN:
        return None
    return _find_spec(name, package)


importlib.util.find_spec = _absent_find_spec


@atexit.register
def _report_loaded():
    loaded = [name for name in sys.modules if name.split(".")[0] in _FORBIDDEN]
    if loaded:
        with open(_LOG, "a") as stream:
            print("loaded", *loaded, file=stream)


class _Options:
    def add_session_config_entry(self, key, value):
        assert (key, value) == ("session.disable_prepacking", "1")


class _Session:
    def __init__(self, path, options, providers):
        assert providers == ["CPUExecutionProvider"]
        assert options.enable_cpu_mem_arena is False and options.enable_mem_pattern is False

    def get_inputs(self):
        return [types.SimpleNamespace(name="input_values", shape=[1, "samples"], type="tensor(float)")]

    def get_outputs(self):
        return [
            types.SimpleNamespace(
                name="last_hidden_state", shape=[1, "frames", 1024], type="tensor(float)"
            )
        ]

    def run(self, names, feed):
        values = feed["input_values"][0]
        assert values.size <= 160_000
        frames = max(1, values.size // 320)
        framed = np.resize(values, (frames, max(1, values.size // frames)))
        zcr = np.mean(np.abs(np.diff(np.sign(framed), axis=1)) > 0, axis=1)
        jitter = 0.05 * np.sin(0.7 * np.arange(frames))[:, None]
        hidden = (zcr[:, None] + jitter) * np.linspace(0.5, 1.5, 1024)[None, :]
        return [hidden[None].astype(np.float32)]


_ort = types.ModuleType("onnxruntime")
_ort.__spec__ = importlib.machinery.ModuleSpec("onnxruntime", None)
_ort.SessionOptions = _Options
_ort.InferenceSession = _Session
sys.modules["onnxruntime"] = _ort

if os.environ.get("SER_TEST_ONNX_PIN"):
    import dataclasses, json
    from ser._internal.repr import onnx_xlsr

    _sha256, _size = json.loads(os.environ["SER_TEST_ONNX_PIN"])
    from types import MappingProxyType

    onnx_xlsr.PINNED_ONNX_GRAPHS = MappingProxyType(
        {
            _key: dataclasses.replace(_pin, sha256=_sha256, size_bytes=_size)
            for _key, _pin in onnx_xlsr.PINNED_ONNX_GRAPHS.items()
        }
    )
"""


def _tone(path: Path, frequency: int, rate: int = 24_000, seconds: float = 2.0) -> None:
    t = np.arange(round(rate * seconds)) / rate
    sf.write(path, 0.2 * np.sin(2 * np.pi * frequency * t), rate)


def _corpus(root: Path) -> None:
    rows = []
    counts: tuple[tuple[SplitName, int], ...] = (("train", 3), ("dev", 5), ("test", 1))
    splits: list[SplitName] = [split for split, count in counts for _ in range(count)]
    for speaker, split in enumerate(splits):
        for index, label in enumerate(("happy", "sad")):
            path = root / f"{speaker}-{label}.wav"
            _tone(path, 250 + 900 * index + 10 * speaker)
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
            rows.append(json.dumps(row.to_record(base_dir=root)))
    (root / "samples.jsonl").write_text("\n".join(rows) + "\n")
    (root / "sitecustomize.py").write_text(_SITECUSTOMIZE)


def _graph(directory: Path, content: bytes = GRAPH, **record_overrides: object) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    graph = directory / "medium-xlsr-int8.onnx"
    graph.write_bytes(content)
    record: dict[str, object] = {
        "export_options": {},
        "exporter_versions": {},
        "kind": "onnx-int8",
        "max_chunk_seconds": 10,
        "onnx_filename": graph.name,
        "onnx_sha256": hashlib.sha256(content).hexdigest(),
        "onnx_size_bytes": len(content),
        "opset_version": 17,
        "quantization_options": QUANTIZATION,
        "schema": "ser.medium.onnx-export-record/v1",
        "source_id": MODEL_ID,
        "source_sha256": dict(PINNED),
        **record_overrides,
    }
    (directory / "export-record.json").write_text(json.dumps(record))
    return graph


def _run(
    root: Path, *args: str, module: str = "ser", pin: bytes = GRAPH, **extra_env: str
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SER_")}
    env.update(
        SER_TEST_ONNX_PIN=json.dumps([hashlib.sha256(pin).hexdigest(), len(pin)]),
        SER_DATA_DIR=str(root),
        SER_TMP_DIR=str(root / "tmp"),
        SER_MODEL_CACHE_DIR=str(root / "model-cache"),
        SER_DATASET_MANIFESTS=str(root / "samples.jsonl"),
        SER_TEST_IMPORT_LOG=str(root / "imports.log"),
        SER_MAX_WORKERS="1",
        PYTHONPATH=str(root),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    env.update(extra_env)
    command = [sys.executable, "-c", args[0]] if module == "-c" else [sys.executable, "-m", module]
    result = subprocess.run(
        [*command, *(args[1:] if module == "-c" else args)],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    print(result.stdout.replace(str(root), "."))
    print(result.stderr.replace(str(root), "."))
    return result


def _train(root: Path, *extra: str, pin: bytes = GRAPH) -> subprocess.CompletedProcess[str]:
    return _run(
        root,
        "--train",
        "--profile",
        "medium",
        "--encoder-runtime",
        "onnx_int8",
        "--preflight",
        "off",
        *extra,
        pin=pin,
    )


def _imports(root: Path) -> str:
    log = root / "imports.log"
    return log.read_text() if log.exists() else ""


_ANALYZE = """
import json, sys
from ser.api import AnalysisConfig, UtteranceAnalyzer
with UtteranceAnalyzer.load(
    profile="medium",
    model_path=sys.argv[1],
    config=AnalysisConfig(isolation="inline", timeout_floor_s=60.0),
) as analyzer:
    print(json.dumps(analyzer.analyze(sys.argv[2])))
"""


def test_int8_training_publishes_a_calibrated_onnx_head_without_torch(tmp_path: Path) -> None:
    _corpus(tmp_path)
    graph = _graph(tmp_path / "model-cache" / "onnx")
    digest = hashlib.sha256(GRAPH).hexdigest()

    trained = _train(tmp_path)

    assert trained.returncode == 0, trained.stderr
    assert _imports(tmp_path) == ""
    (model,) = (tmp_path / "models").rglob("*.ser")
    artifact = verify_artifact(model.read_bytes())
    assert artifact.encoder_runtime == EncoderRuntime(digest, len(GRAPH), dict(PINNED))
    assert artifact.manifest["required"] == ["calibration", "encoder_runtime"]
    assert artifact.calibration is not None and artifact.calibration.n_samples == 10
    assert artifact.encoder_spec is not None and artifact.encoder_spec.model_id == MODEL_ID
    assert str(tmp_path).encode() not in model.read_bytes()

    (report_path,) = model.parent.glob("training_report*.json")
    report_text = report_path.read_text()
    report = json.loads(report_text)
    assert report["encoder_runtime"] == {
        "kind": "onnx-int8",
        "onnx_sha256": digest,
        "onnx_size_bytes": len(GRAPH),
        "source_sha256": dict(PINNED),
        "max_chunk_seconds": 10,
        "opset_version": 17,
        "quantization_options": QUANTIZATION,
    }
    assert report["calibration"] == artifact.manifest["calibration"]
    assert str(graph) not in report_text and str(graph.parent) not in report_text
    assert (tmp_path / "tmp" / f"medium_embeddings_onnx_int8_{digest}").is_dir()
    assert not (tmp_path / "tmp" / "medium_embeddings").exists()

    shown = _run(tmp_path, "models", "show", str(model))
    assert shown.returncode == 0, shown.stderr
    assert json.loads(shown.stdout)["manifest"]["encoder_runtime"]["onnx_sha256"] == digest

    scored = _run(tmp_path, _ANALYZE, str(model), str(tmp_path / "8-sad.wav"), module="-c")
    assert scored.returncode == 0, scored.stderr
    record = json.loads(scored.stdout.strip().splitlines()[-1])
    assert record["status"] == "ok"
    assert max(record["labels"], key=record["labels"].get) == "sad"
    assert _imports(tmp_path) == ""


def test_a_pooled_cache_trains_the_same_head_and_stores_no_frames(tmp_path: Path) -> None:
    _corpus(tmp_path)
    _graph(tmp_path / "model-cache" / "onnx")
    digest = hashlib.sha256(GRAPH).hexdigest()
    train = (
        "--train",
        "--profile",
        "medium",
        "--encoder-runtime",
        "onnx_int8",
        "--preflight",
        "off",
    )
    models: dict[str, bytes] = {}
    for run, cache_mode in (
        ("frames", "false"),
        ("frames-hit", "false"),
        ("pooled", "true"),
        ("pooled-hit", "true"),
    ):
        trained = _run(
            tmp_path,
            *train,
            SER_TMP_DIR=str(tmp_path / f"tmp-{cache_mode}"),
            SER_MODELS_DIR=str(tmp_path / run),
            SER_MODEL_CREATED_AT="2026-01-01T00:00:00Z",
            SER_MEDIUM_POOLED_CACHE=cache_mode,
        )
        assert trained.returncode == 0, trained.stderr
        (model,) = (tmp_path / run).rglob("*.ser")
        models[run] = model.read_bytes()

    assert verify_artifact(models["pooled-hit"]).calibration is not None
    assert models["frames"] == models["frames-hit"] == models["pooled"] == models["pooled-hit"]
    frame_entries = list(
        (tmp_path / "tmp-false" / f"medium_embeddings_onnx_int8_{digest}").rglob("*.npz")
    )
    pooled_root = tmp_path / "tmp-true" / f"medium_embeddings_onnx_int8_{digest}"
    pooled_entries = list(pooled_root.rglob("*.npz"))
    assert len(pooled_entries) == len(frame_entries) == 18
    assert {entry.relative_to(pooled_root).parts[0] for entry in pooled_entries} == {"pooled"}
    assert sum(entry.stat().st_size for entry in pooled_entries) < sum(
        entry.stat().st_size for entry in frame_entries
    )


def test_onnx_model_option_selects_a_graph_outside_the_cache(tmp_path: Path) -> None:
    _corpus(tmp_path)
    graph = _graph(tmp_path / "elsewhere")

    trained = _train(tmp_path, "--onnx-model", str(graph))

    assert trained.returncode == 0, trained.stderr
    (model,) = (tmp_path / "models").rglob("*.ser")
    runtime = verify_artifact(model.read_bytes()).encoder_runtime
    assert runtime is not None and runtime.onnx_sha256 == hashlib.sha256(GRAPH).hexdigest()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ("--train", "--profile", "fast", "--encoder-runtime", "onnx_int8"),
            "--encoder-runtime onnx_int8 requires --profile medium.",
        ),
        (
            ("--train", "--profile", "accurate", "--encoder-runtime", "onnx_int8"),
            "--encoder-runtime onnx_int8 requires --profile medium.",
        ),
        (("--profile", "medium", "--encoder-runtime", "onnx_int8"), "requires --train"),
        (
            ("--train", "--profile", "medium", "--onnx-model", "graph.onnx"),
            "--onnx-model requires --encoder-runtime onnx_int8.",
        ),
        (
            (
                "--train",
                "--profile",
                "medium",
                "--encoder-runtime",
                "onnx_int8",
                "--onnx-model",
                "~ser-no-such-user/graph.onnx",
            ),
            "The medium ONNX encoder graph path is invalid.",
        ),
    ],
)
def test_misused_encoder_runtime_options_exit_2(
    tmp_path: Path, args: tuple[str, ...], message: str
) -> None:
    _corpus(tmp_path)
    _graph(tmp_path / "model-cache" / "onnx")

    result = _run(tmp_path, *args)

    assert result.returncode == 2
    assert message in result.stderr
    assert not (tmp_path / "models").exists()


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("missing graph", "medium-xlsr-int8.onnx is missing"),
        ("missing record", "export-record.json is missing"),
        ("tampered graph", "not the pinned"),
        ("resized graph", "not the pinned"),
        ("unpinned graph and record", "onnx_sha256 does not match the pinned Int8 graph"),
        ("foreign sources", "source_sha256 does not match the pinned Int8 graph"),
        ("chunk cap", "max_chunk_seconds does not match the pinned Int8 graph"),
        ("opset", "opset_version does not match the pinned Int8 graph"),
        ("path in quantization", "quantization_options does not match the pinned Int8 graph"),
    ],
)
def test_unverified_graphs_and_records_exit_2_before_fitting(
    tmp_path: Path, damage: str, message: str
) -> None:
    _corpus(tmp_path)
    overrides: dict[str, object] = {}
    if damage == "foreign sources":
        overrides["source_sha256"] = {name: "0" * 64 for name in PINNED}
    if damage == "chunk cap":
        overrides["max_chunk_seconds"] = 30
    if damage == "opset":
        overrides["opset_version"] = 18
    if damage == "path in quantization":
        overrides["quantization_options"] = {**QUANTIZATION, "calibration": str(tmp_path)}
    content = GRAPH + b"substitute" if damage == "unpinned graph and record" else GRAPH
    graph = _graph(tmp_path / "model-cache" / "onnx", content, **overrides)
    if damage == "missing graph":
        graph.unlink()
    elif damage == "missing record":
        graph.with_name("export-record.json").unlink()
    elif damage == "tampered graph":
        graph.write_bytes(GRAPH[:-1] + b"!")
    elif damage == "resized graph":
        graph.write_bytes(GRAPH + b"!")

    result = _train(tmp_path)

    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert not list(tmp_path.rglob("*.ser"))
    assert _imports(tmp_path) == ""


def test_a_prepared_int8_plan_trains_only_with_its_own_graph(tmp_path: Path) -> None:
    _corpus(tmp_path)
    _graph(tmp_path / "model-cache" / "onnx")
    prepared = _train(tmp_path, "--prepare-only")
    assert prepared.returncode == 0, prepared.stderr
    plan = tmp_path / "tmp" / "prepared-training-medium.json"
    assert json.loads(plan.read_text())["dtype"] == "onnx-int8"

    other_graph = GRAPH + b"other"
    other = _graph(tmp_path / "other", other_graph)
    refused = _train(
        tmp_path, "--prepared-plan", str(plan), "--onnx-model", str(other), pin=other_graph
    )
    assert refused.returncode == 2, refused.stderr
    assert "Prepared plan is stale for: cache_keys, cache_namespace, model_revision" in (
        refused.stderr
    )
    assert not list((tmp_path / "models").rglob("*.ser"))

    trained = _train(tmp_path, "--prepared-plan", str(plan))
    assert trained.returncode == 0, trained.stderr
    (model,) = (tmp_path / "models").rglob("*.ser")
    artifact = verify_artifact(model.read_bytes())
    assert artifact.encoder_runtime is not None
    assert artifact.encoder_runtime.onnx_sha256 == hashlib.sha256(GRAPH).hexdigest()
    assert artifact.calibration is not None
    assert _imports(tmp_path) == ""


def test_an_invalid_graph_override_leaves_other_commands_working(tmp_path: Path) -> None:
    _corpus(tmp_path)

    result = _run(tmp_path, "--help", SER_MEDIUM_ONNX_PATH="~ser-no-such-user/graph.onnx")

    assert result.returncode == 0, result.stderr
    assert "--encoder-runtime" in result.stdout
