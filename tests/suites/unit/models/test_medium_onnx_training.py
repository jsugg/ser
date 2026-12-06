"""Selecting the verified ONNX Int8 encoder for medium training (ADR 0009 part 3)."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest
from tests.suites.unit.analysis import _onnx_stand_in as stand_in

import ser._internal.runtime.registry as registry
from ser._internal.api.runtime import apply_cli_profile_override
from ser._internal.config.schema import MediumOnnxEncoder, default_profile_model_id
from ser._internal.models import profile_runtime
from ser._internal.models.medium_onnx_training import (
    OnnxTrainingEncoder,
    encoder_runtime_for,
    encoder_runtime_report,
    onnx_graph_path,
    read_export_record,
)
from ser._internal.models.training_readiness import expected_cache_namespace, settings_digest
from ser._internal.repr import onnx_xlsr
from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256
from ser.config import AppConfig, reload_settings

GRAPH = b"stand-in int8 graph"
MODEL_ID = default_profile_model_id("medium")
REPO_ID, _, REVISION = MODEL_ID.rpartition("@")
PINNED = PINNED_FILE_SHA256[(REPO_ID, REVISION)]
PROJECT_PIN = onnx_xlsr.PINNED_ONNX_GRAPHS[(REPO_ID, REVISION)]


QUANTIZATION = {
    "op_types_to_quantize": ["MatMul", "Gemm"],
    "per_channel": False,
    "reduce_range": False,
    "use_external_data_format": False,
    "weight_type": "QInt8",
}


@pytest.fixture(autouse=True)
def _stand_in_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    pin = replace(PROJECT_PIN, sha256=hashlib.sha256(GRAPH).hexdigest(), size_bytes=len(GRAPH))
    monkeypatch.setattr(
        onnx_xlsr,
        "PINNED_ONNX_GRAPHS",
        MappingProxyType({**onnx_xlsr.PINNED_ONNX_GRAPHS, (REPO_ID, REVISION): pin}),
    )


def _record(**overrides: object) -> dict[str, object]:
    return {
        "kind": "onnx-int8",
        "max_chunk_seconds": 10,
        "onnx_sha256": hashlib.sha256(GRAPH).hexdigest(),
        "onnx_size_bytes": len(GRAPH),
        "opset_version": 17,
        "quantization_options": QUANTIZATION,
        "schema": "ser.medium.onnx-export-record/v1",
        "source_id": MODEL_ID,
        "source_sha256": dict(PINNED),
        "exporter_versions": {"onnx": "1.23.2"},
        **overrides,
    }


def _graph(tmp_path: Path, record: object, content: bytes = GRAPH) -> Path:
    graph = tmp_path / "medium-xlsr-int8.onnx"
    graph.write_bytes(content)
    (tmp_path / "export-record.json").write_text(json.dumps(record))
    return graph


def _encoder(tmp_path: Path) -> MediumOnnxEncoder:
    return read_export_record(_graph(tmp_path, _record()), model_id=MODEL_ID)


def _settings(tmp_path: Path, encoder: MediumOnnxEncoder | None) -> AppConfig:
    settings = apply_cli_profile_override(reload_settings(), "medium")
    return replace(
        settings,
        models=replace(settings.models, medium_onnx_path=tmp_path / "medium-xlsr-int8.onnx"),
        medium_training=replace(settings.medium_training, onnx_encoder=encoder),
    )


def test_the_project_pins_the_reviewed_export_of_the_default_checkpoint() -> None:
    assert PROJECT_PIN == onnx_xlsr.PinnedOnnxGraph(
        sha256="fe9137fac2d62dc0bf17ba54e932b162fd621f9133ab3795821472c07326ba35",
        size_bytes=354_940_738,
        opset_version=17,
        quantization_options=(
            ("op_types_to_quantize", ("MatMul", "Gemm")),
            ("per_channel", False),
            ("reduce_range", False),
            ("use_external_data_format", False),
            ("weight_type", "QInt8"),
        ),
    )


def test_the_encoder_comes_from_the_pin_not_the_record(tmp_path: Path) -> None:
    encoder = _encoder(tmp_path)

    runtime = encoder_runtime_for(encoder)

    assert runtime.onnx_sha256 == hashlib.sha256(GRAPH).hexdigest()
    assert runtime.onnx_size_bytes == len(GRAPH)
    assert runtime.source_sha256 == PINNED
    assert runtime.kind == "onnx-int8" and runtime.max_chunk_seconds == 10
    assert encoder_runtime_report(encoder)["quantization_options"] == QUANTIZATION
    assert encoder.opset_version == 17
    hash(encoder)


def test_a_graph_and_record_that_agree_but_are_unpinned_are_refused(tmp_path: Path) -> None:
    substitute = GRAPH + b"substitute"
    record = _record(
        onnx_sha256=hashlib.sha256(substitute).hexdigest(), onnx_size_bytes=len(substitute)
    )

    with pytest.raises(ValueError, match="onnx_sha256 does not match the pinned Int8 graph"):
        read_export_record(_graph(tmp_path, record, substitute), model_id=MODEL_ID)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ([], "is not a JSON object"),
        (_record(schema="v0"), "schema does not match"),
        (_record(kind="torch-fp32"), "kind does not match"),
        (_record(source_id="facebook/other@" + "0" * 40), "source_id does not match"),
        (_record(onnx_size_bytes=True), "onnx_size_bytes does not match"),
        (_record(max_chunk_seconds=30), "max_chunk_seconds does not match"),
        (_record(max_chunk_seconds=10.0), "max_chunk_seconds does not match"),
        (_record(opset_version=18), "opset_version does not match"),
        (_record(opset_version=17.0), "opset_version does not match"),
        (
            _record(quantization_options={**QUANTIZATION, "extra": "/home/someone/calib"}),
            "quantization_options does not match",
        ),
        (
            _record(quantization_options={**QUANTIZATION, "per_channel": 0}),
            "quantization_options does not match",
        ),
        (
            _record(source_sha256={**PINNED, "config.json": "0" * 64}),
            "source_sha256 does not match",
        ),
        ({k: v for k, v in _record().items() if k != "opset_version"}, "opset_version does not"),
        (_record(padding="x" * 70_000), "too large"),
    ],
)
def test_malformed_or_foreign_records_are_refused(
    tmp_path: Path, record: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        read_export_record(_graph(tmp_path, record), model_id=MODEL_ID)


def test_an_unpinned_medium_model_cannot_train_on_int8(tmp_path: Path) -> None:
    unpinned = "facebook/wav2vec2-xls-r-300m@" + "1" * 40
    graph = _graph(tmp_path, _record(source_id=unpinned))

    with pytest.raises(ValueError, match="requires a pinned Int8 graph"):
        read_export_record(graph, model_id=unpinned)


def test_a_non_json_record_is_refused(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {})
    graph.with_name("export-record.json").write_text("{")

    with pytest.raises(ValueError, match="is not a JSON object"):
        read_export_record(graph, model_id=MODEL_ID)


def test_graph_path_resolution_is_deferred_and_refuses_unknown_homes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = reload_settings()
    settings = replace(settings, models=replace(settings.models, model_cache_dir=tmp_path))
    monkeypatch.delenv("SER_MEDIUM_ONNX_PATH", raising=False)
    assert onnx_graph_path(settings) == tmp_path / "onnx" / "medium-xlsr-int8.onnx"

    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", "~ser-no-such-user/graph.onnx")
    with pytest.raises(ValueError, match="graph path is invalid"):
        onnx_graph_path(settings)
    with pytest.raises(ValueError, match="graph path is invalid"):
        onnx_graph_path(settings, "~ser-no-such-user/other.onnx")
    assert onnx_graph_path(settings, "graph.onnx") == Path.cwd() / "graph.onnx"


def test_int8_selection_binds_selectors_cache_and_settings_digest(tmp_path: Path) -> None:
    torch_settings = _settings(tmp_path, None)
    onnx_settings = _settings(tmp_path, _encoder(tmp_path))

    selectors = profile_runtime.resolve_runtime_selectors_for_backend_id(
        settings=onnx_settings, backend_id="hf_xlsr", logger=profile_runtime.logging.getLogger()
    )

    assert selectors == ("cpu", "onnx-int8")
    assert expected_cache_namespace(onnx_settings) == (
        f"medium_embeddings_onnx_int8_{hashlib.sha256(GRAPH).hexdigest()}"
    )
    assert expected_cache_namespace(torch_settings) == ("medium_embeddings")
    assert settings_digest(onnx_settings) != settings_digest(torch_settings)


def test_the_medium_backend_factory_loads_the_verified_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", stand_in.fake_onnxruntime())
    monkeypatch.setattr(stand_in.FakeInferenceSession, "created", [])
    settings = _settings(tmp_path, _encoder(tmp_path))

    backend = profile_runtime.build_medium_backend_for_settings(
        MODEL_ID,
        "cpu",
        "onnx-int8",
        settings,
        backend_factory=lambda **_kwargs: pytest.fail("Int8 training must not build Torch XLS-R."),
    )

    assert isinstance(backend, OnnxTrainingEncoder)
    (session,) = stand_in.FakeInferenceSession.created
    assert session.loaded_bytes == GRAPH
    assert backend.backend_id == "hf_xlsr" and backend.feature_dim == stand_in.HIDDEN_SIZE
    assert backend.model_revision == f"{REVISION}+onnx-int8.{hashlib.sha256(GRAPH).hexdigest()}"
    assert backend.encoder_provenance == {
        "model_id": REPO_ID,
        "revision": REVISION,
        "files": dict(sorted(PINNED.items())),
    }
    backend.close()


def test_int8_training_capability_needs_onnxruntime_not_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, _encoder(tmp_path))
    present: set[str] = set()
    monkeypatch.setattr(
        registry.importlib.util,
        "find_spec",
        lambda name: object() if name in present else None,
    )

    missing = registry.resolve_runtime_capability(settings)
    present.add("onnxruntime")
    ready = registry.resolve_runtime_capability(settings)

    assert not missing.available
    assert missing.missing_modules == ("onnxruntime",)
    assert missing.message is not None and "ser[medium-onnx]" in missing.message
    assert ready.available
    torch_medium = replace(
        settings, medium_training=replace(settings.medium_training, onnx_encoder=None)
    )
    assert not registry.resolve_runtime_capability(torch_medium).available
