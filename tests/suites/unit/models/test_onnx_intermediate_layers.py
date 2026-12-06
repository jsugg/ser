"""Policy-aware pinned ONNX graphs: export record, `.ser` envelope and runtime refusals."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tests.suites.unit.analysis import _onnx_stand_in as stand_in
from tests.suites.unit.analysis._contract import INLINE
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone
from tests.suites.unit.models.test_safe_artifact import _ENCODER_RUNTIME_SOURCES, _fit

import ser._internal.analysis.encoder_backend as encoder_backend
from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.config.schema import MediumOnnxEncoder, default_profile_model_id
from ser._internal.models.artifact_safe import (
    EncoderRuntime,
    EncoderSpec,
    encode_model,
    verify_artifact,
)
from ser._internal.models.medium_onnx_training import (
    build_onnx_training_encoder,
    encoder_runtime_report,
    read_export_record,
)
from ser._internal.repr import onnx_xlsr
from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256
from ser.api import AnalysisModelLoadError, UtteranceAnalyzer
from ser.config import reload_settings
from ser.runtime.contracts import LicenceRecord, TrainingAudioForm

GRAPH = b"stand-in last-layer int8 graph"
LAYER_GRAPH = b"stand-in layers:12,13 int8 graph"
POLICY = "layers:12,13"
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


def _digest(graph: bytes) -> str:
    return hashlib.sha256(graph).hexdigest()


@pytest.fixture(autouse=True)
def _pins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SER_ENCODER_LAYER_POLICY", raising=False)
    monkeypatch.setitem(
        onnx_xlsr.PINNED_ONNX_GRAPHS,
        (REPO_ID, REVISION),
        replace(PROJECT_PIN, sha256=_digest(GRAPH), size_bytes=len(GRAPH)),
    )
    monkeypatch.setitem(
        onnx_xlsr.PINNED_ONNX_LAYER_GRAPHS,
        (REPO_ID, REVISION, POLICY),
        replace(
            PROJECT_PIN,
            sha256=_digest(LAYER_GRAPH),
            size_bytes=len(LAYER_GRAPH),
            layer_policy=POLICY,
        ),
    )


def _record(graph: bytes = GRAPH, **overrides: object) -> dict[str, object]:
    return {
        "kind": "onnx-int8",
        "max_chunk_seconds": 10,
        "onnx_sha256": _digest(graph),
        "onnx_size_bytes": len(graph),
        "opset_version": 17,
        "quantization_options": QUANTIZATION,
        "schema": "ser.medium.onnx-export-record/v1",
        "source_id": MODEL_ID,
        "source_sha256": dict(PINNED),
        **overrides,
    }


def _graph(tmp_path: Path, record: object, content: bytes) -> Path:
    graph = tmp_path / "medium-xlsr-int8.onnx"
    graph.write_bytes(content)
    (tmp_path / "export-record.json").write_text(json.dumps(record))
    return graph


def test_the_lookup_helper_keeps_last_graphs_in_the_original_table() -> None:
    last = onnx_xlsr.pinned_onnx_graph(REPO_ID, REVISION)
    assert last is not None
    assert last is onnx_xlsr.PINNED_ONNX_GRAPHS[(REPO_ID, REVISION)]
    assert last.layer_policy == "last"
    layered = onnx_xlsr.pinned_onnx_graph(REPO_ID, REVISION, layer_policy=POLICY)
    assert layered is not None and layered.layer_policy == POLICY
    assert onnx_xlsr.pinned_onnx_graph(REPO_ID, REVISION, layer_policy="mean_all") is None
    assert onnx_xlsr.pinned_onnx_graph(REPO_ID, "0" * 40) is None


def test_a_pin_filed_under_the_wrong_policy_is_not_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        onnx_xlsr.PINNED_ONNX_LAYER_GRAPHS, (REPO_ID, REVISION, "mean_all"), PROJECT_PIN
    )
    assert onnx_xlsr.pinned_onnx_graph(REPO_ID, REVISION, layer_policy="mean_all") is None


@pytest.mark.parametrize("claimed", ["last", POLICY], ids=["claims-last", "claims-layers"])
def test_a_last_pin_refuses_a_record_carrying_layer_policy(tmp_path: Path, claimed: str) -> None:
    graph = _graph(tmp_path, _record(layer_policy=claimed), GRAPH)

    with pytest.raises(ValueError, match="layer_policy does not match the pinned Int8 graph"):
        read_export_record(graph, model_id=MODEL_ID)


def test_a_last_record_without_layer_policy_is_unchanged(tmp_path: Path) -> None:
    encoder = read_export_record(_graph(tmp_path, _record(), GRAPH), model_id=MODEL_ID)

    assert encoder.layer_policy == "last"
    assert "layer_policy" not in encoder_runtime_report(encoder)


def test_a_non_last_pin_accepts_its_matching_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _graph(tmp_path, _record(LAYER_GRAPH, layer_policy=POLICY), LAYER_GRAPH)

    explicit = read_export_record(graph, model_id=MODEL_ID, layer_policy=POLICY)
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", "12,13")
    from_env = read_export_record(graph, model_id=MODEL_ID)

    assert explicit == from_env
    assert explicit.layer_policy == POLICY
    assert explicit.onnx_sha256 == _digest(LAYER_GRAPH)
    assert encoder_runtime_report(explicit)["layer_policy"] == POLICY


@pytest.mark.parametrize(
    "overrides",
    [{}, {"layer_policy": "last"}, {"layer_policy": "layers:8,9"}, {"layer_policy": 12}],
    ids=["missing", "last", "other-layers", "not-text"],
)
def test_a_non_last_pin_refuses_a_missing_or_mismatched_record_policy(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    graph = _graph(tmp_path, _record(LAYER_GRAPH, **overrides), LAYER_GRAPH)

    with pytest.raises(ValueError, match="layer_policy does not match the pinned Int8 graph"):
        read_export_record(graph, model_id=MODEL_ID, layer_policy=POLICY)


def test_a_policy_without_a_pinned_graph_is_refused(tmp_path: Path) -> None:
    graph = _graph(tmp_path, _record(layer_policy="mean_all"), GRAPH)

    with pytest.raises(ValueError, match="'mean_all'.*pinned Int8 graph exported with that policy"):
        read_export_record(graph, model_id=MODEL_ID, layer_policy="mean_all")


def test_training_refuses_a_graph_whose_policy_differs_from_the_active_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = MediumOnnxEncoder(
        onnx_sha256=_digest(LAYER_GRAPH),
        onnx_size_bytes=len(LAYER_GRAPH),
        source_sha256=tuple(sorted(PINNED.items())),
        opset_version=17,
        quantization_options=PROJECT_PIN.quantization_options,
        layer_policy=POLICY,
    )
    settings = reload_settings()

    with pytest.raises(ValueError, match=r"'last'.*layer policy 'layers:12,13'"):
        build_onnx_training_encoder(MODEL_ID, encoder, settings)
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", "layers:8,9")
    with pytest.raises(ValueError, match=r"'layers:8,9'.*layer policy 'layers:12,13'"):
        build_onnx_training_encoder(MODEL_ID, encoder, settings)


def _runtime(graph: bytes) -> EncoderRuntime:
    return EncoderRuntime(
        onnx_sha256=_digest(graph),
        onnx_size_bytes=len(graph),
        source_sha256=dict(_ENCODER_RUNTIME_SOURCES),
    )


def _layer_head(tmp_path: Path, runtime: EncoderRuntime, policy: str | None = POLICY) -> Path:
    data = encode_model(
        _fit(2 * stand_in.HIDDEN_SIZE),
        model_id="medium-onnx-layers-fixture",
        encoder_model_id=MODEL_ID,
        pooling_strategy="mean_std",
        frame_size_seconds=1.0,
        frame_stride_seconds=0.5,
        feature_version=1,
        training_audio=TrainingAudioForm(CANONICAL_RATE_HZ, 1, True),
        datasets=(LicenceRecord("fixture", "test", "open", "fixture"),),
        encoder_runtime=runtime,
        encoder_layer_policy=policy,
    )
    path = tmp_path / "medium-onnx-layers.ser"
    path.write_bytes(data)
    return path


def test_the_envelope_round_trips_an_onnx_runtime_with_a_layer_policy(tmp_path: Path) -> None:
    runtime = _runtime(LAYER_GRAPH)
    verified = verify_artifact(_layer_head(tmp_path, runtime).read_bytes())

    assert verified.encoder_runtime == runtime
    assert verified.encoder_spec is not None
    assert verified.encoder_spec.layer_policy == POLICY
    assert verified.manifest["encoder_layer_policy"] == POLICY
    assert verified.manifest["required"] == ["encoder_runtime", "encoder_layer_policy"]


def test_a_last_onnx_head_still_omits_the_layer_policy(tmp_path: Path) -> None:
    verified = verify_artifact(_layer_head(tmp_path, _runtime(GRAPH), None).read_bytes())

    assert "encoder_layer_policy" not in verified.manifest
    assert verified.manifest["required"] == ["encoder_runtime"]


def _head_request(
    policy: str, runtime: EncoderRuntime | None, monkeypatch: pytest.MonkeyPatch
) -> BackendLoadRequest:
    monkeypatch.setattr(encoder_backend, "load_classifier_payload", lambda *_a, **_k: object())
    spec = EncoderSpec(MODEL_ID, 2 * stand_in.HIDDEN_SIZE, 1.0, 0.5, layer_policy=policy)
    request = SimpleNamespace(
        artifact_format="safe",
        encoder_spec=spec,
        encoder_runtime=runtime,
        manifest=SimpleNamespace(identity=SimpleNamespace(labels=("calm", "happy"))),
        payload=b"",
        temperature=None,
    )
    return cast(BackendLoadRequest, request)


def test_an_onnx_head_loads_its_policy_from_the_graph_when_the_env_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _head_request(POLICY, _runtime(LAYER_GRAPH), monkeypatch)

    head = encoder_backend.load_safe_encoder_head(request, max_chunk_seconds=10.0)

    assert head.layer_policy == POLICY


@pytest.mark.parametrize("env", ["last", "layers:8,9"])
def test_an_onnx_head_refuses_an_explicit_conflicting_policy(
    monkeypatch: pytest.MonkeyPatch, env: str
) -> None:
    request = _head_request(POLICY, _runtime(LAYER_GRAPH), monkeypatch)
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", env)

    with pytest.raises(ValueError, match="runtime SER_ENCODER_LAYER_POLICY"):
        encoder_backend.load_safe_encoder_head(request, max_chunk_seconds=10.0)


def test_an_onnx_head_accepts_the_matching_explicit_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _head_request(POLICY, _runtime(LAYER_GRAPH), monkeypatch)
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", "12,13")

    assert encoder_backend.load_safe_encoder_head(request, max_chunk_seconds=10.0)


def test_a_torch_head_still_needs_the_env_to_match_its_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _head_request(POLICY, None, monkeypatch)

    with pytest.raises(ValueError, match="runtime SER_ENCODER_LAYER_POLICY"):
        encoder_backend.load_safe_encoder_head(request, max_chunk_seconds=10.0)


@pytest.fixture
def layer_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    graph = tmp_path / "graph" / "medium-xlsr-int8.onnx"
    graph.parent.mkdir()
    graph.write_bytes(LAYER_GRAPH)
    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", str(graph))
    monkeypatch.setitem(sys.modules, "onnxruntime", stand_in.fake_onnxruntime())
    monkeypatch.setattr(stand_in.FakeInferenceSession, "created", [])
    return _layer_head(tmp_path, _runtime(LAYER_GRAPH))


def test_a_pinned_layer_graph_scores_without_any_env(layer_head: Path) -> None:
    with UtteranceAnalyzer.load(profile="medium", model_path=layer_head, config=INLINE) as analyzer:
        record = cast(dict[str, Any], analyzer.analyze(tone(3.0), sample_rate_hz=16_000))

    assert record["status"] == "ok"
    (session,) = stand_in.FakeInferenceSession.created
    assert session.loaded_bytes == LAYER_GRAPH


def test_a_head_pointing_at_the_last_graph_is_refused_for_a_layer_policy(
    tmp_path: Path, layer_head: Path
) -> None:
    head = _layer_head(tmp_path, _runtime(GRAPH))

    with pytest.raises(AnalysisModelLoadError, match="not the pinned Int8 graph"):
        UtteranceAnalyzer.load(profile="medium", model_path=head, config=INLINE)
    assert not stand_in.FakeInferenceSession.created


def test_an_explicit_conflicting_policy_is_refused_at_graph_load(
    layer_head: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", "last")

    with pytest.raises(AnalysisModelLoadError, match="could not start"):
        UtteranceAnalyzer.load(profile="medium", model_path=layer_head, config=INLINE)
    assert not stand_in.FakeInferenceSession.created


def test_an_unpinned_policy_needs_the_env_to_confirm_it(
    layer_head: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(onnx_xlsr.PINNED_ONNX_LAYER_GRAPHS, (REPO_ID, REVISION, POLICY))

    with pytest.raises(AnalysisModelLoadError, match="No pinned Int8 ONNX graph"):
        UtteranceAnalyzer.load(profile="medium", model_path=layer_head, config=INLINE)

    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", POLICY)
    with UtteranceAnalyzer.load(profile="medium", model_path=layer_head, config=INLINE):
        pass
    (session,) = stand_in.FakeInferenceSession.created
    assert session.loaded_bytes == LAYER_GRAPH
