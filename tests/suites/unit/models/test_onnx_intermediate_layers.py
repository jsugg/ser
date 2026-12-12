"""Policy-aware pinned ONNX graphs: export record, `.ser` envelope and runtime refusals."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from tests.suites.unit.analysis import _onnx_stand_in as stand_in
from tests.suites.unit.analysis._contract import INLINE
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone
from tests.suites.unit.models.test_safe_artifact import _ENCODER_RUNTIME_SOURCES, _fit

import ser._internal.analysis.encoder_backend as encoder_backend
import ser._internal.analysis.medium as medium_module
import ser._internal.models.medium_onnx_training as training_module
from ser._internal.analysis.backend import BackendLoadRequest
from ser._internal.analysis.errors import _MediumOnnxRefused
from ser._internal.config.schema import MediumOnnxEncoder, default_profile_model_id
from ser._internal.models import profile_runtime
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
KNOWN_PINS = dict(onnx_xlsr.PINNED_ONNX_GRAPHS)
KNOWN_LAYER_PINS = dict(onnx_xlsr.PINNED_ONNX_LAYER_GRAPHS)
QUANTIZATION = {
    "op_types_to_quantize": ["MatMul", "Gemm"],
    "per_channel": False,
    "reduce_range": False,
    "use_external_data_format": False,
    "weight_type": "QInt8",
}


def _digest(graph: bytes) -> str:
    return hashlib.sha256(graph).hexdigest()


def _layer_pins(
    monkeypatch: pytest.MonkeyPatch, pins: dict[tuple[str, str, str], onnx_xlsr.PinnedOnnxGraph]
) -> None:
    monkeypatch.setattr(onnx_xlsr, "PINNED_ONNX_LAYER_GRAPHS", MappingProxyType(pins))


def _last_pins(
    monkeypatch: pytest.MonkeyPatch, pins: dict[tuple[str, str], onnx_xlsr.PinnedOnnxGraph]
) -> None:
    monkeypatch.setattr(onnx_xlsr, "PINNED_ONNX_GRAPHS", MappingProxyType(pins))


@pytest.fixture(autouse=True)
def _pins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SER_ENCODER_LAYER_POLICY", raising=False)
    _last_pins(
        monkeypatch,
        {(REPO_ID, REVISION): replace(PROJECT_PIN, sha256=_digest(GRAPH), size_bytes=len(GRAPH))},
    )
    _layer_pins(
        monkeypatch,
        {
            (REPO_ID, REVISION, POLICY): replace(
                PROJECT_PIN,
                sha256=_digest(LAYER_GRAPH),
                size_bytes=len(LAYER_GRAPH),
                layer_policy=POLICY,
            )
        },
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
    _layer_pins(
        monkeypatch,
        {**onnx_xlsr.PINNED_ONNX_LAYER_GRAPHS, (REPO_ID, REVISION, "mean_all"): PROJECT_PIN},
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


UNPINNED = b"caller-built graph the source never pinned"
UNPINNED_POLICY = "layers:8,9"


def _caller_record(graph: bytes, policy: str, **overrides: object) -> MediumOnnxEncoder:
    fields: dict[str, object] = {
        "onnx_sha256": _digest(graph),
        "onnx_size_bytes": len(graph),
        "source_sha256": tuple(sorted(PINNED.items())),
        "opset_version": 17,
        "quantization_options": PROJECT_PIN.quantization_options,
        "layer_policy": policy,
        **overrides,
    }
    return MediumOnnxEncoder(**fields)  # type: ignore[arg-type]


def _training_loads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    expected: list[tuple[str, int]] = []
    real = training_module.load_verified_onnx_encoder

    def spy(path: Path, *, expected_sha256: str, expected_size_bytes: int, **kwargs: Any) -> Any:
        expected.append((expected_sha256, expected_size_bytes))
        return real(
            path,
            expected_sha256=expected_sha256,
            expected_size_bytes=expected_size_bytes,
            **kwargs,
        )

    monkeypatch.setattr(training_module, "load_verified_onnx_encoder", spy)
    return expected


def _select_policy(monkeypatch: pytest.MonkeyPatch, policy: str) -> None:
    if policy != "last":
        monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", policy)


def _build_through_api_seam(
    monkeypatch: pytest.MonkeyPatch, encoder: MediumOnnxEncoder, via_runtime: bool
) -> Any:
    settings = reload_settings()
    if not via_runtime:
        return build_onnx_training_encoder(MODEL_ID, encoder, settings)
    # ``ser.api.train(settings=...)`` hands the caller's record to this factory unchanged.
    monkeypatch.setattr(profile_runtime, "selected_onnx_encoder", lambda _settings: encoder)
    return profile_runtime.build_medium_backend_for_settings(MODEL_ID, "cpu", "onnx-int8", settings)


@pytest.mark.parametrize("via_runtime", [False, True], ids=["builder", "api-factory"])
@pytest.mark.parametrize(
    "policy",
    ["last", POLICY, UNPINNED_POLICY],
    ids=["default-last", "layers-without-a-pin", "layers-never-pinned"],
)
def test_training_refuses_a_caller_built_graph_the_source_does_not_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str, via_runtime: bool
) -> None:
    _stage_graph(tmp_path, monkeypatch, UNPINNED)
    _last_pins(monkeypatch, {})
    _layer_pins(monkeypatch, {})
    _select_policy(monkeypatch, policy)
    loads = _training_loads(monkeypatch)

    with pytest.raises(ValueError, match="No pinned Int8 ONNX graph"):
        _build_through_api_seam(monkeypatch, _caller_record(UNPINNED, policy), via_runtime)

    assert not loads
    assert not stand_in.FakeInferenceSession.created


@pytest.mark.parametrize("via_runtime", [False, True], ids=["builder", "api-factory"])
@pytest.mark.parametrize("policy", ["last", POLICY])
@pytest.mark.parametrize("field", ["onnx_sha256", "onnx_size_bytes"])
def test_training_refuses_a_caller_record_that_differs_from_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str, field: str, via_runtime: bool
) -> None:
    pinned_graph = GRAPH if policy == "last" else LAYER_GRAPH
    _stage_graph(tmp_path, monkeypatch, UNPINNED)
    _select_policy(monkeypatch, policy)
    loads = _training_loads(monkeypatch)
    forged = {"onnx_sha256": _digest(UNPINNED), "onnx_size_bytes": len(UNPINNED)}
    record = _caller_record(pinned_graph, policy, **{field: forged[field]})

    with pytest.raises(ValueError, match="does not match the pinned Int8"):
        _build_through_api_seam(monkeypatch, record, via_runtime)

    assert not loads
    assert not stand_in.FakeInferenceSession.created


@pytest.mark.parametrize("policy", ["last", POLICY])
def test_training_refuses_a_record_whose_policy_differs_from_the_active_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    graph = GRAPH if policy == "last" else LAYER_GRAPH
    _stage_graph(tmp_path, monkeypatch, graph)
    _select_policy(monkeypatch, "last" if policy != "last" else POLICY)
    loads = _training_loads(monkeypatch)

    with pytest.raises(ValueError, match="does not match the pinned"):
        build_onnx_training_encoder(MODEL_ID, _caller_record(graph, policy), reload_settings())

    assert not loads


@pytest.mark.parametrize("via_runtime", [False, True], ids=["builder", "api-factory"])
@pytest.mark.parametrize("policy", ["last", POLICY])
def test_training_on_the_pinned_graph_loads_the_pin_and_encodes_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str, via_runtime: bool
) -> None:
    graph_bytes = GRAPH if policy == "last" else LAYER_GRAPH
    graph = _stage_graph(tmp_path, monkeypatch, graph_bytes)
    _select_policy(monkeypatch, policy)
    pin = onnx_xlsr.pinned_onnx_graph(REPO_ID, REVISION, layer_policy=policy)
    assert pin is not None
    loads = _training_loads(monkeypatch)
    audio = np.asarray(tone(3.0), dtype=np.float32)
    reference = onnx_xlsr.load_verified_onnx_encoder(
        graph, expected_sha256=pin.sha256, expected_size_bytes=pin.size_bytes, max_threads=1
    )
    expected = reference.encode_sequence(audio, CANONICAL_RATE_HZ)
    reference.close()

    built = _build_through_api_seam(monkeypatch, _caller_record(graph_bytes, policy), via_runtime)
    actual = built.encode_sequence(audio, CANONICAL_RATE_HZ)
    built.close()

    assert loads == [(pin.sha256, pin.size_bytes)]
    assert actual.embeddings.tobytes() == expected.embeddings.tobytes()
    assert actual.frame_start_seconds.tobytes() == expected.frame_start_seconds.tobytes()
    assert actual.frame_end_seconds.tobytes() == expected.frame_end_seconds.tobytes()


def _runtime(graph: bytes) -> EncoderRuntime:
    return EncoderRuntime(
        onnx_sha256=_digest(graph),
        onnx_size_bytes=len(graph),
        source_sha256=dict(_ENCODER_RUNTIME_SOURCES),
    )


def _layer_head(
    tmp_path: Path,
    runtime: EncoderRuntime,
    policy: str | None = POLICY,
    encoder_model_id: str = MODEL_ID,
) -> Path:
    data = encode_model(
        _fit(2 * stand_in.HIDDEN_SIZE),
        model_id="medium-onnx-layers-fixture",
        encoder_model_id=encoder_model_id,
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


def _stage_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes) -> Path:
    graph = tmp_path / "graph" / "medium-xlsr-int8.onnx"
    graph.parent.mkdir(exist_ok=True)
    graph.write_bytes(content)
    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", str(graph))
    monkeypatch.setitem(sys.modules, "onnxruntime", stand_in.fake_onnxruntime())
    monkeypatch.setattr(stand_in.FakeInferenceSession, "created", [])
    return graph


@pytest.fixture
def layer_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _stage_graph(tmp_path, monkeypatch, LAYER_GRAPH)
    return _layer_head(tmp_path, _runtime(LAYER_GRAPH))


def test_a_pinned_layer_graph_scores_without_any_env(layer_head: Path) -> None:
    with UtteranceAnalyzer.load(profile="medium", model_path=layer_head, config=INLINE) as analyzer:
        record = cast(dict[str, Any], analyzer.analyze(tone(3.0), sample_rate_hz=16_000))

    assert record["status"] == "ok"
    (session,) = stand_in.FakeInferenceSession.created
    assert session.loaded_bytes == LAYER_GRAPH


def test_an_explicit_conflicting_policy_is_refused_at_graph_load(
    layer_head: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", "last")

    with pytest.raises(AnalysisModelLoadError, match="could not start"):
        UtteranceAnalyzer.load(profile="medium", model_path=layer_head, config=INLINE)
    assert not stand_in.FakeInferenceSession.created


@pytest.mark.parametrize("env", [None, POLICY], ids=["env-unset", "env-matches-head"])
def test_an_unpinned_policy_is_refused_even_when_the_env_matches_the_head(
    layer_head: Path, monkeypatch: pytest.MonkeyPatch, env: str | None
) -> None:
    _layer_pins(monkeypatch, {})
    if env is not None:
        monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", env)

    with pytest.raises(AnalysisModelLoadError, match="No pinned Int8 ONNX graph"):
        UtteranceAnalyzer.load(profile="medium", model_path=layer_head, config=INLINE)
    assert not stand_in.FakeInferenceSession.created


def _load_request(head: Path, graph: Path) -> BackendLoadRequest:
    from ser._internal.analysis import artifact

    manifest, opened = artifact.open_model(
        head.read_bytes(), profile="medium", expected_sha256=None, allow_legacy_baseline=False
    )
    return BackendLoadRequest(
        manifest.artifact_format,
        opened.payload,
        manifest,
        None,
        encoder_spec=opened.metadata.encoder_spec,
        encoder_runtime=opened.metadata.encoder_runtime,
        onnx_path=str(graph),
        onnx_threads=1,
    )


def _refusal(request: BackendLoadRequest) -> str:
    with pytest.raises(_MediumOnnxRefused) as refused:
        medium_module.load_medium(request)
    assert not stand_in.FakeInferenceSession.created
    return str(refused.value)


@pytest.mark.parametrize("env", [None, "last"], ids=["env-unset", "env-matches-head"])
def test_an_unpinned_last_graph_is_refused_even_when_the_env_matches_the_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: str | None
) -> None:
    graph = _stage_graph(tmp_path, monkeypatch, GRAPH)
    head = _layer_head(tmp_path, _runtime(GRAPH), None)
    _last_pins(monkeypatch, {})
    if env is not None:
        monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", env)

    assert "'last'" in _refusal(_load_request(head, graph))


class _Reached(Exception):
    pass


def _reach_the_loader(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    expected: list[tuple[str, int]] = []

    def stop(_path: object, *, expected_sha256: str, expected_size_bytes: int, **_: Any) -> Any:
        expected.append((expected_sha256, expected_size_bytes))
        raise _Reached

    monkeypatch.setattr(medium_module, "load_verified_onnx_encoder", stop)
    return expected


@pytest.mark.parametrize("known", sorted(KNOWN_PINS), ids=lambda key: key[1][:8])
def test_every_known_pin_is_accepted_for_its_own_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, known: tuple[str, str]
) -> None:
    _last_pins(monkeypatch, dict(KNOWN_PINS))
    pin = KNOWN_PINS[known]
    graph = _stage_graph(tmp_path, monkeypatch, GRAPH)
    runtime = replace(_runtime(GRAPH), onnx_sha256=pin.sha256, onnx_size_bytes=pin.size_bytes)
    head = _layer_head(tmp_path, runtime, None, encoder_model_id="@".join(known))
    expected = _reach_the_loader(monkeypatch)

    with pytest.raises(_Reached):
        medium_module.load_medium(_load_request(head, graph))

    assert expected == [(pin.sha256, pin.size_bytes)]


def test_a_head_naming_an_unknown_digest_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _last_pins(monkeypatch, dict(KNOWN_PINS))
    graph = _stage_graph(tmp_path, monkeypatch, GRAPH)
    head = _layer_head(tmp_path, _runtime(GRAPH), None)
    expected = _reach_the_loader(monkeypatch)

    assert "not the pinned Int8 graph" in _refusal(_load_request(head, graph))
    assert not expected


@pytest.mark.parametrize("policy", [None, POLICY], ids=["last", "layers"])
def test_a_head_digest_that_differs_from_the_pin_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str | None
) -> None:
    forged = b"head and file agree on a graph the pin never approved"
    graph = _stage_graph(tmp_path, monkeypatch, forged)
    head = _layer_head(tmp_path, _runtime(forged), policy)

    assert "not the pinned Int8 graph" in _refusal(_load_request(head, graph))


@pytest.mark.parametrize("env", [None, POLICY], ids=["env-unset", "env-matches-head"])
def test_a_non_default_head_carrying_the_last_graph_digest_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: str | None
) -> None:
    graph = _stage_graph(tmp_path, monkeypatch, GRAPH)
    head = _layer_head(tmp_path, _runtime(GRAPH), POLICY)
    if env is not None:
        monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", env)

    message = _refusal(_load_request(head, graph))
    assert POLICY in message and "not the pinned Int8 graph" in message


@pytest.mark.parametrize("policy", [None, POLICY], ids=["last", "layers"])
def test_a_head_size_that_differs_from_the_pin_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str | None
) -> None:
    content = GRAPH if policy is None else LAYER_GRAPH
    graph = _stage_graph(tmp_path, monkeypatch, content)
    head = _layer_head(
        tmp_path, replace(_runtime(content), onnx_size_bytes=len(content) + 1), policy
    )

    assert "not the pinned Int8 graph" in _refusal(_load_request(head, graph))


def test_the_load_is_verified_against_the_pin_not_the_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _stage_graph(tmp_path, monkeypatch, LAYER_GRAPH)
    head = _layer_head(tmp_path, _runtime(LAYER_GRAPH))
    expected: list[tuple[str, int]] = []
    real = medium_module.load_verified_onnx_encoder

    def spy(path: object, *, expected_sha256: str, expected_size_bytes: int, **kwargs: Any) -> Any:
        expected.append((expected_sha256, expected_size_bytes))
        return real(
            path,  # type: ignore[arg-type]
            expected_sha256=expected_sha256,
            expected_size_bytes=expected_size_bytes,
            **kwargs,
        )

    monkeypatch.setattr(medium_module, "load_verified_onnx_encoder", spy)
    pin = onnx_xlsr.PINNED_ONNX_LAYER_GRAPHS[(REPO_ID, REVISION, POLICY)]

    medium_module.load_medium(_load_request(head, graph)).close()

    assert expected == [(pin.sha256, pin.size_bytes)]


@pytest.mark.parametrize("env", [None, "last", POLICY], ids=["env-unset", "env-last", "env-head"])
def test_the_env_never_changes_which_pinned_graph_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: str | None
) -> None:
    graph = _stage_graph(tmp_path, monkeypatch, GRAPH)
    head = _layer_head(tmp_path, _runtime(GRAPH), None)
    if env is not None:
        monkeypatch.setenv("SER_ENCODER_LAYER_POLICY", env)
    request = _load_request(head, graph)

    if env == POLICY:
        with pytest.raises(ValueError, match="runtime SER_ENCODER_LAYER_POLICY"):
            medium_module.load_medium(request)
        assert not stand_in.FakeInferenceSession.created
    else:
        medium_module.load_medium(request).close()
        (session,) = stand_in.FakeInferenceSession.created
        assert session.loaded_bytes == GRAPH


@pytest.mark.parametrize(
    "known",
    sorted(KNOWN_LAYER_PINS),
    ids=lambda key: f"{key[1][:8]}-{key[2]}",
)
def test_every_known_layer_pin_is_accepted_by_read_export_record_and_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, known: tuple[str, str, str]
) -> None:
    _layer_pins(monkeypatch, dict(KNOWN_LAYER_PINS))
    repo_id, revision, policy = known
    pin = KNOWN_LAYER_PINS[known]
    model_id = f"{repo_id}@{revision}"

    assert onnx_xlsr.pinned_onnx_graph(repo_id, revision, layer_policy=policy) == pin

    quant_json = {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in pin.quantization_options
    }
    graph = tmp_path / "medium-xlsr-int8.onnx"
    graph.write_bytes(LAYER_GRAPH)
    record = {
        "schema": "ser.medium.onnx-export-record/v1",
        "kind": "onnx-int8",
        "source_id": model_id,
        "source_sha256": dict(PINNED_FILE_SHA256[(repo_id, revision)]),
        "onnx_sha256": pin.sha256,
        "onnx_size_bytes": pin.size_bytes,
        "max_chunk_seconds": 10,
        "opset_version": pin.opset_version,
        "quantization_options": quant_json,
        "layer_policy": policy,
    }
    graph.with_name("export-record.json").write_text(json.dumps(record), encoding="utf-8")

    encoder = read_export_record(graph, model_id=model_id, layer_policy=policy)
    assert encoder.onnx_sha256 == pin.sha256
    assert encoder.onnx_size_bytes == pin.size_bytes
    assert encoder.opset_version == pin.opset_version
    assert encoder.layer_policy == policy

    monkeypatch.setenv("SER_MEDIUM_ONNX_PATH", str(graph))
    runtime = replace(_runtime(LAYER_GRAPH), onnx_sha256=pin.sha256, onnx_size_bytes=pin.size_bytes)
    head = _layer_head(tmp_path, runtime, policy, encoder_model_id=model_id)
    expected = _reach_the_loader(monkeypatch)

    with pytest.raises(_Reached):
        medium_module.load_medium(_load_request(head, graph))

    assert expected == [(pin.sha256, pin.size_bytes)]
