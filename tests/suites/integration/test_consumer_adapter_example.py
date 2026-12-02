from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from typing import Any, Never, cast

import numpy as np
import pytest
from tests.suites.contract._safe_model import write_safe_model

from ser.api import AnalysisConfig, UtteranceAnalyzer

_SPEC = importlib.util.spec_from_file_location(
    "consumer_adapter_example", Path("examples/consumer_adapter.py")
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
ADAPTER = cast(Any, _MODULE)


@pytest.fixture
def model_path(tmp_path: Path) -> tuple[Path, str]:
    model = write_safe_model(tmp_path / "model.ser", known=True)
    return model.path, model.sha256


def test_pcm_conversion_covers_signed_int16_edges() -> None:
    pcm = np.array([-32768, 0, 32767], dtype="<i2")
    converted = ADAPTER.pcm_int16_to_float32(pcm)
    assert converted.dtype == np.float32
    assert converted.tolist() == [-1.0, 0.0, 32767 / 32768]
    assert ADAPTER.pcm_int16_to_float32(pcm.tobytes()).tolist() == converted.tolist()
    assert ADAPTER.pcm_int16_to_float32(np.array([], dtype=np.int16)).shape == (0,)


def test_load_analyzer_checks_digest_and_loads_once(
    model_path: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path, digest = model_path
    loads = []
    original = UtteranceAnalyzer.load

    def tracked_load(**kwargs: Any) -> UtteranceAnalyzer:
        loads.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(UtteranceAnalyzer, "load", tracked_load)
    with ADAPTER.load_analyzer(path, digest, isolation="inline") as analyzer:
        assert analyzer.model_manifest.identity.model_sha256 == digest
    assert len(loads) == 1
    assert loads[0]["expected_sha256"] == digest
    assert loads[0]["config"].worker_nice == 19
    assert loads[0]["config"].max_threads == 2
    assert loads[0]["config"].isolation == "inline"


def test_real_analyzer_statuses_map_to_reading_or_explicit_no_reading(
    model_path: tuple[Path, str],
) -> None:
    path, digest = model_path
    short_config = AnalysisConfig(isolation="inline", min_duration_s=0.3, max_duration_s=1.0)
    with ADAPTER.load_analyzer(path, digest, isolation="inline", config=short_config) as analyzer:
        samples = np.full(16_000, 0.1, dtype=np.float32)
        records = [
            analyzer.analyze(samples, sample_rate_hz=16_000, language="en"),
            analyzer.analyze(np.zeros(0, dtype=np.float32), sample_rate_hz=16_000),
            analyzer.analyze(np.zeros(16_001, dtype=np.float32), sample_rate_hz=16_000),
            analyzer.analyze(np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000),
            analyzer.analyze("missing.wav"),
        ]
    assert [record["status"] for record in records] == [
        "ok",
        "too_short",
        "too_long",
        "silent",
        "unreadable",
    ]
    mapped_ok = ADAPTER.map_record(records[0])
    assert mapped_ok["verdict"] == records[0]["top_label"]
    assert mapped_ok["confidence"] == records[0]["confidence"]
    assert mapped_ok["distribution"] == records[0]["labels"]
    identity_fields = (
        "ser_version",
        "model_id",
        "model_sha256",
        "label_set_id",
        "schema_version",
    )
    assert {key: mapped_ok["record"][key] for key in identity_fields} == {
        key: records[0][key] for key in identity_fields
    }
    for record in records[1:]:
        mapped = ADAPTER.map_record(record)
        assert mapped["verdict"] is None
        assert mapped["reason"] == record["status"]
        assert mapped["record"] == dict(record)


def test_real_analyzer_timeout_maps_to_no_reading(model_path: tuple[Path, str]) -> None:
    path, digest = model_path
    config = AnalysisConfig(isolation="inline", timeout_floor_s=1e-9, timeout_per_audio_second=1e-9)
    with ADAPTER.load_analyzer(path, digest, isolation="inline", config=config) as analyzer:
        record = analyzer.analyze(np.full(16_000, 0.1, dtype=np.float32), sample_rate_hz=16_000)
    assert record["status"] == "timeout"
    assert ADAPTER.map_record(record)["verdict"] is None
    assert ADAPTER.map_record(record)["reason"] == "timeout"


def test_real_analyzer_model_error_maps_to_no_reading(
    model_path: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_score(*args: Any, **kwargs: Any) -> Never:
        raise RuntimeError("synthetic scoring failure")

    path, digest = model_path
    with ADAPTER.load_analyzer(path, digest, isolation="inline") as analyzer:
        monkeypatch.setattr(analyzer._session.runner._backend, "score", fail_score)
        record = analyzer.analyze(np.full(16_000, 0.1, dtype=np.float32), sample_rate_hz=16_000)

    assert record["status"] == "model_error"
    assert ADAPTER.map_record(record)["verdict"] is None
    assert ADAPTER.map_record(record)["reason"] == "model_error"


def test_policy_rejections_keep_withheld_prediction_and_policy(tmp_path: Path) -> None:
    floor_model = write_safe_model(tmp_path / "low.ser", known=True, confidence_floor=0.9)
    language_model = write_safe_model(
        tmp_path / "language.ser", known=True, proven_languages=("es",)
    )
    sample = np.full(16_000, 0.1, dtype=np.float32)
    with ADAPTER.load_analyzer(
        floor_model.path, floor_model.sha256, isolation="inline"
    ) as analyzer:
        low = analyzer.analyze(sample, sample_rate_hz=16_000, language="en")
    with ADAPTER.load_analyzer(
        language_model.path, language_model.sha256, isolation="inline"
    ) as analyzer:
        unproven = analyzer.analyze(sample, sample_rate_hz=16_000, language="en")
    for record, expected in ((low, "low_confidence"), (unproven, "language_unproven")):
        mapped = ADAPTER.map_record(record)
        assert record["status"] == expected
        assert mapped["verdict"] is None
        assert mapped["raw_prediction"] == record["unaccepted_model_output"]
        assert mapped["reading_policy"] == {
            "confidence_floor": record["confidence_floor"],
            "proven_language_set_id": record["proven_language_set_id"],
        }
        assert mapped["record"] == dict(record)


def test_reanalysis_appends_a_distinct_model_reading(
    model_path: tuple[Path, str], tmp_path: Path
) -> None:
    first_path, first_digest = model_path
    second = write_safe_model(tmp_path / "second.ser", seed=2, known=True)
    audio = np.full(16_000, 0.1, dtype=np.float32)
    with ADAPTER.load_analyzer(first_path, first_digest, isolation="inline") as first:
        stored = ADAPTER.analyze_and_store(first, audio, sample_rate_hz=16_000, language="en")
    with ADAPTER.load_analyzer(second.path, second.sha256, isolation="inline") as newer:
        updated = ADAPTER.reanalyze(stored, newer, audio, sample_rate_hz=16_000, language="en")
    assert updated["readings"][0] == stored["readings"][0]
    assert len(updated["readings"]) == 2
    assert updated["readings"][1]["record"]["model_sha256"] == second.sha256


def test_example_uses_only_product_agnostic_dependencies() -> None:
    tree = ast.parse(Path("examples/consumer_adapter.py").read_text(encoding="utf-8"))
    imports = {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    imports.update(
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    )
    assert imports <= {"__future__", "dataclasses", "pathlib", "typing", "numpy", "ser"}
