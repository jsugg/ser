"""U16: the published, packaged utterance schema validates analyzer records."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
import subprocess
import sys
import time
import typing
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from tests.suites.contract._safe_model import read_safe_model, write_safe_model
from tests.suites.contract._support import SCHEMA_V2, samples_of, write_tone_wav
from tests.suites.contract.conftest import Served
from tests.suites.unit.analysis._contract import record_type_errors
from tests.suites.unit.analysis._json_schema_subset import unsupported_keywords, validate

from ser.api import (
    AnalysisConfig,
    UtteranceAnalyzer,
    UtteranceRecord,
    UtteranceStatus,
    utterance_record_json_schema,
)

_HEADER = struct.Struct(">10sII")
_ALL_STATUSES: frozenset[str] = frozenset(
    {
        "ok",
        "too_short",
        "too_long",
        "silent",
        "unreadable",
        "low_confidence",
        "language_unproven",
        "timeout",
        "model_error",
    }
)
_POLICY_REJECTION_STATUSES: frozenset[str] = frozenset({"low_confidence", "language_unproven"})
_NON_POLICY_FAILURE_STATUSES: frozenset[str] = _ALL_STATUSES - {"ok"} - _POLICY_REJECTION_STATUSES
_VERDICT_FIELDS: tuple[str, ...] = ("labels", "top_label", "confidence", "frames")
_REQUIRED_TOP_LEVEL_FIELDS: tuple[str, ...] = (
    "schema_version",
    "ser_version",
    "model_id",
    "model_sha256",
    "label_set_id",
    "labels",
    "top_label",
    "confidence",
    "frames",
    "dimensions",
    "audio",
    "status",
    "timing_ms",
    "confidence_floor",
    "proven_language_set_id",
)


def _packaged_schema() -> dict[str, object]:
    raw = files("ser").joinpath("schemas/utterance.v2.schema.json").read_text(encoding="utf-8")
    return cast(dict[str, object], json.loads(raw))


def _portable_feature_model(
    path: Path,
    *,
    confidence_floor: float | None = None,
    proven_languages: Sequence[str] | None = None,
) -> Path:
    """Writes a valid data-only model declaring portable handcrafted features (version 3).

    Portable handcrafted extraction requires at least 1,536 canonical samples; lowering
    ``AnalysisConfig.min_duration_s`` below 0.096 s lets a non-silent 1,000-sample clip
    reach feature extraction and deterministically produce ``model_error``.
    """
    source = write_safe_model(
        path,
        known=True,
        confidence_floor=confidence_floor,
        proven_languages=proven_languages,
    )
    manifest, payload = read_safe_model(source.path.read_bytes())
    features = dict(cast(dict[str, object], manifest["features"]))
    features["version"] = 3
    manifest["features"] = features
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    body = _HEADER.pack(b"SER-MODEL\0", 1, len(encoded)) + encoded + payload
    path.write_bytes(body + hashlib.sha256(body).digest())
    return path


def _clone(record: UtteranceRecord) -> dict[str, object]:
    return copy.deepcopy(dict(record))


@contextmanager
def _advancing_monotonic_clock(*, step_s: float) -> Iterator[None]:
    """Scopes a deterministic monotonic clock that advances by ``step_s`` on each read."""
    saved_monotonic = time.monotonic
    saved_monotonic_ns = time.monotonic_ns
    current_ns = saved_monotonic_ns()
    step_ns = max(1, round(step_s * 1_000_000_000))

    def fake_monotonic() -> float:
        nonlocal current_ns
        value_s = current_ns / 1_000_000_000
        current_ns += step_ns
        return value_s

    def fake_monotonic_ns() -> int:
        nonlocal current_ns
        value_ns = current_ns
        current_ns += step_ns
        return value_ns

    time.monotonic = fake_monotonic
    time.monotonic_ns = fake_monotonic_ns
    try:
        yield
    finally:
        time.monotonic = saved_monotonic
        time.monotonic_ns = saved_monotonic_ns


def _assert_valid_v2_record(record: UtteranceRecord) -> None:
    public_schema = utterance_record_json_schema(SCHEMA_V2)
    packaged = _packaged_schema()
    assert validate(record, public_schema) == []
    assert validate(record, packaged) == []
    assert record_type_errors(record) == []
    round_tripped = cast(object, json.loads(json.dumps(record, allow_nan=False)))
    assert round_tripped == record
    assert validate(round_tripped, public_schema) == []


@pytest.fixture(scope="module")
def live_records_by_status(
    served: Served, tmp_path_factory: pytest.TempPathFactory, warm_inline_features: None
) -> dict[str, UtteranceRecord]:
    """Produces one real ``UtteranceAnalyzer`` record for each of the nine v2 statuses."""
    work_dir = tmp_path_factory.mktemp("u16-all-statuses")
    unreadable = work_dir / "unreadable.wav"
    unreadable.touch()

    by_status: dict[str, UtteranceRecord] = {
        "ok": served.first_record,
        "too_short": served.analyzer.analyze(samples_of(0.1), sample_rate_hz=16_000),
        "too_long": served.analyzer.analyze(
            np.zeros(121 * 16_000, dtype=np.float32), sample_rate_hz=16_000
        ),
        "silent": served.analyzer.analyze(
            np.zeros(16_000, dtype=np.float32), sample_rate_hz=16_000
        ),
        "unreadable": served.analyzer.analyze(unreadable),
    }

    policy_model = write_safe_model(
        work_dir / "policy.ser",
        known=True,
        confidence_floor=0.5,
        proven_languages=("en",),
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=policy_model.path,
        config=AnalysisConfig(isolation="inline"),
    ) as policy_analyzer:
        by_status["low_confidence"] = policy_analyzer.analyze(
            samples_of(1.0), sample_rate_hz=16_000, language="en"
        )
        by_status["language_unproven"] = policy_analyzer.analyze(
            samples_of(1.0), sample_rate_hz=16_000, language="es"
        )

    timeout_config = AnalysisConfig(
        isolation="inline",
        timeout_floor_s=0.05,
        timeout_per_audio_second=0.05,
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=policy_model.path,
        config=timeout_config,
    ) as timeout_analyzer:
        with _advancing_monotonic_clock(step_s=0.1):
            by_status["timeout"] = timeout_analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)

    portable_path = _portable_feature_model(work_dir / "portable-v3.ser")
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=portable_path,
        config=AnalysisConfig(isolation="inline", min_duration_s=0.05),
    ) as model_error_analyzer:
        by_status["model_error"] = model_error_analyzer.analyze(
            np.full(1_000, 0.25, dtype=np.float32), sample_rate_hz=16_000
        )

    return by_status


def test_packaged_schema_validates_real_analyzer_records(
    live_records_by_status: dict[str, UtteranceRecord],
) -> None:
    assert set(live_records_by_status) == _ALL_STATUSES
    for expected_status, record in live_records_by_status.items():
        assert record["status"] == expected_status
        assert record["schema_version"] == SCHEMA_V2
        assert record["dimensions"] is None
        _assert_valid_v2_record(record)

        mapping = dict(record)
        if expected_status == "ok":
            assert all(mapping[field] is not None for field in _VERDICT_FIELDS)
            assert "unaccepted_model_output" not in mapping
        elif expected_status in _POLICY_REJECTION_STATUSES:
            assert all(mapping[field] is None for field in _VERDICT_FIELDS)
            assert "unaccepted_model_output" in mapping
        else:
            assert expected_status in _NON_POLICY_FAILURE_STATUSES
            assert all(mapping[field] is None for field in _VERDICT_FIELDS)
            assert "unaccepted_model_output" not in mapping


def test_public_schema_validates_policy_and_config_variants_across_statuses(
    served: Served, tmp_path: Path
) -> None:
    accepted_policy_model = write_safe_model(
        tmp_path / "policy-ok.ser",
        known=True,
        confidence_floor=0.1,
        proven_languages=("en",),
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=accepted_policy_model.path,
        config=AnalysisConfig(isolation="inline"),
    ) as analyzer:
        policy_ok = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000, language="en")
        policy_unproven_none = analyzer.analyze(
            samples_of(1.0), sample_rate_hz=16_000, language=None
        )
    assert policy_ok["status"] == "ok"
    assert policy_ok["confidence_floor"] == 0.1
    assert policy_ok["proven_language_set_id"] == "contract-set/v1"
    assert "unaccepted_model_output" not in policy_ok
    _assert_valid_v2_record(policy_ok)

    assert policy_unproven_none["status"] == "language_unproven"
    unproven_none_raw = policy_unproven_none.get("unaccepted_model_output")
    assert unproven_none_raw is not None and unproven_none_raw["language"] is None
    _assert_valid_v2_record(policy_unproven_none)

    floor_only_model = write_safe_model(
        tmp_path / "floor-only.ser",
        known=True,
        confidence_floor=0.5,
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=floor_only_model.path,
        config=AnalysisConfig(isolation="inline"),
    ) as analyzer:
        low_no_lang = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000)
    assert low_no_lang["status"] == "low_confidence"
    assert low_no_lang["confidence_floor"] == 0.5
    assert low_no_lang["proven_language_set_id"] is None
    low_no_lang_raw = low_no_lang.get("unaccepted_model_output")
    assert low_no_lang_raw is not None and low_no_lang_raw["language"] is None
    _assert_valid_v2_record(low_no_lang)

    language_only_model = write_safe_model(
        tmp_path / "language-only.ser",
        known=True,
        proven_languages=("en",),
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=language_only_model.path,
        config=AnalysisConfig(isolation="inline"),
    ) as analyzer:
        unproven_pt = analyzer.analyze(samples_of(1.0), sample_rate_hz=16_000, language="pt")
    assert unproven_pt["status"] == "language_unproven"
    assert unproven_pt["confidence_floor"] is None
    assert unproven_pt["proven_language_set_id"] == "contract-set/v1"
    unproven_pt_raw = unproven_pt.get("unaccepted_model_output")
    assert unproven_pt_raw is not None and unproven_pt_raw["language"] == "pt"
    _assert_valid_v2_record(unproven_pt)

    custom_limits = AnalysisConfig(
        isolation="inline",
        min_duration_s=0.5,
        max_duration_s=1.0,
        silence_rms_dbfs=-6.0,
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=floor_only_model.path,
        config=custom_limits,
    ) as analyzer:
        short_custom = analyzer.analyze(samples_of(0.4), sample_rate_hz=16_000)
        long_custom = analyzer.analyze(samples_of(1.5), sample_rate_hz=16_000)
        silent_custom = analyzer.analyze(samples_of(0.6), sample_rate_hz=16_000)
    assert short_custom["status"] == "too_short"
    assert long_custom["status"] == "too_long"
    assert silent_custom["status"] == "silent"
    for record in (short_custom, long_custom, silent_custom):
        assert record["confidence_floor"] == 0.5
        assert "unaccepted_model_output" not in record
        _assert_valid_v2_record(record)

    nan_unreadable = served.analyzer.analyze(
        np.full(16_000, np.nan, dtype=np.float32), sample_rate_hz=16_000
    )
    assert nan_unreadable["status"] == "unreadable"
    assert nan_unreadable["audio"] == {"duration_s": 1.0, "input_sample_rate_hz": 16_000}
    _assert_valid_v2_record(nan_unreadable)

    wav_path = write_tone_wav(tmp_path / "clip.wav", 1.0)
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=accepted_policy_model.path,
        config=AnalysisConfig(
            isolation="inline",
            timeout_floor_s=0.05,
            timeout_per_audio_second=0.05,
        ),
    ) as timeout_analyzer:
        with _advancing_monotonic_clock(step_s=0.03):
            pre_decode_timeout = timeout_analyzer.analyze(wav_path)
        with _advancing_monotonic_clock(step_s=0.015):
            post_decode_timeout = timeout_analyzer.analyze(wav_path)
    assert pre_decode_timeout["status"] == "timeout"
    assert pre_decode_timeout["audio"] == {"duration_s": None, "input_sample_rate_hz": None}
    assert "unaccepted_model_output" not in pre_decode_timeout
    _assert_valid_v2_record(pre_decode_timeout)

    assert post_decode_timeout["status"] == "timeout"
    assert post_decode_timeout["audio"] == {"duration_s": 1.0, "input_sample_rate_hz": 16_000}
    assert "unaccepted_model_output" not in post_decode_timeout
    _assert_valid_v2_record(post_decode_timeout)

    policy_portable = _portable_feature_model(
        tmp_path / "portable-policy.ser",
        confidence_floor=0.5,
        proven_languages=("en",),
    )
    with UtteranceAnalyzer.load(
        profile="fast",
        model_path=policy_portable,
        config=AnalysisConfig(isolation="inline", min_duration_s=0.05),
    ) as error_analyzer:
        policy_model_error = error_analyzer.analyze(
            np.full(1_000, 0.25, dtype=np.float32), sample_rate_hz=16_000, language="en"
        )
    assert policy_model_error["status"] == "model_error"
    assert policy_model_error["confidence_floor"] == 0.5
    assert policy_model_error["proven_language_set_id"] == "contract-set/v1"
    assert "unaccepted_model_output" not in policy_model_error
    _assert_valid_v2_record(policy_model_error)


@pytest.mark.parametrize("required_field", _REQUIRED_TOP_LEVEL_FIELDS)
@pytest.mark.parametrize("status", ["ok", "low_confidence", "timeout", "model_error"])
def test_schema_rejects_missing_required_top_level_fields(
    live_records_by_status: dict[str, UtteranceRecord],
    status: str,
    required_field: str,
) -> None:
    schema = utterance_record_json_schema(SCHEMA_V2)
    candidate = _clone(live_records_by_status[status])
    del candidate[required_field]
    assert validate(candidate, schema) != []


def test_schema_rejects_missing_required_nested_fields(
    live_records_by_status: dict[str, UtteranceRecord],
) -> None:
    schema = utterance_record_json_schema(SCHEMA_V2)

    for status, record in live_records_by_status.items():
        for audio_key in ("duration_s", "input_sample_rate_hz"):
            candidate = _clone(record)
            del cast(dict[str, object], candidate["audio"])[audio_key]
            assert validate(candidate, schema) != [], (status, audio_key)
        for timing_key in ("features", "predict"):
            candidate = _clone(record)
            del cast(dict[str, object], candidate["timing_ms"])[timing_key]
            assert validate(candidate, schema) != [], (status, timing_key)

    for frame_key in ("start_s", "end_s", "labels"):
        ok_candidate = _clone(live_records_by_status["ok"])
        frames = cast(list[dict[str, object]], ok_candidate["frames"])
        del frames[0][frame_key]
        assert validate(ok_candidate, schema) != [], frame_key

    for policy_status in _POLICY_REJECTION_STATUSES:
        without_unaccepted = _clone(live_records_by_status[policy_status])
        del without_unaccepted["unaccepted_model_output"]
        assert validate(without_unaccepted, schema) != [], policy_status
        for nested_key in ("scores", "confidence", "language"):
            candidate = _clone(live_records_by_status[policy_status])
            del cast(dict[str, object], candidate["unaccepted_model_output"])[nested_key]
            assert validate(candidate, schema) != [], (policy_status, nested_key)


def test_schema_rejects_extra_keys_at_every_object_level(
    live_records_by_status: dict[str, UtteranceRecord],
) -> None:
    schema = utterance_record_json_schema(SCHEMA_V2)

    for status, record in live_records_by_status.items():
        top_extra = {**_clone(record), "unexpected_key": True}
        assert validate(top_extra, schema) != [], status

        audio_extra = _clone(record)
        cast(dict[str, object], audio_extra["audio"])["channels"] = 1
        assert validate(audio_extra, schema) != [], status

        timing_extra = _clone(record)
        cast(dict[str, object], timing_extra["timing_ms"])["total"] = 1
        assert validate(timing_extra, schema) != [], status

    frame_extra = _clone(live_records_by_status["ok"])
    cast(list[dict[str, object]], frame_extra["frames"])[0]["confidence"] = 0.5
    assert validate(frame_extra, schema) != []

    for policy_status in _POLICY_REJECTION_STATUSES:
        unaccepted_extra = _clone(live_records_by_status[policy_status])
        cast(dict[str, object], unaccepted_extra["unaccepted_model_output"])["top_label"] = "calm"
        assert validate(unaccepted_extra, schema) != [], policy_status


def test_schema_rejects_wrong_status_shapes_across_all_live_statuses(
    live_records_by_status: dict[str, UtteranceRecord],
) -> None:
    schema = utterance_record_json_schema(SCHEMA_V2)
    ok_record = live_records_by_status["ok"]
    unaccepted_sample = copy.deepcopy(
        live_records_by_status["low_confidence"].get("unaccepted_model_output")
    )
    assert unaccepted_sample is not None

    for non_ok_status in sorted(_ALL_STATUSES - {"ok"}):
        assert validate({**_clone(ok_record), "status": non_ok_status}, schema) != [], non_ok_status

    for verdict_field in _VERDICT_FIELDS:
        assert validate({**_clone(ok_record), verdict_field: None}, schema) != [], verdict_field
    assert validate({**_clone(ok_record), "labels": {}}, schema) != []
    assert validate({**_clone(ok_record), "top_label": ""}, schema) != []
    assert validate({**_clone(ok_record), "frames": []}, schema) != []
    assert (
        validate(
            {**_clone(ok_record), "unaccepted_model_output": copy.deepcopy(unaccepted_sample)},
            schema,
        )
        != []
    )
    for audio_key in ("duration_s", "input_sample_rate_hz"):
        ok_null_audio = _clone(ok_record)
        cast(dict[str, object], ok_null_audio["audio"])[audio_key] = None
        assert validate(ok_null_audio, schema) != [], audio_key

    ok_values = _clone(ok_record)
    for failure_status in sorted(_NON_POLICY_FAILURE_STATUSES):
        base = live_records_by_status[failure_status]
        for verdict_field in _VERDICT_FIELDS:
            contaminated = _clone(base)
            contaminated[verdict_field] = copy.deepcopy(ok_values[verdict_field])
            assert validate(contaminated, schema) != [], (failure_status, verdict_field)
        with_unaccepted = {
            **_clone(base),
            "unaccepted_model_output": copy.deepcopy(unaccepted_sample),
        }
        assert validate(with_unaccepted, schema) != [], failure_status
        for target_status in ("ok", "low_confidence", "language_unproven"):
            assert validate({**_clone(base), "status": target_status}, schema) != [], (
                failure_status,
                target_status,
            )

    for policy_status in sorted(_POLICY_REJECTION_STATUSES):
        base = live_records_by_status[policy_status]
        for verdict_field in _VERDICT_FIELDS:
            contaminated = _clone(base)
            contaminated[verdict_field] = copy.deepcopy(ok_values[verdict_field])
            assert validate(contaminated, schema) != [], (policy_status, verdict_field)

        bad_empty_scores = _clone(base)
        cast(dict[str, object], bad_empty_scores["unaccepted_model_output"])["scores"] = {}
        assert validate(bad_empty_scores, schema) != [], policy_status

        bad_score_range = _clone(base)
        cast(dict[str, object], bad_score_range["unaccepted_model_output"])["scores"] = {
            "neutral": 1.2
        }
        assert validate(bad_score_range, schema) != [], policy_status

        bad_conf_range = _clone(base)
        cast(dict[str, object], bad_conf_range["unaccepted_model_output"])["confidence"] = -0.1
        assert validate(bad_conf_range, schema) != [], policy_status

        bad_language = _clone(base)
        cast(dict[str, object], bad_language["unaccepted_model_output"])["language"] = "de"
        assert validate(bad_language, schema) != [], policy_status

    low_missing_floor = {
        **_clone(live_records_by_status["low_confidence"]),
        "confidence_floor": None,
    }
    assert validate(low_missing_floor, schema) != []

    unproven_missing_set = {
        **_clone(live_records_by_status["language_unproven"]),
        "proven_language_set_id": None,
    }
    assert validate(unproven_missing_set, schema) != []

    unproven_bad_set = {
        **_clone(live_records_by_status["language_unproven"]),
        "proven_language_set_id": "set with spaces",
    }
    assert validate(unproven_bad_set, schema) != []


def test_schema_rejects_malformed_records(served: Served) -> None:
    schema = utterance_record_json_schema(SCHEMA_V2)
    valid = _clone(served.first_record)
    mutations: list[object] = [
        None,
        [],
        "not-an-object",
        {**valid, "typo": True},
        {**valid, "schema_version": "ser.utterance/v1"},
        {**valid, "ser_version": ""},
        {**valid, "model_id": "invalid id"},
        {**valid, "model_sha256": "XYZ"},
        {**valid, "label_set_id": "invalid label set"},
        {**valid, "status": "unknown_status"},
        {**valid, "dimensions": {"valence": 0.2}},
        {**valid, "labels": None},
        {**valid, "status": "too_short", "labels": valid["labels"]},
        {
            **valid,
            "status": "low_confidence",
            "labels": None,
            "top_label": None,
            "confidence": None,
            "frames": None,
        },
        {
            **valid,
            "status": "low_confidence",
            "labels": None,
            "top_label": None,
            "confidence": None,
            "frames": None,
            "unaccepted_model_output": {
                "scores": valid["labels"],
                "confidence": valid["confidence"],
                "language": "en",
            },
        },
        {**valid, "confidence": 1.1},
        {**valid, "confidence": -0.01},
        {**valid, "confidence_floor": 1.1},
        {**valid, "confidence_floor": -0.01},
        {**valid, "audio": {"duration_s": -0.1, "input_sample_rate_hz": 16_000}},
        {**valid, "audio": {"duration_s": 0.5, "input_sample_rate_hz": 0}},
        {**valid, "timing_ms": {"features": -1, "predict": 0}},
        {**valid, "timing_ms": {"features": 0, "predict": True}},
        {**valid, "timing_ms": {"features": 0, "predict": 1.5}},
    ]
    for record in mutations:
        assert validate(record, schema) != [], record


def test_schema_declares_all_nine_statuses() -> None:
    packaged = _packaged_schema()
    published = utterance_record_json_schema(SCHEMA_V2)
    assert packaged == published
    assert published["$id"] == "https://github.com/jsugg/ser/schemas/ser.utterance/v2"
    assert published["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert unsupported_keywords(published) == set()
    properties = cast(dict[str, object], published["properties"])
    status = cast(dict[str, object], properties["status"])
    declared = set(cast(list[str], status["enum"]))
    literal_statuses = set(typing.get_args(UtteranceStatus.__value__))
    assert declared == literal_statuses == _ALL_STATUSES

    published["title"] = "mutated"
    assert utterance_record_json_schema(SCHEMA_V2)["title"] == SCHEMA_V2
    with pytest.raises(ValueError):
        utterance_record_json_schema(cast(Any, "ser.utterance/v99"))


def test_api_import_does_not_load_optional_or_heavy_schema_dependencies() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, ser.api; assert not {'jsonschema', 'scipy', 'torch'} & sys.modules.keys()",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    schema = _packaged_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema == utterance_record_json_schema("ser.utterance/v2")
