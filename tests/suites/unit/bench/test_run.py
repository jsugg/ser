"""``run_benchmark`` with a scripted observer in place of the analyser (ADR 0003, decision 8)."""

from __future__ import annotations

import dataclasses
import io
import json
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
from numpy.typing import NDArray
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth

import ser.api
from ser._internal.bench.contracts import CallOptions, PredictionRow
from ser._internal.bench.designation import PlanRef
from ser._internal.bench.errors import (
    AudioIdentityError,
    BenchError,
    EnvironmentMismatchError,
    ModelCardError,
    OutputExistsError,
    PlanError,
)
from ser._internal.bench.observe import Observer
from ser._internal.bench.provenance import LoadedModelCard, load_model_card
from ser._internal.bench.replay import replay_run
from ser._internal.bench.run import LEGACY_FAST_ARTIFACT_SHA256, RunRequest, run_benchmark
from ser.config import AppConfig, FeatureFlags, reload_settings
from ser.runtime.contracts import ModelIdentity, ModelManifest

LABEL_SET = "synth-alpha-4-v1"
"""A bundle label set with the synthetic labels: a card must name its labels so (decision 3)."""
RUN_FILES = [
    "inputs/comparator-card.json",
    "inputs/model-card.json",
    "predictions/fast-16k.jsonl",
    "predictions/fast-native.jsonl",
    "predictions/model.jsonl",
    "replay.json",
    "report.json",
    "report.md",
]


def _request(tmp_path: Path, spec: synth.BundleSpec, out: str = "out") -> RunRequest:
    bundle = synth.write_bundle(spec, tmp_path / "bundle")
    models = tmp_path / "models"
    return RunRequest(
        bundle=bundle.root,
        model=_runs.write_model(models, "synth-candidate", label_set_id=LABEL_SET),
        comparator=_runs.write_model(models, "synth-fast", profile="fast", label_set_id=LABEL_SET),
        out=tmp_path / out,
        selection_plan=None,
        own_recordings=None,
    )


def _run(request: RunRequest, factory: Any = _runs.scripted_observer, **options: Any) -> Any:
    return run_benchmark(
        request, observer_factory=factory, code_version_provider=lambda: _runs.CODE, **options
    )


def _nothing_written(tmp_path: Path, request: RunRequest) -> None:
    assert not request.out.exists()
    assert not (tmp_path / f"{request.out.name}.incomplete").exists()


def test_a_run_writes_the_run_directory(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.clean_spec())
    outcome = _run(request)
    files = _runs.tree(request.out)
    assert sorted(files) == RUN_FILES
    assert outcome.audit.passed
    assert outcome.report_sha256 == synth.sha256_hex(files["report.json"])
    assert files["inputs/model-card.json"] == request.model.read_bytes()
    lines = files["predictions/model.jsonl"].splitlines()
    header = json.loads(lines[0])
    assert (header["configuration"], header["rows"]) == ("model", 10)
    rows = [json.loads(line) for line in lines[1:]]
    assert [r["sample_id"] for r in rows] == sorted(r["sample_id"] for r in rows)
    assert synth.UNDECODABLE_SAMPLE_ID not in {r["sample_id"] for r in rows}
    assert rows[2] == _runs.scripted_row("synth-beta", _runs.FAILING_SAMPLE_ID, "model")
    native = json.loads(files["predictions/fast-native.jsonl"].splitlines()[0])
    assert native["input_rate"] == "native"
    assert not (tmp_path / "out.incomplete").exists()


def test_two_runs_and_a_replay_agree_byte_for_byte(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.clean_spec())
    _run(request)
    again = replace(request, out=tmp_path / "again")
    _run(again)
    assert _runs.tree(request.out) == _runs.tree(again.out)
    replay_run(request.bundle, request.out, tmp_path / "replayed")
    replayed = _runs.tree(tmp_path / "replayed")
    assert sorted(replayed) == ["replay.json", "report.json", "report.md"]
    original = _runs.tree(request.out)
    assert {name: original[name] for name in replayed} == replayed


def test_each_configuration_receives_its_own_input(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.clean_spec())
    factory = _runs.RecordingFactory()
    _run(request, factory)
    assert [opened[0] for opened in factory.opened] == [
        "synth-candidate",
        "synth-fast",
        "synth-fast",
    ]
    assert len({id(opened[2]) for opened in factory.opened}) == 1
    written = synth.write_bundle(synth.clean_spec(), tmp_path / "reference")
    scored = [r.sample_id for r in _runs.scored_rows(written)]
    for observer in (0, 1, 2):
        calls = [c for c in factory.calls_of(observer) if c.dataset != "probe"]
        assert [c.sample_id for c in calls] == scored
        assert all(c.samples.dtype == np.float32 and c.samples.ndim == 1 for c in calls)
    stereo = written.row(synth.STEREO_48K_SAMPLE_ID)
    segment = written.row(synth.SEGMENT_SAMPLE_ID)
    for observer in (0, 1):
        by_id = {c.sample_id: c for c in factory.calls_of(observer)}
        assert by_id[stereo.sample_id].sample_rate_hz == 16_000
        np.testing.assert_array_equal(
            by_id[stereo.sample_id].samples, synth.pcm16k(stereo.audio).astype(np.float32)
        )
        np.testing.assert_array_equal(
            by_id[segment.sample_id].samples,
            synth.pcm16k(segment.audio, segment.segment).astype(np.float32),
        )
    native = {c.sample_id: c for c in factory.calls_of(2)}
    assert native[stereo.sample_id].sample_rate_hz == 48_000
    np.testing.assert_array_equal(
        native[stereo.sample_id].samples, synth.decode_mono(stereo.audio)[0].astype(np.float32)
    )
    assert (native[segment.sample_id].sample_rate_hz, len(native[segment.sample_id].samples)) == (
        16_000,
        8_000,
    )
    probes = [c for c in factory.calls_of(2) if c.dataset == "probe"]
    assert [(c.sample_id, c.sample_rate_hz, len(c.samples)) for c in probes] == [
        ("probe!16000", 16_000, 16_000),
        ("probe!48000", 48_000, 48_000),
    ]
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(16_000) / 16_000)
    np.testing.assert_array_equal(probes[0].samples, tone.astype(np.float32))
    report = json.loads((request.out / "report.json").read_bytes())
    fed = {c["id"]: c["sample_rates_fed_hz"] for c in report["configurations"]}
    assert fed == {"model": [16_000], "fast@16k": [16_000], "fast@native": [16_000, 48_000]}
    assert all(c["flags"] == [] for c in report["configurations"])


def test_a_failed_audit_opens_no_observer_and_writes_nothing(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.shared_audio_spec())
    factory = _runs.RecordingFactory()
    outcome = _run(request, factory)
    assert not outcome.audit.passed
    assert outcome.report_sha256 is None
    assert factory.opened == []
    _nothing_written(tmp_path, request)


def test_an_existing_output_is_refused_before_anything_else(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.shared_audio_spec())
    request.out.mkdir()
    with pytest.raises(OutputExistsError):
        _run(request)
    assert list(request.out.iterdir()) == []


def test_an_existing_staging_directory_is_refused(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.clean_spec())
    (tmp_path / "out.incomplete").mkdir()
    with pytest.raises(OutputExistsError):
        _run(request)
    assert not request.out.exists()


def test_audio_that_no_longer_hashes_to_its_ledger_entry_is_refused(tmp_path: Path) -> None:
    spec = synth.clean_spec()
    target = "audio/synth-beta/a/clip-1.wav"
    replacement = synth.wav_bytes([synth.tone(3000.0)])

    def swap(files: dict[str, bytes]) -> None:
        files[target] = replacement
        lines = [json.loads(line) for line in files["manifest-rows.jsonl"].splitlines()]
        for row in lines:
            if row["sample_id"] == "synth-beta:a/clip-1.wav":
                row["source_sha256"] = synth.sha256_hex(replacement)
        files["manifest-rows.jsonl"] = b"".join(synth.dumps_line(r) for r in lines)
        manifest = json.loads(files["manifest.json"])
        manifest["rows_sha256"] = synth.sha256_hex(files["manifest-rows.jsonl"])
        files["manifest.json"] = synth.dumps_document(manifest)

    spec.tamper.append(swap)
    request = _request(tmp_path, spec)
    with pytest.raises(AudioIdentityError):
        _run(request, _runs.RecordingFactory())
    _nothing_written(tmp_path, request)


def test_without_a_comparator_card_the_resolver_supplies_it(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.clean_spec())
    comparator = request.comparator
    assert comparator is not None
    settings = reload_settings()
    seen: list[object] = []

    def resolver(given: object) -> Any:
        seen.append(given)
        return load_model_card(comparator)

    factory = _runs.RecordingFactory()
    _run(
        replace(request, comparator=None),
        factory,
        comparator_resolver=resolver,
        settings_provider=lambda: settings,
    )
    assert seen == [settings]
    assert all(opened[2] is settings for opened in factory.opened)
    assert (request.out / "inputs/comparator-card.json").read_bytes() == comparator.read_bytes()


def test_feature_flags_other_than_the_defaults_are_refused(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.clean_spec())
    settings = dataclasses.replace(reload_settings(), feature_flags=FeatureFlags(tonnetz=False))
    factory = _runs.RecordingFactory()
    with pytest.raises(EnvironmentMismatchError):
        _run(request, factory, settings_provider=lambda: settings)
    assert factory.opened == []
    _nothing_written(tmp_path, request)


def test_a_native_rate_the_comparator_refuses_stops_the_run(tmp_path: Path) -> None:
    request = _request(tmp_path, synth.clean_spec())
    factory = _runs.RecordingFactory(refuse_rates=frozenset({48_000}))
    with pytest.raises(BenchError) as caught:
        _run(request, factory)
    assert caught.value.code == "native_rate_unsupported"
    assert [c for c in factory.calls if c.dataset != "probe"] == []
    _nothing_written(tmp_path, request)


def _fallback_archive(tmp_path: Path, request: RunRequest) -> Path:
    """The ``fast@native`` archive of an earlier run, at another commit."""
    _run(request, _runs.RecordingFactory())
    lines = (request.out / "predictions/fast-native.jsonl").read_bytes().splitlines(keepends=True)
    header = json.loads(lines[0])
    header["code"] = {**header["code"], "commit": "f" * 40}
    path = tmp_path / "fast-native.jsonl"
    path.write_bytes(synth.dumps_line(header) + b"".join(lines[1:]))
    return path


def test_the_native_fallback_archive_is_used_and_flagged(tmp_path: Path) -> None:
    archive = _fallback_archive(tmp_path, _request(tmp_path, synth.clean_spec(), out="earlier"))
    request = replace(_request(tmp_path, synth.clean_spec()), native_archive=archive)
    factory = _runs.RecordingFactory(refuse_rates=frozenset({48_000}))
    _run(request, factory, native_fallback_revision="f" * 40)
    assert (request.out / "predictions/fast-native.jsonl").read_bytes() == archive.read_bytes()
    assert [c.sample_id for c in factory.calls_of(2)] == ["probe!16000", "probe!48000"]
    report = json.loads((request.out / "report.json").read_bytes())
    native = next(c for c in report["configurations"] if c["id"] == "fast@native")
    assert (native["flags"], native["code_revision"]) == (["confounded_code_revision"], "f" * 40)


def test_a_fallback_archive_without_a_refused_rate_is_a_usage_error(tmp_path: Path) -> None:
    archive = _fallback_archive(tmp_path, _request(tmp_path, synth.clean_spec(), out="earlier"))
    request = replace(_request(tmp_path, synth.clean_spec()), native_archive=archive)
    with pytest.raises(BenchError) as caught:
        _run(request, _runs.RecordingFactory(), native_fallback_revision="f" * 40)
    assert caught.value.code == "usage"
    _nothing_written(tmp_path, request)


def _plan(
    written: synth.WrittenBundle, request: RunRequest, scoring: str, **changes: Any
) -> dict[str, Any]:
    example = json.loads(
        (Path(__file__).parent / "fixtures/examples/selection-plan.valid.json").read_bytes()
    )
    model = load_model_card(request.model)
    assert request.comparator is not None
    comparator = load_model_card(request.comparator)
    plan: dict[str, Any] = {
        **example,
        "bundle": {
            "id": written.manifest["bundle_id"],
            "manifest_sha256": written.manifest_sha256,
            "split_ledger_sha256": written.split_ledger_sha256,
        },
        "candidates": [
            {
                "artifact_sha256": model.card["artifact"]["sha256"],
                "card_sha256": model.card_sha256,
                "label_set_id": model.card["label_set"]["id"],
                "provenance": "declared",
            }
        ],
        "comparator": {
            "artifact_sha256": comparator.card["artifact"]["sha256"],
            "call": synth.CALL,
            "card_sha256": comparator.card_sha256,
            "code_revision": scoring,
            "timeout_seconds": 120,
        },
        "familywise": {"candidate_pairs": 0, "m": 0, "required_contrasts": 2},
        "languages": _runs.plan_languages(written),
    }
    plan.update(changes)
    return plan


def _reference_request(tmp_path: Path) -> tuple[RunRequest, synth.WrittenBundle]:
    request = replace(
        _request(tmp_path, synth.clean_spec()),
        model=_runs.write_model(
            tmp_path / "models",
            "synth-reference",
            label_set_id="ser-8-v1",
            labels=synth.REFERENCE_LABELS,
        ),
    )
    return request, synth.write_bundle(synth.clean_spec(), tmp_path / "reference")


def _planned(
    tmp_path: Path, **changes: Any
) -> tuple[RunRequest, _runs.PlanRepository, PlanRef, bytes]:
    """A reference-label request, a repository at its scoring revision and the
    designated plan commit of decision 10."""
    request, written = _reference_request(tmp_path)
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    data = synth.dumps_document(_plan(written, request, repo.scoring, **changes))
    ref = repo.commit_plan(data)
    return replace(request, selection_plan=ref), repo, ref, data


def _run_planned(
    request: RunRequest, repo: _runs.PlanRepository, factory: Any, **options: Any
) -> Any:
    options.setdefault("code_version_provider", repo.code)
    return run_benchmark(request, observer_factory=factory, repository=repo.repository, **options)


def test_a_run_reads_its_plan_from_the_designated_commit(tmp_path: Path) -> None:
    request, repo, ref, data = _planned(tmp_path)
    (repo.root / ref.path).write_bytes(b"edited in the working tree\n")
    _run_planned(request, repo, _runs.RecordingFactory())
    assert (request.out / "inputs/selection-plan.json").read_bytes() == data
    replay = json.loads((request.out / "replay.json").read_bytes())
    assert replay["selection_plan"] == {"commit": ref.commit, "path": ref.path}
    assert replay["observation_code"]["commit"] == repo.scoring
    report = json.loads((request.out / "report.json").read_bytes())
    assert report["acceptance"]["selection_plan_sha256"] == synth.sha256_hex(data)
    assert report["acceptance"]["comparator_frozen"] is True


def test_a_plan_that_froze_another_comparator_is_refused_before_observing(tmp_path: Path) -> None:
    request, written = _reference_request(tmp_path)
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    plan = _plan(written, request, repo.scoring)
    plan["comparator"] = {**plan["comparator"], "artifact_sha256": "0" * 64}
    request = replace(request, selection_plan=repo.commit_plan(synth.dumps_document(plan)))
    factory = _runs.RecordingFactory()
    with pytest.raises(PlanError) as caught:
        _run_planned(request, repo, factory)
    assert caught.value.code == "plan_mismatch"
    assert factory.opened == []
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize(
    "case",
    [
        "path-not-in-commit",
        "dirty-tree",
        "scoring-revision-holds-the-plan",
        "not-descending-from-the-scoring-revision",
    ],
)
def test_a_plan_not_read_from_its_designated_commit_is_refused(tmp_path: Path, case: str) -> None:
    request, repo, ref, data = _planned(tmp_path)
    code = repo.code()
    if case == "path-not-in-commit":
        request = replace(request, selection_plan=PlanRef(ref.commit, "bench/other.json"))
    elif case == "dirty-tree":
        code = {**code, "clean_tree": False}
    elif case == "scoring-revision-holds-the-plan":
        code = repo.code(ref.commit)
    else:
        sibling = repo.commit_plan(data, parent=repo.earlier, message="plan on another line")
        request = replace(request, selection_plan=sibling)
    factory = _runs.RecordingFactory()
    with pytest.raises(PlanError) as caught:
        _run_planned(request, repo, factory, code_version_provider=lambda: code)
    assert caught.value.code == "plan_uncommitted"
    assert factory.opened == []
    _nothing_written(tmp_path, request)


def test_a_replayed_run_whose_plan_is_not_the_designated_blob_is_refused(tmp_path: Path) -> None:
    request, repo, _, data = _planned(tmp_path)
    _run_planned(request, repo, _runs.RecordingFactory())
    (request.out / "inputs/selection-plan.json").write_bytes(data + b"\n")
    _runs.rebind(request.out)
    with pytest.raises(PlanError) as caught:
        replay_run(request.bundle, request.out, tmp_path / "replayed", repository=repo.repository)
    assert caught.value.code == "plan_uncommitted"
    assert not (tmp_path / "replayed").exists()


@pytest.mark.parametrize("commit_graph", [True, False], ids=["commit-graph", "no-commit-graph"])
def test_a_planned_run_is_refused_when_a_parent_object_is_missing(
    tmp_path: Path, commit_graph: bool
) -> None:
    request, repo, _, _ = _planned(tmp_path)
    repo.drop_commit(repo.earlier, commit_graph=commit_graph)
    factory = _runs.RecordingFactory()
    with pytest.raises(PlanError) as caught:
        _run_planned(request, repo, factory)
    assert caught.value.code == "history_incomplete"
    assert factory.opened == []
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize("commit_graph", [True, False], ids=["commit-graph", "no-commit-graph"])
def test_a_planned_replay_is_refused_when_a_parent_object_is_missing(
    tmp_path: Path, commit_graph: bool
) -> None:
    request, repo, _, _ = _planned(tmp_path)
    _run_planned(request, repo, _runs.RecordingFactory())
    repo.drop_commit(repo.earlier, commit_graph=commit_graph)
    with pytest.raises(PlanError) as caught:
        replay_run(request.bundle, request.out, tmp_path / "replayed", repository=repo.repository)
    assert caught.value.code == "history_incomplete"
    assert not (tmp_path / "replayed").exists()


@pytest.mark.parametrize("path", ["explicit", "derived"])
def test_on_both_comparator_paths_the_plan_pins_the_comparator_card(
    tmp_path: Path, path: str
) -> None:
    request, repo, ref, data = _planned(tmp_path)
    other = _runs.write_model(
        tmp_path / "other", "synth-fast", profile="fast", named=["x"], label_set_id=LABEL_SET
    )
    assert synth.sha256_hex(other.read_bytes()) != json.loads(data)["comparator"]["card_sha256"]
    options: dict[str, Any] = {}
    if path == "explicit":
        request = replace(request, comparator=other)
    else:
        request = replace(request, comparator=None)
        options["comparator_resolver"] = lambda settings: load_model_card(other)
    factory = _runs.RecordingFactory()
    with pytest.raises(PlanError) as caught:
        _run_planned(request, repo, factory, **options)
    assert caught.value.code == "plan_mismatch"
    assert factory.opened == []


@pytest.mark.parametrize("path", ["explicit", "derived"])
def test_a_comparator_card_that_is_not_the_legacy_fast_baseline_is_refused(
    tmp_path: Path, path: str
) -> None:
    request = _request(tmp_path, synth.clean_spec())
    medium = _runs.write_model(tmp_path / "other", "synth-medium")
    options: dict[str, Any] = {}
    if path == "explicit":
        request = replace(request, comparator=medium)
    else:
        request = replace(request, comparator=None)
        options["comparator_resolver"] = lambda settings: load_model_card(medium)
    factory = _runs.RecordingFactory()
    with pytest.raises(BenchError) as caught:
        _run(request, factory, **options)
    assert caught.value.code == "comparator_invalid"
    assert factory.opened == []
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize(
    "answer",
    [
        ("returned", "timeout", None),
        ("returned", "too_short", None),
        ("returned", "silent", None),
        ("returned", "model_error", None),
        ("raised", None, "AnalysisModelError"),
    ],
    ids=["timeout", "too_short", "silent", "model_error", "raised-model-error"],
)
def test_a_probe_that_says_nothing_about_the_rate_is_not_a_refusal(
    tmp_path: Path, answer: _runs.Answer
) -> None:
    archive = _fallback_archive(tmp_path, _request(tmp_path, synth.clean_spec(), out="earlier"))
    request = replace(_request(tmp_path, synth.clean_spec()), native_archive=archive)
    factory = _runs.RecordingFactory(probe_answer=answer)
    with pytest.raises(BenchError) as caught:
        _run(request, factory, native_fallback_revision="f" * 40)
    assert caught.value.code == "native_probe_inconclusive"
    assert [c for c in factory.calls if c.dataset != "probe"] == []
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize(
    "answer",
    [
        ("returned", "unreadable", None),
        ("returned", "model_error", None),
        ("raised", None, "AnalysisUsageError"),
        ("raised", None, "AnalysisModelError"),
    ],
    ids=["unreadable", "model_error", "raised-usage-error", "raised-model-error"],
)
def test_a_backend_that_always_fails_is_inconclusive_not_a_refused_rate(
    tmp_path: Path, answer: _runs.Answer
) -> None:
    archive = _fallback_archive(tmp_path, _request(tmp_path, synth.clean_spec(), out="earlier"))
    request = replace(_request(tmp_path, synth.clean_spec()), native_archive=archive)
    factory = _runs.RecordingFactory(failing=answer)
    with pytest.raises(BenchError) as caught:
        _run(request, factory, native_fallback_revision="f" * 40)
    assert caught.value.code == "native_probe_inconclusive"
    assert [c.sample_id for c in factory.calls_of(2)][:1] == ["probe!16000"]
    assert [c for c in factory.calls if c.dataset != "probe"] == []
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize(
    "answer",
    [("returned", "unreadable", None), ("raised", None, "AnalysisUsageError")],
    ids=["unreadable", "raised-usage-error"],
)
def test_a_rate_failure_under_a_passing_control_is_a_refusal(
    tmp_path: Path, answer: _runs.Answer
) -> None:
    archive = _fallback_archive(tmp_path, _request(tmp_path, synth.clean_spec(), out="earlier"))
    request = replace(_request(tmp_path, synth.clean_spec()), native_archive=archive)
    factory = _runs.RecordingFactory(probe_answer=answer)
    _run(request, factory, native_fallback_revision="f" * 40)
    assert [c.sample_id for c in factory.calls_of(2)] == ["probe!16000", "probe!48000"]
    assert (request.out / "predictions/fast-native.jsonl").read_bytes() == archive.read_bytes()


@pytest.mark.parametrize(
    ("pin", "code"),
    [("e" * 40, "run_invalid"), (None, "native_rate_unsupported")],
    ids=["another-commit", "no-pin"],
)
def test_a_fallback_archive_is_taken_only_from_the_pinned_native_revision(
    tmp_path: Path, pin: str | None, code: str
) -> None:
    archive = _fallback_archive(tmp_path, _request(tmp_path, synth.clean_spec(), out="earlier"))
    request = replace(_request(tmp_path, synth.clean_spec()), native_archive=archive)
    factory = _runs.RecordingFactory(refuse_rates=frozenset({48_000}))
    with pytest.raises(BenchError) as caught:
        _run(request, factory, native_fallback_revision=pin)
    assert caught.value.code == code
    assert [c for c in factory.calls if c.dataset != "probe"] == []
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize(
    "answer",
    [None, ("returned", "unreadable", None), ("returned", "timeout", None)],
    ids=["probe-accepted", "probe-refused", "probe-inconclusive"],
)
def test_a_decoded_rate_other_than_the_recorded_one_is_refused(
    tmp_path: Path, answer: _runs.Answer | None
) -> None:
    def misrate(files: dict[str, bytes]) -> None:
        lines = [json.loads(line) for line in files["manifest-rows.jsonl"].splitlines()]
        for row in lines:
            if row["sample_id"] == synth.STEREO_48K_SAMPLE_ID:
                row["native_sample_rate_hz"] = 44_100
        files["manifest-rows.jsonl"] = b"".join(synth.dumps_line(r) for r in lines)
        card = json.loads(files["cards/synth-beta.json"])
        card["native_sample_rates_hz"] = [16_000, 44_100]
        files["cards/synth-beta.json"] = synth.dumps_document(card)
        synth.rehash(files)

    spec = synth.clean_spec()
    spec.tamper.append(misrate)
    request = _request(tmp_path, spec)
    factory = _runs.RecordingFactory(probe_answer=answer)
    with pytest.raises(AudioIdentityError) as caught:
        _run(request, factory, native_fallback_revision="f" * 40)
    assert caught.value.code == "audio_identity_mismatch"
    assert all(c.sample_rate_hz != 44_100 for c in factory.calls)
    assert factory.opened == []
    _nothing_written(tmp_path, request)


def test_audio_swapped_between_passes_is_refused(tmp_path: Path) -> None:
    """A WAV replaced after every row was verified, when the first observer opens: the
    second pass reads it again and refuses it before it is observed."""
    request = _request(tmp_path, synth.clean_spec())
    swapped = "synth-beta:b/clip-1.wav"
    target = request.bundle / "audio/synth-beta/b/clip-1.wav"
    inner = _runs.RecordingFactory()

    @contextmanager
    def factory(
        card: LoadedModelCard, call: CallOptions, settings: AppConfig
    ) -> Iterator[Observer]:
        if not inner.opened:
            target.write_bytes(synth.wav_bytes([synth.tone(3000.0)]))
        with inner(card, call, settings) as observer:
            yield observer

    with pytest.raises(AudioIdentityError) as caught:
        _run(request, factory)
    assert caught.value.code == "audio_identity_mismatch"
    observed = [c.sample_id for c in inner.calls if c.dataset != "probe"]
    assert observed
    assert swapped not in observed
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize("planned", [False, True], ids=["descriptive", "planned"])
def test_settings_and_the_code_version_are_read_once_per_run(tmp_path: Path, planned: bool) -> None:
    request = _request(tmp_path, synth.clean_spec())
    code = _runs.CODE
    options: dict[str, Any] = {}
    if planned:
        request, repo, _, _ = _planned(tmp_path / "planned")
        code = repo.code()
        options["repository"] = repo.repository
    reads: list[str] = []
    settings = reload_settings()

    def code_version() -> Any:
        reads.append("code")
        return code

    def read_settings() -> AppConfig:
        reads.append("settings")
        return settings

    run_benchmark(
        request,
        observer_factory=_runs.RecordingFactory(),
        code_version_provider=code_version,
        settings_provider=read_settings,
        **options,
    )
    assert sorted(reads) == ["code", "settings"]


def test_a_derived_comparator_whose_labels_the_bundle_names_otherwise_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The resolver sees no bundle and names an installed artifact's labels against
    ``ser-8-v1`` only; labels that are another bundle label set are refused as a comparator."""
    labels = tuple(synth.SYNTH_LABELS)
    public = "labels:" + synth.sha256_hex(
        json.dumps(sorted(labels), separators=(",", ":")).encode()
    )
    pin = LEGACY_FAST_ARTIFACT_SHA256
    manifest = ModelManifest(
        identity=ModelIdentity("fast", f"baseline:fast-handcrafted@{pin}", pin, public, labels),
        artifact_format="legacy-pickle",
        training_audio=None,
        provenance=None,
        baseline=True,
    )

    class Inspecting:
        @staticmethod
        def inspect_model(**kwargs: Any) -> ModelManifest:
            return manifest

    monkeypatch.setattr(ser.api, "UtteranceAnalyzer", Inspecting)
    request = replace(_request(tmp_path, synth.clean_spec()), comparator=None)
    factory = _runs.RecordingFactory()
    with pytest.raises(ModelCardError) as caught:
        _run(request, factory)
    assert caught.value.code == "comparator_invalid"
    assert factory.opened == []
    _nothing_written(tmp_path, request)


HUGE_SAMPLE_ID = "synth-beta:b/clip-1.wav"


def _huge_spec() -> synth.BundleSpec:
    """``clean_spec`` with one scored file of finite float64 PCM beyond float32's range."""
    spec = synth.clean_spec()
    row = next(r for r in spec.rows if f"{r.dataset}:{r.path}" == HUGE_SAMPLE_ID)
    buffer = io.BytesIO()
    soundfile.write(buffer, np.tile([1e100, -1e100], 4000), 16_000, subtype="DOUBLE", format="WAV")
    row.audio = buffer.getvalue()
    return spec


class _NonFiniteIsUnreadable:
    """Answers ``unreadable`` to samples with a non-finite value, as the public call's
    conversion step does (``pipeline.run_pipeline`` step 3)."""

    def __init__(self, inner: Observer) -> None:
        self.inner = inner

    def observe(
        self, dataset: str, sample_id: str, samples: NDArray[np.float32], sample_rate_hz: int
    ) -> PredictionRow:
        row = self.inner.observe(dataset, sample_id, samples, sample_rate_hz)
        if np.isfinite(samples).all():
            return row
        return PredictionRow(
            dataset=dataset,
            sample_id=sample_id,
            outcome="returned",
            status="unreadable",
            error=None,
            probabilities=None,
        )


def test_samples_beyond_float32_are_cast_and_their_answer_archived_as_a_failed_row(
    tmp_path: Path,
) -> None:
    """Protocol 2.2: the call takes the 2.1 output cast to float32; a finite value beyond
    float32's range casts to an infinity, the call answers ``unreadable`` and the row is a
    failed row (2.2, section 7). No warning is shown and the run stays byte-identical."""
    inner = _runs.RecordingFactory()

    @contextmanager
    def factory(
        card: LoadedModelCard, call: CallOptions, settings: AppConfig
    ) -> Iterator[Observer]:
        with inner(card, call, settings) as observer:
            yield _NonFiniteIsUnreadable(observer)

    request = _request(tmp_path, _huge_spec())
    again = replace(request, out=tmp_path / "again")
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("error")
        _run(request, factory)
        _run(again, factory)
    assert shown == []
    assert _runs.tree(request.out) == _runs.tree(again.out)
    huge = [c for c in inner.calls if c.sample_id == HUGE_SAMPLE_ID]
    assert len(huge) == 6
    assert all(c.samples.dtype == np.float32 and np.isinf(c.samples).all() for c in huge)
    clean = _request(tmp_path / "clean", synth.clean_spec())
    _run(clean)
    for name in _runs.CONFIGURATION_FILES.values():
        rows = [json.loads(line) for line in (request.out / name).read_bytes().splitlines()[1:]]
        failed = next(r for r in rows if r["sample_id"] == HUGE_SAMPLE_ID)
        assert (failed["outcome"], failed["status"], failed["probabilities"]) == (
            "returned",
            "unreadable",
            None,
        )
        reference = (clean.out / name).read_bytes().splitlines()[1:]
        assert [json.loads(line) for line in reference if HUGE_SAMPLE_ID.encode() not in line] == [
            r for r in rows if r["sample_id"] != HUGE_SAMPLE_ID
        ]
    report = json.loads((request.out / "report.json").read_bytes())
    beta = next(d for d in report["datasets"] if d["id"] == "synth-beta")
    assert beta["results"]["model"]["n_failed"] == 2


def _rewritten_header(archive: Path, **fields: Any) -> Path:
    lines = archive.read_bytes().splitlines(keepends=True)
    header = {**json.loads(lines[0]), **fields}
    archive.write_bytes(synth.dumps_line(header) + b"".join(lines[1:]))
    return archive


@pytest.mark.parametrize(
    "change",
    [
        {"timeout_seconds": 119},
        {"manifest_sha256": "0" * 64},
        {"input_rate": "16k"},
        {"code": {**_runs.CODE, "commit": "f" * 40, "clean_tree": False}},
    ],
    ids=["timeout", "manifest", "input-rate", "dirty-tree"],
)
def test_a_fallback_archive_bound_to_anything_else_is_refused_before_any_row_is_observed(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    archive = _fallback_archive(tmp_path, _request(tmp_path, synth.clean_spec(), out="earlier"))
    request = replace(
        _request(tmp_path, synth.clean_spec()), native_archive=_rewritten_header(archive, **change)
    )
    factory = _runs.RecordingFactory(refuse_rates=frozenset({48_000}))
    with pytest.raises(BenchError) as caught:
        _run(request, factory, native_fallback_revision="f" * 40)
    assert caught.value.code == "run_invalid"
    assert [c for c in factory.calls if c.dataset != "probe"] == []
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize("content", [None, b"not an archive\n"], ids=["missing", "malformed"])
def test_a_missing_or_malformed_fallback_archive_is_refused(
    tmp_path: Path, content: bytes | None
) -> None:
    archive = tmp_path / "fast-native.jsonl"
    if content is not None:
        archive.write_bytes(content)
    request = replace(_request(tmp_path, synth.clean_spec()), native_archive=archive)
    factory = _runs.RecordingFactory()
    with pytest.raises(BenchError) as caught:
        _run(request, factory, native_fallback_revision="f" * 40)
    assert caught.value.code == "run_invalid"
    assert factory.opened == []
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize(
    "content",
    [None, b"not json\n", b'{"schema": "ser.bench.own-recordings/v1"}\n'],
    ids=["missing", "not-json", "schema"],
)
def test_missing_or_malformed_own_recordings_are_refused(
    tmp_path: Path, content: bytes | None
) -> None:
    own = tmp_path / "own.json"
    if content is not None:
        own.write_bytes(content)
    request = replace(_request(tmp_path, synth.clean_spec()), own_recordings=own)
    factory = _runs.RecordingFactory()
    with pytest.raises(BenchError) as caught:
        _run(request, factory)
    assert caught.value.code == "own_recordings_invalid"
    assert factory.opened == []
    _nothing_written(tmp_path, request)


@pytest.mark.parametrize("data", [b"not json\n", b"{}\n"], ids=["not-json", "schema"])
def test_a_designated_plan_that_is_not_a_valid_plan_is_refused(tmp_path: Path, data: bytes) -> None:
    request, written = _reference_request(tmp_path)
    repo = _runs.PlanRepository.create(tmp_path / "repo")
    request = replace(request, selection_plan=repo.commit_plan(data))
    factory = _runs.RecordingFactory()
    with pytest.raises(PlanError) as caught:
        _run_planned(request, repo, factory)
    assert caught.value.code == "plan_invalid"
    assert factory.opened == []
    _nothing_written(tmp_path, request)


def test_a_source_with_its_recorded_digest_that_does_not_decode_is_refused(tmp_path: Path) -> None:
    spec = synth.clean_spec()
    target = "audio/synth-beta/b/clip-2.wav"
    garbage = b"RIFF but not a wave file\n"

    def corrupt(files: dict[str, bytes]) -> None:
        files[target] = garbage
        lines = [json.loads(line) for line in files["manifest-rows.jsonl"].splitlines()]
        for row in lines:
            if row["sample_id"] == "synth-beta:b/clip-2.wav":
                row["source_sha256"] = synth.sha256_hex(garbage)
        files["manifest-rows.jsonl"] = b"".join(synth.dumps_line(r) for r in lines)
        manifest = json.loads(files["manifest.json"])
        manifest["rows_sha256"] = synth.sha256_hex(files["manifest-rows.jsonl"])
        files["manifest.json"] = synth.dumps_document(manifest)

    spec.tamper.append(corrupt)
    request = _request(tmp_path, spec)
    factory = _runs.RecordingFactory()
    with pytest.raises(AudioIdentityError):
        _run(request, factory)
    assert factory.opened == []
    _nothing_written(tmp_path, request)
