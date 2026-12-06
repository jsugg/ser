"""Protocol 12's toy example through ``build_report``: values, null shapes and flag placement."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from math import lcm
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench import _toy as toy

from ser._internal.bench import report as report_module
from ser._internal.bench.audit import AuditResult, PairCounts, render_audit
from ser._internal.bench.bootstrap import draw_indices, interval, linear_percentile, resample_values
from ser._internal.bench.bundle import LoadedBundle, load_bundle
from ser._internal.bench.canonical_json import format_decimal
from ser._internal.bench.contracts import (
    CONFIGURATIONS,
    PREDICTIONS_FILES,
    BundleRow,
    CodeVersion,
    Configuration,
    OwnRecordings,
    PredictionRow,
    PredictionsHeader,
    Report,
    SelectionPlan,
    SplitLedgerEntry,
)
from ser._internal.bench.identity import serialise_split_ledger
from ser._internal.bench.predictions import PredictionsArchive
from ser._internal.bench.provenance import (
    LoadedModelCard,
    ProvenanceAssessment,
    load_model_card,
)
from ser._internal.bench.report import (
    ScoringInputs,
    build_replay_manifest,
    build_report,
    serialise_report,
    uar_resamples,
)
from ser._internal.bench.schemas import validate
from ser._internal.bench.scoring import RowScore, Tally, compute_metrics, score_row, tally

EXAMPLES = Path(__file__).parent / "fixtures" / "examples"
NATIVE_RATE = 48_000
DECLARED = ProvenanceAssessment("declared", frozenset(), frozenset(), frozenset())


def _ledger(language: str) -> tuple[SplitLedgerEntry, ...]:
    return tuple(
        cast(SplitLedgerEntry, {**entry, "language": language}) for entry in toy.ledger_entries()
    )


def _toy_bundle(language: str) -> LoadedBundle:
    """The toy of protocol 12 as a loaded bundle; speaker S2 was recorded at 48 kHz."""
    ledger = _ledger(language)
    rows = tuple(
        cast(
            BundleRow,
            {
                "audio_path": f"{sample_id}.wav",
                "dataset": "toy",
                "native_sample_rate_hz": NATIVE_RATE if speaker == "S2" else 16_000,
                "official_split": None,
                "raw_category": label,
                "sample_id": sample_id,
                "segment": None,
                "source_sha256": "0" * 64,
            },
        )
        for sample_id, speaker, label, _ in toy.ROWS
    )
    ledger_sha256 = synth.sha256_hex(serialise_split_ledger(ledger))
    manifest = {
        "bundle_id": "toy-v1",
        "contracts": synth.CONTRACTS,
        "datasets": [
            {
                "card_sha256": "c" * 64,
                "id": "toy",
                "label_set_id": toy.LABEL_SET_ID,
                "language": language,
                "qualification_record_sha256": None,
                "role": "test_only",
                "source_listing_sha256": "d" * 64,
                "speaker_identity": True,
            }
        ],
        "identity_ledger_sha256": "e" * 64,
        "label_sets": {"ser-8-v1": synth.REFERENCE_LABELS, toy.LABEL_SET_ID: list(toy.LABELS)},
        "preprocessing": synth.installed_preprocessing(),
        "protocol": synth.PROTOCOL,
        "rows_sha256": "f" * 64,
        "schema": "ser.bench.bundle/v1",
        "split_ledger_sha256": ledger_sha256,
        "split_seed": 17,
    }
    return LoadedBundle(
        root=Path("toy"),
        manifest=cast(Any, manifest),
        manifest_sha256="a" * 64,
        rows=rows,
        split_ledger=ledger,
        identity_ledger=(),
        cards={},
        card_sha256={"toy": "c" * 64},
        split_ledger_sha256=ledger_sha256,
        identity_ledger_sha256="e" * 64,
        source_listings={},
    )


def _card(model_id: str, labels: tuple[str, ...], profile: str) -> LoadedModelCard:
    label_set_id = f"toy-{len(labels)}-v1"
    card = _runs.model_card(
        model_id,
        _runs.artifact_bytes(model_id),
        profile=profile,
        label_set_id=label_set_id,
        labels=labels,
    )
    data = synth.dumps_document(card)
    return LoadedModelCard(
        card=cast(Any, card),
        card_bytes=data,
        card_sha256=synth.sha256_hex(data),
        artifact_path=Path(f"{model_id}.ser"),
        inventory=None,
        inventory_bytes=None,
        inventory_sha256=None,
    )


def _toy_rows(labels: tuple[str, ...] = toy.LABELS) -> tuple[PredictionRow, ...]:
    """The rows of 12.1; with two labels, ``happy`` takes the ``neutral`` mass."""
    rows = []
    for raw in toy.prediction_rows():
        probabilities = cast(dict[str, str] | None, raw["probabilities"])
        if probabilities is not None and labels == ("angry", "happy"):
            merged = Fraction(probabilities["happy"]) + Fraction(probabilities["neutral"])
            probabilities = {"angry": probabilities["angry"], "happy": str(float(merged))}
        rows.append(cast(PredictionRow, {**raw, "probabilities": probabilities}))
    return tuple(rows)


def _raised_rows() -> tuple[PredictionRow, ...]:
    return tuple(
        PredictionRow(
            dataset="toy",
            sample_id=sample_id,
            outcome="raised",
            status=None,
            error="AnalysisModelError",
            probabilities=None,
        )
        for sample_id, _, _, _ in toy.ROWS
    )


def _archive(
    bundle: LoadedBundle,
    configuration: Configuration,
    card: LoadedModelCard,
    rows: tuple[PredictionRow, ...],
    code: CodeVersion,
) -> PredictionsArchive:
    described = card.card
    header: PredictionsHeader = {
        "bundle_id": bundle.manifest["bundle_id"],
        "call": cast(Any, synth.CALL),
        "code": code,
        "configuration": configuration,
        "input_rate": "native" if configuration == "fast@native" else "16k",
        "manifest_sha256": bundle.manifest_sha256,
        "model": {
            "artifact_sha256": described["artifact"]["sha256"],
            "label_set_id": described["label_set"]["id"],
            "labels": described["label_set"]["labels"],
            "model_id": described["model_id"],
            "profile": described["artifact"]["profile"],
            "public_label_set_id": described["label_set"]["public_id"],
        },
        "rows": len(rows),
        "schema": "ser.bench.predictions/v1",
        "split_ledger_sha256": bundle.split_ledger_sha256,
        "timeout_seconds": 120,
    }
    return PredictionsArchive(header, rows)


def _audit() -> AuditResult:
    none = PairCounts(0, 0, 0)
    return AuditResult(
        bundle_id="toy-v1",
        ledger_recorded=toy.LEDGER_SHA256,
        ledger_recomputed=toy.LEDGER_SHA256,
        identity_recorded="e" * 64,
        identity_recomputed="e" * 64,
        manifest_rows=20,
        ledger_rows=20,
        missing_from_ledger=0,
        missing_from_manifest=0,
        rows=20,
        split_counts={"dev": 0, "excluded": 0, "test": 20, "train": 0},
        shared_speakers=none,
        unresolved_pairs=0,
        shared_audio=none,
        duplicate_audio_scored=0,
        model_provenance="declared",
        test_overlap_datasets=0,
        source_in_training=frozenset(),
        offending_ids=(),
    )


def _inputs(
    language: str = "und",
    *,
    model_labels: tuple[str, ...] = toy.LABELS,
    comparator_rows: tuple[PredictionRow, ...] | None = None,
    model_assessment: ProvenanceAssessment = DECLARED,
    comparator_assessment: ProvenanceAssessment = DECLARED,
    native_code: CodeVersion | None = None,
    plan: SelectionPlan | None = None,
    own: OwnRecordings | None = None,
) -> ScoringInputs:
    bundle = _toy_bundle(language)
    model = _card("toy-model", model_labels, "medium")
    comparator = _card("toy-fast", toy.LABELS, "fast")
    fast = _toy_rows() if comparator_rows is None else comparator_rows
    code = _runs.CODE
    archives = {
        "model": _archive(bundle, "model", model, _toy_rows(model_labels), code),
        "fast@16k": _archive(bundle, "fast@16k", comparator, fast, code),
        "fast@native": _archive(
            bundle, "fast@native", comparator, fast, code if native_code is None else native_code
        ),
    }
    return ScoringInputs(
        bundle=bundle,
        audit=_audit(),
        model=model,
        model_assessment=model_assessment,
        comparator=comparator,
        comparator_assessment=comparator_assessment,
        archives=cast(Any, archives),
        archive_sha256={c: f"{i}" * 64 for i, c in enumerate(CONFIGURATIONS, start=1)},
        selection_plan=plan,
        selection_plan_sha256=None if plan is None else "9" * 64,
        selection_plan_ref=None if plan is None else {"commit": "8" * 40, "path": "plan.json"},
        own_recordings=own,
        own_recordings_sha256=None if own is None else "7" * 64,
        code=code,
    )


def _report(inputs: ScoringInputs) -> Report:
    report = build_report(inputs, "6" * 64)
    validate("ser.bench.report/v1", json.loads(serialise_report(report)))
    return report


def _toy_result(report: Report, key: str) -> Any:
    [dataset] = report["datasets"]
    return dataset["results"][key]


def _bins(*filled: tuple[int, int, str, str]) -> list[dict[str, Any]]:
    by_bin = {b: (count, accuracy, confidence) for b, count, accuracy, confidence in filled}
    return [
        {
            "accuracy": by_bin.get(b, (0, None, None))[1],
            "bin": b,
            "confidence": by_bin.get(b, (0, None, None))[2],
            "count": by_bin.get(b, (0, None, None))[0],
            "lower": format_decimal(Fraction(b - 1, 10)),
            "upper": format_decimal(Fraction(b, 10)),
        }
        for b in range(1, 11)
    ]


def _per_class(*values: tuple[str, int, str, str, str]) -> list[dict[str, Any]]:
    return [
        {"f1": f1, "label": label, "precision": precision, "recall": recall, "support": support}
        for label, support, recall, precision, f1 in values
    ]


def test_the_toy_model_result_has_the_values_of_protocol_12() -> None:
    model = _toy_result(_report(_inputs()), "model")
    assert model["scored_labels"] == ["angry", "happy", "neutral"]
    assert (model["n_rows"], model["n_failed"], model["rows_label_not_in_model"]) == (20, 1, 0)
    assert model["confusion"] == {
        "columns": ["angry", "happy", "neutral", "no_prediction"],
        "rows": [
            {"counts": [6, 1, 1, 0], "label": "angry"},
            {"counts": [1, 4, 0, 1], "label": "happy"},
            {"counts": [1, 1, 4, 0], "label": "neutral"},
        ],
    }
    assert model["per_class"] == _per_class(
        ("angry", 8, "0.750000", "0.750000", "0.750000"),
        ("happy", 6, "0.666667", "0.666667", "0.666667"),
        ("neutral", 6, "0.666667", "0.800000", "0.727273"),
    )
    assert (model["uar"], model["macro_f1"], model["accuracy"]) == (
        "0.694444",
        "0.714646",
        "0.700000",
    )
    assert (model["coverage"], model["mean_out_of_set_mass"], model["ece"]) == (
        "0.950000",
        "0.000000",
        "0.052632",
    )
    assert model["ece_bins"] == _bins(
        (6, 3, "0.333333", "0.500000"),
        (7, 5, "0.600000", "0.600000"),
        (9, 5, "0.800000", "0.800000"),
        (10, 6, "1.000000", "0.916667"),
    )


def test_the_toy_dataset_facts_and_baselines_have_the_values_of_protocol_12() -> None:
    [dataset] = _report(_inputs())["datasets"]
    assert (dataset["id"], dataset["role"], dataset["resampling_unit"]) == (
        "toy",
        "test_only",
        "speaker_group",
    )
    assert (dataset["n_units"], dataset["n_speakers"], dataset["flags"]) == (4, 4, ["underpowered"])
    assert (dataset["reference_labels"], dataset["labels_without_test_rows"]) == (
        ["angry", "happy", "neutral"],
        [],
    )
    chance = dataset["results"]["chance"]
    assert (chance["uar"], chance["accuracy"], chance["macro_f1"]) == (
        "0.333333",
        "0.333333",
        "0.331738",
    )
    assert chance["per_class"] == _per_class(
        ("angry", 8, "0.333333", "0.400000", "0.363636"),
        ("happy", 6, "0.333333", "0.300000", "0.315789"),
        ("neutral", 6, "0.333333", "0.300000", "0.315789"),
    )
    assert (chance["n_rows"], chance["flags"]) == (20, [])
    for key in ("confusion", "ece", "ece_bins", "n_failed", "coverage", "mean_out_of_set_mass"):
        assert chance[key] is None, key
    assert chance["intervals"] == {"ece": None, "macro_f1": None, "uar": None}

    majority: Any = dataset["results"]["majority"]
    assert (majority["uar"], majority["macro_f1"], majority["accuracy"]) == (
        "0.333333",
        "0.190476",
        "0.400000",
    )
    assert (majority["ece"], majority["coverage"], majority["n_failed"]) == (
        "0.600000",
        "1.000000",
        0,
    )
    assert majority["confusion"]["rows"] == [
        {"counts": [8, 0, 0, 0], "label": "angry"},
        {"counts": [6, 0, 0, 0], "label": "happy"},
        {"counts": [6, 0, 0, 0], "label": "neutral"},
    ]
    assert majority["per_class"] == _per_class(
        ("angry", 8, "1.000000", "0.400000", "0.571429"),
        ("happy", 6, "0.000000", "0.000000", "0.000000"),
        ("neutral", 6, "0.000000", "0.000000", "0.000000"),
    )
    assert majority["ece_bins"] == _bins((10, 20, "0.400000", "1.000000"))
    assert majority["flags"] == ["majority_from_test"]


def _speaker_counts() -> dict[str, dict[str, tuple[int, int]]]:
    """Per speaker, per true label: (correct, total) from 12.1."""
    counts: dict[str, dict[str, tuple[int, int]]] = {s: {} for s in toy.SPEAKERS}
    for sample_id, speaker, true, _ in toy.ROWS:
        correct, total = counts[speaker].get(true, (0, 0))
        hit = sample_id in toy.PREDICTED and toy.PREDICTED[sample_id][0] == true
        counts[speaker][true] = (correct + hit, total + 1)
    return counts


def test_the_toy_uar_interval_is_drawn_from_the_toy_seed() -> None:
    """An independent 8.3: the generator seeded with ``s_toy``, speaker units in group
    order, the UAR of each resample in draw order, and the linear percentile."""
    counts = _speaker_counts()
    draws = np.random.Generator(np.random.PCG64(toy.SEED)).integers(
        0, 4, size=(10_000, 4), dtype=np.int64
    )
    memo: dict[tuple[int, ...], Fraction] = {}
    values = []
    for draw in draws:
        drawn = tuple(sorted(int(i) for i in draw))
        if drawn not in memo:
            recalls = []
            for label in toy.LABELS:
                correct = sum(counts[toy.SPEAKERS[i]].get(label, (0, 0))[0] for i in drawn)
                total = sum(counts[toy.SPEAKERS[i]].get(label, (0, 0))[1] for i in drawn)
                if total:
                    recalls.append(Fraction(correct, total))
            memo[drawn] = sum(recalls, Fraction(0)) / len(recalls)
        values.append(memo[drawn])
    inputs = _inputs()
    _, resampled = uar_resamples(
        inputs.bundle, "toy", inputs.archives["model"], list(toy.LABELS), list(toy.LABELS)
    )
    assert resampled == tuple(values)
    values.sort()
    expected = {
        "lower": format_decimal(linear_percentile(values, Fraction(1, 40))),
        "upper": format_decimal(linear_percentile(values, Fraction(39, 40))),
    }
    report = _report(inputs)
    for key in ("model", "fast@16k", "fast@native"):
        assert _toy_result(report, key)["intervals"]["uar"] == expected, key
    assert _toy_result(report, "majority")["intervals"]["uar"] == {
        "lower": "0.333333",
        "upper": "0.333333",
    }


def test_a_language_averages_its_required_datasets_and_acceptance_reads_them() -> None:
    report = _report(_inputs("en"))
    en, es = report["languages"]
    assert (en["language"], en["required_datasets"], en["chance"], en["flags"]) == (
        "en",
        ["toy"],
        "0.333333",
        [],
    )
    model = en["results"]["model"]
    dataset = _toy_result(report, "model")
    assert {k: model[k] for k in ("uar", "macro_f1", "ece", "coverage", "intervals")} == {
        k: dataset[k] for k in ("uar", "macro_f1", "ece", "coverage", "intervals")
    }
    assert (model["n_rows"], model["n_failed"], model["flags"]) == (20, 1, [])
    assert sorted(en["results"]) == ["fast@16k", "fast@native", "majority", "model"]
    assert (es["required_datasets"], es["chance"], es["flags"]) == ([], None, [])
    assert all(
        result
        == {
            "coverage": None,
            "ece": None,
            "flags": [],
            "intervals": {"ece": None, "macro_f1": None, "uar": None},
            "macro_f1": None,
            "n_failed": None,
            "n_rows": None,
            "uar": None,
        }
        for result in es["results"].values()
    )

    acceptance = report["acceptance"]
    assert (
        acceptance["selection_plan_sha256"],
        acceptance["comparator_frozen"],
        acceptance["label_set_is_reference"],
        acceptance["accepted"],
    ) == (None, False, False, False)
    assert acceptance["portuguese_own_recordings"] == {"status": None, "turns": None}
    accepted_en, accepted_es = acceptance["languages"]
    assert (accepted_en["uar"], accepted_en["chance"], accepted_en["ece"]) == (
        "0.694444",
        "0.333333",
        "0.052632",
    )
    assert (accepted_en["n_failed"], accepted_en["own_recordings_turns"]) == (1, None)
    assert accepted_en["conditions"] == {
        "ece": True,
        "no_failed_rows": False,
        "own_recordings": False,
        "uar_vs_chance": True,
        "uar_vs_comparator": False,
    }
    assert (
        accepted_es["uar"],
        accepted_es["comparator_uar"],
        accepted_es["comparator_datasets"],
    ) == (
        None,
        None,
        [],
    )
    assert not any(accepted_es["conditions"].values())


def test_a_plan_and_own_recordings_enter_acceptance() -> None:
    plan = json.loads((EXAMPLES / "selection-plan.valid.json").read_bytes())
    own: OwnRecordings = {
        "languages": [
            {"language": "en", "status": "recorded", "turns": 120},
            {"language": "es", "status": "not_recorded", "turns": 300},
            {"language": "pt", "status": "not_recorded", "turns": None},
        ],
        "schema": "ser.bench.own-recordings/v1",
    }
    acceptance = _report(_inputs("en", comparator_rows=_raised_rows(), plan=plan, own=own))[
        "acceptance"
    ]
    assert (acceptance["selection_plan_sha256"], acceptance["comparator_frozen"]) == (
        "9" * 64,
        True,
    )
    assert acceptance["portuguese_own_recordings"] == {"status": "not_recorded", "turns": None}
    en, es = acceptance["languages"]
    assert (en["comparator_uar"], en["own_recordings_turns"]) == ("0.000000", 120)
    assert en["conditions"]["uar_vs_comparator"] and en["conditions"]["own_recordings"]
    assert es["own_recordings_turns"] is None
    assert acceptance["accepted"] is False


def test_the_comparator_is_scored_on_the_models_labels_and_rescored_on_the_reference() -> None:
    """``fast@16k`` on the model's ``K = {angry, happy}`` in the dataset results, and on
    ``K*_toy = {angry, happy, neutral}`` for U11 only."""
    report = _report(_inputs("en", model_labels=("angry", "happy")))
    model = _toy_result(report, "model")
    assert (model["scored_labels"], model["rows_label_not_in_model"], model["uar"]) == (
        ["angry", "happy"],
        6,
        format_decimal(Fraction(17, 24)),
    )
    for key in ("fast@16k", "fast@native"):
        fast = _toy_result(report, key)
        assert (fast["scored_labels"], fast["uar"]) == (["angry", "happy"], "0.770833"), key
    assert _toy_result(report, "chance")["uar"] == "0.500000"
    en = report["acceptance"]["languages"][0]
    assert en["comparator_datasets"] == [
        {"dataset": "toy", "scored_labels": ["angry", "happy", "neutral"], "uar": "0.694444"}
    ]
    assert (en["comparator_uar"], en["uar"], en["chance"]) == (
        "0.694444",
        format_decimal(Fraction(17, 24)),
        "0.500000",
    )


def test_each_flag_lands_on_its_own_results() -> None:
    model = ProvenanceAssessment("declared", frozenset({"toy"}), frozenset(), frozenset())
    comparator = ProvenanceAssessment("unknown", frozenset(), frozenset({"toy"}), frozenset())
    report = _report(_inputs("en", model_assessment=model, comparator_assessment=comparator))
    flags = {key: result["flags"] for key, result in report["datasets"][0]["results"].items()}
    assert flags == {
        "chance": [],
        "fast@16k": ["provenance_unknown", "separation_unverified"],
        "fast@native": ["provenance_unknown", "separation_unverified"],
        "majority": ["majority_from_test"],
        "model": ["provenance_declared", "test_overlap"],
    }
    assert report["datasets"][0]["flags"] == ["underpowered"]
    assert report["acceptance"]["languages"][0]["model_flags_on_required"] == ["test_overlap"]
    assert report["languages"][0]["required_datasets"] == ["toy"]
    assert (report["model"]["provenance"], report["comparator"]["provenance"]) == (
        "declared",
        "unknown",
    )


def test_a_model_with_one_scored_label_is_flagged_on_its_own_result_only() -> None:
    report = _report(_inputs(model_labels=("angry",)))
    results = report["datasets"][0]["results"]
    assert results["model"]["scored_labels"] == ["angry"]
    assert "degenerate_label_set" in results["model"]["flags"]
    assert all("degenerate_label_set" not in results[k]["flags"] for k in results if k != "model")
    assert "degenerate_label_set" not in report["datasets"][0]["flags"]


def test_configurations_record_their_archives_rates_and_revisions() -> None:
    fallback: CodeVersion = {**_runs.CODE, "commit": "f" * 40}
    report = _report(_inputs(native_code=fallback))
    assert [c["id"] for c in report["configurations"]] == list(CONFIGURATIONS)
    fields = {
        c["id"]: (
            c["input_rate"],
            c["sample_rates_fed_hz"],
            c["code_revision"],
            c["flags"],
            c["predictions_sha256"],
        )
        for c in report["configurations"]
    }
    assert fields == {
        "model": ("16k", [16_000], _runs.CODE["commit"], [], "1" * 64),
        "fast@16k": ("16k", [16_000], _runs.CODE["commit"], [], "2" * 64),
        "fast@native": (
            "native",
            [16_000, NATIVE_RATE],
            "f" * 40,
            ["confounded_code_revision"],
            "3" * 64,
        ),
    }
    assert report["code"] == _runs.CODE
    assert (report["audit"], report["replay_manifest_sha256"]) == (
        {"result": "PASS", "text": render_audit(_audit())},
        "6" * 64,
    )


def test_the_same_inputs_serialise_to_the_same_canonical_bytes() -> None:
    first = serialise_report(build_report(_inputs("en"), "6" * 64))
    second = serialise_report(build_report(_inputs("en"), "6" * 64))
    assert first == second
    assert first == synth.dumps_document(json.loads(first))


def _run_inputs(bundle: synth.WrittenBundle, run_dir: Path) -> ScoringInputs:
    """``ScoringInputs`` of an archived run, read without the archive parser."""
    loaded = load_bundle(bundle.root)
    archives = {}
    digests = {}
    for configuration, name in PREDICTIONS_FILES.items():
        data = (run_dir / name).read_bytes()
        header, *rows = (json.loads(line) for line in data.splitlines())
        archives[configuration] = PredictionsArchive(header, tuple(rows))
        digests[configuration] = synth.sha256_hex(data)
    model = load_model_card(
        run_dir / "inputs/model-card.json", inventory_path=run_dir / "inputs/model-inventory.jsonl"
    )
    comparator = load_model_card(
        run_dir / "inputs/comparator-card.json",
        inventory_path=run_dir / "inputs/comparator-inventory.jsonl",
    )
    return ScoringInputs(
        bundle=loaded,
        audit=replace(_audit(), bundle_id=loaded.manifest["bundle_id"]),
        model=model,
        model_assessment=DECLARED,
        comparator=comparator,
        comparator_assessment=DECLARED,
        archives=cast(Any, archives),
        archive_sha256=cast(Any, digests),
        selection_plan=None,
        selection_plan_sha256=None,
        selection_plan_ref=None,
        own_recordings=None,
        own_recordings_sha256=None,
        code=_runs.CODE,
    )


def test_the_replay_manifest_binds_every_input_of_the_run(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    run_dir = tmp_path / "run"
    _runs.write_run_dir(bundle, run_dir, inventories=True, attempt="ab" * 16)
    manifest = build_replay_manifest(
        _run_inputs(bundle, run_dir),
        attempt="ab" * 16,
        platform=_runs.PLATFORM,
        scoring_code_sha256=_runs.scoring_code_sha256(),
    )
    validate("ser.bench.replay-manifest/v1", manifest)
    assert synth.dumps_document(manifest) == (run_dir / "replay.json").read_bytes()


def test_a_scored_dataset_reports_every_label_without_a_test_row(tmp_path: Path) -> None:
    bundle = synth.write_bundle(synth.clean_spec(), tmp_path / "bundle")
    run_dir = tmp_path / "run"
    _runs.write_run_dir(bundle, run_dir, inventories=True)
    report = _report(_run_inputs(bundle, run_dir))
    test_labels = {(r.dataset, r.label or "") for r in _runs.scored_rows(bundle)}
    for dataset in report["datasets"]:
        present = sorted(label for (d, label) in test_labels if d == dataset["id"])
        missing = sorted(set(synth.SYNTH_LABELS) - set(present))
        assert dataset["labels_without_test_rows"] == missing, dataset["id"]
        assert dataset["results"]["model"]["scored_labels"] == present, dataset["id"]


def test_resampled_values_equal_the_reference_definition() -> None:
    """``report._resampled`` against ``bootstrap.resample_values`` with ``compute_metrics``
    on units whose confidences have unrelated large denominators, as real archives do."""
    rng = np.random.default_rng(3)
    labels = ("angry", "happy", "neutral")
    units = []
    for _ in range(7):
        rows = []
        for _ in range(int(rng.integers(1, 4))):
            true = labels[int(rng.integers(0, 3))]
            if rng.random() < 0.2:
                rows.append(RowScore(true, None, None, None))
                continue
            vector = {
                k: repr(float(v)) for k, v in zip(labels, rng.dirichlet([1, 1, 1]), strict=True)
            }
            rows.append(score_row(true, _scored_row(vector), labels, labels))
        units.append(tally(rows, labels))
    indices = draw_indices("synth-resampled", len(units), resamples=300)
    weights = np.zeros((len(indices), len(units)), dtype=np.int64)
    for b, draw in enumerate(indices):
        for i in draw:
            weights[b, i] += 1
    samples = report_module._resampled(units, weights, labels, calibration=True)

    def reference(name: str) -> tuple[Fraction | None, ...]:
        def statistic(counts: Tally) -> Fraction | None:
            metrics = compute_metrics(counts, labels)
            return None if metrics is None else cast(Fraction | None, getattr(metrics, name))

        return resample_values(units, indices, statistic)

    actual = _sample_fractions(samples)
    assert actual == (reference("uar"), reference("macro_f1"), reference("ece"))
    assert any(v is not None and v.denominator > 2**64 for v in actual[2])


def _scored_row(probabilities: dict[str, str]) -> PredictionRow:
    return PredictionRow(
        dataset="synth-resampled",
        sample_id="synth-resampled:x.wav",
        outcome="returned",
        status="ok",
        error=None,
        probabilities=probabilities,
    )


def _fraction_resamples(
    units: Sequence[Tally], weights: np.ndarray[Any, np.dtype[np.int64]], labels: Sequence[str]
) -> tuple[tuple[Fraction | None, ...], ...]:
    """The original common-denominator ECE formula, reduced on every draw."""
    denominator = lcm(*(c.denominator for unit in units for c in unit.bin_confidence.values()))
    values: list[tuple[Fraction | None, Fraction | None, Fraction | None]] = []
    for draw in weights:
        counts = Tally.combine(zip(units, map(int, draw), strict=True))
        metrics = compute_metrics(counts, labels)
        if metrics is None:
            values.append((None, None, None))
            continue
        gap = sum(
            abs(
                counts.bin_correct.get(m, 0) * denominator
                - int(counts.bin_confidence.get(m, Fraction(0)) * denominator)
            )
            for m in range(1, 11)
        )
        ece = Fraction(gap, counts.n_valid * denominator) if counts.n_valid else None
        values.append((metrics.uar, metrics.macro_f1, ece))
    return tuple(zip(*values, strict=True))


def _sample_fractions(values: report_module._Values) -> tuple[tuple[Fraction | None, ...], ...]:
    def column(samples: report_module._Samples, scale: int = 1) -> tuple[Fraction | None, ...]:
        return tuple(None if v is None else Fraction(v[0], v[1] * scale) for v in samples)

    calibration = values.ece
    assert calibration is not None
    ece = tuple(calibration.exact(i) for i in range(len(values.uar)))
    return column(values.uar), column(values.macro_f1), column(ece, calibration.scale)


@pytest.mark.parametrize("seed", range(12))
def test_resampled_intervals_match_fraction_oracle(seed: int) -> None:
    rng = np.random.default_rng(seed)
    labels = ("angry", "happy", "neutral")
    zero = Fraction(0)
    names = ("uar", "macro_f1", "ece")

    def random_row() -> RowScore:
        true = str(rng.choice(labels))
        if rng.random() < 0.25:
            return RowScore(true, None, None, None)
        confidence = Fraction(int(rng.integers(10**16)), 10**16 + int(rng.integers(10**15)))
        return RowScore(true, str(rng.choice(labels)), confidence, zero)

    resamples = []
    scores = []
    references = []
    for n_units in (3, 9):
        rows_by_unit = [
            [random_row() for _ in range(int(rng.integers(1, 6)))] for _ in range(n_units)
        ]
        units = [tally(rows, labels) for rows in rows_by_unit]
        indices = draw_indices("fraction-oracle", len(units), resamples=37)
        weights = np.stack([np.bincount(draw, minlength=len(units)) for draw in indices])
        metrics = compute_metrics(tally((r for rows in rows_by_unit for r in rows), labels), labels)
        assert metrics is not None
        samples = report_module._resampled(units, weights, labels, calibration=True)
        score = report_module._Scored(metrics, samples)
        expected = _fraction_resamples(units, weights, labels)
        assert _sample_fractions(samples) == expected
        expected_bounds = [interval(column) for column in expected]
        assert [
            report_module._metric_interval([samples], name) for name in names
        ] == expected_bounds
        actual, undefined = report_module._intervals(score)
        assert actual == _rendered_intervals(names, expected_bounds)
        assert undefined == any(
            bounds is None and getattr(metrics, name) is not None
            for name, bounds in zip(names, expected_bounds, strict=True)
        )
        resamples.append(samples)
        scores.append(score)
        references.append(expected)

    expected_means = [
        interval(report_module.mean_per_resample(columns))
        for columns in zip(*references, strict=True)
    ]
    assert [report_module._metric_interval(resamples, name) for name in names] == expected_means
    language = report_module._language_result(scores, ())
    assert language["intervals"] == _rendered_intervals(names, expected_means)


def _rendered_intervals(
    names: Sequence[str], bounds: Sequence[tuple[Fraction, Fraction] | None]
) -> dict[str, dict[str, str] | None]:
    return {
        name: (
            None
            if pair is None
            else {"lower": format_decimal(pair[0]), "upper": format_decimal(pair[1])}
        )
        for name, pair in zip(names, bounds, strict=True)
    }


def test_calibration_orders_overlapping_bounds_exactly() -> None:
    labels = ("angry", "happy")
    scale = 10**30
    units = [
        tally([RowScore("angry", "angry", Fraction(scale // 2 + i, scale), Fraction(0))], labels)
        for i in (2, 0, 3, 1, 1)
    ]
    weights = np.eye(len(units), dtype=np.int64) * len(units)
    values = report_module._resampled(units, weights, labels, calibration=True)
    calibration = values.ece
    assert calibration is not None
    assert max(calibration.lower) <= min(calibration.upper)
    expected = _fraction_resamples(units, weights, labels)[2]
    assert report_module._metric_interval([values], "ece") == interval(expected)


def test_calibration_refuses_row_counts_its_integer_bounds_cannot_hold() -> None:
    labels = ("angry", "happy")
    unit = tally([RowScore("angry", "angry", Fraction(1, 2), Fraction(0))], labels)
    rows = 1 << 61
    huge = replace(unit, n_valid=rows)
    weights = np.ones((1, 1), dtype=np.int64)
    n_valid = np.array([rows], dtype=np.int64)
    with pytest.raises(OverflowError, match="2\\*\\*61"):
        report_module._calibration([huge], weights, n_valid)
    below = replace(unit, n_valid=rows - 1)
    assert report_module._calibration([below], weights, n_valid - 1) is not None


@pytest.mark.parametrize("denominator", [11, 10**30 + 7])
def test_resampling_does_not_construct_fractions(denominator: int) -> None:
    labels = ("angry", "happy")
    units = [
        tally(
            [RowScore("angry", "angry", Fraction(denominator // 2, denominator), Fraction(0))],
            labels,
        ),
        tally([RowScore("happy", "angry", Fraction(5, 7), Fraction(0))] * 2, labels),
    ]
    weights = np.array([[2, 0], [1, 1], [0, 2]], dtype=np.int64)
    with patch.object(report_module, "Fraction", wraps=Fraction) as fractions:
        values = report_module._resampled(units, weights, labels, calibration=True)
        assert fractions.call_count == 0
        for name in ("uar", "macro_f1", "ece"):
            assert report_module._metric_interval([values], name) is not None
    assert fractions.call_count == 6


@pytest.mark.parametrize(
    ("counted", "expected"),
    [(False, []), (True, ["provenance_declared"])],
    ids=["declared-not-counted", "declared-counted"],
)
def test_declared_provenance_counts_as_a_model_flag_only_when_switched_on(
    monkeypatch: pytest.MonkeyPatch, counted: bool, expected: list[str]
) -> None:
    monkeypatch.setattr(report_module, "DECLARED_PROVENANCE_IS_A_MODEL_FLAG", counted)
    report = _report(_inputs("en"))
    assert report["datasets"][0]["results"]["model"]["flags"] == ["provenance_declared"]
    en = report["acceptance"]["languages"][0]
    assert en["model_flags_on_required"] == expected


def test_majority_on_a_train_dev_test_dataset_reads_only_its_train_rows() -> None:
    """Protocol 9: the test-partition oracle is for test-only datasets. Here no train row
    is in ``K = {angry, happy}``, so both counts are zero and the tie goes to ``angry``."""
    inputs = _inputs()
    bundle = inputs.bundle
    kept = {"toy-s1-01", "toy-s1-03", "toy-s2-03"}
    test = [e for e in bundle.split_ledger if e["sample_id"] in kept]
    train = cast(
        SplitLedgerEntry,
        {
            **test[0],
            "label": "neutral",
            "reason": "assigned",
            "sample_id": "toy-s9-01",
            "split": "train",
        },
    )
    manifest = cast(Any, {**bundle.manifest})
    manifest["datasets"] = [{**bundle.manifest["datasets"][0], "role": "train_dev_test"}]
    bundle = replace(
        bundle,
        manifest=manifest,
        rows=tuple(r for r in bundle.rows if r["sample_id"] in kept),
        split_ledger=(*test, train),
    )
    archives = {
        c: replace(a, rows=tuple(r for r in a.rows if r["sample_id"] in kept))
        for c, a in inputs.archives.items()
    }
    narrowed = replace(inputs, bundle=bundle, archives=cast(Any, archives))
    majority = _report(narrowed)["datasets"][0]["results"]["majority"]
    assert (majority["scored_labels"], majority["accuracy"], majority["flags"]) == (
        ["angry", "happy"],
        "0.333333",
        [],
    )


def test_a_configuration_records_only_the_rates_its_rows_were_fed() -> None:
    inputs = _inputs()
    empty = {
        c: replace(a, header={**a.header, "rows": 0}, rows=()) for c, a in inputs.archives.items()
    }
    report = _report(replace(inputs, archives=cast(Any, empty)))
    assert [c["sample_rates_fed_hz"] for c in report["configurations"]] == [[], [], []]


def test_the_report_example_holds_the_toys_reference_labels() -> None:
    example = json.loads((EXAMPLES / "report.valid.json").read_bytes())
    [toy_entry] = example["datasets"]
    [built] = _report(_inputs())["datasets"]
    assert toy_entry["reference_labels"] == built["reference_labels"] == list(toy.LABELS)
