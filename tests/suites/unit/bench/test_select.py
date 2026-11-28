"""A frozen plan, two candidate runs and confirmatory selection, end to end (protocol 10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.suites.unit.bench import _runs
from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.provenance import load_model_card
from ser._internal.bench.replay import select_candidates
from ser._internal.bench.run import RunRequest, run_benchmark

EXAMPLES = Path(__file__).parent / "fixtures" / "examples"


def _reference_labels(written: synth.WrittenBundle, dataset: str) -> list[str]:
    return sorted(
        {r.label for r in written.rows if r.dataset == dataset and r.split == "test" and r.label}
    )


def _setup(tmp_path: Path) -> tuple[synth.WrittenBundle, dict[str, Path], Path, Path, Path]:
    written = synth.write_bundle(synth.three_dataset_spec(), tmp_path / "bundle")
    models = tmp_path / "models"
    cards = {
        model_id: _runs.write_model(
            models,
            model_id,
            label_set_id="ser-8-v1",
            labels=synth.REFERENCE_LABELS,
            inventory=_runs.separating_inventory(written),
            stages=_runs.SEPARATING_STAGES,
        )
        for model_id in ("synth-cand-a", "synth-cand-b")
    }
    comparator = _runs.write_model(models, "synth-fast", profile="fast")
    loaded = {model_id: load_model_card(path) for model_id, path in cards.items()}
    shas = sorted(card.card["artifact"]["sha256"] for card in loaded.values())
    cost: dict[str, Any] = {
        "candidates": [
            {
                "artifact_sha256": sha,
                "model_file_bytes": 1000,
                "p95_seconds_per_audio_second": "0.041000",
                "peak_memory_bytes": 200 if sha == shas[0] else 100,
            }
            for sha in shas
        ],
        "machine_class": "x86_64-2-threads",
        "schema": "ser.bench.cost-evidence/v1",
    }
    cost_path = tmp_path / "cost.json"
    cost_path.write_bytes(synth.dumps_document(cost))
    comparator_card = load_model_card(comparator)
    plan = {
        "bundle": {
            "id": written.manifest["bundle_id"],
            "manifest_sha256": written.manifest_sha256,
            "split_ledger_sha256": written.split_ledger_sha256,
        },
        "candidates": [
            {
                "artifact_sha256": card.card["artifact"]["sha256"],
                "card_sha256": card.card_sha256,
                "label_set_id": "ser-8-v1",
                "provenance": "declared",
            }
            for card in sorted(loaded.values(), key=lambda c: c.card["artifact"]["sha256"])
        ],
        "comparator": {
            "artifact_sha256": comparator_card.card["artifact"]["sha256"],
            "call": synth.CALL,
            "card_sha256": comparator_card.card_sha256,
            "code_revision": _runs.CODE["commit"],
            "timeout_seconds": 120,
        },
        "cost_evidence_sha256": synth.sha256_hex(cost_path.read_bytes()),
        "familywise": {"candidate_pairs": 1, "m": 3, "required_contrasts": 3},
        "languages": [
            {
                "language": "en",
                "required_datasets": ["synth-alpha"],
                "scored_labels": {"synth-alpha": _reference_labels(written, "synth-alpha")},
            },
            {
                "language": "es",
                "required_datasets": ["synth-beta", "synth-gamma"],
                "scored_labels": {
                    d: _reference_labels(written, d) for d in ("synth-beta", "synth-gamma")
                },
            },
        ],
        "protocol": synth.PROTOCOL,
        "schema": "ser.bench.selection-plan/v1",
        "thresholds": json.loads((EXAMPLES / "selection-plan.valid.json").read_bytes())[
            "thresholds"
        ],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_bytes(synth.dumps_document(plan))
    own = tmp_path / "own.json"
    own.write_bytes(
        synth.dumps_document(
            {
                "languages": [
                    {"language": "en", "status": "recorded", "turns": 100},
                    {"language": "es", "status": "recorded", "turns": 100},
                    {"language": "pt", "status": "recorded", "turns": 12},
                ],
                "schema": "ser.bench.own-recordings/v1",
            }
        )
    )
    runs = {}
    truth = {r.sample_id: r.label for r in written.rows if r.label is not None}
    for model_id, card in cards.items():
        out = tmp_path / "runs" / model_id
        run_benchmark(
            RunRequest(
                bundle=written.root,
                model=card,
                comparator=comparator,
                out=out,
                selection_plan=plan_path,
                own_recordings=own,
            ),
            observer_factory=_runs.RecordingFactory(respond=_runs.perfect(truth)),
            code_version_provider=lambda: _runs.CODE,
        )
        runs[loaded[model_id].card["artifact"]["sha256"]] = out
    return written, runs, plan_path, cost_path, own


@PENDING
def test_two_tied_candidates_are_ordered_by_cost(tmp_path: Path) -> None:
    written, runs, plan, cost, _ = _setup(tmp_path)
    a, b = sorted(runs)
    for run in runs.values():
        report = json.loads((run / "report.json").read_bytes())
        assert report["acceptance"]["accepted"] is True
        assert report["acceptance"]["comparator_frozen"] is True
        assert report["acceptance"]["selection_plan_sha256"] == synth.sha256_hex(plan.read_bytes())
        es = next(x for x in report["languages"] if x["language"] == "es")
        assert es["flags"] == ["ci_mixed_units"]
    digest = select_candidates(written.root, plan, cost, [runs[b], runs[a]], tmp_path / "sel")
    data = (tmp_path / "sel" / "selection.json").read_bytes()
    assert digest == synth.sha256_hex(data)
    selection = json.loads(data)
    assert [c["artifact_sha256"] for c in selection["candidates"]] == [a, b]
    assert [(c["eligible"], c["wins"]) for c in selection["candidates"]] == [(True, 0), (True, 0)]
    assert selection["tail_levels"] == ["1/120", "119/120"]
    [pair] = selection["comparisons"]
    assert (pair["a"], pair["b"], pair["a_beats_b"], pair["b_beats_a"]) == (a, b, False, False)
    assert pair["contrasts"] == [
        {"basis": "language", "id": "en", "lower": "0.000000", "upper": "0.000000"},
        {"basis": "dataset", "id": "synth-beta", "lower": "0.000000", "upper": "0.000000"},
        {"basis": "dataset", "id": "synth-gamma", "lower": "0.000000", "upper": "0.000000"},
    ]
    assert (selection["selected"], selection["tie_break"]) == (b, [b, a])
    assert [f["name"] for f in selection["files"]] == sorted(f["name"] for f in selection["files"])
    assert all(f["name"].split("/")[0] in runs for f in selection["files"])


@PENDING
def test_selection_bytes_do_not_depend_on_the_order_of_runs(tmp_path: Path) -> None:
    written, runs, plan, cost, _ = _setup(tmp_path)
    a, b = sorted(runs)
    select_candidates(written.root, plan, cost, [runs[a], runs[b]], tmp_path / "one")
    select_candidates(written.root, plan, cost, [runs[b], runs[a]], tmp_path / "two")
    assert _runs.tree(tmp_path / "one") == _runs.tree(tmp_path / "two")
