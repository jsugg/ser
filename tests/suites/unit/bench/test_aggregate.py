"""Resampling units and dataset flags, including a test-only dataset without speaker identity."""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench.aggregate import (
    dataset_flags,
    language_interval_block,
    mean_or_none,
    required_datasets,
    resampling_unit,
    resampling_units,
)
from ser._internal.bench.bundle import LoadedBundle
from ser._internal.bench.contracts import LanguageFlag, SplitLedgerEntry
from ser._internal.bench.errors import BundleError


def _bundle(spec: synth.BundleSpec, root: Path) -> LoadedBundle:
    files = synth.bundle_files(spec)
    return LoadedBundle(
        root=root,
        manifest=json.loads(files["manifest.json"]),
        manifest_sha256=synth.sha256_hex(files["manifest.json"]),
        rows=tuple(map(json.loads, files["manifest-rows.jsonl"].splitlines())),
        split_ledger=tuple(map(json.loads, files["split-ledger.jsonl"].splitlines())),
        identity_ledger=tuple(map(json.loads, files["identity-ledger.jsonl"].splitlines())),
        cards={},
        card_sha256={},
        split_ledger_sha256=synth.sha256_hex(files["split-ledger.jsonl"]),
        identity_ledger_sha256=synth.sha256_hex(files["identity-ledger.jsonl"]),
        source_listings={},
    )


def test_rows_without_speaker_identity_resample_one_row_per_unit(tmp_path: Path) -> None:
    bundle = _bundle(synth.no_speaker_spec(), tmp_path)
    assert resampling_unit(bundle, "synth-gamma") == "row"
    assert resampling_units(bundle, "synth-gamma") == tuple(
        (f"synth-gamma:c/{k:04d}.wav",) for k in range(1, 5)
    )
    assert resampling_unit(bundle, "synth-alpha") == "speaker_group"


def test_dataset_flags_and_required_datasets(tmp_path: Path) -> None:
    bundle = _bundle(synth.no_speaker_spec(), tmp_path)
    flags = dataset_flags(bundle, frozenset())
    assert flags["synth-gamma"] == ("ci_utterance_unit", "underpowered")
    assert flags["synth-alpha"] == ("underpowered",)
    assert required_datasets(bundle, "es", flags) == ("synth-gamma",)
    assert required_datasets(bundle, "en", flags) == ("synth-alpha",)
    flagged = dataset_flags(bundle, frozenset({"synth-gamma"}))
    assert "source_in_training" in flagged["synth-gamma"]
    assert required_datasets(bundle, "es", flagged) == ()


def test_mixed_units_block_a_language_interval(tmp_path: Path) -> None:
    spec = synth.no_speaker_spec()
    spec.datasets = [synth.ALPHA, synth.GAMMA, synth.BETA]
    spec.rows += synth.clean_spec().rows[10:]
    bundle = _bundle(spec, tmp_path)
    assert language_interval_block(bundle, ("synth-beta", "synth-gamma")) == ("ci_mixed_units",)
    assert language_interval_block(bundle, ("synth-beta",)) == ()


@pytest.mark.parametrize("mixed_units", [False, True], ids=["shared-only", "shared-and-mixed"])
def test_shared_test_group_blocks_independent_bootstraps(tmp_path: Path, mixed_units: bool) -> None:
    spec = synth.no_speaker_spec() if mixed_units else synth.clean_spec()
    spec.datasets = [replace(synth.ALPHA, language="es"), synth.BETA]
    datasets: tuple[str, ...] = ("synth-alpha", "synth-beta")
    expected: tuple[LanguageFlag, ...] = ("ci_unavailable_shared_groups",)
    if mixed_units:
        spec.datasets.append(synth.GAMMA)
        spec.rows += synth.clean_spec().rows[10:]
        datasets += ("synth-gamma",)
        expected = ("ci_mixed_units", *expected)
    bundle = _bundle(spec, tmp_path)
    group = next(
        row["speaker_group"]
        for row in bundle.split_ledger
        if row["dataset"] == "synth-alpha" and row["split"] == "test"
    )
    ledger: list[SplitLedgerEntry] = []
    for row in bundle.split_ledger:
        ledger.append({**row, "speaker_group": group} if row["dataset"] == "synth-beta" else row)
    assert (
        language_interval_block(replace(bundle, split_ledger=tuple(ledger)), datasets) == expected
    )


def test_unresolved_identity_excludes_both_datasets_from_their_cohorts(tmp_path: Path) -> None:
    bundle = _bundle(synth.declared_pair_spec(), tmp_path)
    flags = dataset_flags(bundle, frozenset())
    assert "identity_unresolved" in flags["synth-alpha"]
    assert "identity_unresolved" in flags["synth-beta"]
    assert required_datasets(bundle, "en", flags) == ()
    assert required_datasets(bundle, "es", flags) == ()


def test_mean_of_an_empty_or_null_cohort_is_null() -> None:
    assert mean_or_none([]) is None
    assert mean_or_none([Fraction(1, 2), None]) is None
    assert mean_or_none([Fraction(1, 2), Fraction(1, 4)]) == Fraction(3, 8)


def test_a_speaker_whose_only_label_a_model_lacks_stays_a_unit(tmp_path: Path) -> None:
    bundle = _bundle(synth.unsupported_label_spec(), tmp_path)
    units = resampling_units(bundle, "synth-beta")
    assert len(units) == 3
    assert ("synth-beta:c/clip-1.wav", "synth-beta:c/clip-2.wav") in units


def test_units_hold_test_rows_only_and_excluded_rows_never(tmp_path: Path) -> None:
    bundle = _bundle(synth.no_speaker_with_excluded_row_spec(), tmp_path)
    excluded = next(
        row for row in bundle.split_ledger if row["sample_id"] == synth.UNSCORED_SAMPLE_ID
    )
    assert (excluded["split"], excluded["reason"]) == ("excluded", "label_not_scored")
    units = resampling_units(bundle, "synth-gamma")
    assert units == tuple((f"synth-gamma:c/{k:04d}.wav",) for k in range(1, 5))
    assert (synth.UNSCORED_SAMPLE_ID,) not in units


def test_a_null_label_in_test_units_is_refused_as_test_label_null(tmp_path: Path) -> None:
    bundle = _bundle(synth.no_speaker_with_excluded_row_spec(), tmp_path)
    ledger = list(bundle.split_ledger)
    index = next(i for i, row in enumerate(ledger) if row["sample_id"] == synth.UNSCORED_SAMPLE_ID)
    ledger[index] = {**ledger[index], "split": "test", "reason": "test_only_dataset"}
    with pytest.raises(BundleError, match=r"\Atest_label_null\Z") as error:
        resampling_units(replace(bundle, split_ledger=tuple(ledger)), "synth-gamma")
    assert (error.value.code, error.value.check) == ("bundle_invalid", "L8")


def test_source_nodes_do_not_turn_row_units_into_groups(tmp_path: Path) -> None:
    bundle = _bundle(synth.source_nodes_spec(), tmp_path)
    assert resampling_unit(bundle, "synth-gamma") == "row"
    assert len(resampling_units(bundle, "synth-gamma")) == 4


def test_a_dataset_whose_every_row_is_excluded_is_degenerate_and_not_required(
    tmp_path: Path,
) -> None:
    bundle = _bundle(synth.too_few_groups_spec(), tmp_path)
    flags = dataset_flags(bundle, frozenset())
    assert "degenerate_label_set" in flags["synth-delta"]
    assert resampling_units(bundle, "synth-delta") == ()
    assert required_datasets(bundle, "en", flags) == ("synth-alpha",)
