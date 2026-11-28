"""Resampling units and dataset flags, including a test-only dataset without speaker identity."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from tests.suites.unit.bench import _synthetic_bundle as synth
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.aggregate import (
    dataset_flags,
    language_interval_block,
    mean_or_none,
    required_datasets,
    resampling_unit,
    resampling_units,
)
from ser._internal.bench.bundle import load_bundle


@PENDING
def test_rows_without_speaker_identity_resample_one_row_per_unit(tmp_path: Path) -> None:
    bundle = load_bundle(synth.write_bundle(synth.no_speaker_spec(), tmp_path / "b").root)
    assert resampling_unit(bundle, "synth-gamma") == "row"
    assert resampling_units(bundle, "synth-gamma") == tuple(
        (f"synth-gamma:c/{k:04d}.wav",) for k in range(1, 5)
    )
    assert resampling_unit(bundle, "synth-alpha") == "speaker_group"


@PENDING
def test_dataset_flags_and_required_datasets(tmp_path: Path) -> None:
    bundle = load_bundle(synth.write_bundle(synth.no_speaker_spec(), tmp_path / "b").root)
    flags = dataset_flags(bundle, frozenset())
    assert flags["synth-gamma"] == ("ci_utterance_unit", "underpowered")
    assert flags["synth-alpha"] == ("underpowered",)
    assert required_datasets(bundle, "es", flags) == ("synth-gamma",)
    assert required_datasets(bundle, "en", flags) == ("synth-alpha",)
    flagged = dataset_flags(bundle, frozenset({"synth-gamma"}))
    assert "source_in_training" in flagged["synth-gamma"]
    assert required_datasets(bundle, "es", flagged) == ()


@PENDING
def test_mixed_units_block_a_language_interval(tmp_path: Path) -> None:
    spec = synth.no_speaker_spec()
    spec.datasets = [synth.ALPHA, synth.GAMMA, synth.BETA]
    spec.rows += synth.clean_spec().rows[10:]
    bundle = load_bundle(synth.write_bundle(spec, tmp_path / "b").root)
    assert language_interval_block(bundle, ("synth-beta", "synth-gamma")) == "ci_mixed_units"
    assert language_interval_block(bundle, ("synth-beta",)) is None


@PENDING
def test_mean_of_an_empty_or_null_cohort_is_null() -> None:
    assert mean_or_none([]) is None
    assert mean_or_none([Fraction(1, 2), None]) is None
    assert mean_or_none([Fraction(1, 2), Fraction(1, 4)]) == Fraction(3, 8)
