"""Builds ``report.json`` (``ser.bench.report/v1``) from archived observations only.

Pure: every input is bytes or a parsed object already checked. The same inputs give the
same bytes, so a replay of a run's ``inputs/`` and ``predictions/`` reproduces it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cmp_to_key
from math import lcm
from typing import Final, Literal, cast

import numpy as np
from numpy.typing import NDArray

from ser._internal.bench import canonical_json
from ser._internal.bench.aggregate import (
    dataset_flags,
    language_interval_block,
    mean_or_none,
    reference_labels,
    required_datasets,
    resampling_unit,
    resampling_units,
)
from ser._internal.bench.audit import AuditResult, render_audit
from ser._internal.bench.baselines import chance_values, majority_label, majority_rows
from ser._internal.bench.bootstrap import DESCRIPTIVE_LEVELS, draw_indices, linear_percentile
from ser._internal.bench.bundle import LoadedBundle, row_for, scored_entries
from ser._internal.bench.contracts import (
    BENCHMARK_LANGUAGES,
    BOOTSTRAP_RESAMPLES,
    CONFIGURATIONS,
    NO_PREDICTION,
    PREDICTIONS_FILES,
    REFERENCE_LABEL_SET_ID,
    REFERENCE_LABELS,
    SCHEMA_REPLAY_MANIFEST,
    SCHEMA_REPORT,
    SPLIT_SEED,
    TARGET_SAMPLE_RATE_HZ,
    AcceptanceLanguage,
    BoundFile,
    Codec,
    CodeVersion,
    ComparatorDataset,
    Configuration,
    DatasetResult,
    DatasetRole,
    Interval,
    Intervals,
    LanguageFlag,
    LanguageResult,
    ModelIdentityRef,
    OwnRecordings,
    OwnRecordingsStatus,
    PerClass,
    ReplayManifest,
    Report,
    ReportConfiguration,
    ReportDataset,
    ReportLanguage,
    ReportModel,
    ResultFlag,
    SelectionPlan,
    SelectionPlanRef,
)
from ser._internal.bench.decision import (
    LanguageValues,
    acceptance_language,
    portuguese_recorded,
    portuguese_status,
)
from ser._internal.bench.errors import AuditFailedError
from ser._internal.bench.predictions import PredictionsArchive
from ser._internal.bench.provenance import LoadedModelCard, ProvenanceAssessment
from ser._internal.bench.scoring import (
    DatasetMetrics,
    PerClassValues,
    RowScore,
    Tally,
    compute_metrics,
    score_row,
    scored_labels,
    tally,
)

_LANGUAGE_RESULTS: Final = ("model", "fast@16k", "fast@native", "majority")
_DESCRIPTIVE_MODEL_FLAGS: Final[frozenset[ResultFlag]] = frozenset(
    {
        "degenerate_label_set",
        "overlap_unverified",
        "provenance_unknown",
        "separation_unverified",
        "test_overlap",
    }
)
"""The model flags of protocol sections 1 and 4.3: a result carrying one is descriptive."""
DECLARED_PROVENANCE_IS_A_MODEL_FLAG: Final = False
"""Whether ``provenance_declared`` counts in ``model_flags_on_required`` and so makes a
candidate ineligible; off until the lead decides otherwise."""
_METRICS: Final = ("uar", "macro_f1", "ece")
_BINS: Final = range(1, 11)
_ECE_SCALE: Final = 1 << 48
_MAX_RESAMPLE_ROWS: Final = 1 << 61

type _Ratio = tuple[int, int]
type _Samples = tuple[_Ratio | None, ...]


@dataclass(frozen=True, slots=True)
class _Calibration:
    """Integer bounds at _ECE_SCALE and exact ratios with their common scale factored out."""

    lower: NDArray[np.int64]
    upper: NDArray[np.int64]
    defined: bool
    exact: Callable[[int], _Ratio | None]
    scale: int


@dataclass(frozen=True, slots=True)
class _Values:
    """Each metric's values across the paired resamples."""

    uar: _Samples
    macro_f1: _Samples
    ece: _Calibration | None


@dataclass(frozen=True, slots=True)
class ScoringInputs:
    """Everything a report depends on; nothing else is read."""

    bundle: LoadedBundle
    audit: AuditResult
    model: LoadedModelCard
    model_assessment: ProvenanceAssessment
    comparator: LoadedModelCard
    comparator_assessment: ProvenanceAssessment
    archives: Mapping[Configuration, PredictionsArchive]
    archive_sha256: Mapping[Configuration, str]
    selection_plan: SelectionPlan | None
    selection_plan_sha256: str | None
    selection_plan_ref: SelectionPlanRef | None
    """The designated plan commit and path the plan was read from (decision 10)."""
    own_recordings: OwnRecordings | None
    own_recordings_sha256: str | None
    """SHA-256 of ``inputs/own-recordings.json``, which ``replay.json`` binds."""
    code: CodeVersion


@dataclass(frozen=True, slots=True)
class _Scored:
    """One result on one dataset: exact point values and the value of each resample."""

    metrics: DatasetMetrics | None
    values: _Values | None


@dataclass(frozen=True, slots=True)
class _Dataset:
    """What every result of one dataset shares: its rows, the model's ``K`` and the draws."""

    id: str
    truth: Mapping[str, str]
    """True label of every scored test row, by ``sample_id``."""
    scored: tuple[str, ...]
    units: tuple[tuple[str, ...], ...]
    weights: NDArray[np.int64] | None
    """Multiplicity of each unit in each resample; ``None`` without units."""


def model_identity(card: LoadedModelCard) -> ModelIdentityRef:
    """The ``model`` of an archive header observed with ``card``."""
    described = card.card
    return {
        "artifact_sha256": described["artifact"]["sha256"],
        "model_id": described["model_id"],
        "label_set_id": described["label_set"]["id"],
        "public_label_set_id": described["label_set"]["public_id"],
        "labels": list(described["label_set"]["labels"]),
        "profile": described["artifact"]["profile"],
    }


def archive_model(card: LoadedModelCard) -> ModelIdentityRef:
    """The ``model`` of an archive header: ``model_identity`` plus, when the run read
    one, the ``training_rows_sha256`` of the artifact the card pins."""
    identity = model_identity(card)
    if card.artifact_training_rows_sha256 is not None:
        identity["training_rows_sha256"] = card.artifact_training_rows_sha256
    return identity


def _decimal(value: Fraction | None) -> str | None:
    return None if value is None else canonical_json.format_decimal(value)


def _weights(dataset: str, n_units: int) -> NDArray[np.int64] | None:
    if not n_units:
        return None
    indices = draw_indices(dataset, n_units, resamples=BOOTSTRAP_RESAMPLES)
    offsets = indices + n_units * np.arange(len(indices), dtype=np.int64)[:, None]
    counts = np.bincount(offsets.ravel(), minlength=len(indices) * n_units)
    return counts.reshape(len(indices), n_units).astype(np.int64)


def _calibration(
    units: Sequence[Tally], weights: NDArray[np.int64], n_valid: NDArray[np.int64]
) -> _Calibration:
    """Bound each draw's ECE and keep its exact integer gap available on demand."""
    bins: list[list[tuple[int, int, int]]] = []
    for m in _BINS:
        terms = []
        for i, unit in enumerate(units):
            confidence = unit.bin_confidence.get(m)
            den = 1 if confidence is None else confidence.denominator
            num = unit.bin_correct.get(m, 0) * den
            if confidence is not None:
                num -= confidence.numerator
            if num:
                terms.append((i, num, den))
        bins.append(terms)
    denominators = [lcm(*(d for _, _, d in terms)) for terms in bins]
    common = lcm(*denominators)

    # The sum of absolute bin gaps is at most the row count. A rounded bin
    # contributes less than one additional unit of error per copy in the draw.
    max_rows = len(units) * max(unit.n_valid for unit in units)
    if max_rows >= _MAX_RESAMPLE_ROWS:
        raise OverflowError(
            "Calibration resampling keeps its bounds in 64-bit integers and supports fewer "
            f"than 2**61 valid rows per resample; got up to {max_rows}."
        )
    limit = min(_ECE_SCALE, 1 << max(0, 60 - max_rows.bit_length()))
    scale = common if common <= limit else limit
    rounded = np.zeros((len(units), len(bins) + 1), dtype=np.int64)
    for j, terms in enumerate(bins):
        for i, num, den in terms:
            value, remainder = divmod(num * scale, den)
            rounded[i, j] = value
            rounded[i, -1] += bool(remainder)
    sums = weights @ rounded
    gaps = np.abs(sums[:, :-1]).sum(axis=1)
    divisor = np.maximum(n_valid, 1)
    defined = bool(np.all(n_valid > 0))

    if scale == common:
        scaled = [
            divmod(int(gap) * _ECE_SCALE, int(n) * scale)
            for gap, n in zip(gaps, divisor, strict=True)
        ]
        lower = np.array([q for q, _ in scaled], dtype=np.int64)
        upper = np.array([q + bool(r) for q, r in scaled], dtype=np.int64)

        def exact_small(index: int) -> _Ratio | None:
            n = int(n_valid[index])
            return (int(gaps[index]), n) if n else None

        return _Calibration(lower, upper, defined, exact_small, common)

    error = sums[:, -1]
    stride = _ECE_SCALE // scale
    lower = (np.maximum(gaps - error, 0) // divisor) * stride
    upper = np.minimum(((gaps + error + divisor - 1) // divisor) * stride, _ECE_SCALE)

    @cache
    def exact_bins() -> list[tuple[list[tuple[int, int]], int]]:
        return [
            ([(i, num * (den // d)) for i, num, d in terms], common // den)
            for terms, den in zip(bins, denominators, strict=True)
            if terms
        ]

    @cache
    def exact(index: int) -> _Ratio | None:
        n = int(n_valid[index])
        if not n:
            return None
        draw = weights[index].tolist()
        gap = sum(
            abs(sum(num * draw[i] for i, num in terms if draw[i])) * multiplier
            for terms, multiplier in exact_bins()
        )
        return gap, n

    return _Calibration(lower, upper, defined, exact, common)


def _rates(confusion: Sequence[Sequence[int]]) -> tuple[_Ratio | None, _Ratio | None]:
    """Exact UAR and macro-F1 as integer ratios, excluding labels without support."""
    recalls: list[tuple[int, int]] = []
    f1s: list[tuple[int, int]] = []
    for i, counts in enumerate(confusion):
        support = sum(counts)
        if support:
            predicted = sum(r[i] for r in confusion)
            recalls.append((counts[i], support))
            f1s.append((2 * counts[i], support + predicted))
    if not recalls:
        return None, None
    k = len(recalls)
    recall_base = lcm(*(d for _, d in recalls))
    f1_base = lcm(*(d for _, d in f1s))
    uar = (sum(n * (recall_base // d) for n, d in recalls), recall_base * k)
    macro_f1 = (sum(n * (f1_base // d) for n, d in f1s), f1_base * k)
    return uar, macro_f1


def _resampled(
    unit_tallies: Sequence[Tally],
    weights: NDArray[np.int64],
    scored: Sequence[str],
    *,
    calibration: bool,
) -> _Values:
    """Protocol 8.3: sum each resample's units and retain the exact metric ratios."""
    columns = (*scored, NO_PREDICTION)
    pairs = [(a, b) for a in scored for b in columns]
    counts = np.array(
        [[t.confusion.get(p, 0) for p in pairs] + [t.n_valid] for t in unit_tallies],
        dtype=np.int64,
    )
    summed = weights @ counts
    ece = _calibration(unit_tallies, weights, summed[:, -1].copy()) if calibration else None
    width = len(columns)
    memo: dict[bytes, tuple[_Ratio | None, _Ratio | None]] = {}
    recalls = []
    f1s = []
    for row in summed:
        key = row[:-1].tobytes()
        if key not in memo:
            confusion = [
                [int(c) for c in row[i * width : (i + 1) * width]] for i in range(len(scored))
            ]
            memo[key] = _rates(confusion)
        uar, macro_f1 = memo[key]
        recalls.append(uar)
        f1s.append(macro_f1)
    return _Values(tuple(recalls), tuple(f1s), ece)


def _score(
    dataset: _Dataset,
    rows: Mapping[str, RowScore],
    scored: Sequence[str],
    *,
    resample: bool = True,
    calibration: bool = True,
) -> _Scored:
    """Point values over ``rows`` and, with ``resample``, their bootstrap over the
    dataset's units (ECE's only with ``calibration``)."""
    metrics = compute_metrics(tally(rows.values(), scored), scored)
    if metrics is None or dataset.weights is None or not resample:
        return _Scored(metrics, None)
    unit_tallies = [tally((rows[s] for s in unit if s in rows), scored) for unit in dataset.units]
    values = _resampled(unit_tallies, dataset.weights, scored, calibration=calibration)
    return _Scored(metrics, values)


def _observed(
    dataset: _Dataset,
    archive: PredictionsArchive,
    labels: Sequence[str],
    scored: Sequence[str],
    *,
    resample: bool = True,
    calibration: bool = True,
) -> _Scored:
    """A configuration's archive on ``dataset``, scored on ``scored`` (protocol 4.3)."""
    keep = set(scored)
    rows = {
        row["sample_id"]: score_row(dataset.truth[row["sample_id"]], row, labels, scored)
        for row in archive.rows
        if row["dataset"] == dataset.id and dataset.truth.get(row["sample_id"]) in keep
    }
    if not keep:
        return _Scored(None, None)
    return _score(dataset, rows, scored, resample=resample, calibration=calibration)


def _state(
    bundle: LoadedBundle, dataset_id: str, truth: Mapping[str, str], scored: Sequence[str]
) -> _Dataset:
    units = resampling_units(bundle, dataset_id)
    return _Dataset(dataset_id, truth, tuple(scored), units, _weights(dataset_id, len(units)))


def _truth(bundle: LoadedBundle, dataset_id: str) -> dict[str, str]:
    return {e["sample_id"]: cast(str, e["label"]) for e in scored_entries(bundle, dataset_id)}


def uar_resamples(
    bundle: LoadedBundle,
    dataset_id: str,
    archive: PredictionsArchive,
    labels: Sequence[str],
    scored: Sequence[str],
) -> tuple[Fraction | None, tuple[Fraction | None, ...] | None]:
    """UAR of ``archive`` (observed with ``labels``) on ``dataset_id`` scored on
    ``scored``, and its value on each resample of protocol 8.3; ``None`` when ``N = 0``."""
    state = _state(bundle, dataset_id, _truth(bundle, dataset_id), scored)
    result = _observed(state, archive, labels, scored, calibration=False)
    if result.metrics is None:
        return None, None
    if result.values is None:
        return result.metrics.uar, None
    return result.metrics.uar, tuple(
        None if ratio is None else Fraction(*ratio) for ratio in result.values.uar
    )


def _majority(bundle: LoadedBundle, dataset: _Dataset, role: DatasetRole) -> tuple[_Scored, bool]:
    """Protocol 9: the label of ``K`` with most rows in the train partition, or in the
    test partition for a test-only dataset (the second value, ``majority_from_test``);
    ties, zero counts included, go to the first label in code-point order."""
    scored = dataset.scored
    if not scored:
        return _Scored(None, None), False
    from_test = role == "test_only"
    counts: dict[str, int] = {}
    if from_test:
        for label in dataset.truth.values():
            if label in scored:
                counts[label] = counts.get(label, 0) + 1
    else:
        for entry in bundle.split_ledger:
            train = entry["label"]
            if entry["dataset"] == dataset.id and entry["split"] == "train" and train in scored:
                counts[train] = counts.get(train, 0) + 1
    label = majority_label(counts, scored)
    rows = {
        sample_id: majority_rows([true], label)[0]
        for sample_id, true in dataset.truth.items()
        if true in scored
    }
    return _score(dataset, rows, scored), from_test


def percentile_interval(
    values: Sequence[Fraction | None], levels: tuple[Fraction, Fraction] = DESCRIPTIVE_LEVELS
) -> tuple[Fraction, Fraction] | None:
    """``bootstrap.interval``, sorting only the distinct values, each by its correctly
    rounded ``float`` first and exactly only where two floats tie."""
    counts = Counter(values)
    if not values or None in counts:
        return None
    distinct = sorted(cast(list[Fraction], list(counts)), key=lambda v: (float(v), v))
    ordered = [v for v in distinct for _ in range(counts[v])]
    return linear_percentile(ordered, levels[0]), linear_percentile(ordered, levels[1])


def mean_per_resample(columns: Sequence[Sequence[Fraction | None]]) -> tuple[Fraction | None, ...]:
    """Per resample, the mean of the datasets' values (protocol 8.4, 10.2)."""
    memo: dict[tuple[Fraction | None, ...], Fraction | None] = {}
    means = []
    for per_b in zip(*columns, strict=True):
        if per_b not in memo:
            memo[per_b] = mean_or_none(per_b)
        means.append(memo[per_b])
    return tuple(means)


def _compare_ratios(a: _Ratio, b: _Ratio) -> int:
    left, right = a[0] * b[1], b[0] * a[1]
    return (left > right) - (left < right)


def _ratio_interval(
    count: int, at_rank: Callable[[int], _Ratio], scale: int = 1
) -> tuple[Fraction, Fraction]:
    def percentile(q: Fraction) -> Fraction:
        width = q.denominator
        index, offset = divmod(q.numerator * (count - 1), width)
        num, den = at_rank(index)
        if not offset:
            return Fraction(num, den * scale)
        high_num, high_den = at_rank(index + 1)
        return Fraction(
            num * high_den * (width - offset) + high_num * den * offset,
            width * den * high_den * scale,
        )

    return percentile(DESCRIPTIVE_LEVELS[0]), percentile(DESCRIPTIVE_LEVELS[1])


def _sample_interval(samples: _Samples) -> tuple[Fraction, Fraction] | None:
    if not samples or None in samples:
        return None
    counts = Counter(cast(tuple[_Ratio, ...], samples))
    ordered = [
        ratio
        for ratio in sorted(counts, key=cmp_to_key(_compare_ratios))
        for _ in range(counts[ratio])
    ]
    return _ratio_interval(len(ordered), ordered.__getitem__)


def _mean_ratios(ratios: Sequence[_Ratio], multipliers: Sequence[int]) -> _Ratio:
    denominator = lcm(*(d for _, d in ratios))
    numerator = sum(
        n * (denominator // d) * factor for (n, d), factor in zip(ratios, multipliers, strict=True)
    )
    return numerator, denominator * len(ratios)


def _calibration_interval(columns: Sequence[_Calibration]) -> tuple[Fraction, Fraction] | None:
    if not columns or not len(columns[0].lower) or any(not c.defined for c in columns):
        return None
    # The sum of the bounds orders the paired dataset means on a common scale.
    dtype = np.int64 if len(columns) * _ECE_SCALE < 2**63 else object
    lower = np.sum([c.lower for c in columns], axis=0, dtype=dtype)
    upper = np.sum([c.upper for c in columns], axis=0, dtype=dtype)
    ordered_lower, ordered_upper = np.sort(lower), np.sort(upper)
    scale = lcm(*(column.scale for column in columns))
    multipliers = [scale // column.scale for column in columns]

    @cache
    def exact(index: int) -> _Ratio:
        ratios = [column.exact(index) for column in columns]
        return _mean_ratios(cast(list[_Ratio], ratios), multipliers)

    def at_rank(rank: int) -> _Ratio:
        # The kth ordered bounds enclose the kth exact value. Only draws
        # overlapping that range can occupy the requested rank.
        below = upper < ordered_lower[rank]
        candidates = np.flatnonzero(~below & (lower <= ordered_upper[rank]))
        ordered = sorted((exact(int(i)) for i in candidates), key=cmp_to_key(_compare_ratios))
        return ordered[rank - int(np.count_nonzero(below))]

    return _ratio_interval(len(lower), at_rank, scale)


def _metric_interval(columns: Sequence[_Values], name: str) -> tuple[Fraction, Fraction] | None:
    if name == "ece":
        calibrations = [column.ece for column in columns if column.ece is not None]
        return _calibration_interval(calibrations) if len(calibrations) == len(columns) else None
    samples = [column.uar if name == "uar" else column.macro_f1 for column in columns]
    if len(samples) == 1:
        return _sample_interval(samples[0])
    multipliers = [1] * len(samples)
    means = tuple(
        None if None in draw else _mean_ratios(cast(tuple[_Ratio, ...], draw), multipliers)
        for draw in zip(*samples, strict=True)
    )
    return _sample_interval(means)


def _bounds(bounds: tuple[Fraction, Fraction]) -> Interval:
    return {
        "lower": canonical_json.format_decimal(bounds[0]),
        "upper": canonical_json.format_decimal(bounds[1]),
    }


def _intervals(scored: _Scored) -> tuple[Intervals, bool]:
    """The three intervals, and whether one whose point value exists is undefined."""
    result: dict[str, Interval | None] = {}
    undefined = False
    metrics = scored.metrics
    for name in _METRICS:
        point = None if metrics is None else getattr(metrics, name)
        bounds = None
        if point is not None and scored.values is not None:
            bounds = _metric_interval([scored.values], name)
            undefined |= bounds is None
        result[name] = None if bounds is None else _bounds(bounds)
    return Intervals(uar=result["uar"], macro_f1=result["macro_f1"], ece=result["ece"]), undefined


def _per_class(values: Sequence[PerClassValues]) -> list[PerClass]:
    return [
        {
            "label": c.label,
            "support": c.support,
            "recall": canonical_json.format_decimal(c.recall),
            "precision": canonical_json.format_decimal(c.precision),
            "f1": canonical_json.format_decimal(c.f1),
        }
        for c in values
    ]


def _result(
    dataset: _Dataset, scored: _Scored, flags: Sequence[ResultFlag], rows_not_in_model: int
) -> DatasetResult:
    intervals, undefined = _intervals(scored)
    all_flags: set[ResultFlag] = set(flags)
    if undefined:
        all_flags.add("ci_undefined")
    metrics = scored.metrics
    labels = list(dataset.scored)
    if metrics is None:
        return {
            "scored_labels": labels,
            "rows_label_not_in_model": rows_not_in_model,
            "n_rows": 0,
            "n_failed": 0,
            "coverage": None,
            "mean_out_of_set_mass": None,
            "uar": None,
            "macro_f1": None,
            "accuracy": None,
            "ece": None,
            "per_class": [],
            "confusion": None,
            "ece_bins": None,
            "intervals": intervals,
            "flags": sorted(all_flags),
        }
    return {
        "scored_labels": labels,
        "rows_label_not_in_model": rows_not_in_model,
        "n_rows": metrics.n_rows,
        "n_failed": metrics.n_failed,
        "coverage": _decimal(metrics.coverage),
        "mean_out_of_set_mass": _decimal(metrics.mean_out_of_set_mass),
        "uar": _decimal(metrics.uar),
        "macro_f1": _decimal(metrics.macro_f1),
        "accuracy": _decimal(metrics.accuracy),
        "ece": _decimal(metrics.ece),
        "per_class": _per_class(metrics.per_class),
        "confusion": {
            "columns": [*labels, NO_PREDICTION],
            "rows": [
                {"label": label, "counts": list(counts)}
                for label, counts in zip(labels, metrics.confusion, strict=True)
            ],
        },
        "ece_bins": [
            {
                "bin": b.bin,
                "lower": canonical_json.format_decimal(Fraction(b.bin - 1, 10)),
                "upper": canonical_json.format_decimal(Fraction(b.bin, 10)),
                "count": b.count,
                "accuracy": _decimal(b.accuracy),
                "confidence": _decimal(b.confidence),
            }
            for b in metrics.bins
        ],
        "intervals": intervals,
        "flags": sorted(all_flags),
    }


def _chance(dataset: _Dataset, rows_not_in_model: int) -> DatasetResult:
    supports = {label: 0 for label in dataset.scored}
    for label in dataset.truth.values():
        if label in supports:
            supports[label] += 1
    n_rows = sum(supports.values())
    values = chance_values(supports, dataset.scored) if n_rows else None
    return {
        "scored_labels": list(dataset.scored),
        "rows_label_not_in_model": rows_not_in_model,
        "n_rows": n_rows,
        "n_failed": None,
        "coverage": None,
        "mean_out_of_set_mass": None,
        "uar": None if values is None else _decimal(values.uar),
        "macro_f1": None if values is None else _decimal(values.macro_f1),
        "accuracy": None if values is None else _decimal(values.accuracy),
        "ece": None,
        "per_class": [] if values is None else _per_class(values.per_class),
        "confusion": None,
        "ece_bins": None,
        "intervals": {"uar": None, "macro_f1": None, "ece": None},
        "flags": [],
    }


def _language_result(scored: Sequence[_Scored], block: Sequence[LanguageFlag]) -> LanguageResult:
    """Protocol 8.4 over ``D_ℓ``: means of the dataset values, summed counts, and the
    interval of the per-resample means; a ``block`` flag nulls every interval."""
    metrics = [s.metrics for s in scored]
    flags: set[LanguageFlag] = set(block)
    points: dict[str, Fraction | None] = {}
    intervals: dict[str, Interval | None] = {}
    for name in _METRICS:
        point = mean_or_none([None if m is None else getattr(m, name) for m in metrics])
        points[name] = point
        bounds = None
        if point is not None and not block:
            columns = [s.values for s in scored if s.values is not None]
            if len(columns) == len(scored):
                bounds = _metric_interval(columns, name)
            if bounds is None:
                flags.add("ci_undefined")
        intervals[name] = None if bounds is None else _bounds(bounds)
    known = [m for m in metrics if m is not None]
    coverage = None
    if metrics and len(known) == len(metrics):
        valid = sum(m.n_rows - m.n_failed for m in known)
        coverage = Fraction(valid, sum(m.n_rows for m in known))
    return {
        "uar": _decimal(points["uar"]),
        "macro_f1": _decimal(points["macro_f1"]),
        "ece": _decimal(points["ece"]),
        "n_rows": sum(0 if m is None else m.n_rows for m in metrics) if metrics else None,
        "n_failed": sum(0 if m is None else m.n_failed for m in metrics) if metrics else None,
        "coverage": _decimal(coverage),
        "intervals": Intervals(
            uar=intervals["uar"], macro_f1=intervals["macro_f1"], ece=intervals["ece"]
        ),
        "flags": sorted(flags),
    }


def _report_model(card: LoadedModelCard, assessment: ProvenanceAssessment) -> ReportModel:
    result: ReportModel = {
        **model_identity(card),
        "provenance": assessment.level,
        "distribution": card.card["distribution"],
        "card_sha256": card.card_sha256,
        "training_inventory_sha256": card.inventory_sha256,
    }
    if assessment.qualifier is not None:
        result["provenance_qualifier"] = assessment.qualifier
    if assessment.reason is not None:
        result["provenance_reason"] = assessment.reason
    if assessment.test_overlap_rows:
        result["provenance_test_overlap_rows"] = assessment.test_overlap_rows
    return result


def _rates_fed(inputs: ScoringInputs, configuration: Configuration) -> list[int]:
    """The rates the archive's rows were fed: 16 kHz, or each row's native rate."""
    rows = inputs.archives[configuration].rows
    if configuration != "fast@native":
        return [TARGET_SAMPLE_RATE_HZ] if rows else []
    rates = {
        row_for(inputs.bundle, row["dataset"], row["sample_id"])["native_sample_rate_hz"]
        for row in rows
    }
    return sorted(rate for rate in rates if rate is not None)


def _configuration(inputs: ScoringInputs, configuration: Configuration) -> ReportConfiguration:
    header = inputs.archives[configuration].header
    native = configuration == "fast@native"
    return {
        "id": configuration,
        "artifact_sha256": header["model"]["artifact_sha256"],
        "input_rate": header["input_rate"],
        "call": header["call"],
        "timeout_seconds": header["timeout_seconds"],
        "code_revision": header["code"]["commit"],
        "sample_rates_fed_hz": _rates_fed(inputs, configuration),
        "predictions_sha256": inputs.archive_sha256[configuration],
        "flags": ["confounded_code_revision"] if native and header["code"] != inputs.code else [],
    }


def _own_turns(own: OwnRecordings | None, language: str) -> int | None:
    """Turns of the ``recorded`` own-recordings entry of ``language``, else ``None``."""
    for entry in () if own is None else own["languages"]:
        if entry["language"] == language and entry["status"] == "recorded":
            return entry["turns"]
    return None


def build_report(inputs: ScoringInputs, replay_manifest_sha256: str) -> Report:
    """Every value of protocol 8.2, 8.4, 9 and 10.4, as decimal strings and integers.

    ``datasets`` are the bundle's train/dev/test and test-only datasets in code-point
    order; each has results ``model``, ``fast@16k``, ``fast@native``, ``chance`` and
    ``majority``, all on the model's ``K`` (protocol 9: the same test partition and
    scored label set as the model). Separately, for U11, ``fast@16k`` is rescored on
    exactly ``K*_d`` of every ``d ∈ D_ℓ`` (``score_row`` with ``scored = K*_d``) into
    ``acceptance.languages[*].comparator_datasets``; ``comparator_uar`` is their mean.
    Both are reported whether or not a plan is present; only a plan freezes them.
    ``acceptance.accepted`` uses ``decision.portuguese_recorded``, never the ``pt``
    status or turn count.

    Flags: ``model_assessment.result_flags`` go on ``model`` only and
    ``comparator_assessment``'s on ``fast@16k`` and ``fast@native`` only;
    ``degenerate_label_set`` on ``model`` when its ``K`` has at most one label;
    ``majority_from_test`` on ``majority`` for a test-only dataset;
    ``ci_undefined`` on a result whose point value exists and whose interval does not. A
    language's ``ci_mixed_units`` or ``ci_unavailable_shared_groups`` is on the language
    and on each of its results. ``model_flags_on_required`` holds the model's
    descriptive-only flags (protocol 1, 4.3) on ``D_ℓ``, and ``provenance_declared`` too
    when ``DECLARED_PROVENANCE_IS_A_MODEL_FLAG``; any of them makes ``accepted`` false,
    since such a result never enters 10.4. ``own_recordings_turns`` is the
    turn count of a ``recorded`` entry only. With ``N = 0`` a result's ``n_failed`` is 0.

    Arrays are ordered as decision 5 fixes: flags by code point, ``configurations`` as
    ``CONFIGURATIONS``, languages as ``BENCHMARK_LANGUAGES``, datasets and
    ``comparator_datasets`` by id, ``sample_rates_fed_hz`` ascending without duplicates.

    Raises:
        AuditFailedError: ``inputs.audit`` did not pass (protocol 6); nothing is scored.
    """
    audit_result: Literal["PASS", "FAIL"] = "PASS" if inputs.audit.passed else "FAIL"
    if audit_result != "PASS":
        raise AuditFailedError(inputs.audit)
    bundle = inputs.bundle
    manifest = bundle.manifest
    model_labels = inputs.model.card["label_set"]["labels"]
    comparator_labels = inputs.comparator.card["label_set"]["labels"]
    flags = dataset_flags(bundle, inputs.audit.source_in_training)

    datasets: list[ReportDataset] = []
    states: dict[str, _Dataset] = {}
    scores: dict[str, dict[str, _Scored]] = {}
    for entry in sorted(manifest["datasets"], key=lambda item: item["id"]):
        if entry["role"] == "training_only":
            continue
        dataset_id = entry["id"]
        label_set_id = cast(str, entry["label_set_id"])
        dataset_labels = manifest["label_sets"][label_set_id]
        truth = _truth(bundle, dataset_id)
        state = _state(
            bundle, dataset_id, truth, scored_labels(dataset_labels, model_labels, truth.values())
        )
        units = state.units
        states[dataset_id] = state
        rows_not_in_model = sum(label not in state.scored for label in truth.values())
        majority, from_test = _majority(bundle, state, entry["role"])
        scored = {
            "model": _observed(state, inputs.archives["model"], model_labels, state.scored),
            "fast@16k": _observed(
                state, inputs.archives["fast@16k"], comparator_labels, state.scored
            ),
            "fast@native": _observed(
                state, inputs.archives["fast@native"], comparator_labels, state.scored
            ),
            "majority": majority,
        }
        scores[dataset_id] = scored
        model_flags = list(inputs.model_assessment.result_flags(dataset_id))
        if len(state.scored) <= 1:
            model_flags.append("degenerate_label_set")
        comparator_flags = inputs.comparator_assessment.result_flags(dataset_id)
        unit = resampling_unit(bundle, dataset_id)
        datasets.append(
            {
                "id": dataset_id,
                "language": entry["language"],
                "role": entry["role"],
                "label_set_id": label_set_id,
                "flags": list(flags[dataset_id]),
                "resampling_unit": unit,
                "n_units": len(units),
                "n_speakers": len(units) if unit == "speaker_group" else None,
                "reference_labels": list(reference_labels(bundle, dataset_id)),
                "labels_without_test_rows": sorted(set(dataset_labels) - set(truth.values())),
                "results": {
                    "model": _result(state, scored["model"], model_flags, rows_not_in_model),
                    "fast@16k": _result(
                        state, scored["fast@16k"], comparator_flags, rows_not_in_model
                    ),
                    "fast@native": _result(
                        state, scored["fast@native"], comparator_flags, rows_not_in_model
                    ),
                    "chance": _chance(state, rows_not_in_model),
                    "majority": _result(
                        state,
                        majority,
                        ["majority_from_test"] if from_test else [],
                        rows_not_in_model,
                    ),
                },
            }
        )
    by_id = {d["id"]: d for d in datasets}

    languages: list[ReportLanguage] = []
    accepted_languages: list[AcceptanceLanguage] = []
    plan_present = inputs.selection_plan is not None
    for language in BENCHMARK_LANGUAGES:
        required = required_datasets(bundle, language, flags)
        block = language_interval_block(bundle, required) if required else ()
        language_results = {
            key: _language_result([scores[d][key] for d in required], block)
            for key in _LANGUAGE_RESULTS
        }
        chance = mean_or_none(
            [Fraction(1, len(states[d].scored)) if states[d].scored else None for d in required]
        )
        languages.append(
            {
                "language": language,
                "required_datasets": list(required),
                "chance": _decimal(chance),
                "flags": sorted(block),
                "results": language_results,
            }
        )
        comparator_datasets: list[ComparatorDataset] = []
        comparator_values: list[Fraction | None] = []
        for d in required:
            reference = reference_labels(bundle, d)
            rescored = _observed(
                states[d], inputs.archives["fast@16k"], comparator_labels, reference, resample=False
            ).metrics
            uar = None if rescored is None else rescored.uar
            comparator_values.append(uar)
            comparator_datasets.append(
                {"dataset": d, "scored_labels": list(reference), "uar": _decimal(uar)}
            )
        model_metrics = [scores[d]["model"].metrics for d in required]
        values = LanguageValues(
            language=language,
            uar=mean_or_none([None if m is None else m.uar for m in model_metrics]),
            chance=chance,
            comparator_uar=mean_or_none(comparator_values),
            ece=mean_or_none([None if m is None else m.ece for m in model_metrics]),
            n_failed=language_results["model"]["n_failed"],
            own_recordings_turns=_own_turns(inputs.own_recordings, language),
            model_flags_on_required=tuple(
                flag
                for d in required
                for flag in by_id[d]["results"]["model"]["flags"]
                if flag in _DESCRIPTIVE_MODEL_FLAGS
                or (DECLARED_PROVENANCE_IS_A_MODEL_FLAG and flag == "provenance_declared")
            ),
        )
        accepted = acceptance_language(values, plan_present=plan_present)
        accepted["comparator_datasets"] = comparator_datasets
        accepted_languages.append(accepted)

    label_set = inputs.model.card["label_set"]
    label_set_is_reference = label_set["id"] == REFERENCE_LABEL_SET_ID and sorted(
        label_set["labels"]
    ) == list(REFERENCE_LABELS)
    status, turns = portuguese_status(inputs.own_recordings)
    return {
        "schema": SCHEMA_REPORT,
        "protocol": manifest["protocol"],
        "bundle": {
            "id": manifest["bundle_id"],
            "manifest_sha256": bundle.manifest_sha256,
            "split_ledger_sha256": bundle.split_ledger_sha256,
            "identity_ledger_sha256": bundle.identity_ledger_sha256,
            "contracts": manifest["contracts"],
        },
        "code": inputs.code,
        "model": _report_model(inputs.model, inputs.model_assessment),
        "comparator": _report_model(inputs.comparator, inputs.comparator_assessment),
        "configurations": [
            _configuration(inputs, configuration) for configuration in CONFIGURATIONS
        ],
        "audit": {"result": audit_result, "text": render_audit(inputs.audit)},
        "datasets": datasets,
        "languages": languages,
        "acceptance": {
            "selection_plan_sha256": inputs.selection_plan_sha256,
            "comparator_frozen": plan_present,
            "label_set_is_reference": label_set_is_reference,
            "languages": accepted_languages,
            "portuguese_own_recordings": cast(
                OwnRecordingsStatus, {"status": status, "turns": turns}
            ),
            "accepted": label_set_is_reference
            and plan_present
            and all(all(a["conditions"].values()) for a in accepted_languages)
            and not any(a["model_flags_on_required"] for a in accepted_languages)
            and portuguese_recorded(inputs.own_recordings),
        },
        "replay_manifest_sha256": replay_manifest_sha256,
    }


def _codec(codec: Codec) -> Codec:
    return {"name": codec["name"], "version": codec["version"], "components": codec["components"]}


def build_replay_manifest(
    inputs: ScoringInputs, *, attempt: str | None, platform: str, scoring_code_sha256: str
) -> ReplayManifest:
    """Binds every input file of ``inputs`` by name and SHA-256 (``replay.json``), with
    ``selection_plan`` the plan reference ``inputs.selection_plan_ref``.

    ``attempt``, ``platform`` (``sys.platform + "-" + platform.machine()``) and
    ``scoring_code_sha256`` (``replay.scoring_code_sha256()``) are the observing
    process's, passed in so that this stays pure.
    """
    bundle = inputs.bundle
    manifest = bundle.manifest
    bound = {
        "inputs/model-card.json": ("model_card", inputs.model.card_sha256),
        "inputs/comparator-card.json": ("comparator_card", inputs.comparator.card_sha256),
    }
    for role, card in (("model", inputs.model), ("comparator", inputs.comparator)):
        if card.inventory_sha256 is not None:
            bound[f"inputs/{role}-inventory.jsonl"] = (f"{role}_inventory", card.inventory_sha256)
    if inputs.selection_plan_sha256 is not None:
        bound["inputs/selection-plan.json"] = ("selection_plan", inputs.selection_plan_sha256)
    if inputs.own_recordings_sha256 is not None:
        bound["inputs/own-recordings.json"] = ("own_recordings", inputs.own_recordings_sha256)
    for configuration, name in PREDICTIONS_FILES.items():
        bound[name] = ("predictions", inputs.archive_sha256[configuration])
    files: list[BoundFile] = [
        {"name": name, "role": role, "sha256": sha256}
        for name, (role, sha256) in sorted(bound.items())
    ]
    preprocessing = manifest["preprocessing"]
    plan = inputs.selection_plan_ref
    return {
        "schema": SCHEMA_REPLAY_MANIFEST,
        "protocol": manifest["protocol"],
        "bundle": {
            "id": manifest["bundle_id"],
            "manifest_sha256": bundle.manifest_sha256,
            "rows_sha256": manifest["rows_sha256"],
            "split_ledger_sha256": bundle.split_ledger_sha256,
            "identity_ledger_sha256": bundle.identity_ledger_sha256,
            "dataset_cards": dict(bundle.card_sha256),
        },
        "files": files,
        "observation_code": inputs.code,
        "environment": {
            "decoder": _codec(preprocessing["decoder"]),
            "resampler": _codec(preprocessing["resampler"]),
            "platform": platform,
        },
        "split_seed": SPLIT_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "scoring_code_sha256": scoring_code_sha256,
        "selection_plan": (
            None if plan is None else {"commit": plan["commit"], "path": plan["path"]}
        ),
        "attempt": attempt,
    }


def serialise_report(report: Report) -> bytes:
    """``canonical_json.dumps_document(report)``."""
    return canonical_json.dumps_document(report)


__all__ = [
    "ScoringInputs",
    "archive_model",
    "build_replay_manifest",
    "build_report",
    "mean_per_resample",
    "model_identity",
    "percentile_interval",
    "serialise_report",
    "uar_resamples",
]
