"""Dev partition and paired metrics for head ablations."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ser._internal.bench import scoring
from ser._internal.bench.bootstrap import draw_indices
from ser._internal.bench.canonical_json import JsonValue, format_probability, loads_strict
from ser._internal.bench.contracts import BOOTSTRAP_RESAMPLES, REFERENCE_LABELS

OUTER_SEEDS: Final = (42, 137, 2026)
RISK_COVERAGE_TARGETS: Final = (1.0, 0.8, 0.6)
_NEGATIVE_CLASSES: Final = ("angry", "disgust", "fearful", "sad")
_LABEL_INDEX: Final = {label: i for i, label in enumerate(REFERENCE_LABELS)}
_N_LABELS: Final = len(REFERENCE_LABELS)
_CONFUSION_LABELS: Final = (*REFERENCE_LABELS, "no_prediction")
_PREDICTION_INDEX: Final = {label: i for i, label in enumerate(_CONFUSION_LABELS)}

type _Floats = NDArray[np.float64]
type _ClipKey = tuple[str, str]
type _CorpusPredictions = dict[str, dict[int, dict[_ClipKey, Prediction]]]


@dataclass(frozen=True, slots=True)
class DiagnosticRole:
    name: str
    corpus: str
    negative_recall: bool = False
    regression_alarm: bool = False
    optional: bool = False


@dataclass(frozen=True, slots=True)
class ScoringPlan:
    primary_corpora: tuple[str, ...]
    corpus_labels: dict[str, tuple[str, ...]]
    diagnostics: tuple[DiagnosticRole, ...] = ()
    natural_corpora: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            not self.primary_corpora
            or len(set(self.primary_corpora)) != len(self.primary_corpora)
            or any(not corpus.strip() for corpus in self.primary_corpora)
        ):
            raise ValueError("primary_corpora must contain unique nonempty corpus IDs")
        roles = {role.name for role in self.diagnostics}
        if (
            len(roles) != len(self.diagnostics)
            or "primary" in roles
            or any(not role.name.strip() or not role.corpus.strip() for role in self.diagnostics)
        ):
            raise ValueError("diagnostics must have unique role names and nonempty corpus IDs")

        corpora = (*self.primary_corpora, *(role.corpus for role in self.diagnostics))
        if len(corpora) != len(set(corpora)):
            raise ValueError("a corpus appears in more than one role")
        if len(set(self.natural_corpora)) != len(self.natural_corpora) or any(
            not corpus.strip() for corpus in self.natural_corpora
        ):
            raise ValueError("natural_corpora must contain unique nonempty corpus IDs")
        if unknown_natural := set(self.natural_corpora) - set(corpora):
            raise ValueError(
                f"natural_corpora references unknown corpora {sorted(unknown_natural)}"
            )
        if missing := set(corpora) - self.corpus_labels.keys():
            raise ValueError(f"missing label set for corpora {sorted(missing)}")
        for corpus, labels in self.corpus_labels.items():
            if (
                not corpus.strip()
                or not labels
                or len(set(labels)) != len(labels)
                or not set(labels) <= _LABEL_INDEX.keys()
            ):
                raise ValueError(f"invalid label set for corpus {corpus!r}")


def _string_list(value: JsonValue, field: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of strings")
    strings = []
    for entry in value:
        if not isinstance(entry, str):
            raise ValueError(f"{field} must be a list of strings")
        strings.append(entry)
    return tuple(strings)


def _diagnostic_role(value: JsonValue) -> DiagnosticRole:
    if not isinstance(value, dict):
        raise ValueError("diagnostics must be a list of role objects")
    flags = ("negative_recall", "regression_alarm", "optional")
    if unknown := value.keys() - {"name", "corpus", *flags}:
        raise ValueError(f"unknown diagnostic keys {sorted(unknown)}")
    name, corpus = value.get("name"), value.get("corpus")
    if not isinstance(name, str) or not isinstance(corpus, str):
        raise ValueError("diagnostics require a name and corpus")
    options = {}
    for key in flags:
        flag = value.get(key, False)
        if not isinstance(flag, bool):
            raise ValueError(f"diagnostic {key} must be a boolean")
        options[key] = flag
    return DiagnosticRole(name, corpus, **options)


def parse_scoring_plan(value: JsonValue) -> ScoringPlan:
    if not isinstance(value, dict):
        raise ValueError("the scoring plan must be a JSON object")
    if unknown := value.keys() - {
        "primary_corpora",
        "corpus_labels",
        "diagnostics",
        "natural_corpora",
    }:
        raise ValueError(f"unknown scoring plan keys {sorted(unknown)}")
    labels = value.get("corpus_labels")
    if not isinstance(labels, dict):
        raise ValueError("corpus_labels must be an object mapping corpus IDs to label sets")
    diagnostics = value.get("diagnostics", [])
    if not isinstance(diagnostics, list):
        raise ValueError("diagnostics must be a list of role objects")
    natural_corpora = (
        _string_list(value["natural_corpora"], "natural_corpora")
        if "natural_corpora" in value
        else ()
    )
    return ScoringPlan(
        _string_list(value.get("primary_corpora"), "primary_corpora"),
        {corpus: _string_list(entries, corpus) for corpus, entries in labels.items()},
        tuple(_diagnostic_role(role) for role in diagnostics),
        natural_corpora,
    )


@dataclass(frozen=True, slots=True)
class DevClip:
    """One clip with its corpus-local speaker or podcast group ID."""

    corpus: str
    clip_id: str
    group_id: str

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.corpus, self.clip_id, self.group_id)):
            raise ValueError("corpus, clip_id and group_id must be nonempty")

    @property
    def key(self) -> _ClipKey:
        return self.corpus, self.clip_id


@dataclass(frozen=True, slots=True)
class PartitionCounts:
    dev_fit_groups: int
    dev_fit_clips: int
    dev_select_groups: int
    dev_select_clips: int


@dataclass(frozen=True, slots=True)
class DevPartition:
    dev_fit: tuple[DevClip, ...]
    dev_select: tuple[DevClip, ...]
    counts: dict[str, PartitionCounts]


def partition_dev(clips: Iterable[DevClip]) -> DevPartition:
    """Apply the frozen SHA-256 alternation to clips from the original dev split."""
    by_corpus: dict[str, list[DevClip]] = defaultdict(list)
    seen: set[_ClipKey] = set()
    for clip in clips:
        if clip.key in seen:
            raise ValueError(f"duplicate clip {clip.key!r}")
        seen.add(clip.key)
        by_corpus[clip.corpus].append(clip)
    if not seen:
        raise ValueError("the dev split is empty")

    fit, select, counts = [], [], {}
    for corpus, rows in sorted(by_corpus.items()):
        groups = sorted(
            {row.group_id for row in rows},
            key=lambda group: (
                sha256(f"ablation-dev-split-v1:{corpus}:{group}".encode()).hexdigest(),
                group,
            ),
        )
        fit_groups = set(groups[::2])
        ordered = sorted(rows, key=lambda row: row.clip_id)
        corpus_fit = [row for row in ordered if row.group_id in fit_groups]
        corpus_select = [row for row in ordered if row.group_id not in fit_groups]
        select_groups = {row.group_id for row in corpus_select}
        if not fit_groups.isdisjoint(select_groups):
            raise ValueError(f"{corpus} has groups in both dev partitions")
        fit.extend(corpus_fit)
        select.extend(corpus_select)
        counts[corpus] = PartitionCounts(
            len(fit_groups), len(corpus_fit), len(select_groups), len(corpus_select)
        )
    return DevPartition(tuple(fit), tuple(select), counts)


@dataclass(frozen=True, slots=True)
class Prediction:
    """One outer seed's post-calibration probabilities for a dev-select clip."""

    clip: DevClip
    seed: int
    label: str
    probabilities: Mapping[str, float]
    split: str = "dev-select"


def read_jsonl_rows(path: Path) -> Iterator[dict[str, JsonValue]]:
    with path.open("rb") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = loads_strict(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                yield row
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error


def required_text(row: dict[str, JsonValue], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def parse_clip(row: dict[str, JsonValue]) -> DevClip:
    return DevClip(
        required_text(row, "corpus"), required_text(row, "clip_id"), required_text(row, "group_id")
    )


def read_predictions(path: Path) -> Iterator[Prediction]:
    if path.is_dir():
        for outer_seed in OUTER_SEEDS:
            yield from read_predictions(path / str(outer_seed) / "predictions.jsonl")
        return
    for row in read_jsonl_rows(path):
        seed, values = row.get("seed"), row.get("probabilities")
        if not isinstance(seed, int) or isinstance(seed, bool) or not isinstance(values, dict):
            raise ValueError(f"{path}: seed must be an integer and probabilities a JSON object")
        probabilities = {}
        for label, value in values.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{path}: probabilities must be JSON numbers")
            probabilities[label] = float(value)
        yield Prediction(
            parse_clip(row),
            seed,
            required_text(row, "label"),
            probabilities,
            required_text(row, "split"),
        )


@dataclass(frozen=True, slots=True)
class MetricComparison:
    baseline: float
    candidate: float
    delta: float
    ci95: tuple[float, float]


@dataclass(frozen=True, slots=True)
class ConfusionPair:
    label: str
    predicted: str
    mean_clips: float
    count: int = 0
    rate: float = 0.0


@dataclass(frozen=True, slots=True)
class RiskCoveragePoint:
    coverage: float
    accuracy: float
    uar: float
    threshold: float
    kept_clips: int


@dataclass(frozen=True, slots=True)
class CorpusBreakdown:
    clips: int
    groups: int
    uar: float
    ece: float | None
    recall: dict[str, float]
    top_confusions: tuple[ConfusionPair, ...]
    precision: dict[str, float] = field(default_factory=dict)
    f1: dict[str, float] = field(default_factory=dict)
    risk_coverage: tuple[RiskCoveragePoint, ...] = ()


@dataclass(frozen=True, slots=True)
class Breakdown:
    corpora: dict[str, CorpusBreakdown]
    primary_recall: dict[str, float]
    primary_precision: dict[str, float] = field(default_factory=dict)
    primary_f1: dict[str, float] = field(default_factory=dict)
    primary_risk_coverage: tuple[RiskCoveragePoint, ...] = ()


@dataclass(frozen=True, slots=True)
class ArmComparison:
    metrics: dict[str, MetricComparison]
    breakdown: Breakdown
    promotion_failures: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AblationReport:
    seeds: tuple[int, ...]
    bootstrap_draws: int
    baseline: Breakdown
    arms: dict[str, ArmComparison]
    winner: str | None


def _index_predictions(
    predictions: Iterable[Prediction], name: str, *, split: str = "dev-select"
) -> _CorpusPredictions:
    indexed: _CorpusPredictions = {}
    for row in predictions:
        clip = row.clip
        if row.split != split:
            raise ValueError(f"{name} has a prediction outside {split} for {clip.key!r}")
        if type(row.seed) is not int or row.seed not in OUTER_SEEDS:
            raise ValueError(f"{name} must use outer seeds {OUTER_SEEDS}")
        probabilities = row.probabilities
        if (
            row.label not in _LABEL_INDEX
            or not probabilities.keys() <= _LABEL_INDEX.keys()
            or not all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities.values())
            or abs(math.fsum(probabilities.values()) - 1) > 1e-4
        ):
            raise ValueError(f"{name} has an invalid label or probability vector for {clip.key!r}")
        seed_rows = indexed.setdefault(clip.corpus, {}).setdefault(row.seed, {})
        if clip.key in seed_rows:
            raise ValueError(f"{name} has a duplicate prediction for seed {row.seed}, {clip.key!r}")
        seed_rows[clip.key] = row
    return indexed


def _validate_pairing(
    indexed: _CorpusPredictions, reference: _CorpusPredictions, name: str
) -> None:
    if indexed.keys() != reference.keys():
        raise ValueError(f"{name} and Baseline must have the same dev-select corpora")
    for corpus, by_seed in indexed.items():
        if by_seed.keys() != set(OUTER_SEEDS):
            raise ValueError(f"{name} must provide all three outer seeds for {corpus}")
        expected = reference[corpus][OUTER_SEEDS[0]]
        for seed, rows in by_seed.items():
            if rows.keys() != expected.keys() or any(
                (row.label, row.clip.group_id) != (expected[key].label, expected[key].clip.group_id)
                for key, row in rows.items()
            ):
                raise ValueError(
                    f"{name} seed {seed} does not match Baseline clips, labels and groups for {corpus}"
                )


@dataclass(frozen=True, slots=True)
class _GroupSamples:
    groups: tuple[str, ...]
    weights: _Floats


def _bootstrap_groups(corpus: str, rows: Iterable[Prediction]) -> _GroupSamples:
    groups = tuple(sorted({row.clip.group_id for row in rows}))
    size = len(groups)
    indices = draw_indices(corpus, size, resamples=BOOTSTRAP_RESAMPLES)
    offsets = size * np.arange(BOOTSTRAP_RESAMPLES)[:, None]
    weights = np.bincount((indices + offsets).ravel(), minlength=BOOTSTRAP_RESAMPLES * size)
    return _GroupSamples(groups, weights.reshape(BOOTSTRAP_RESAMPLES, size).astype(np.float64))


@dataclass(frozen=True, slots=True)
class _ScoredClip:
    clip_key: _ClipKey
    true_label: str
    prediction: str | None
    confidence: float


@dataclass(frozen=True, slots=True)
class _CorpusScores:
    point: CorpusBreakdown
    hits: _Floats
    support: _Floats
    predicted: _Floats
    ece: _Floats
    scored_clips: tuple[tuple[_ScoredClip, ...], ...]


def _recall(hits: _Floats, support: _Floats) -> _Floats:
    return np.divide(hits, support, out=np.zeros_like(hits), where=support != 0)


def _precision(hits: _Floats, predicted: _Floats) -> _Floats:
    return np.divide(hits, predicted, out=np.zeros_like(hits), where=predicted != 0)


def _f1(hits: _Floats, support: _Floats, predicted: _Floats) -> _Floats:
    denom = support + predicted
    return np.divide(2.0 * hits, denom, out=np.zeros_like(hits), where=denom != 0)


def _risk_coverage(
    rows_by_seed: Sequence[Sequence[_ScoredClip]],
    targets: tuple[float, ...] = RISK_COVERAGE_TARGETS,
) -> tuple[RiskCoveragePoint, ...]:
    """Compute risk-coverage points across outer seeds sorted by top-1 probability."""
    if not rows_by_seed or not rows_by_seed[0]:
        return ()
    n_clips = len(rows_by_seed[0])
    ordered_by_seed = [
        sorted(seed_rows, key=lambda item: (-item.confidence, item.clip_key))
        for seed_rows in rows_by_seed
    ]
    points: list[RiskCoveragePoint] = []
    for target in targets:
        kept = max(1, min(n_clips, round(target * n_clips)))
        accuracies: list[float] = []
        uars: list[float] = []
        thresholds: list[float] = []
        for ordered in ordered_by_seed:
            selected = ordered[:kept]
            thresholds.append(selected[-1].confidence)
            hits_by_label: dict[str, int] = defaultdict(int)
            support_by_label: dict[str, int] = defaultdict(int)
            correct = 0
            for item in selected:
                support_by_label[item.true_label] += 1
                if item.prediction == item.true_label:
                    hits_by_label[item.true_label] += 1
                    correct += 1
            accuracies.append(correct / kept)
            recalls = [hits_by_label[label] / count for label, count in support_by_label.items()]
            uars.append(sum(recalls) / len(recalls))
        points.append(
            RiskCoveragePoint(
                coverage=kept / n_clips,
                accuracy=float(np.mean(accuracies)),
                uar=float(np.mean(uars)),
                threshold=float(np.mean(thresholds)),
                kept_clips=kept,
            )
        )
    return tuple(points)


def _macro_recall(hits: _Floats, support: _Floats) -> _Floats:
    present = (support != 0).sum(axis=-1)
    return np.divide(
        _recall(hits, support).sum(axis=-1),
        present,
        out=np.full(present.shape, np.nan),
        where=present != 0,
    )


def _score_row(row: Prediction, labels: tuple[str, ...]) -> scoring.RowScore:
    probabilities = {label: format_probability(value) for label, value in row.probabilities.items()}
    return scoring.score_row(
        row.label,
        {
            "dataset": row.clip.corpus,
            "sample_id": row.clip.clip_id,
            "outcome": "returned",
            "status": "ok",
            "error": None,
            "probabilities": probabilities,
        },
        tuple(probabilities),
        labels,
    )


def _score_corpus(
    by_seed: dict[int, dict[_ClipKey, Prediction]], samples: _GroupSamples, labels: tuple[str, ...]
) -> _CorpusScores:
    """Aggregate benchmark tallies over the original clips and paired group draws."""
    n_groups = len(samples.groups)
    confusion = np.zeros((len(OUTER_SEEDS), n_groups, _N_LABELS, len(_CONFUSION_LABELS)))
    bin_gaps = np.zeros((len(OUTER_SEEDS), n_groups, 10))
    valid = np.zeros((len(OUTER_SEEDS), n_groups, 1))
    point_uar, point_ece = [], []
    scored_clips_by_seed: list[tuple[_ScoredClip, ...]] = []
    for i, seed in enumerate(OUTER_SEEDS):
        rows_by_group: dict[str, list[scoring.RowScore]] = defaultdict(list)
        seed_scored: list[_ScoredClip] = []
        for row in by_seed[seed].values():
            if row.label in labels:
                scored_row = _score_row(row, labels)
                rows_by_group[row.clip.group_id].append(scored_row)
                seed_scored.append(
                    _ScoredClip(
                        clip_key=row.clip.key,
                        true_label=row.label,
                        prediction=scored_row.prediction,
                        confidence=(
                            0.0 if scored_row.confidence is None else float(scored_row.confidence)
                        ),
                    )
                )
        scored_clips_by_seed.append(tuple(seed_scored))
        tallies = [scoring.tally(rows_by_group[group], labels) for group in samples.groups]
        point = scoring.compute_metrics(scoring.Tally.combine((t, 1) for t in tallies), labels)
        assert point is not None
        point_uar.append(float(point.uar))
        if point.ece is not None:
            point_ece.append(float(point.ece))
        for group, tally in enumerate(tallies):
            for (label, predicted), count in tally.confusion.items():
                confusion[i, group, _LABEL_INDEX[label], _PREDICTION_INDEX[predicted]] = count
            for index, confidence in tally.bin_confidence.items():
                bin_gaps[i, group, index - 1] = float(tally.bin_correct[index] - confidence)
            valid[i, group, 0] = tally.n_valid

    # Index 0 holds the original sample. Every following row is a paired bootstrap draw.
    weights = np.vstack((np.ones(n_groups), samples.weights))
    hits = weights @ np.diagonal(confusion[..., :_N_LABELS], axis1=-2, axis2=-1).copy()
    support = weights @ confusion.sum(axis=-1)
    predicted = confusion[..., :_N_LABELS].sum(axis=(1, 2))
    valid_counts = (weights @ valid)[..., 0]
    ece = np.divide(
        np.abs(weights @ bin_gaps).sum(axis=-1),
        valid_counts,
        out=np.full(valid_counts.shape, np.nan),
        where=valid_counts != 0,
    )
    total_confusion = confusion.sum(axis=(0, 1))
    mean_confusion = total_confusion / len(OUTER_SEEDS)
    pooled_support = support[:, 0].sum(axis=0)
    mean_recall = _recall(hits[:, 0], support[:, 0]).mean(axis=0)
    mean_precision = _precision(hits[:, 0], predicted).mean(axis=0)
    mean_f1 = _f1(hits[:, 0], support[:, 0], predicted).mean(axis=0)
    top_pairs = sorted(
        (
            ConfusionPair(
                label=label,
                predicted=predicted_label,
                mean_clips=float(mean_confusion[i, j]),
                count=(pair_count := int(round(float(total_confusion[i, j])))),
                rate=pair_count / int(round(float(pooled_support[i]))),
            )
            for i, label in enumerate(REFERENCE_LABELS)
            for j, predicted_label in enumerate(_CONFUSION_LABELS)
            if i != j and total_confusion[i, j] > 0
        ),
        key=lambda pair: (-pair.count, pair.label, pair.predicted),
    )
    scored_clips = tuple(scored_clips_by_seed)
    point_scores = CorpusBreakdown(
        clips=int(support[0, 0].sum()),
        groups=n_groups,
        uar=float(np.mean(point_uar)),
        ece=float(np.mean(point_ece)) if len(point_ece) == len(OUTER_SEEDS) else None,
        recall={
            label: float(mean_recall[i])
            for i, label in enumerate(REFERENCE_LABELS)
            if support[0, 0, i]
        },
        top_confusions=tuple(top_pairs[:5]),
        precision={
            label: float(mean_precision[i])
            for i, label in enumerate(REFERENCE_LABELS)
            if support[0, 0, i]
        },
        f1={
            label: float(mean_f1[i]) for i, label in enumerate(REFERENCE_LABELS) if support[0, 0, i]
        },
        risk_coverage=_risk_coverage(scored_clips),
    )
    return _CorpusScores(point_scores, hits, support, predicted, ece, scored_clips)


def _scorable_rows(
    corpus: str, rows: Iterable[Prediction], corpus_labels: Mapping[str, tuple[str, ...]]
) -> tuple[tuple[str, ...], list[Prediction]]:
    if corpus not in corpus_labels:
        raise ValueError(f"missing label set for corpus {corpus!r}")
    eligible = set(corpus_labels[corpus])
    selected = [row for row in rows if row.label in eligible]
    if not selected:
        raise ValueError(f"{corpus} has no clips in its scoring label set")
    labels = tuple(sorted({row.label for row in selected}))
    return labels, selected


def _score_arm(
    predictions: _CorpusPredictions,
    samples: Mapping[str, _GroupSamples],
    labels: Mapping[str, tuple[str, ...]],
    plan: ScoringPlan,
) -> tuple[Breakdown, dict[str, _Floats]]:
    scores = {
        corpus: _score_corpus(predictions[corpus], sample, labels[corpus])
        for corpus, sample in samples.items()
    }
    primary = [scores[corpus] for corpus in plan.primary_corpora]
    hits = np.sum([score.hits for score in primary], axis=0)
    support = np.sum([score.support for score in primary], axis=0)
    predicted = np.sum([score.predicted for score in primary], axis=0)
    recall = _recall(hits, support)
    precision = _precision(hits[:, 0], predicted).mean(axis=0)
    f1 = _f1(hits[:, 0], support[:, 0], predicted).mean(axis=0)
    worst_recall = np.where(support != 0, recall, np.inf).min(axis=-1).mean(axis=0)
    metrics = {
        "primary.uar": np.mean(
            [_macro_recall(score.hits, score.support) for score in primary], axis=(0, 1)
        ),
        "primary.worst_class_recall": worst_recall,
        "primary.ece": np.mean([score.ece for score in primary], axis=(0, 1)),
    }
    natural = [scores[corpus] for corpus in plan.natural_corpora if corpus in scores]
    if natural:
        metrics["natural_uar"] = np.mean(
            [_macro_recall(score.hits, score.support) for score in natural], axis=(0, 1)
        )
    for role in plan.diagnostics:
        if (score := scores.get(role.corpus)) is None:
            continue
        metrics[f"{role.name}.uar"] = _macro_recall(score.hits, score.support).mean(axis=0)
        if not role.negative_recall:
            continue
        indices = [_LABEL_INDEX[label] for label in _NEGATIVE_CLASSES]
        negative_support = score.support[..., indices]
        if not negative_support[:, 0].any():
            raise ValueError(f"{role.corpus} dev-select has no negative-class clips")
        metrics[f"{role.name}.negative_recall"] = _macro_recall(
            score.hits[..., indices], negative_support
        ).mean(axis=0)
    pooled_primary_clips = tuple(
        tuple(clip for score in primary for clip in score.scored_clips[seed_index])
        for seed_index in range(len(OUTER_SEEDS))
    )
    breakdown = Breakdown(
        corpora={corpus: score.point for corpus, score in scores.items()},
        primary_recall={
            label: float(recall[:, 0, i].mean())
            for i, label in enumerate(REFERENCE_LABELS)
            if support[0, 0, i]
        },
        primary_precision={
            label: float(precision[i])
            for i, label in enumerate(REFERENCE_LABELS)
            if support[0, 0, i]
        },
        primary_f1={
            label: float(f1[i]) for i, label in enumerate(REFERENCE_LABELS) if support[0, 0, i]
        },
        primary_risk_coverage=_risk_coverage(pooled_primary_clips),
    )
    return breakdown, metrics


def _compare(baseline: _Floats, candidate: _Floats) -> MetricComparison:
    if not (np.isfinite(baseline[0]) and np.isfinite(candidate[0])):
        raise ValueError("a comparison metric is undefined on the original clips")
    delta = candidate - baseline
    # A draw without any true negative-class clip has no negative-class recall.
    draws = delta[1:][np.isfinite(delta[1:])]
    if not draws.size:
        raise ValueError("no paired resample has support for the metric")
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return MetricComparison(
        float(baseline[0]), float(candidate[0]), float(delta[0]), (float(lower), float(upper))
    )


def metric_label(key: str) -> str:
    if key == "natural_uar":
        return "Natural UAR"
    role, _, metric = key.rpartition(".")
    label = {
        "uar": "UAR",
        "ece": "ECE",
        "worst_class_recall": "worst-class recall",
        "negative_recall": "negative-class recall",
    }[metric]
    return f"{'Primary' if role == 'primary' else role} {label}"


def promotion_failures(
    metrics: Mapping[str, MetricComparison], diagnostics: tuple[DiagnosticRole, ...] = ()
) -> tuple[str, ...]:
    """Use a CI wholly below zero as evidence of material recall loss."""
    failures = []
    uar = metrics["primary.uar"]
    if uar.ci95[0] <= 0:
        failures.append(
            "Primary UAR improvement is inconclusive"
            if uar.ci95[1] >= 0
            else "Primary UAR regressed"
        )
    if metrics["primary.worst_class_recall"].ci95[1] < 0:
        failures.append("Primary worst-class recall regressed")
    ece = metrics["primary.ece"]
    if ece.candidate > ece.baseline and ece.ci95[0] > 0:
        failures.append("Primary ECE regressed")
    alarm_roles = {role.name for role in diagnostics if role.regression_alarm}
    for key, metric in metrics.items():
        if key.rpartition(".")[0] in alarm_roles and metric.ci95[1] < 0:
            failures.append(f"{metric_label(key)} regression alarm")
    return tuple(failures)


def _select_winner(arms: Mapping[str, ArmComparison]) -> str | None:
    eligible = [name for name, arm in arms.items() if not arm.promotion_failures]
    if not eligible:
        return None
    leader = max(eligible, key=lambda name: arms[name].metrics["primary.uar"].candidate)
    leader_low, leader_high = arms[leader].metrics["primary.uar"].ci95
    tied = [
        name
        for name in eligible
        if arms[name].metrics["primary.uar"].ci95[0] <= leader_high
        and arms[name].metrics["primary.uar"].ci95[1] >= leader_low
    ]
    keys = [
        key
        for key in arms[leader].metrics
        if key != "natural_uar" and key.rpartition(".")[0] != "primary"
    ]
    keys.append("primary.uar")
    return max(tied, key=lambda name: tuple(arms[name].metrics[key].candidate for key in keys))


def compare_arms(
    baseline: Iterable[Prediction],
    candidates: Mapping[str, Iterable[Prediction]],
    *,
    plan: ScoringPlan,
) -> AblationReport:
    """Compare matched post-calibration dev-select observations by outer seed and clip.

    Bootstrap draws are paired across arms and seeds and stratified by corpus. UAR and
    ECE give each primary corpus equal weight. Worst-class recall takes the minimum
    over present classes after pooling their clip counts across primary corpora.
    Each metric is computed for each seed before averaging. Positive deltas always
    mean the candidate's metric is larger.
    """
    if not candidates or any(
        not name.strip() or name.casefold() == "baseline" for name in candidates
    ):
        raise ValueError("provide named candidate arms distinct from Baseline")
    reference = _index_predictions(baseline, "Baseline")
    missing = set(plan.primary_corpora) - reference.keys()
    if missing:
        raise ValueError(f"Baseline is missing primary corpora {sorted(missing)}")
    missing_diagnostics = {
        role.corpus for role in plan.diagnostics if not role.optional
    } - reference.keys()
    if missing_diagnostics:
        raise ValueError(
            f"Baseline is missing required diagnostic corpora {sorted(missing_diagnostics)}"
        )
    unknown = reference.keys() - {
        *plan.primary_corpora,
        *(role.corpus for role in plan.diagnostics),
    }
    if unknown:
        raise ValueError(f"Baseline has unexpected corpora {sorted(unknown)}")
    _validate_pairing(reference, reference, "Baseline")
    samples, labels = {}, {}
    for corpus, by_seed in sorted(reference.items()):
        labels[corpus], rows = _scorable_rows(
            corpus, by_seed[OUTER_SEEDS[0]].values(), plan.corpus_labels
        )
        samples[corpus] = _bootstrap_groups(corpus, rows)
    baseline_breakdown, baseline_scores = _score_arm(reference, samples, labels, plan)
    arms = {}
    for name, predictions in sorted(candidates.items()):
        indexed = _index_predictions(predictions, name)
        _validate_pairing(indexed, reference, name)
        breakdown, scores = _score_arm(indexed, samples, labels, plan)
        metrics = {key: _compare(baseline_scores[key], score) for key, score in scores.items()}
        arms[name] = ArmComparison(
            metrics, breakdown, promotion_failures(metrics, plan.diagnostics)
        )
    return AblationReport(
        OUTER_SEEDS, BOOTSTRAP_RESAMPLES, baseline_breakdown, arms, _select_winner(arms)
    )


def _md_cell(value: str) -> str:
    return value.replace("|", r"\|").replace("\n", " ").replace("\r", " ")


def format_confusion_diagnostics_markdown(
    report: AblationReport, *, corpus_aliases: Mapping[str, str] | None = None
) -> str:
    """Render compact per-arm, per-corpus class recall and top-5 confusion pairs."""
    aliases = corpus_aliases or {}
    labels = tuple(
        label
        for label in REFERENCE_LABELS
        if any(label in breakdown.recall for breakdown in report.baseline.corpora.values())
    )
    header = ["Arm", "Corpus", *labels, "Top confusions (`true -> pred: count, rate`)"]
    align = ["---", "---", *("---:" for _ in labels), "---"]
    lines = [
        "### Per-Class Recall & Top Confusions",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ]
    arm_breakdowns: list[tuple[str, Breakdown]] = [
        ("Baseline", report.baseline),
        *((name, arm.breakdown) for name, arm in report.arms.items()),
    ]
    for corpus in report.baseline.corpora:
        display_corpus = aliases.get(corpus, corpus)
        for arm_name, breakdown in arm_breakdowns:
            score = breakdown.corpora[corpus]
            recall_cells = [
                f"{score.recall[label]:.4f}" if label in score.recall else "—" for label in labels
            ]
            confusions = "; ".join(
                f"{pair.label} -> {pair.predicted}: {pair.count} ({pair.rate:.1%})"
                for pair in score.top_confusions
            )
            row = [
                _md_cell(arm_name),
                _md_cell(display_corpus),
                *recall_cells,
                confusions or "None",
            ]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_precision_f1_markdown(
    report: AblationReport, *, corpus_aliases: Mapping[str, str] | None = None
) -> str:
    """Render compact per-arm pooled primary and per-corpus precision/F1 table."""
    aliases = corpus_aliases or {}
    labels = tuple(
        label
        for label in REFERENCE_LABELS
        if label in report.baseline.primary_recall
        or any(label in breakdown.recall for breakdown in report.baseline.corpora.values())
    )
    header = ["Arm", "Scope", *(f"{label} (P/F1)" for label in labels)]
    align = ["---", "---", *("---:" for _ in labels)]
    lines = [
        "### Per-Class Precision & F1",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ]
    arm_breakdowns: list[tuple[str, Breakdown]] = [
        ("Baseline", report.baseline),
        *((name, arm.breakdown) for name, arm in report.arms.items()),
    ]
    for arm_name, breakdown in arm_breakdowns:
        cells = [
            (
                f"{breakdown.primary_precision[label]:.4f} / {breakdown.primary_f1[label]:.4f}"
                if label in breakdown.primary_precision and label in breakdown.primary_f1
                else "—"
            )
            for label in labels
        ]
        lines.append("| " + " | ".join([_md_cell(arm_name), "Primary (pooled)", *cells]) + " |")
    for corpus in report.baseline.corpora:
        display_corpus = aliases.get(corpus, corpus)
        for arm_name, breakdown in arm_breakdowns:
            score = breakdown.corpora[corpus]
            cells = [
                (
                    f"{score.precision[label]:.4f} / {score.f1[label]:.4f}"
                    if label in score.precision and label in score.f1
                    else "—"
                )
                for label in labels
            ]
            lines.append(
                "| " + " | ".join([_md_cell(arm_name), _md_cell(display_corpus), *cells]) + " |"
            )
    return "\n".join(lines)


def format_risk_coverage_markdown(
    report: AblationReport, *, corpus_aliases: Mapping[str, str] | None = None
) -> str:
    """Render compact risk-coverage (abstention) table for pooled primary and per-corpus slices."""
    aliases = corpus_aliases or {}
    header = ["Arm", "Scope", "Coverage", "Kept clips", "Threshold", "Accuracy", "UAR"]
    align = ["---", "---", "---:", "---:", "---:", "---:", "---:"]
    lines = [
        "### Risk–Coverage (Abstention)",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ]
    arm_breakdowns: list[tuple[str, Breakdown]] = [
        ("Baseline", report.baseline),
        *((name, arm.breakdown) for name, arm in report.arms.items()),
    ]
    for arm_name, breakdown in arm_breakdowns:
        for point in breakdown.primary_risk_coverage:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _md_cell(arm_name),
                        "Primary (pooled)",
                        f"{point.coverage:.1%}",
                        str(point.kept_clips),
                        f"{point.threshold:.4f}",
                        f"{point.accuracy:.4f}",
                        f"{point.uar:.4f}",
                    ]
                )
                + " |"
            )
    for corpus in report.baseline.corpora:
        display_corpus = aliases.get(corpus, corpus)
        for arm_name, breakdown in arm_breakdowns:
            for point in breakdown.corpora[corpus].risk_coverage:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            _md_cell(arm_name),
                            _md_cell(display_corpus),
                            f"{point.coverage:.1%}",
                            str(point.kept_clips),
                            f"{point.threshold:.4f}",
                            f"{point.accuracy:.4f}",
                            f"{point.uar:.4f}",
                        ]
                    )
                    + " |"
                )
    lines.extend(
        (
            "",
            "Note: Primary (pooled) risk–coverage pools clips across primary corpora, whereas "
            "headline Primary UAR weights each primary corpus equally.",
        )
    )
    return "\n".join(lines)


def summarize_final(
    predictions: Iterable[Prediction], corpus_labels: Mapping[str, tuple[str, ...]]
) -> dict[str, CorpusBreakdown]:
    """Mean per-corpus metrics after the winner has been frozen."""
    indexed = _index_predictions(predictions, "Frozen arm", split="test")
    _validate_pairing(indexed, indexed, "Frozen arm")
    result = {}
    for corpus, by_seed in sorted(indexed.items()):
        labels, rows = _scorable_rows(corpus, by_seed[OUTER_SEEDS[0]].values(), corpus_labels)
        groups = tuple(sorted({row.clip.group_id for row in rows}))
        result[corpus] = _score_corpus(
            by_seed, _GroupSamples(groups, np.empty((0, len(groups)))), labels
        ).point
    return result
