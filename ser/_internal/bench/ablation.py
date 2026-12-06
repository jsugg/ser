"""Dev partition and paired metrics for the A–D2 ablation plan."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ser._internal.bench.bootstrap import draw_indices
from ser._internal.bench.contracts import BOOTSTRAP_RESAMPLES, REFERENCE_LABELS

ENGLISH_CORPORA: Final = ("crema-d", "ears", "meld", "msp-podcast", "ravdess")
OUTER_SEEDS: Final = (42, 137, 2026)
_PT: Final = "emouerj"
_ES: Final = "mspmea-spanish"
_NEGATIVE_CLASSES: Final = ("angry", "disgust", "fearful", "sad")
_LABEL_INDEX: Final = {label: i for i, label in enumerate(REFERENCE_LABELS)}
_N_LABELS: Final = len(REFERENCE_LABELS)
_ECE_EDGES: Final = np.arange(1, 10) / 10

type _Floats = NDArray[np.float64]
type _ClipKey = tuple[str, str]
type _CorpusPredictions = dict[str, dict[int, dict[_ClipKey, Prediction]]]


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


@dataclass(frozen=True, slots=True)
class CorpusBreakdown:
    clips: int
    groups: int
    uar: float
    ece: float
    recall: dict[str, float]
    top_confusions: tuple[ConfusionPair, ...]


@dataclass(frozen=True, slots=True)
class Breakdown:
    corpora: dict[str, CorpusBreakdown]
    english_recall: dict[str, float]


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
    if split == "test":
        return indexed
    missing = set(ENGLISH_CORPORA) - indexed.keys()
    if missing:
        raise ValueError(f"{name} is missing English corpora {sorted(missing)}")
    unknown = indexed.keys() - {*ENGLISH_CORPORA, _PT, _ES}
    if unknown:
        raise ValueError(f"{name} has unexpected corpora {sorted(unknown)}")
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
class _CorpusScores:
    point: CorpusBreakdown
    hits: _Floats
    support: _Floats
    ece: _Floats


def _recall(hits: _Floats, support: _Floats) -> _Floats:
    return np.divide(hits, support, out=np.zeros_like(hits), where=support != 0)


def _macro_recall(hits: _Floats, support: _Floats) -> _Floats:
    present = (support != 0).sum(axis=-1)
    return np.divide(
        _recall(hits, support).sum(axis=-1),
        present,
        out=np.full(present.shape, np.nan),
        where=present != 0,
    )


def _score_corpus(
    by_seed: dict[int, dict[_ClipKey, Prediction]], samples: _GroupSamples
) -> _CorpusScores:
    """Compute per-seed metrics for the original clips and the same group resamples."""
    n_groups = len(samples.groups)
    group_indices = {group: i for i, group in enumerate(samples.groups)}
    confusion = np.zeros((len(OUTER_SEEDS), n_groups, _N_LABELS, _N_LABELS))
    bin_gaps = np.zeros((len(OUTER_SEEDS), n_groups, 10))
    for i, seed in enumerate(OUTER_SEEDS):
        for _, row in sorted(by_seed[seed].items()):
            group = group_indices[row.clip.group_id]
            label = _LABEL_INDEX[row.label]
            winner = min(row.probabilities, key=lambda key: (-row.probabilities[key], key))
            prediction = _LABEL_INDEX[winner]
            confidence = row.probabilities[winner]
            confusion[i, group, label, prediction] += 1
            bin_index = np.searchsorted(_ECE_EDGES, confidence, side="right")
            bin_gaps[i, group, bin_index] += (label == prediction) - confidence

    # Index 0 holds the original sample. Every following row is a paired bootstrap draw.
    weights = np.vstack((np.ones(n_groups), samples.weights))
    hits = weights @ np.diagonal(confusion, axis1=-2, axis2=-1).copy()
    support = weights @ confusion.sum(axis=-1)
    ece = np.abs(weights @ bin_gaps).sum(axis=-1) / support.sum(axis=-1)
    mean_confusion = confusion.sum(axis=1).mean(axis=0)
    mean_recall = _recall(hits[:, 0], support[:, 0]).mean(axis=0)
    top_pairs = sorted(
        (
            ConfusionPair(label, predicted, float(mean_confusion[i, j]))
            for i, label in enumerate(REFERENCE_LABELS)
            for j, predicted in enumerate(REFERENCE_LABELS)
            if i != j and mean_confusion[i, j] > 0
        ),
        key=lambda pair: (-pair.mean_clips, pair.label, pair.predicted),
    )
    point = CorpusBreakdown(
        clips=int(support[0, 0].sum()),
        groups=n_groups,
        uar=float(_macro_recall(hits[:, 0], support[:, 0]).mean()),
        ece=float(ece[:, 0].mean()),
        recall={
            label: float(mean_recall[i])
            for i, label in enumerate(REFERENCE_LABELS)
            if support[0, 0, i]
        },
        top_confusions=tuple(top_pairs[:5]),
    )
    return _CorpusScores(point, hits, support, ece)


def _score_arm(
    predictions: _CorpusPredictions, samples: Mapping[str, _GroupSamples]
) -> tuple[Breakdown, dict[str, _Floats]]:
    scores = {
        corpus: _score_corpus(predictions[corpus], sample) for corpus, sample in samples.items()
    }
    english = [scores[corpus] for corpus in ENGLISH_CORPORA]
    hits = np.sum([score.hits for score in english], axis=0)
    support = np.sum([score.support for score in english], axis=0)
    recall = _recall(hits, support)
    metrics = {
        "english_uar": np.mean(
            [_macro_recall(score.hits, score.support) for score in english], axis=(0, 1)
        ),
        "worst_class_recall": np.where(support != 0, recall, np.inf).min(axis=-1).mean(axis=0),
        "english_ece": np.mean([score.ece for score in english], axis=(0, 1)),
    }
    if _PT in scores:
        pt = scores[_PT]
        metrics["pt_br_uar"] = _macro_recall(pt.hits, pt.support).mean(axis=0)
    if _ES in scores:
        es = scores[_ES]
        indices = [_LABEL_INDEX[label] for label in _NEGATIVE_CLASSES]
        negative_support = es.support[..., indices]
        if not negative_support[:, 0].any():
            raise ValueError("mspmea-spanish dev-select has no negative-class clips")
        metrics["es_synth_uar"] = _macro_recall(es.hits, es.support).mean(axis=0)
        metrics["es_synth_negative_recall"] = _macro_recall(
            es.hits[..., indices], negative_support
        ).mean(axis=0)
    breakdown = Breakdown(
        corpora={corpus: score.point for corpus, score in scores.items()},
        english_recall={
            label: float(recall[:, 0, i].mean())
            for i, label in enumerate(REFERENCE_LABELS)
            if support[0, 0, i]
        },
    )
    return breakdown, metrics


def _compare(baseline: _Floats, candidate: _Floats) -> MetricComparison:
    delta = candidate - baseline
    # A draw without any true negative-class clip has no negative-class recall.
    draws = delta[1:][np.isfinite(delta[1:])]
    if not draws.size:
        raise ValueError("no paired resample has support for the metric")
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return MetricComparison(
        float(baseline[0]), float(candidate[0]), float(delta[0]), (float(lower), float(upper))
    )


def promotion_failures(metrics: Mapping[str, MetricComparison]) -> tuple[str, ...]:
    """Apply section 4, using a CI wholly below zero as evidence of material recall loss."""
    failures = []
    uar = metrics["english_uar"]
    if uar.ci95[0] <= 0:
        failures.append(
            "English UAR improvement is inconclusive"
            if uar.ci95[1] >= 0
            else "English UAR regressed"
        )
    if metrics["worst_class_recall"].ci95[1] < 0:
        failures.append("English worst-class recall regressed")
    ece = metrics["english_ece"]
    if ece.candidate > ece.baseline and ece.ci95[0] > 0:
        failures.append("English ECE regressed")
    for key, label in (
        ("es_synth_uar", "es-synth UAR"),
        ("es_synth_negative_recall", "es-synth negative-class recall"),
    ):
        if key in metrics and metrics[key].ci95[1] < 0:
            failures.append(f"{label} regression alarm")
    return tuple(failures)


def _select_winner(arms: Mapping[str, ArmComparison]) -> str | None:
    eligible = [name for name, arm in arms.items() if not arm.promotion_failures]
    if not eligible:
        return None
    leader = max(eligible, key=lambda name: arms[name].metrics["english_uar"].candidate)
    leader_low, leader_high = arms[leader].metrics["english_uar"].ci95
    tied = [
        name
        for name in eligible
        if arms[name].metrics["english_uar"].ci95[0] <= leader_high
        and arms[name].metrics["english_uar"].ci95[1] >= leader_low
    ]
    tie_breakers = ("pt_br_uar", "es_synth_uar", "es_synth_negative_recall", "english_uar")
    keys = [key for key in tie_breakers if key in arms[leader].metrics]
    return max(tied, key=lambda name: tuple(arms[name].metrics[key].candidate for key in keys))


def compare_arms(
    baseline: Iterable[Prediction], candidates: Mapping[str, Iterable[Prediction]]
) -> AblationReport:
    """Compare matched post-calibration dev-select observations by outer seed and clip.

    Bootstrap draws are paired across arms and seeds and stratified by corpus. UAR and
    ECE give each English corpus equal weight. Worst-class recall takes the minimum
    over present English classes after pooling their clip counts across corpora.
    Each metric is computed for each seed before averaging. Positive deltas always
    mean the candidate's metric is larger.
    """
    if not candidates or any(
        not name.strip() or name.casefold() == "baseline" for name in candidates
    ):
        raise ValueError("provide named candidate arms distinct from Baseline")
    reference = _index_predictions(baseline, "Baseline")
    _validate_pairing(reference, reference, "Baseline")
    samples = {
        corpus: _bootstrap_groups(corpus, by_seed[OUTER_SEEDS[0]].values())
        for corpus, by_seed in sorted(reference.items())
    }
    baseline_breakdown, baseline_scores = _score_arm(reference, samples)
    arms = {}
    for name, predictions in sorted(candidates.items()):
        indexed = _index_predictions(predictions, name)
        _validate_pairing(indexed, reference, name)
        breakdown, scores = _score_arm(indexed, samples)
        metrics = {key: _compare(baseline_scores[key], score) for key, score in scores.items()}
        arms[name] = ArmComparison(metrics, breakdown, promotion_failures(metrics))
    return AblationReport(
        OUTER_SEEDS, BOOTSTRAP_RESAMPLES, baseline_breakdown, arms, _select_winner(arms)
    )


def summarize_final(predictions: Iterable[Prediction]) -> dict[str, CorpusBreakdown]:
    """Mean per-corpus metrics after the winner has been frozen."""
    indexed = _index_predictions(predictions, "Frozen arm", split="test")
    _validate_pairing(indexed, indexed, "Frozen arm")
    result = {}
    for corpus, by_seed in sorted(indexed.items()):
        groups = tuple(sorted({row.clip.group_id for row in by_seed[OUTER_SEEDS[0]].values()}))
        result[corpus] = _score_corpus(
            by_seed, _GroupSamples(groups, np.empty((0, len(groups))))
        ).point
    return result
