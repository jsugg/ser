"""Utterance-level corpus/class sampling and bounded window selection."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ClassWeighting = Literal["uniform", "tempered_sqrt", "inverse_sqrt"]


@dataclass(frozen=True)
class UtteranceSamplingItem:
    """Minimal utterance metadata needed by the balanced sampler."""

    sample_id: str
    corpus: str
    label: str
    window_count: int
    duration_seconds: float | None = None

    def validate(self) -> None:
        """Validates item identity and bounded integer window count."""
        if not self.sample_id.strip() or not self.corpus.strip() or not self.label.strip():
            raise ValueError("Sampling item identifiers and label must be non-empty.")
        if self.window_count <= 0:
            raise ValueError("Sampling item window_count must be positive.")
        if self.duration_seconds is not None and self.duration_seconds <= 0.0:
            raise ValueError("Sampling item duration_seconds must be positive when provided.")


@dataclass(frozen=True)
class SamplingProbability:
    """Expected contribution of one utterance under hierarchical sampling."""

    sample_id: str
    corpus: str
    label: str
    probability: float


def _apply_corpus_caps(
    shares: dict[str, float],
    caps: Mapping[str, float],
) -> dict[str, float]:
    """Clamps corpus shares to ``caps`` and redistributes surplus proportionally."""
    for corpus, cap in caps.items():
        if not math.isfinite(cap) or cap < 0.0:
            raise ValueError(f"Corpus cap for {corpus!r} must be finite and non-negative.")
    adjusted = dict(shares)
    for _ in range(len(adjusted) + 1):
        excess = 0.0
        capped: set[str] = set()
        for corpus, share in list(adjusted.items()):
            cap_limit = caps.get(corpus)
            if cap_limit is not None and share >= cap_limit - 1e-15:
                excess += max(0.0, share - cap_limit)
                adjusted[corpus] = cap_limit
                capped.add(corpus)
        if excess <= 1e-15:
            break
        free = {c: s for c, s in adjusted.items() if c not in capped and s > 0.0}
        free_sum = sum(free.values())
        if free_sum <= 0.0:
            raise ValueError("Corpus max_share caps sum to less than 1.0.")
        for corpus, share in free.items():
            adjusted[corpus] = share + excess * (share / free_sum)
    total = sum(adjusted.values())
    if total <= 0.0:
        raise ValueError("Corpus max_share caps eliminated all sampling mass.")
    return {corpus: share / total for corpus, share in adjusted.items()}


def utterance_sampling_distribution(
    items: list[UtteranceSamplingItem],
    *,
    class_weighting: ClassWeighting = "uniform",
    corpus_max_share: Mapping[str, float] | None = None,
) -> tuple[SamplingProbability, ...]:
    """Computes ``sqrt(corpus)`` utterance sampling probabilities with configurable class weighting.

    - ``"uniform"`` (default): instance-uniform within each corpus (class share ``∝ n_k``,
      item weight ``∝ 1``). Use together with logit-adjusted CE rather than resampling.
    - ``"tempered_sqrt"``: tempered class share ``∝ sqrt(n_k)`` (item weight ``∝ n_k^{-1/2}``).
    - ``"inverse_sqrt"``: legacy inverted class share ``∝ 1 / sqrt(n_k)`` (item weight
      ``∝ n_k^{-3/2}``), kept only for reproducing pre-v1.8 artifacts.
    """
    if not items:
        raise ValueError("Cannot build a sampling distribution for an empty dataset.")
    if class_weighting not in ("uniform", "tempered_sqrt", "inverse_sqrt"):
        raise ValueError(f"Unsupported class_weighting {class_weighting!r}.")
    sample_ids: set[str] = set()
    corpus_counts: Counter[str] = Counter()
    class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for item in items:
        item.validate()
        if item.sample_id in sample_ids:
            raise ValueError(f"Duplicate sampling sample_id {item.sample_id!r}.")
        sample_ids.add(item.sample_id)
        corpus_counts[item.corpus] += 1
        class_counts[item.corpus][item.label] += 1

    corpus_normalizer = sum(math.sqrt(count) for count in corpus_counts.values())
    corpus_shares = {
        corpus: math.sqrt(count) / corpus_normalizer for corpus, count in corpus_counts.items()
    }
    if corpus_max_share:
        corpus_shares = _apply_corpus_caps(corpus_shares, corpus_max_share)

    def _raw_class_mass(count: int) -> float:
        if class_weighting == "uniform":
            return float(count)
        if class_weighting == "tempered_sqrt":
            return math.sqrt(count)
        return 1.0 / math.sqrt(count)

    class_normalizers = {
        corpus: sum(_raw_class_mass(count) for count in counts.values())
        for corpus, counts in class_counts.items()
    }
    probabilities = []
    for item in items:
        corpus_probability = corpus_shares[item.corpus]
        label_count = class_counts[item.corpus][item.label]
        class_probability = _raw_class_mass(label_count) / class_normalizers[item.corpus]
        item_probability = corpus_probability * class_probability / label_count
        probabilities.append(
            SamplingProbability(item.sample_id, item.corpus, item.label, item_probability)
        )
    total = sum(row.probability for row in probabilities)
    if not math.isclose(total, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError(f"Sampling probabilities do not sum to one: {total!r}.")
    return tuple(sorted(probabilities, key=lambda row: row.sample_id))


def select_training_windows(
    *,
    sample_id: str,
    window_count: int,
    max_windows: int,
    seed: int,
    epoch: int = 0,
) -> tuple[int, ...]:
    """Selects a deterministic random bounded window subset for one epoch."""
    if not sample_id.strip():
        raise ValueError("sample_id must be non-empty.")
    if window_count <= 0 or max_windows <= 0:
        raise ValueError("window_count and max_windows must be positive.")
    if epoch < 0:
        raise ValueError("epoch must be non-negative.")
    if window_count <= max_windows:
        return tuple(range(window_count))
    digest = hashlib.sha256(f"{seed}:{epoch}:{sample_id}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return tuple(sorted(rng.sample(range(window_count), max_windows)))


def sampling_contributions(
    items: list[UtteranceSamplingItem],
    *,
    class_weighting: ClassWeighting = "uniform",
    corpus_max_share: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Reports expected sample and duration contributions by corpus and class."""
    item_by_id = {item.sample_id: item for item in items}
    probabilities = utterance_sampling_distribution(
        items, class_weighting=class_weighting, corpus_max_share=corpus_max_share
    )
    corpus: defaultdict[str, float] = defaultdict(float)
    classes: defaultdict[str, float] = defaultdict(float)
    duration: defaultdict[str, float] = defaultdict(float)
    for row in probabilities:
        corpus[row.corpus] += row.probability
        classes[f"{row.corpus}:{row.label}"] += row.probability
        seconds = item_by_id[row.sample_id].duration_seconds
        if seconds is not None:
            duration[row.corpus] += row.probability * seconds
    return {
        "corpus": dict(sorted(corpus.items())),
        "class": dict(sorted(classes.items())),
        "expected_duration_seconds": dict(sorted(duration.items())),
    }


def window_sample_weights(
    *,
    sample_ids: list[str],
    corpora: list[str],
    labels: list[str],
    class_weighting: ClassWeighting = "uniform",
    corpus_max_share: Mapping[str, float] | None = None,
) -> list[float]:
    """Computes hierarchical corpus × class × ``1 / windows`` weights per training window.

    Uses :func:`utterance_sampling_distribution` (default ``sqrt(corpus)`` × instance-uniform
    within corpus) so no single large corpus or long utterance dominates gradient updates.
    Returns weights normalized to mean ``1.0`` across all windows.
    """
    n_rows = len(sample_ids)
    if n_rows == 0 or len(corpora) != n_rows or len(labels) != n_rows:
        raise ValueError("sample_ids, corpora, and labels must be non-empty and equal length.")

    window_counts: Counter[str] = Counter(sample_ids)
    seen: set[str] = set()
    items: list[UtteranceSamplingItem] = []
    for sample_id, corpus, label in zip(sample_ids, corpora, labels, strict=True):
        if sample_id in seen:
            continue
        seen.add(sample_id)
        items.append(
            UtteranceSamplingItem(
                sample_id=sample_id,
                corpus=corpus,
                label=label,
                window_count=window_counts[sample_id],
            )
        )

    probs = {
        row.sample_id: row.probability
        for row in utterance_sampling_distribution(
            items, class_weighting=class_weighting, corpus_max_share=corpus_max_share
        )
    }
    raw = [probs[sid] / window_counts[sid] for sid in sample_ids]
    mean_weight = sum(raw) / n_rows
    if mean_weight <= 0.0:
        return [1.0] * n_rows
    return [value / mean_weight for value in raw]
