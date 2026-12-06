"""Pooling helpers for profile-specific inference pipelines."""

from .stats_pool import (
    POOLING_STRATEGIES,
    mean_std_pool,
    mean_std_q10_q90_pool,
    pool_encoded_sequence,
    pooled_feature_multiplier,
    resolve_pooling_strategy,
)
from .windowing import temporal_pooling_windows

__all__ = [
    "POOLING_STRATEGIES",
    "mean_std_pool",
    "mean_std_q10_q90_pool",
    "pool_encoded_sequence",
    "pooled_feature_multiplier",
    "resolve_pooling_strategy",
    "temporal_pooling_windows",
]
