"""Pooling helpers for profile-specific inference pipelines."""

from .stats_pool import (
    POOLING_STRATEGIES,
    mean_std_pool,
    mean_std_q10_q90_pool,
    pool_encoded_sequence,
    pooled_feature_multiplier,
    resolve_pooling_strategy,
    resolve_silence_gate_dbfs,
    speech_active_frame_mask,
)
from .windowing import temporal_pooling_windows

__all__ = [
    "POOLING_STRATEGIES",
    "mean_std_pool",
    "mean_std_q10_q90_pool",
    "pool_encoded_sequence",
    "pooled_feature_multiplier",
    "resolve_pooling_strategy",
    "resolve_silence_gate_dbfs",
    "speech_active_frame_mask",
    "temporal_pooling_windows",
]
