"""Feature preparation for train-only auxiliary rows (no primary emotion label)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Final

import numpy as np

from ser._internal.data.manifest import Utterance
from ser._internal.models.training_execution import (
    TORCH_HEAD_AUX_TASKS_ENV,
    resolve_torch_head_aux_tasks,
    torch_aux_training_active,
)
from ser._internal.models.training_orchestration import current_training_state
from ser._internal.models.training_types import AuxiliaryOnlyFeatures

# Feature builders require a label per row; the returned labels are discarded for these rows.
_FEATURE_ONLY_LABEL: Final[str] = "__auxiliary_only__"

type BuildAuxiliaryFeatures = Callable[[list[Utterance]], tuple[np.ndarray, Sequence[object]]]


def prepare_auxiliary_only_features(
    *,
    plan_active: bool,
    ensure_consents: Callable[[list[Utterance]], None],
    build_features: BuildAuxiliaryFeatures,
    logger: logging.Logger,
) -> AuxiliaryOnlyFeatures | None:
    """Pools the run's auxiliary-only rows when ``SER_TORCH_HEAD_AUX_TASKS`` is active.

    Rows come from ``TrainingRunState.auxiliary_only_utterances`` (already restricted to the
    ``train`` split by the loader) and pass the same dataset-consent gate as primary rows.
    Utterances that fail to encode are skipped and counted; a run
    where every row fails raises. Prepared feature plans do not carry these rows, so combining
    them with a plan fails fast instead of silently training without them.
    """
    rows = current_training_state().auxiliary_only_utterances
    if not rows or not torch_aux_training_active():
        return None
    tasks = resolve_torch_head_aux_tasks()
    rows = tuple(row for row in rows if any(getattr(row, task) is not None for task in tasks))
    if not rows:
        return None
    if plan_active:
        from ser._internal.heads.torch_trainer import TorchHeadConfigError

        raise TorchHeadConfigError(
            f"{TORCH_HEAD_AUX_TASKS_ENV} with {len(rows)} auxiliary-only manifest row(s) is not "
            "supported with a prepared feature plan; train without --prepared-plan or unset the variable."
        )
    ensure_consents(list(rows))
    blocks: list[np.ndarray] = []
    meta: list[object] = []
    kept: list[Utterance] = []
    skipped: list[str] = []
    for utterance in rows:
        try:
            features, window_meta = build_features([replace(utterance, label=_FEATURE_ONLY_LABEL)])
        except Exception as err:  # noqa: BLE001 - per-row isolation; counted and reported
            logger.warning("AUX_ONLY_ENCODE_SKIP sample_id=%s error=%s", utterance.sample_id, err)
            skipped.append(utterance.sample_id)
            continue
        matrix = np.asarray(features)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or len(window_meta) != matrix.shape[0]:
            skipped.append(utterance.sample_id)
            continue
        blocks.append(matrix)
        meta.extend(window_meta)
        kept.append(utterance)
    if not blocks:
        raise RuntimeError(
            f"All {len(rows)} auxiliary-only rows failed to encode; "
            f"unset {TORCH_HEAD_AUX_TASKS_ENV} or fix the dataset media."
        )
    logger.info(
        "AUX_ONLY_FEATURES utterances=%d windows=%d skipped=%d",
        len(kept),
        sum(block.shape[0] for block in blocks),
        len(skipped),
    )
    return AuxiliaryOnlyFeatures(
        x=np.vstack(blocks),
        meta=tuple(meta),
        utterances=tuple(kept),
        skipped_sample_ids=tuple(skipped),
    )


__all__ = ["prepare_auxiliary_only_features"]
