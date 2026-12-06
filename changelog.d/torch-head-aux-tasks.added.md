- Opt-in auxiliary multi-task supervision for `SER_HEAD_TRAINER=torch` medium and accurate
  training via `SER_TORCH_HEAD_AUX_TASKS` (comma-separated subset of `vad,binary_affect`). `vad`
  regresses manifest valence/arousal/dominance targets and `binary_affect` regresses
  `neutral` → 0 / non-neutral → 1, both aligned to the fitted windows after the grouped
  early-stopping holdout is carved, through `MaskedUncertaintyWeightedLoss` auxiliary heads.
  Only the primary emotion head is exported, so the `.ser` format and inference cost are
  unchanged. Active tasks and per-task target window counts are recorded in
  `data_controls.classifier` and `provenance.torch_head_training` only when opted in (Mixup is
  skipped while auxiliary targets are present); unset keeps default model bytes and report keys,
  and blank or unknown values fail with exit code 2.
