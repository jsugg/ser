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
- ESCorpus-PE manifests now carry the exact filename-encoded VAD ratings (1–5, mapped to
  `[-1, 1]` as `(rating - 3) / 2`) as `vad` targets with no categorical label; the heuristic
  VAD-to-emotion proxy no longer becomes a primary label. CORAA-SER manifests now carry
  `binary_affect` (`neutral` / `non_neutral`) from the exact source labels; categorical label
  rules are unchanged, so non-neutral rows become auxiliary-only under the canonical ontology.
  Regenerate with `ser data download --dataset <id> --skip-download`.
- Auxiliary-only rows (no primary label, an exact `vad` or `binary_affect` target) are dropped by
  the training loader by default. With `SER_TORCH_HEAD_AUX_TASKS` active they are admitted to
  the train split only (never dev, test, calibration or the early-stopping holdout, and never
  when they share a speaker with any non-fitted row), appended after the holdout carve behind a
  `primary_mask`, and excluded from primary cross-entropy, class priors, hierarchical primary
  weights and primary metrics. Their counts, licences and exclusions are recorded as
  `aux_only_windows`, `aux_only_sources` and `aux_only_excluded_utterances`. Combining them
  with `--prepared-plan` fails with exit code 2.
