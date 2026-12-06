- Set `SER_TORCH_HEAD_AUX_TASKS` to `vad`, `binary_affect`, or both to supervise the
  shared torch trunk in medium and accurate training. The `.ser` export keeps the
  primary emotion head. Leaving the variable unset preserves the default training path.
- ESCorpus-PE manifests store valence, arousal and dominance from filename ratings
  scaled to `[-1, 1]`. CORAA-SER manifests store `neutral` or `non_neutral` from the
  provider's labels. Regenerate existing manifests with
  `ser data download --dataset <id> --skip-download`.
- Auxiliary-only rows enter the fit set after the early-stopping holdout is carved.
  Their targets feed the auxiliary heads, and the training report records fitted
  auxiliary utterances and windows by corpus.
