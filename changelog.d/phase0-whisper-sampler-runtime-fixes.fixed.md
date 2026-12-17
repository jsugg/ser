- Trim `WhisperBackend` padded 30 s `max_length` encoder outputs to the active
  chunk frames before building timestamps, normalize multi-chunk FastConformer
  log-mel features with streaming utterance-wide statistics, emit exact tail
  frame counts in `OnnxStreamNemotronBackend.flush_raw_tail`, weight rolling
  streaming EMA updates by frame count, default `utterance_sampling` to
  instance-uniform within-corpus weighting (with optional `corpus_max_share`),
  support single-letter codes, `Test1`/`Test2`/`Test3` splits, and optional
  VAD-only rows in the MSP-Podcast adapter, and allow explicit `device`/`dtype`
  selection on `BackendLoadRequest` (keeping worker GPU hiding when `cpu`).
