- Add opt-in pause-bounded active-hop phrase framing to `StreamConfig`
  (`frame_mode="phrase"`, `phrase_pause_hops`, `phrase_min_active_hops`, and
  `phrase_max_hops`) for `ser.stream/v1` sessions, keeping default
  `frame_mode="hop"` and incremental partial events unchanged.
- Aggregate terminal utterance probabilities and continuous VAD `dimensions` by
  phrase duration (`max(end_s - start_s, 0.0)`) before applying the reading
  policy in `finalize()` when `frame_mode="phrase"`, preventing long-turn
  between-phrase variance inflation from flipping labels or demoting steady
  multi-phrase turns to `low_confidence`.
