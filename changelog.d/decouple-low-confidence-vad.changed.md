- Emit continuous VAD `dimensions` (and streaming `ema_dimensions`) on eligible
  `low_confidence` `ser.utterance/v3` and `ser.stream/v1` outputs (proven language,
  valid duration, active speech) when a decoupled `vad_trunk` is present, while
  keeping categorical `labels`, `top_label`, `confidence`, `frames`, and
  `uncertainty` `null`.
