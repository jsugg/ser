- Support phrase-incremental streaming of pinned `onnx-fastconformer-int8`
  artifacts in `StreamingAnalyzer` when `StreamConfig(frame_mode="phrase")` is
  selected (keeping default `frame_mode="hop"` fail-closed for non-streaming
  artifacts), encoding each completed phrase during `push_pcm()` with exact
  parity to `UtteranceAnalyzer(frame_mode="phrase")` while leaving only the
  trailing phrase for `finalize()`.
