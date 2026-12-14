- Add opt-in `ser.stream/v1` stateful O(1) incremental utterance streaming (`StreamingAnalyzer`,
  `StreamSession`, `StreamConfig`, `StreamPartialEvent`, `StreamFinalEvent`, `StreamCapacityError`,
  `StreamClosedError`, and `stream_event_json_schema`) backed by digest-pinned `onnx-stream-int8`
  ONNX graphs, strict chunk-size invariance, multiplexed bounded concurrency, and nested unmodified
  `ser.utterance/v3` terminal records (`ser/schemas/stream.v1.schema.json`, ADR 0010).
