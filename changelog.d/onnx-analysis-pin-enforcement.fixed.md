- Analysis now refuses a medium ONNX model whose graph this library does not know. The graph the
  model names must match the project's pinned digest and size for its encoder layer policy,
  including the default `last` policy, and the graph is verified against that pin rather than the
  model's own record, as ADR 0009 requires. `SER_ENCODER_LAYER_POLICY` can no longer admit an
  unpinned graph. Models built on the pinned `last` graph are unaffected.
