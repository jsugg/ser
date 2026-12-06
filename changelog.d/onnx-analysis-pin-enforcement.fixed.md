- Analysis now refuses a medium ONNX model whose graph this library does not know. The graph the
  model names must match the project's pinned digest and size for its encoder layer policy,
  including the default `last` policy, and the graph is verified against that pin rather than the
  model's own record, as ADR 0009 requires. `SER_ENCODER_LAYER_POLICY` can no longer admit an
  unpinned graph. Training through `ser.api.train` follows the same rule: a caller-supplied graph
  record is checked against the pin and the graph is verified against the pin's digest and size.
  This is a deliberate tightening: heads trained on an unpinned custom graph are now refused and
  must be retrained on a pinned graph (only graphs pinned by the installed release load; see
  `docs/adr/0009-medium-onnx-runtime.md`). Models built on the pinned `last` graph are unaffected.
