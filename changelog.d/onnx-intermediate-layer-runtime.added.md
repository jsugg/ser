- The medium ONNX Int8 runtime can now train and score a non-default layer-policy graph (for
  example `layers:12,13`) once a release pins one; no such graph is pinned yet. `export-record.json`
  must record the pinned `layer_policy` (and must omit it for `last`), `.ser` heads may combine
  `encoder_runtime` with `encoder_layer_policy`, and any explicit `SER_ENCODER_LAYER_POLICY` that
  conflicts with the graph is refused. Existing `last` graphs and models are unchanged.
