- Medium ONNX Int8 graphs exported with a non-default `--layer-policy` (for example `layers:12,13`)
  can now be pinned per layer policy, trained on, and scored. `export-record.json` must record the
  pinned `layer_policy` (and must omit it for `last`), `.ser` heads may combine `encoder_runtime`
  with `encoder_layer_policy`, and any explicit `SER_ENCODER_LAYER_POLICY` that conflicts with the
  graph is refused. Existing `last` graphs and models are unchanged.
