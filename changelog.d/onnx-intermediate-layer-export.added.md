- Opt-in `--layer-policy` for `scripts/export_medium_onnx.py` (default `last`, byte-identical
  export and `export-record.json`). Non-default policies (for example `12:19`) export the mean of
  the selected encoder hidden states using standard ONNX ops only, truncate the transformer layers
  above the deepest selected one to shrink the graph, and record the canonical policy as
  `layer_policy` in `export-record.json`.
