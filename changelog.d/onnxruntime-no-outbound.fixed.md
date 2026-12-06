- Disable ONNX Runtime's built-in usage telemetry by default before SER imports it. Preserve
  explicit `ORT_DISABLE_TELEMETRY` values and warn if the host already imported the runtime with
  the variable unset.
