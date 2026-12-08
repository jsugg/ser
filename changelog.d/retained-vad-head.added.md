- Expose the optional trained continuous VAD linear head on `TorchHeadTrainResult` and allow
  retaining it opt-in inside safe `.ser` artifacts via `encode_model(..., vad_head=...)` with
  `SafeClassifier.predict_vad(...)` inference and byte-identical output when omitted.
