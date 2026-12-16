- Pin the Static `A16W8` QDQ (opset 21) `Parakeet-TDT-0.6b-v3` (`wide_10_22`) ONNX graph for
  offline FastConformer `medium` analysis to clear the 420-clip perturbation invariance gate, and
  teach the release-gate graph verifier to check `onnx-fastconformer-int8` heads against
  `PINNED_FASTCONFORMER_ONNX_GRAPHS`.
