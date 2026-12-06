- The `medium-onnx` clean-install check (`scripts/workflows/check_medium_onnx_install.sh`) now
  loads a small medium ONNX model through `UtteranceAnalyzer.load(profile="medium")`, analyses a
  generated WAV inline and in a worker process, and fails if any audited process imports PyTorch,
  Transformers or another heavy runtime besides ONNX Runtime. `make test-release-gate` runs it
  for a medium release record, as the new pinned release check
  `test_a_clean_medium_onnx_install_analyses_without_torch_for_a_medium_release`.
