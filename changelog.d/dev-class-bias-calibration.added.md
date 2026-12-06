- Add opt-in post-hoc per-class logit bias calibration (`SER_CALIBRATE_CLASS_BIAS=true`, default off)
  that optimizes zero-sum per-class logit offsets on speaker-disjoint dev calibration utterances
  using L-BFGS-B over class-balanced cross-entropy with L2 regularization and folds the offsets
  directly into the final MLP layer's intercept before `.ser` export, keeping the `.ser` format and
  inference latency unchanged.
