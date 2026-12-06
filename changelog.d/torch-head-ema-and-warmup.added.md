- Add opt-in Exponential Moving Average (EMA) weight averaging (`SER_TORCH_HEAD_EMA_DECAY`)
  and linear learning-rate warmup (`SER_TORCH_HEAD_WARMUP_EPOCHS`) to the PyTorch MLP head
  trainer, keeping default training byte-identical when unset and exporting standard `.ser`
  artifacts with zero inference overhead.
