- Wire opt-in `SER_POOLING_STRATEGY=mean_std_q10_q90` through training, medium noise
  filtering, pooled feature caching, prepared plans, `.ser` artifacts, and encoder analysis
  inference, with `float32` weight export above 2048 input features while keeping the default
  `mean_std` path byte-identical.
