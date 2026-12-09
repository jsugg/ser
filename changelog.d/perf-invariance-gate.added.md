- Add the `perf.invariance` perturbation invariance gate (`ser.perf.invariance/v1`): scores
  dev clips under gain 0.999, PCM16 rounding, -90 dBFS dither and a one-sample delay, judges
  only `noise_floor` clips against fixed `max_dp` p95 and wide-margin flip-rate ceilings,
  reports `digital_silence` clips without failing on them, and refuses `test` split rows by
  default.
