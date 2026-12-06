- `scripts/own_recordings_eval.py --calibration` adds the model's digest, reading policy and
  recorded calibration, expected calibration error in 10 equal-width bins over scored readings, and
  a confidence-floor sweep (0.5 to 0.9 and the model's own floor) over every model reading, overall
  and per language. The error uses the benchmark's ten bins and bin-edge rule on the confidence the
  library reports; the benchmark renormalises probabilities over the scored labels first, so its
  figure can differ. Figures from fewer than 50 readings, or fewer than 50 kept at a floor, are
  marked indicative only. `--json-output` writes the same figures as aggregate JSON
  (`ser.own-recordings.report/v1`); it and `--status-output` are published together or not at all.
  Default output is unchanged.
