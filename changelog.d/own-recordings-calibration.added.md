- `scripts/own_recordings_eval.py --calibration` adds the model's digest, reading policy and
  recorded calibration, expected calibration error in 10 equal-width bins (computed as the
  benchmark does) over scored readings, and a confidence-floor sweep (0.5 to 0.9 and the model's
  own floor) over every model reading, overall and per language; figures from fewer than 50
  readings are marked indicative only. `--json-output` writes the same figures as aggregate JSON
  (`ser.own-recordings.report/v1`) with the status export's protections. Default output is
  unchanged.
