# Utterance analysis contract suite

These tests check that a build honours the contract a consumer of `ser.api.UtteranceAnalyzer`
relies on: checklist U1 to U14 of the SER plan, without U11 (the benchmark), plus the privacy
checks of brief T8-3. Each test reaches SER only through `ser.api` and the `ser` command. Audio
is generated (tones, noise, silence) and the models are tiny stand-ins fitted on random vectors.
No test uses real speech, a dataset or the network.

Run it with `make test-contract`. It prints the measured numbers and the slowest tests.

The stand-in model builder is the one place that reaches below `ser.api`. It uses the unit
suite's builder (`tests/suites/unit/analysis/_stand_ins.py`), and it reads the feature width
from the extractor because no public name provides it. The stand-ins are legacy `fast` pickles,
which load only with `allow_legacy_baseline=True`. Every proof here therefore holds for the
`fast` backend only.

A test whose prerequisite is not on `main` is `xfail(strict=True, raises=NotOnMain)`. It can
fail only with `NotOnMain`, which is raised when the prerequisite is missing. Once the
prerequisite lands, any other failure is reported as a failure, and a pass is reported as an
unexpected pass, which means the marker must be removed.

| Line | Meaning | Tests | State |
|---|---|---|---|
| U1 | SER installs without a GPU into a clean Python 3.12 environment, and `import ser` takes under 2 s. | `test_u01_import.py` | Import: proven, wall time in a fresh interpreter with GPUs hidden, no GPU stack loaded. Clean install: cannot be proven here, because it needs a network install; that is the CI job of brief T8-2. |
| U2 | A WAV path and an in-memory array are both accepted, and 8, 16, 44.1 and 48 kHz versions of a clip agree within 0.05. | `test_u02_inputs_and_rates.py` | Proven for `fast` only. Also covers `str` paths, 16-bit PCM and stereo. |
| U3 | Every record validates against `ser.utterance/v1`, probabilities sum to 1 ± 1e-6, and every identity field is present. | `test_u03_record_schema.py` | Proven for `fast` only, on `ok`, `silent`, `too_short` and `unreadable` records. |
| U4 | The same audio twice gives the same record, timing excluded. | `test_u04_determinism.py` | Proven for `fast` only: the same file twice, file against array, two worker processes with the same configuration. False on `main` across thread counts: scores differ by about 1e-8 between `max_threads=1` and `2`, and an inline analyser follows the caller's thread pools. Strict xfail naming the defect. |
| U5 | Analysis writes nothing to stdout or stderr, creates no file, opens no network connection, and logs no content. | `test_u05_quiet_offline.py`, `test_u05_privacy.py` | Proven for `fast` only, in the caller and in the worker. The worker runs in read-only working and temporary directories, with its output on a tap file and an audit probe (`_probe/sitecustomize.py`). |
| U6 | 100 analyses with one analyser load the model once, and memory grows by less than 5%. | `test_u06_load_once.py` | Proven for `fast` only. The model file is deleted after `load`, and the worker process stays the same. |
| U7 | p95 processing time is at most 0.5 × audio length on 2 threads, and the first call returns within 20 s. | `test_u07_latency.py` | First call: proven for `fast` on this machine. p95: cannot be proven here; it needs the performance harness on a reference machine (brief C7-1). |
| U8 | Peak memory of the default model is at most 1.0 GB. | `test_u08_memory.py` | Proven for the `fast` worker on this machine. The default model: cannot be proven yet; it needs that model and the C7-1 harness. |
| U9 | Too short, silent, corrupt and missing inputs give their documented status or exception, and nothing hangs past the deadline. | `test_u09_bad_inputs.py` | Proven for `fast` only. Covers 15 bad inputs with their `audio` fields, the misuse and missing-model exceptions, a read that blocks forever and scoring slower than the deadline. |
| U10 | A batch over many files, killed with SIGKILL, resumes with no duplicate and no missing row. | `test_u10_batch_resume.py` | Cannot be proven yet: `ser analyze --manifest --out` (brief A1-3, branch `feat/analyze-batch-command`) is not on `main`. Strict xfail. |
| U12 | Records of the same turn from two models coexist in one store, and both parse. | `test_u12_two_models.py` | Proven for `fast` only, with two stand-in models. |
| U13 | `ser models show` prints the model's licence record, and a caller can refuse a disallowed class. | `test_u13_licence_record.py` | Pickle refusal without the opt-in, baseline identity and digest pinning: proven. Licence record: cannot be proven yet; it needs the safe model format, its writer and `ser models show`/`convert` (brief P2-4, branch `feat/safe-model-artifact`), and `fast` scoring of safe files. Strict xfail. |
| U14 | Re-analysing an archive of N recordings gives N rows or explicit per-file errors. | `test_u14_archive_reanalysis.py` | Cannot be proven yet, for the same reason as U10. Strict xfail. |
| T8-3 | Paths, file names and file contents never reach a record, a log line at any level, an exception, a warning or the output, including on failure and on a deadline overrun. | `test_u05_privacy.py` | Proven for `fast` only. |
