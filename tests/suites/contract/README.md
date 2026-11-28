# Utterance analysis contract suite

These tests check that a build honours the contract a consumer of `ser.api.UtteranceAnalyzer`
relies on: checklist U1 to U14 of the SER plan, without U11 (the benchmark), plus the privacy
checks of brief T8-3. Audio is generated (tones, noise, silence, a voiced mix) and the models are
tiny stand-ins fitted on random vectors. No test uses real speech, a dataset or the network.

Run it with `make test-contract`. It prints the measured numbers and the slowest tests. The budget
is under 60 s of wall time pinned to two CPUs (`taskset -c 0,1 make test-contract`).

## Public surface only

Assertions go through `ser.api`, `ser` itself and the `ser` command; `test_public_surface_only.py`
checks the imports of every module here and of the two unit-suite helpers it reuses.

`_model_files.py` is the one module that uses private code. It writes the stand-in model files,
which are legacy `fast` pickles in SER's private envelope: no public name gives the feature width a
model must match, and no model file format is documented on `main`. Only the `models` fixture
imports it, inside the fixture. Any import error there propagates. Because the stand-ins are
pickles loaded with `allow_legacy_baseline=True`, every proof here holds for the `fast` backend
only. Once a documented model file format is on `main`, `_model_files.py` must write the fixtures
from the documented bytes, without importing SER.

## Observing the worker

While the shared analysers spawn their workers, the workers' stdout and stderr go to a tap file,
their working and temporary directories are read-only, and `_probe/sitecustomize.py` is on their
`PYTHONPATH`. The probe records log records, file writes, network use, the SHA-256 of each `.wav`
path opened for reading, each deserialisation of the stand-in's classifier class, and the audit
event the blocking stand-in raises when its scoring starts. Restarted workers run without it.

## Prerequisites not on `main`

A test whose prerequisite is not on `main` is `xfail(strict=True, raises=NotOnMain)` and names the
prerequisite. `NotOnMain` is raised in one place, `CliProbe.require`, and only when `ser --help`
succeeds with the recognised root help and the needed subcommand's `--help` prints exactly that
root help (an unknown subcommand falls through to the root parser). A crash, help that is neither
the root help nor names the options the test uses, or any later failure is reported as a failure;
a pass is reported as an unexpected pass, which means the marker must be removed.

| Test | Waits for | Probe |
|---|---|---|
| `test_u10_batch_resume.py::test_a_killed_batch_resumes_without_duplicate_or_missing_rows` | `ser analyze --manifest --out` (brief A1-3, branch `feat/analyze-batch-command`) | `ser analyze --help` names `--manifest`, `--out`, `--model`, `--allow-legacy-baseline` |
| `test_u14_archive_reanalysis.py::test_an_archive_with_bad_rows_gives_one_row_per_turn` | the same command | the same |
| `test_u13_licence_record.py::test_show_prints_the_licence_record_and_a_caller_refuses_a_class_before_load` | `ser models show` and `ser models convert --provenance` (brief P2-4, branch `feat/safe-model-artifact`), and `fast` scoring of safe files | `ser models show --help` names `file`; `ser models convert --help` names `--trust-pickle` and `--provenance` |
| `test_u13_licence_record.py::test_a_converted_pickle_without_a_licence_record_is_refused_at_inspection` | the same | the same |

`fast` scoring of safe files has no help text to probe. If the commands land without it, both U13
tests fail at `load` rather than xfail.

## Notes on single lines

- U4: `near_tie()` is a 0.9 s noise-to-voice mix, rebuilt from its recipe and checked by its
  SHA-256, on which the seed-0 stand-in's two best labels differ by about 2.5e-8. If the stand-in
  model changes, its "inside the tie band" check fails and the input must be found again by
  bisecting the mix weight.
- U9 and T8-3: each deadline overrun has its own analyser with a one-second deadline, because a
  timeout evicts the worker and a call made while it restarts never reaches a worker. A watchdog
  bounds every call at 5 s.
- U10: 1,000 files, most of them 0.3 s of silence, so the run stays within the budget once the
  batch command lands.

## Checklist

| Line | Meaning | Tests | State |
|---|---|---|---|
| U1 | SER installs without a GPU into a clean Python 3.12 environment, and `import ser` takes under 2 s. | `test_u01_import.py` | Import: proven, wall time in a fresh interpreter with GPUs hidden, no GPU stack loaded. Clean install: not checked here; it needs a network install, which is the CI job of brief T8-2. No executable check is on `main` yet. |
| U2 | A WAV path and an in-memory array are both accepted, and 8, 16, 44.1 and 48 kHz versions of a clip give the same top label and probabilities within 0.05. | `test_u02_inputs_and_rates.py` | Proven for `fast` only. The returned `top_label` at every rate is compared with the 16 kHz record and with its own scores. Also covers `str` paths, 16-bit PCM and stereo. |
| U3 | Every record validates against `ser.utterance/v1`, probabilities sum to 1 ± 1e-6, and every identity field is present. | `test_u03_record_schema.py` | Proven for `fast` only, on `ok`, `silent`, `too_short` and `unreadable` records. The schema is requested by its literal id and the record's version is compared with that literal. |
| U4 | The same audio twice gives the same record, timing excluded (ADR 0001, D14: across thread configurations, scores within 1e-6 and the winner rule). | `test_u04_determinism.py` | Proven for `fast` only: the same file twice, file against array, two workers with one configuration, and workers at 1, 2 and 4 threads on a clear winner and on a near tie. |
| U5 | Analysis writes nothing to stdout or stderr, creates no file, opens no network connection, and logs no content. | `test_u05_quiet_offline.py`, `test_u05_privacy.py` | Proven for `fast` only, in the caller and in the worker. |
| U6 | 100 analyses with one analyser load the model once, and memory grows by less than 5%. | `test_u06_load_once.py` | Proven for `fast` only. The worker deserialises the model once, at load, and the caller not at all during the calls; the model file is deleted after `load` and the worker process stays the same. |
| U7 | p95 processing time is at most 0.5 × audio length on 2 threads, and the first call returns within 20 s. | `test_u07_latency.py` | First call: proven for `fast` on this machine, against the plan's 20 s. p95: not checked here; it needs the performance harness on a reference machine (brief C7-1, branch `feat/perf-harness`), not on `main` yet. |
| U8 | Peak memory of the default model is at most 1.0 GB. | `test_u08_memory.py` | Proven for the `fast` worker on this machine, against the plan's 1,000,000,000 bytes. The default model: not checked here; it needs that model and the C7-1 harness. |
| U9 | Too short, silent, corrupt and missing inputs give their documented status or exception, and nothing hangs past the deadline. | `test_u09_bad_inputs.py` | Proven for `fast` only. 16 bad inputs with their `audio` fields, both duration limits, the misuse and missing-model exceptions, a read that blocks forever and scoring that blocks, each shown to reach its stage. |
| U10 | A batch over 1,000 files, killed with SIGKILL, resumes with no duplicate and no missing row. | `test_u10_batch_resume.py` | Waits for the batch command (see above). Every row is validated against v1 under the `record` key. |
| U12 | Records of the same turn from two models coexist in one store, and both parse. | `test_u12_two_models.py` | Proven for `fast` only, with two stand-in models. |
| U13 | `ser models show` prints the model's licence record, and a caller can refuse a disallowed class. | `test_u13_licence_record.py` | Pickle refusal without the opt-in, baseline identity and digest pinning: proven. Licence record and refusal before load: wait for the safe model format (see above). |
| U14 | Re-analysing an archive of N recordings gives N rows or explicit per-file errors. | `test_u14_archive_reanalysis.py` | Waits for the batch command (see above). Each failure is a v1 record with its status. |
| T8-3 | Paths, file names and file contents never reach a record, a log line at any level, an exception, a warning or the output, including on failure and on a deadline overrun. | `test_u05_privacy.py`, `test_u09_bad_inputs.py::test_a_call_past_its_deadline_returns_timeout_in_time_and_leaks_nothing` | Proven for `fast` only, in worker and inline isolation; deadline overruns in worker isolation. |
