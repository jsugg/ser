# Utterance analysis contract suite

These tests check that a build honours the contract a consumer of `ser.api.UtteranceAnalyzer`
relies on: checklist U1 to U14 of the SER plan, without U11 (the benchmark), plus the privacy
checks of brief T8-3. Audio is generated (tones, noise, silence, a voiced mix) and the models are
tiny stand-ins fitted on random vectors. No test uses real speech, a dataset or the network.

Run it with `make test-contract`. It prints the measured numbers and the slowest tests. The budget
is 85 s of wall time for the whole suite on two reserved cores (`taskset -c <two idle cores> make
test-contract`), once the batch command is on `main` and U10's 1,000-input resume runs. Measured
runs are listed at the end.

## Release gate

A release tag requires `make test-release-gate` to pass. The target owns its pytest run: it drops
every inherited `PYTEST_*` and `PYTHON*` variable, names the configuration file, the root and this
directory itself, loads `_release_gate.py` with `-p`, and refuses `make -n`, `-t`, `-q` and `-i`.
In that run the plugin fails the session unless all of these hold:

- the run was given this directory itself, and no test was deselected (`-k`, `-m`, `--deselect`,
  `--lf` and the like); every `test_*.py` file here was collected with pytest's default names,
  and `--runxfail` is off;
- each release check below was collected under its name with the `release_pending` marker, and
  no other test carries it;
- every collected test ran and passed: no failure, error, skip, xfail or xpass.

The plugin writes what it saw to a result file the target deleted before the run, tagged with a
nonce the target drew. The target then runs `_release_gate.py` as a script in a process of its
own, and exits 0 only if pytest exited 0, the file exists and carries the nonce, and every pinned
check and every test function found by parsing the suite's files has a passing result there. A
run that never reached the end of a session (`--help`, a crash, the plugin switched off) leaves no
file and fails.

So the gate fails today: the release checks are skipped outside the target or until the change
each one names lands, and the strict xfails below are not passes. `test_release_gate.py` runs the
plugin on suites of its own with each evasion, runs the real target from this repository's
Makefile on a stand-in project for every route the review of round 3 found (`--help`, the plugin
switched off, a narrowed selection, `python_functions` overridden, `--runxfail`, a plugin or an
ini file from outside, the root or shell overridden, `make -n`, `-t`, `-i`, a test hidden from
collection) and requires each to exit non-zero while the unmodified project exits 0, and pins
these release checks:

| Test | Waits for |
|---|---|
| `test_u01_import.py::test_a_clean_install_with_the_core_dependencies_gives_a_usable_analyser` | the clean-install job of brief T8-2 |
| `test_u07_latency.py::test_the_first_call_after_start_returns_within_twenty_seconds_on_reserved_cores` | nothing: it runs, and only, in the release target, which runs on reserved cores |
| `test_u07_latency.py::test_p95_processing_time_on_the_reference_machine_is_at_most_half_the_audio_length` | the p95 measurement of the performance harness, brief C7-1 |
| `test_u08_memory.py::test_the_release_default_model_peaks_within_one_gigabyte` | the release default model's peak memory, brief C7-1 |

The target cannot defend against what runs before it reads its own recipe: another `uv` or
`python` earlier on `PATH`, a `sitecustomize` in the environment, `make -f` of another Makefile,
`MAKEFILES` or `--eval`.

## Public surface only

Assertions go through `ser.api`, `ser` itself and the `ser` command; `test_public_surface_only.py`
checks the imports of every module here and of the two unit-suite helpers it reuses, with aliases
(`from ser import _internal`) and relative imports resolved.

`_safe_model.py` writes the data-only model files from ADR 0004 without SER: the framing, the
manifest and the weights of a small perceptron fitted with scikit-learn. ADR 0004 does not give the
width of each handcrafted feature group, so the writer holds them.

`_model_files.py` is the one module that uses private code. It writes legacy pickles in SER's
private envelope, which has no public writer, for what only a legacy file shows: refusal without
the baseline opt-in, a baseline's identity, `ser models convert`, scoring that blocks (executable
code cannot be data-only), and the legacy branch of loading, scoring and memory. Only the `models`
fixture imports it, inside the fixture, and its private import runs inside its function. The
blocking classifier lives in `_blocking.py`, which imports nothing from SER, because a worker
imports it to unpickle the model.

## Observing the worker

While the observed analysers spawn their workers, the workers' stdout and stderr go to a tap file,
their working and temporary directories are read-only, their user cache directory
(`XDG_CACHE_HOME`) is a fresh one, and `_probe/sitecustomize.py` is on their `PYTHONPATH`. From
interpreter start the probe records log records, file writes and network use with their time,
the SHA-256 of each `.wav` path opened for reading, each deserialisation of a model (`json.loads`
of a data-only payload, recognised by its SHA-256, or the unpickler resolving the blocking
classifier), and the audit event the blocking stand-in raises when its scoring starts. On request
it refuses every file write, as a read-only file system would. Restarted workers run without it.
The resumed batch of U10 runs with it too, in the `ser` process and its worker.

The probe is a Python audit hook. It sees writes made through Python (`open`, `os.open`,
`os.mkdir`, `os.rename` and the like, a file descriptor resolved to its file) after the
interpreter has started. A write must be a compile cache file (`*.pyc`, `*.nbi`, `*.nbc` and
their temporary names) in a compile cache location; any other name there fails. Each `.wav`
opened for reading is named by the SHA-256 of its resolved path, so a relative name, a symlink or
`/proc/self/root` names the same file.

Native code writes without an audit event, so U5 also runs a fresh caller under `strace -ff`
(`_fs_trace.py`, with `--seccomp-bpf` so that the traced worker still starts in time). The trace
records every creation, write, rename, deletion, link and directory change of every process and
thread of the tree, from Python or native code, and finds the worker's ready message in its own
write to the supervisor's pipe. Until that message only the numerical dependency's real cache files
may change, judged by content: a numba index or data file that is a complete pickle, in
`NUMBA_CACHE_DIR`, reached only by renaming its temporary file, and a `.pyc` with the
interpreter's magic number in another package's `__pycache__`; a file that merely has the suffix
fails. From the message on, nothing may change anywhere in the tree. This works on this machine and
on a stock GitHub Linux runner with the `strace` package installed (`apt-get install strace`;
`ptrace_scope` 1 allows tracing a child). Without `strace`, or off Linux, the test skips, and the
release target fails on the skip. Its limits: what is stored through a shared memory mapping
(only the open for writing is seen), metadata changes (`chmod`, `utime`), and POSIX semaphores in
`/dev/shm` that are gone by the end of the run are not judged.

## Product defects

ADR 0001 lets a worker write its numerical dependencies' compile cache at load and nothing else,
and nothing at all during analysis. Two defects contradict it and are strict xfails naming the
defect, so each fails loudly once the change fixing it lands and the marker must go:

| Test | Defect |
|---|---|
| `test_u05_quiet_offline.py::test_a_first_inline_analysis_writes_nothing` | an inline analyser writes the compile cache during its first analysis |
| `test_u05_quiet_offline.py::test_with_no_writable_compile_cache_a_worker_becomes_ready` | with no writable compile cache a worker does not become ready |

## Notes on single lines

- U4: `near_tie()` is a 0.9 s noise-to-voice mix, rebuilt from its recipe and checked by its
  SHA-256, on which the seed-0 stand-in's two best labels differ by a few 1e-9. If the stand-in
  model changes, its "inside the tie band" check fails and the input must be found again by
  bisecting the mix weight.
- U5: at load a worker may write the compile cache of its numerical dependencies (the
  `__pycache__` directories of installed packages other than SER, or `$XDG_CACHE_HOME/numba`);
  every other write, and any write after the worker's ready message, fails.
- U6: a fresh process loading a model of several megabytes must read, by its `rchar` count, at
  least the file's size and less than 1.5 times it: the file once, not twice.
- U7: the ratio is measured on every even length from 2 to 30 s, after the background loads of
  other analysers have settled.
- U9 and T8-3: each deadline overrun has its own analyser, because a timeout evicts the worker and
  a call made while it restarts never reaches a worker. A watchdog bounds every call at 5 s.
- U10: 1,000 files, most of them 0.3 s of silence.

## Checklist

| Line | Meaning | Tests | State |
|---|---|---|---|
| U1 | SER installs without a GPU into a clean Python 3.12 environment, and `import ser` takes under 2 s. | `test_u01_import.py` | Import: proven, wall time in a fresh interpreter with GPUs hidden, no GPU stack loaded. Clean install: release check, waits for brief T8-2. |
| U2 | A WAV path and an in-memory array are both accepted, and 8, 16, 44.1 and 48 kHz versions of a clip give the same top label and probabilities within 0.05. | `test_u02_inputs_and_rates.py` | Proven for `fast` only. At every rate the record gives the source duration and rate, frames covering it, and the reference's top label. Also covers `str` paths, 16-bit PCM and stereo. |
| U3 | Every record validates against `ser.utterance/v1`, probabilities sum to 1 ± 1e-6, and every identity field is present. | `test_u03_record_schema.py` | Proven for `fast` only, on `ok`, `silent`, `too_short` and `unreadable` records. The schema is requested by its literal id; scored records carry the documented 3 s windows, 1 s apart, over the whole duration. |
| U4 | The same audio twice gives the same record, timing excluded (ADR 0001, D14: across thread configurations, scores within 1e-6 and the winner rule). | `test_u04_determinism.py` | Proven for `fast` only: the same file twice, file against array, two workers with one configuration, and workers at 1, 2 and 4 threads, every pair compared, on a clear winner and on a near tie. |
| U5 | Analysis writes nothing to stdout or stderr, creates no file, opens no network connection, and logs no content. | `test_u05_quiet_offline.py`, `test_u05_privacy.py` | Proven for `fast` only, in the caller and in the worker, in worker and inline isolation, on deadline overruns, and at worker start (compile cache only). |
| U6 | 100 analyses with one analyser load the model once, and memory grows by less than 5%. | `test_u06_load_once.py` | Proven for `fast` only, for data-only models and legacy pickles: one deserialisation in the caller from before `load`, one in the worker at readiness, none during the calls. |
| U7 | p95 processing time is at most 0.5 × audio length on 2 threads, and the first call returns within 20 s. | `test_u07_latency.py` | First call and the ratio on 2 to 30 s clips: proven for `fast` on this machine. p95 on the reference machine: release check, waits for brief C7-1. |
| U8 | Peak memory of the default model is at most 1.0 GB. | `test_u08_memory.py` | Proven for `fast` workers of every feature group on this machine. The release default model: release check, waits for brief C7-1. |
| U9 | Too short, silent, corrupt and missing inputs give their documented status or exception, and nothing hangs past the deadline. | `test_u09_bad_inputs.py` | Proven for `fast` only. 16 bad inputs with their `audio` fields, both duration limits, the misuse and missing-model exceptions, a read that blocks forever (floor deadline) and scoring that blocks (duration deadline), each shown to reach its stage and to return neither early nor late. |
| U10 | A batch over 1,000 files, killed with SIGKILL, resumes with no duplicate and no missing row. | `test_u10_batch_resume.py` | Proven for `fast` only, through `ser analyze --manifest --out` (ADR 0002). Every row is validated against v1 under the `record` key; the resumed run reads no committed input. |
| U12 | Records of the same turn from two models coexist in one store, and both parse. | `test_u12_two_models.py` | Proven for `fast` only, with two data-only and two legacy stand-ins whose scores differ, and stand-ins with a fixed, distinct score per label that every record and frame must report under that label. |
| U13 | `ser models show` prints the model's licence record, and a caller can refuse a disallowed class. | `test_u13_licence_record.py` | Proven: pickle refusal without the opt-in, baseline identity, digest pinning, conversion with and without a licence record, `show` printing exactly the verified manifest without weights, provenance equal to the file's, refusal before load, and no class unpickled on a refusal. |
| U14 | Re-analysing an archive of N recordings gives N rows or explicit per-file errors. | `test_u14_archive_reanalysis.py` | Proven for `fast` only, through the same command. Each failure is a v1 record with its status; each success carries its own turn's duration and the scores, top label and frames of a direct analysis of that turn's file. |
| T8-3 | Paths, file names and file contents never reach a record, a log line at any level, an exception, a warning or the output, including on failure and on a deadline overrun. | `test_u05_privacy.py`, `test_u09_bad_inputs.py::test_a_call_past_its_deadline_returns_timeout_in_time_and_leaks_nothing` | Proven for `fast` only, in worker and inline isolation; deadline overruns in worker isolation. |

## Measured runs

`taskset -c <cores> make test-contract` at the head that added this section, batch command not on
`main` (U10 and U14 end as expected failures). The host had 8 cores, with a deliberate load on 6
and 7 and other users' work on the rest; "busy" is each chosen core's share in the 4 s before the
start.

| Run | Cores | Busy before start | Load average (1 min) at start / end | pytest | Wall |
|---|---|---|---|---|---|
| 1 | 2, 3 | 11.2%, 12.9% | 5.3 / 19.2 | 71 passed, 3 skipped, 4 xfailed in 74.0 s | 78.2 s |
| 2 | 2, 3 | 7.6%, 11.7% | 19.6 / 24.7 | 71 passed, 3 skipped, 4 xfailed in 76.6 s | 81.4 s |
| 3 | 3, 2 | 6.2%, 13.7% | 24.3 / 25.7 | 71 passed, 3 skipped, 4 xfailed in 77.5 s | 81.8 s |

The same suite with the batch command's branch applied ran in 96.2 s wall on cores 3 and 2 at a
load average of 22, U10 taking 15.7 s and U14 5.1 s on their own. That is over the 85 s budget on
this loaded host; the budget has to be measured again on reserved cores when the batch command
lands.
