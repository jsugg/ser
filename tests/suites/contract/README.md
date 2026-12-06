# Utterance analysis contract suite

These tests check that a build honours the contract a consumer of `ser.api.UtteranceAnalyzer`
relies on: checklist U1 to U14 of the SER plan, without U11 (the benchmark), plus the privacy
checks of brief T8-3. The suite uses generated tones, noise and silence. CI runs the fast
and medium ONNX cases with generated heads and a small ONNX graph pinned by its head.

Run it with `make test-contract`. It prints the measured numbers and the slowest tests. No test
in it asserts a wall-clock figure that depends on how busy the machine is: the suite's own run time
and the 20 s first call are measured, not enforced, in shared runs. Both belong to the release run,
made on reserved cores of the machine class the project designates for release: the 20 s check is
a release check, run only by the release target, and the whole-suite time budget is to be enforced
there, not here; the release target does not enforce it yet. The measured time is at the end.

## Release gate

A release tag requires `make test-release-gate` to pass. The target owns its pytest run: it drops
every inherited `PYTEST_*`, `PYTHON*` and `COVERAGE_*` variable (so the run is never under
coverage measurement), names the configuration file, the root and this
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

The release checks are skipped outside the target. Inside it, U1 clean install (and, for a medium
record, the clean `medium-onnx` install), U7 p95 and U8 release default model run through command
lines only (`_release_checks.py`). The two U5 defects under "Product defects" are fixed and no
longer block it. `test_release_gate.py` runs the plugin on suites of its own with each evasion, runs
the real target from this repository's Makefile on a stand-in project for every route the review of
round 3 found (`--help`, the plugin switched off, a narrowed selection, `python_functions`
overridden, `--runxfail`, a plugin or an ini file from outside, the root or shell overridden,
`make -n`, `-t`, `-i`, a test hidden from collection) and requires each to exit non-zero while the
unmodified project exits 0, and pins these release checks:

| Test | In the release target |
|---|---|
| `test_u01_import.py::test_a_clean_install_with_the_core_dependencies_gives_a_usable_analyser` | `scripts/workflows/check_core_install.sh 3.12` and `--reference 3.12` both exit 0 |
| `test_u01_import.py::test_a_clean_medium_onnx_install_analyses_without_torch_for_a_medium_release` | for a medium record, `scripts/workflows/check_medium_onnx_install.sh 3.12` exits 0; for a fast record it passes without running |
| `test_u07_latency.py::test_the_first_call_after_start_returns_within_twenty_seconds_on_reserved_cores` | the recorded model's first call returns within 20 s |
| `test_u07_latency.py::test_p95_processing_time_on_the_reference_machine_is_at_most_half_the_audio_length` | `perf.run --release-check u7` on the release model gives an accepted verdict |
| `test_u07_start_environment.py::test_the_installed_modules_the_worker_starts_with_have_current_bytecode` | every installed module the worker imports before ready has current bytecode |
| `test_u08_memory.py::test_the_release_default_model_peaks_within_one_gigabyte` | `perf.run --release-check u8` on the release model gives an accepted verdict |

### Release record

The release model is private and never in the repository. The gate learns about it from one JSON
file outside the repository. Give its path in the make variable `RELEASE_RECORD`.

#### Before you run it

1. Use Linux with GNU make, Bash, Git, `uv`, a system installation of Python 3.12, `taskset`,
   and `strace`. Without `strace`, the system-call checks skip, and the gate rejects any skip.
2. Start with a clean checkout at the commit you intend to release.
3. Reserve two CPUs free of other work on the machine class the project designates for release.
4. Run `sha256sum /absolute/path/to/model.ser`. Write the record using the model's absolute path
   and the 64 lowercase hex digits from that command. Replace both placeholders in this example
   of `release_record.schema.json`.

   ```json
   {
     "schema": "ser.release.record/v1",
     "model_path": "/absolute/path/to/model.ser",
     "model_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
   }
   ```

5. Only the clean-install check needs network access to resolve the wheel's dependencies from
   the package index.

For a medium ONNX release, add an `onnx_graph` object with the graph's absolute `path`,
lowercase `sha256` from `sha256sum`, and integer `size_bytes` from `stat -c %s`. The gate checks
both files and requires the graph digest and size to match both the head's pin and the
project pin for its encoder. The medium contract cases and U7/U8 use this head and graph.
The optional `profile` field accepts `fast` or `medium`. A record with an `onnx_graph` selects
medium, and a record without one selects fast. If supplied, `profile` must agree.

```sh
make test-release-gate RELEASE_RECORD=/srv/ser/release/record.json
```

The gate fails for a missing or invalid record, or when a named artifact disagrees with the
record. U1 checks the clean install independently.

The release run is made on the machine class the project designates for release. The target
passes or fails wherever it runs, but a result from another machine is not release evidence.

A harness verdict is accepted only if `perf.run` exited 0, its JSON validates against
`perf/release.schema.json`, `passed` and `clean_host` are both true, its model digest is the
record's, its profile is the selected profile, and its commit is this checkout's HEAD with a clean tree (`ser.dirty` false and nothing
uncommitted or untracked now). Each check runs the harness once: three pinned runs on two CPUs.

The target empties `reports/release-gate/` at the start of every run and leaves there what the
checks wrote, for a release to attach: `u7.json` and `u8.json` (the verdicts), `u7.log` and
`u8.log` (the harness's standard error), and `u1-core-install-check.log` and
`u1-core-install-reference.log`. `test_release_gate.py` runs these checks on a stand-in project
whose harness and install script obey the test, for a valid record and for each failure above,
and for a verdict that did not pass, fails the schema, has an unclean host, another digest,
another commit or a dirty tree, and a checkout with an untracked file.

The target cannot defend against what runs before it reads its own recipe: another `uv` or
`python` earlier on `PATH`, a `sitecustomize` in the environment, `make -f` of another Makefile,
`MAKEFILES` or `--eval`.

## Public surface only

Assertions go through `ser.api`, `ser` itself and the `ser` command; `test_public_surface_only.py`
checks the imports of every module here and of the two unit-suite helpers it reuses, with aliases
(`from ser import _internal`) and relative imports resolved.

`_safe_model.py` writes the data-only model fast files from ADR 0004 without SER: the framing, the
manifest and the weights of a small perceptron fitted with scikit-learn. ADR 0004 does not give the
width of each handcrafted feature group, so the writer holds them. It also writes the two policy
extensions of ADR 0004, `confidence_floor` and `proven_language_set`, each named in `required`.

`_model_files.py` writes legacy pickles and safe medium heads. The medium head pins the
digest and size of the graph built with the ONNX helper API. The graph measures absolute
sample-to-sample changes, and the fixture checks that tone and noise yield distinct scores.
Assertions use the public API
and CLI to exercise the same verification and inference paths used by a real head.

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

ADR 0001 lets the analyser write its numerical dependencies' compile cache at load, in the
private location D3 states, and nothing else, and nothing at all during analysis. Two defects
contradicted it and were strict xfails; the change that fixed both (brief A1-6: inline warm-up at
load, and a worker that becomes ready with no writable compile cache) removed the markers, and
both are now plain tests:

| Test | Checks that |
|---|---|
| `test_u05_quiet_offline.py::test_a_first_inline_analysis_writes_nothing` | an inline analyser's first analysis writes nothing |
| `test_u05_quiet_offline.py::test_with_no_writable_compile_cache_a_worker_becomes_ready` | with no writable compile cache a worker becomes ready |

Each still raises an exception class of the test module, from the test body and only after its
own assertions (for the worker: some write was refused, and only compile cache writes were), so a
return of the defect fails with that class's name, and a failure anywhere else, such as the shared
worker's setup, is a different error.

## Notes on single lines

- U4: `near_tie()` is a 0.9 s noise-to-voice mix, rebuilt from its recipe and checked by its
  SHA-256, on which the seed-0 stand-in's two best labels differ by a few 1e-9. If the stand-in
  model changes, its "inside the tie band" check fails and the input must be found again by
  bisecting the mix weight.
- U5 under `make test-cov`: coverage patches `multiprocessing`, so each spawned worker starts
  measurement in its bootstrap, which creates the directory of `COVERAGE_FILE` and later removes
  and renames its own data file. The product makes none of these calls. The probe reports
  `MEASURED` when `coverage.Coverage.current()` in the observed process is a started instance,
  and only for that process `writes` leaves out an `os.mkdir` of exactly that directory and an
  `os.remove` or `os.rename` of the data file or of that process's own data file as coverage
  names it (`.HOST.pidPID.X??????x`, optionally `.H??????????h`). Anything else is still
  reported (`test_u05_measured_writes.py`).
- U5: at load a worker may write the compile cache of its numerical dependencies (the
  `__pycache__` directories of installed packages other than SER, or `$XDG_CACHE_HOME/numba`);
  every other write, and any write after the worker's ready message, fails.
- U2: a valid clip, as an array and as a file, is `ok` under each language hint, `en`, `es`, `pt`
  and none.
- U6: a fresh process loading a model of several megabytes must read, by its `rchar` count, at
  least the file's size and less than 1.5 times it: the file once, not twice. Under `strace` the
  same load reads that much through descriptors of the model file and maps it never.
- U7: the ratio is measured on every whole second from 2 to 30 s and on odd and non-integral
  lengths between them (2.25 s to 29.9 s, 14.96 s and 15.04 s around 15 s), after the loads of
  the other started analysers have settled. Each test session has its own private, initially
  empty compile cache (`tests/fixtures/settings.py`); before the shared analyser starts, one worker
  load of the every-feature model fills it, as a deployment prepares its cache (ADR 0001, D3), so
  the first call is timed on a prepared cache, not on the compile.
- U8: besides each worker's peak, a fresh process measures its whole tree from before the public
  `load`: its own peak above its memory before `load` and every worker's lifetime peak.
- U9 and T8-3: each deadline overrun has its own analyser, because a timeout evicts the worker and
  a call made while it restarts never reaches a worker. A watchdog bounds every call at 5 s.
- U10: 1,000 files, most of them 0.3 s of silence. A third run on the completed output leaves it
  byte for byte as it was and reads no input.
- Workers: the background analysers start when a test first asks for one, and a module whose
  timing depends on a warm worker (U9's deadlines) starts its own when it begins.

## Checklist

| Line | Meaning | Tests | State |
|---|---|---|---|
| U1 | SER installs without a GPU into a clean Python 3.12 environment, and `import ser` takes under 2 s. | `test_u01_import.py` | Import: proven, wall time in a fresh interpreter with GPUs hidden, no GPU stack loaded. Clean install: release check, the core-install script in both modes. |
| U2 | A WAV path and an in-memory array are both accepted, and 8, 16, 44.1 and 48 kHz versions of a clip give the same top label and probabilities within 0.05. | `test_u02_inputs_and_rates.py` | Fast and medium ONNX. At every rate the record gives the source duration and rate, frames covering it, and the reference's top label. Also covers `str` paths, 16-bit PCM, stereo and the language hints `en`, `es`, `pt` and none. |
| U3 | Every record validates against `ser.utterance/v2`, probabilities sum to 1 ± 1e-6, and every identity field and both policy fields (`confidence_floor`, `proven_language_set_id`) are present. | `test_u03_record_schema.py`, `test_u03_reading_policy.py` | Fast and medium ONNX on `ok`, `silent`, `too_short` and `unreadable` records. The profile’s windows cover the full duration. The v1 schema is still served, closed, and refuses every v2 record. Policy, with stand-ins declaring a floor, a proven-language set or both: `low_confidence` and `language_unproven` records with no verdict and the withheld scores summing to 1; language decides when both rules apply; a proven hint above the floor is `ok`; a confidence equal to the floor, bit for bit (the floor taken from the model's own output), is `ok` and one float below it is `low_confidence`; a hint differing from a member by case or space is a usage error and such a code in a manifest set is refused; a failed input keeps its status; a data-only or legacy model that declares neither is `ok` under every hint with both fields `null`. |
| U4 | The same audio twice gives the same record, timing excluded (ADR 0001, D14: across thread configurations, scores within 1e-6 and the winner rule). | `test_u04_determinism.py` | Fast and medium ONNX on repeated file and array calls, across two workers with the same configuration and at 1, 2 and 4 threads. The near-tie fixture uses fast. |
| U5 | Analysis writes nothing to stdout or stderr, creates no file, opens no network connection, and logs no content. | `test_u05_quiet_offline.py`, `test_u05_privacy.py` | Fast and medium ONNX in worker and inline isolation. The native trace includes network calls and allows the verified graph staging at medium load. |
| U6 | 100 analyses with one analyser load the model once, and memory grows by less than 5%. | `test_u06_load_once.py` | Fast and medium ONNX count one head deserialisation in the caller and one in the worker, plus one medium ONNX session at readiness. Fast also checks legacy unpickling and the model file’s read count. |
| U7 | p95 processing time is at most 0.5 × audio length on 2 threads, and the first call returns within 20 s. | `test_u07_latency.py` | First call (status and record) and the ratio on 2 to 30 s clips: checked with stand-ins for both profiles. The 20 s first call: release check, run by the release target on reserved cores of the designated release machine class. p95 on that machine class: release check, the harness's `u7` verdict on the release model. |
| U8 | Peak memory of the default model is at most 1.0 GB. | `test_u08_memory.py` | Whole-tree peaks for both profiles. Fast also covers workers with every feature group and legacy pickles. The release default model: release check, the harness's `u8` verdict on the release model. |
| U9 | Too short, silent, corrupt and missing inputs give their documented status or exception, and nothing hangs past the deadline. | `test_u09_bad_inputs.py` | Fast and medium ONNX. 16 bad inputs with their `audio` fields, both duration limits, the misuse and missing-model exceptions, a read that blocks forever (floor deadline) and scoring that blocks (duration deadline), each shown to reach its stage and to return neither early nor late. |
| U10 | A batch over 1,000 files, killed with SIGKILL, resumes with no duplicate and no missing row. | `test_u10_batch_resume.py` | Fast and medium ONNX through `ser analyze --profile --manifest --out` (ADR 0002). Every row is validated against v2 under the `record` key; the resumed run reads no committed input; a run on a completed output changes nothing and reads no input. An output of v1 records, complete or a prefix, is refused with exit 2 and left unchanged, while the same prefix in v2 resumes. |
| U12 | Records of the same turn from two models coexist in one store, and both parse. | `test_u12_two_models.py` | Two fast records, or one fast and one medium record from the same turn, keep their own identities. Fixed-score heads verify label names for utterance and frame scores. |
| U13 | `ser models show` prints the model's licence record, and a caller can refuse a disallowed class. | `test_u13_licence_record.py` | Medium inspection and licence output work before loading the graph. Fast also covers pickle refusal without the opt-in, baseline identity, digest pinning, conversion with and without a licence record, `show` printing exactly the verified manifest, with no weights on stdout or stderr, provenance equal to the file's, refusal before load (including share-alike under an open-only allow-list), mixed classes, historical CREMA-D records, unknown class refusal, and no class unpickled on a refusal. |
| U14 | Re-analysing an archive of N recordings gives N rows or explicit per-file errors. | `test_u14_archive_reanalysis.py` | Fast and medium ONNX through the same command. Each failure is a v2 record with its status; each success carries its own turn's duration and the scores, top label and frames of a direct analysis of that turn's file. A manifest hint in the model’s proven-language set lets a scored turn receive a reading. With no hint, the same scored turns are `language_unproven`; silent and unreadable turns keep their status. |
| T8-3 | Paths, file names and file contents never reach a record, a log line at any level, an exception, a warning or the output, including on failure and on a deadline overrun. | `test_u05_privacy.py`, `test_u09_bad_inputs.py::test_a_call_past_its_deadline_returns_timeout_in_time_and_leaks_nothing` | Fast and medium ONNX in worker and inline isolation, including worker deadline overruns. |

## Cold compile cache

The first analysis in a process whose numerical dependency has no compiled functions cached
compiles them: about 15 s on 4 shared cores, past the 10 s default deadline of an inline call. A
worker pays it at start, within its 60 s start limit. Every file must pass when run alone on a
cold cache, so a module whose first analysis may be inline compiles the feature path in a module
fixture with a 600 s deadline (`warm_feature_path` in U3 and U13). `NUMBA_CACHE_DIR` takes
precedence over every other cache location and the workers inherit it, so this runs each file
alone on an empty cache (about 5 minutes on 4 shared cores):

```sh
for f in tests/suites/contract/test_*.py; do
  d=$(mktemp -d)
  NUMBA_CACHE_DIR="$d" uv run --frozen --extra dev pytest -q -p no:cacheprovider "$f" ||
    echo "fails cold: $f"
  rm -rf "$d"
done
```

## Measured runs

No test asserts the suite's own wall-clock time, and the 20 s first-call threshold runs only in
`make test-release-gate`. The whole-suite time budget is to be enforced on the reserved-core
release run; on a shared machine the figure below is a measurement, not a limit.

`nice -n 5 taskset -c 0-5 make test-contract`, the suite alone (no other job of this checkout),
on a shared 8-core host where another job kept four busy loops running:

| `uptime` at start | `uptime` at end | pytest | Wall |
|---|---|---|---|
| 21:23:33, load 9.25, 9.49, 8.99 | 21:26:27, load 7.50, 8.26, 8.58 | 116 passed, 4 skipped, 2 xfailed in 169.60 s | 173.5 s |

The slowest tests were the U5 file-system trace (22.3 s), the two U10 batch tests (16.8 s and 14.1 s),
the U5 tap test (12.2 s) and the U7 latency grid (12.0 s).
