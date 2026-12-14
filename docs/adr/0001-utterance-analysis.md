# ADR 0001: Utterance analysis interface

- Status: proposed. Interface, stubs and tests only; the implementation is brief A1-2.
- Contract source: SER plan section 2.2, "The integration contract SER must meet", and checklist U1 to U14.
- Revised after the independent review of 95b5eef and the re-check of ecbebaf. Rulings marked "lead" and
  decisions D-a to D-g were settled by the lead of this work.

## Context

`ser.api.infer()` takes a file path, reloads the model on every call, prints a timeline and transcribes
by default. A consuming application needs a quiet, load-once call that analyses one utterance and returns
one JSON-serialisable, versioned utterance record within a hard deadline.

The stubs in `ser/_internal/analysis/` raise `NotImplementedError`. The tests in
`tests/suites/unit/analysis/` pin each decision below. They are marked
`xfail(strict=True, raises=NotImplementedError)`, one marker per test, until the implementation lands.
Every test uses generated audio and generated or synthetic models. All test paths below are relative to
that directory.

```python
from ser.api import UtteranceAnalyzer

manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=path)
# the caller checks manifest.provenance against its own licence allow-list, then:
with UtteranceAnalyzer.load(profile="fast", model_path=path,
                            expected_sha256=manifest.identity.model_sha256) as analyzer:
    record = analyzer.analyze("clip.wav")
    record = analyzer.analyze(samples, sample_rate_hz=48_000, language="es")
```

In a script, put the worker-mode `load` call under `if __name__ == "__main__":`
so Python's spawn process can import the main module safely.

## Decisions

Each decision gives the rule, then the reason, then the tests that pin it.

### D1. The call is public in `ser.api` now (lead ruling 1)

**Rule**

`ser.api` re-exports the analysis names:
- `UtteranceAnalyzer`, the `Analysis*Error` family, and `utterance_record_json_schema`;
- the record `TypedDict`s and `UTTERANCE_SCHEMA_VERSION`;
- `AnalysisConfig`, `AnalysisTargets` and `AnalysisIsolation`;
- `LanguageHint`;
- `ModelIdentity`, `ModelManifest`, `ModelCalibration`, `ModelFormat`, `TrainingAudioForm`, `ModelProvenance`, `LicenceRecord` and `LicenceClass`.

Data types live in the contract leaves `ser.runtime.contracts` and `ser.runtime.schema`. Behaviour lives
in `ser._internal.analysis`.

This change updates the `ser.api` literal in
`tests/suites/integration/architecture/test_api_import_boundary.py`. It regenerates
`public_api_snapshot.json` with `scripts/dump_public_api.py --write`.

**Reason**

The brief requires public names and tests that use them. The lead approved the API review in this change.

**Tests**

Every contract test imports public names from `ser.api`. The architecture suite pins the export list,
the snapshot, and the rule that importing `ser.api` loads no PyTorch.

### D2. One construction route

**Rule**

The analyser is built only with `UtteranceAnalyzer.load(*, profile, ...)`. `profile` is required.
`__init__` takes a private session and is not part of the contract.

The `load` arguments:
- `model_path` overrides the configured model;
- `expected_sha256` pins the bytes;
- `allow_legacy_baseline` opts into a non-conforming model;
- `config` and `settings` override the defaults.

The analyser is a context manager, and leaving the block is `close()`. The `close()` rules are in D3
(lead decision D-a).

**Reason**

A required profile means a later change of the default can never silently change a caller's results.
A single route keeps the implementation seam out of the contract.

**Tests**

- `test_analyzer_runtime.py::test_close_is_idempotent_and_ends_the_analyzer`
- `test_analyzer_runtime.py::test_close_waits_for_the_call_in_flight`

### D3. Hard deadline through a persistent worker process (lead ruling 2; decisions D-a, D-b, D-d)

**Rule: the deadline (D-b)**

`analyze` returns no later than its deadline, whatever the backend is doing. The deadline is measured
from entry to `analyze` and includes queueing behind other calls. Its length is
`max(timeout_floor_s, timeout_per_audio_second × duration_s)`, where `duration_s` is the source
duration:
- **Array input.** The duration is known at entry, so the formula applies from the start.
- **A path.** The deadline starts at `timeout_floor_s`. When the worker reports the source duration
  (from the header, or after decoding), the deadline is extended once to the formula's value. If the
  floor passes first, the call is `timeout`.

**Rule: supervision (D-b)**

- The caller's wait is a bounded wait on "result or deadline", never a blocking receive
  (`AnalysisWorker.next_event(until_monotonic_s=...)`).
- Killing, reaping and restarting the worker run on the supervisor's own thread, never on a caller's
  path.
- Decoding a path happens in the worker, so a blocked decode is bounded like scoring.
- **Tie between result and deadline.** A result fully received before the deadline is returned.
  Otherwise the call returns `timeout`.

**Rule: the worker**

`load` reads the model bytes once, then spawns one child process, the worker. The worker loads the
backend and keeps it loaded. Calls on one analyser are served one at a time, in arrival order.

**Rule: states (D-a)**

`WorkerSupervisor` in `worker.py` holds the states `starting`, `ready`, `busy`, `restarting`,
`failed`, `closing` and `closed`.

| From | Event | To |
|---|---|---|
| `starting` | the child is ready, and `load` returns | `ready` |
| `starting` | the start fails, or exceeds `worker_start_timeout_s` | none: `load` raises `AnalysisModelLoadError` |
| `ready` | a call is admitted and the child is alive | `busy` |
| `ready` | a call is admitted and the child died while idle | `restarting`; the call waits |
| `busy` | the outcome is fully received before the deadline | `ready` |
| `busy` | the deadline passes; the call returns `timeout`, and the child is killed | `restarting` |
| `busy` | the child dies; the call returns `model_error` | `restarting` |
| `restarting` | the child is ready | `ready` |
| `restarting` | the start fails, or exceeds `worker_start_timeout_s` | `failed` |
| `failed` | a call is admitted; one new start attempt is made | `restarting` |
| any open state | `close()` begins | `closing` |
| `closing` | the call in flight has ended, and the child is stopped | `closed` |

- **During a restart.** A call that arrives while the worker restarts waits for it, inside its own
  deadline. It gets its result if the worker comes back, `timeout` if its own deadline passes first,
  and `model_error` if the restart fails. A call that times out while queued or waiting neither evicts
  the worker nor cancels the restart.
- **Idle death.** A worker that dies while idle is restarted at the next call, in the same way. That
  costs one reload, and there is no error unless the restart fails.
- **A failed restart with no caller waiting.** It leaves the analyser `failed`. The next call triggers
  one new restart attempt and reports `model_error` if that attempt fails too.
- **Reload.** A restart starts from the bytes that `load` kept, so the file is not read again.
  Load-once holds while the worker is healthy.
- **Close.** These raise `AnalysisClosedError`, a subclass of `AnalysisUsageError`:
  - a call that arrives after `close()` began;
  - a queued call that had not started when `close()` began.

  `close()` lets the call in flight finish or reach its deadline. It is idempotent.
- **What a caller observes.** A caller never waits past its own deadline. After an eviction, within
  `worker_start_timeout_s` calls either succeed again or return `model_error`.

**Rule: process settings (D-d)**

- **The worker.** It runs at `worker_nice` (default 5: below the caller, but able to work beside a
  busy process on the same core; at 19, the lowest priority, a worker that shares one core with a
  single busy process gets about 1.4% of it and was measured failing to start within the 60 s
  limit). Its native thread pools
  are capped at `max_threads` (default 2), and every GPU is hidden from it. A nice value can only be
  raised relative to the caller's, so the worker runs at `max(worker_nice, caller nice)`.
- **Inline mode.** `isolation="inline"` is an explicit opt-in for callers that isolate SER themselves.
  It runs the backend in the caller's process and checks the deadline only between stages, so it is
  **not** a hard bound.
- **Inline never changes process-wide settings** (nice value, thread pools, environment): the caller
  owns its process. `BackendLoadRequest.max_threads` is `None` inline, and a loader then leaves thread
  settings alone.

**Rule: start-up and the compile cache**

- **Warm-up.** Both modes warm the backend up at `load`, before it returns. The first `analyze`
  then compiles nothing and imports nothing. In both modes `worker_start_timeout_s` bounds the
  load plus the warm-up. Inline, the budget is checked after the loader and after the warm-up:
  past it, the backend is closed and `load` raises `AnalysisModelLoadError`. In-process start
  cannot interrupt a stage that is already running, so inline `load` can return its error late
  by up to the length of that stage.
- **One trust decision.** The fast backend's feature code is compiled by numba on first use,
  and numba executes the compiled code it reads from its cache: whoever can write that cache can
  run code as the analyser's user. Inline `load` and the worker's start therefore go through one
  decision, `cache_policy.compile_cache`, and read compiled code only from a place that, as far as
  the process can tell at the moment of reading, only its own user could ever have written. Where
  that cannot be established the code is compiled in memory, the analyser works, and one WARNING
  says why the cache was not used and what to do. Preparing a cache at deployment is one `load`
  in either mode, so it goes through the same decision.
- **A new private namespace.** Compiled code lives in a directory named `ser-compiled` that this
  version creates itself, mode 0700 whatever the umask. It is looked for, in order:
  1. under the caller's `NUMBA_CACHE_DIR`;
  2. under the user cache directory (`$XDG_CACHE_HOME` or `~/.cache` on Linux, `~/Library/Caches`
     on macOS).

  Every directory above it, from `/` down and checked without following links, must be owned by
  the current user or root and not writable by group or others unless sticky; missing ones are
  created 0700. Root is accepted because root can change any file anyway; any other owner is
  refused, a package manager's or service account included, and so is the overflow user (65534)
  through which a user namespace shows the real root's files: each of those could replace what
  lies below, and the process cannot tell them apart from another user. The
  namespace itself must be owned by the current user with no group or other access. A location
  that fails is not used and not modified, and the next one is tried; a location that is private
  but cannot hold the namespace (read-only, for instance) is skipped silently. Where ownership
  cannot be checked (Windows), there is no cache.
- **Earlier caches are never used or modified.** A namespace found with wider permissions or
  another owner is refused with one WARNING that names it and says to delete it; a new private one
  is created on the next run. The directories earlier versions used (`ser-analysis-worker` under
  `NUMBA_CACHE_DIR`, `ser/numba` under the user cache) are never read: on the run that creates the
  new namespace, one WARNING names the old directory and says to delete it. From the next run on
  the namespace exists and the old directory is not looked at, so the WARNING does not repeat.
- **Each file, on the open file.** numba reads its cache through two methods of its cache file
  class; the analyser's cache class replaces both. Each file is opened below the namespace one
  directory at a time, relative to the directory already opened and without following links, and
  each directory is checked on its open descriptor (owned by the user, no group or other access).
  The file is opened without following a link, without blocking, and checked on that descriptor:
  a regular file, owned by the user, not writable by group or others, link count 1. The same
  descriptor is then read. A file or anything else at an entry name that fails is not read, and is never renamed,
  rewritten, deleted or replaced: that function compiles in memory for the rest of the process
  and nothing is written for it, and one WARNING per start names the entry and says its owner must
  remove it. Trust comes from the namespace having been private since this version created it,
  not from a file's current mode, so the WARNING says remove, not repair: making such a file
  private later does not make its bytes trustworthy. Before an entry is written, an existing one at
  that name is checked the same way and, if it fails, nothing is written for that function. A
  per-source directory that fails the check is neither read nor written, with one WARNING. The
  descriptor of every opened entry is closed on every path.
  Files are written 0600 to a new name and renamed into place, directories are created 0700.
- **Only there.** The analyser's cache class picks its location itself: `NUMBA_CACHE_LOCATOR_CLASSES`,
  `.numba_config.yaml` and numba's own fallbacks (the package `__pycache__`, numba's user-wide
  directory) are ignored, and the environment is not changed. Compiled code goes to the namespace
  or nowhere; it never goes beside the installed packages. When no location qualifies, or the
  per-source subdirectory below the namespace is not private or not writable, that code gets
  numba's `NullCache`, which neither reads nor writes, and is compiled on each start.
- **Whose functions.** The policy governs only functions defined in `librosa`, the numerical
  package SER imports (`ser._internal.utils.numerical.PACKAGES`). numba's cache constructor is
  replaced once, process-wide, by one that, for those functions, returns the trusted cache while a
  policy is in force and otherwise a deferred cache that compiles in memory and reads and writes
  nothing, and that the next load gives the policy. For every other function, in every thread,
  inside a load or not, it returns exactly what numba would: the same class, location and hits.
  The host's own `@njit(cache=True)` functions are therefore never redirected.
- **Imports.** SER imports librosa and numba only through `numerical.import_numerical` (a test
  checks every module), which always goes through Python's import machinery, so a module another
  thread is still importing is waited for. With `EAGER_IMPORT` set, librosa compiles while it is
  imported: numba is then imported and checked first, and the constructor replaced, before
  librosa. Otherwise nothing compiles at that import; if numba is imported meanwhile after all,
  the constructor is replaced as soon as numba's caching module has run. This covers
  `import ser.api`, inline and worker loads, deployment preparation and `ser analyze`.
- **How it is installed.** A load first checks the names below, then makes the trust decision. The
  worker puts its policy in force for its whole process before the loader runs; inline, the policy
  is in force only while `load` runs the loader and the warm-up, under a lock. Either way, librosa
  functions that already exist are given the policy, and functions created meanwhile keep it. If
  installation fails midway, what it did is undone; numba's constructor cannot be given back an
  inherited `__new__` once one was assigned (deleting it breaks construction in CPython), so the
  undo leaves a pass-through that behaves as numba's own. A library the caller imported before
  SER, and code the caller compiled before `load`, are the caller's.
- **The compiler's interface.** The policy relies on these numba names
  (`numerical.INTERFACE`): in `numba.core.caching`, `Cache` (`load_overload`, `save_overload`),
  `NullCache`, `FunctionCache._impl_class`, `CacheImpl.get_filename_base`, `IndexDataCacheFile`
  (`_load_index`, `_load_data`, `_save_index`, `_save_data`, `_data_name`, `_data_path`,
  `_open_for_write`), `UserProvidedCacheLocator` (`from_function`, `get_cache_path`,
  `get_source_stamp`, `get_suitable_cache_subpath`) and `_cache_log`; in `numba.core.dispatcher`,
  `Dispatcher.enable_caching`; in `numba.np.ufunc.ufuncbuilder`, `UFuncDispatcher.enable_caching`.
  They are checked before any process state changes. If one is
  missing nothing is changed, and the load raises `AnalysisModelLoadError` naming the installed
  numba version and saying this SER version cannot guarantee its compiled-code rule with it; an
  import that would compile at once (`EAGER_IMPORT`) raises `ImportError` with the same text, since
  it cannot otherwise avoid numba's own cache. Tested at run time with numba 0.63.1 (the locked
  version on Linux and Apple silicon); the names were also found, by reading the source, in 0.62.1
  (locked on Intel macOS) and 0.66.0. `pyproject.toml` allows numba `>=0.62,<0.67` (`>=0.63` on
  Python 3.13, 0.62 on Intel macOS); a clean install resolved numba 0.66.0 in November 2026, outside
  the version tested at run time.
- **Open: code outside the analyser.** Training and feature extraction outside `load` and
  `analyze` (for instance `ser._internal.features.feature_extractor`, which calls the fast
  backend's window extraction) still use numba's own cache settings. With no `NUMBA_CACHE_DIR`,
  numba keeps that cache in the `__pycache__` directory beside each cached function's source, inside
  the installed librosa package, when it can write there, and otherwise in its user-wide directory
  (`~/.cache/numba` on Linux). Whoever can write the installed packages can therefore write that
  cache: in a virtual environment its owner and, with the usual umask 002, the owner's group, since
  numba creates those directories 0775; in a system install, root, and each user's
  `~/.cache/numba` is created the same way. Bringing that code under the trust decision is separate
  work.
- **Open: the directories above the namespace** are checked by name when the location is chosen,
  not again on each read; between the two only the user or root could change them. Pinning them by
  descriptor from `/` is separate work. Compiled code an earlier version's inline analyser wrote
  directly in numba's layout under the caller's `NUMBA_CACHE_DIR` is not named in the upgrade
  WARNING, because it cannot be told apart from the caller's own numba caches there; it is never
  read.
- **No audio-derived data on disk.** librosa can cache function results, resampled audio
  included, in `LIBROSA_CACHE_DIR`. The worker removes that variable from its environment before
  librosa's cache module loads, so analysis in the worker never caches results. In-process, librosa
  decides at import which functions cache and nested calls go through those module bindings, so
  no uncached form can be called per call; inline `load` therefore raises `AnalysisUsageError`
  naming `LIBROSA_CACHE_DIR` while librosa's data cache is on, and changes nothing in the caller's
  process.
- **What a first start costs.** A first start compiles for roughly 30 CPU-seconds. A prepared
  private cache removes most of it: prepare it once at deployment with one worker load into a
  private, persistent `NUMBA_CACHE_DIR`; inline and worker share the namespace. A read-only
  deployment with no writable private cache pays the compile at every start. At
  low priority on a busy machine a cold start can exceed the default `worker_start_timeout_s` of
  60 s; the error raised then says to prepare the cache or raise that setting. No measurement on
  an idle machine exists yet.
- **Measured on a busy machine** (fast backend, 1 s clip, three fresh interpreters each, worker
  mode, a 16-core Linux machine shared with other work; measured once, not a test):

  | Cache | Worker priority | Load (s), three starts | Worker CPU (s) | 1-min load before |
  |---|---|---|---|---|
  | cold (empty private cache) | nice 19 | 34.7, 42.8, 48.5 | 38.5, 45.9, 50.4 | 12.5, 15.2, 17.9 |
  | cold | caller's (nice 5) | 43.0, 48.5, 48.5 | 45.2, 50.3, 51.1 | 11.7, 15.9, 20.5 |
  | prepared | nice 19 | 7.0, 7.7, 7.6 | 10.0, 10.9, 10.6 | 17.1, 16.9, 20.3 |
  | prepared | caller's (nice 5) | 6.9, 7.5, 7.3 | 10.0, 10.1, 10.2 | 16.7, 17.1, 20.6 |
  | none writable | nice 19 | 41.7, 44.7, 48.0 | 45.2, 47.5, 50.7 | 16.3, 18.4, 20.2 |
  | none writable | caller's (nice 5) | 40.8, 44.4, 37.6 | 44.1, 47.1, 41.1 | 14.8, 17.9, 16.8 |

  Worker CPU includes the worker's imports and model load, about 10 s with a prepared cache. The
  first and the tenth analysis took 0.17 to 0.35 s in every row.

**Reason**

- Section 2.2 makes the deadline part of the contract, and U9 says nothing hangs past it.
- Only another process can stop a native call that is stuck, and only a wait that never blocks can
  return on time while that process is killed.
- Naming each state settles what a caller observes in every race; the alternative is an implementation
  choice the consumer cannot see.
- The owner has decided that SER runs in its own process at the lowest priority, beside its consumer.
  That makes the worker's priority and thread cap part of the configuration. A process-wide cap applied
  inline would change the caller's other work.

**Reuse of what the repository has**

- Reused:
  - the spawn start method, as `fast_public_boundary.py` uses through `mp.get_context` (line 260);
  - `worker_lifecycle.terminate_worker_process` (line 136), called on the supervisor thread only.
- Not reused:
  - `worker_lifecycle.recv_worker_message` (line 34), because it blocks;
  - `run_process_setup_compute_handshake` (`worker_lifecycle.py:150`), and the medium and accurate
    `run_with_process_timeout`: each starts one process per call, which breaks load-once;
  - `run_with_timeout` (`worker_lifecycle.py:98`), which is thread-based and cannot stop native code;
  - the module-global `_SINGLE_FLIGHT_REGISTRY` (`fast_public_boundary.py:65`), because instances are
    independent (D15).
- Nothing in the repository sets a nice value or caps thread pools. The worker adds both.

**Tests (`test_analyzer_deadline.py` unless named)**

The supervisor deadline tests use an injected clock and controllable gates. The real-process test
holds worker eviction until both the hung call and a waiting call have returned.

| Pins | Test |
|---|---|
| The formula table | `test_deadline_is_the_floor_or_two_seconds_per_audio_second` |
| Both branches of the formula | `test_both_deadline_branches_allow_work_within_them` |
| A hung backend returns `timeout` on time; one restart and one file read | `test_a_hung_backend_times_out_on_time_and_the_worker_comes_back` |
| A queued call times out without evicting | `test_a_call_that_times_out_in_the_queue_does_not_evict_the_running_one` |
| A dead worker | `test_a_worker_that_dies_is_a_model_error_and_is_replaced` |
| A failed restart, then the retry | `test_a_failed_restart_is_a_model_error_and_the_next_call_retries` |
| Inline is not a hard bound | `test_inline_isolation_checks_the_deadline_between_stages_only` |
| Worker priority and thread cap | `test_analyzer_config.py::test_worker_runs_at_low_priority_with_capped_threads_and_no_gpu` |
| Inline leaves the caller alone | `test_analyzer_config.py::test_inline_mode_leaves_the_caller_process_alone` |
| Close and the closed error | `test_analyzer_runtime.py::test_close_is_idempotent_and_ends_the_analyzer`, `test_analyzer_runtime.py::test_close_waits_for_the_call_in_flight` |

### D4. Models load through one artifact protocol with digest-bound provenance (lead ruling 3; decision D-c)

**Rule: the protocol**

The model is loaded only through `ser._internal.analysis.artifact.open_model`. That function receives the
bytes that `read_model_file` read once. The `ArtifactFormat` protocol (`name`, `claims`, `open`) yields an
`OpenedArtifact`. Its `ModelManifest` carries:
- `identity`: the SHA-256 of the verified bytes, the model id, the label set id and the labels;
- `training_audio`: the audio form the model was trained on;
- `provenance`: the payload SHA-256, the encoder licence and the dataset licences. Each licence has a
  name, a licence, a licence class and a source.

The safe format is the seam that brief P2-4 fills.

**Rule: verification order**

1. Match `expected_sha256` if given.
2. Find the format that claims the bytes.
3. Require provenance whose payload digest matches the payload.
4. Require a complete licence record (decision D-c):
   - `encoder` is the encoder's licence, or the explicit `"none"`, which means no pretrained encoder
     was used;
   - at least one training dataset is listed;
   - every record has a non-empty `name` (the id an allow-list matches on), `licence` and `source`,
     and a known `licence_class`.

   An incomplete record is `AnalysisModelLoadError`, not a warning, even with the opt-in.
5. Require `model_id` and `label_set_id`.
6. Require the artifact's profile to match.
7. Require canonical training audio (D6).

**Rule: the licence allow-list hand-off**

`UtteranceAnalyzer.inspect_model(...)` returns the manifest without starting a backend. The caller checks
the licences against its own allow-list. It then calls `load(expected_sha256=...)`, so that the bytes that
load are the bytes it inspected. SER keeps no allow-list. A caller that already knows the digest passes
`inspect_model(expected_sha256=...)` too: a file with another digest is refused, as by `load`, before anything
in it is deserialised.

**Rule: pickle**

Pickle is trusted legacy plumbing only. Without `allow_legacy_baseline=True`, a pickle is refused, with
`AnalysisModelNotConformingError`, before any unpickling. With the opt-in it loads as a baseline (D6).
It never satisfies provenance.

**Reason**

Section 2.2 rules out pickle and requires a licence gate before analysis. Binding the provenance to the
digest means it describes the bytes that run. An allow-list can only judge what is recorded, so a
missing entry must stop the load rather than pass as "no restriction".

**Tests (`test_analyzer_load.py`, with synthetic artifacts)**

- `test_safe_artifact_manifest_is_its_verified_identity_and_licence`
- `test_inspection_reads_the_licence_without_loading_the_model`
- `test_allow_list_hand_off_pins_the_inspected_bytes`
- `test_unverifiable_safe_artifacts_never_load`: tampered, missing or incomplete provenance (encoder
  unrecorded, no datasets, a dataset without id, licence or class), with and without the opt-in
- `test_a_model_without_a_pretrained_encoder_says_so`
- `test_safe_artifacts_must_name_model_and_label_set`
- `test_an_artifact_for_another_profile_is_a_load_error`
- `test_a_pickle_is_refused_before_it_is_unpickled`: a booby-trapped pickle

### D5. `model_sha256` is the identity; `model_id` is a label (decision D-c)

**Rule**

- **Identity.** `model_sha256` is the SHA-256 of the bytes that were loaded, in full lower-case hex. It
  is the identity of a model.
- **`model_id`.** It is a label chosen by whoever built the model and is not promised unique. A safe
  artifact's `model_id` is copied verbatim, so two different files may share it. A consumer keys stored
  results on the pair (`model_id`, `model_sha256`).
- **Safe artifacts.** These must carry `model_id` and `label_set_id`.
- **Baselines.** The id is `baseline:<name>@<full sha256>`. `<name>` is the artifact's `model_id`, else
  the legacy envelope's `model_revision` (`ArtifactMetadata.model_revision`), else
  `<profile>-<backend_id>`.
- **Legacy label sets.** `label_set_id` is `"labels:" + sha256(json.dumps(sorted(set(labels)), separators=(",", ":")))`.

**Reason**

SER cannot make a builder's label unique; a digest is unique without coordination. A 12-hex prefix is
not guaranteed unique. The canonical JSON form cannot collide the way a delimiter-joined list can.

**Tests (`test_analyzer_load.py`)**

- `test_legacy_pickle_loads_only_as_a_baseline_with_exact_ids`
- `test_legacy_model_revision_names_the_baseline`
- `test_baseline_ids_carry_the_digest_and_label_set_ids_follow_the_labels`

### D6. Canonical audio only; non-canonical models are baselines on opt-in (lead ruling 6)

**Rule**

The analyser always converts input to canonical audio, and there is no model-native path. A model whose
recorded training audio is not canonical raises `AnalysisModelNotConformingError`. A model whose training
audio is unknown, as with today's pickles, raises the same error. Not canonical means any of:
- a rate other than 16 kHz;
- more than one channel;
- no record that the model went through the canonical conversion.

Either kind of model loads only with `allow_legacy_baseline=True`. It is then marked by the `baseline:`
prefix of its `model_id`. The schema stays closed: no new field is added.

The existing `fast` model is a plumbing baseline only. It is uncalibrated and is not a conforming model.

**Reason**

The existing reader keeps the source rate (`audio_utils.py:104`), and the training feature path accepts
it (`data_loader.py:497`). Today's model may therefore have been trained on audio that inference would
not produce. A silent fallback would hide that difference.

**Tests (`test_analyzer_load.py`)**

- `test_non_canonical_training_audio_is_a_baseline_on_opt_in_only`
- `test_legacy_pickle_loads_only_as_a_baseline_with_exact_ids`

### D7. One canonical conversion seam (lead ruling 5)

**Rule**

Both input forms pass, in native channels and at the native rate, through
`ser._internal.utils.audio_utils.to_canonical_audio(samples, sample_rate, *, channel_axis=1)`. That is
brief M5-1's seam. It is frames-first, never guesses the layout, and raises `ValueError` on invalid input.

`ser._internal.analysis.audio_input` calls it as `audio_utils.to_canonical_audio`, and re-exports
`CanonicalAudio` and `CANONICAL_SAMPLE_RATE` from the same module. Nothing mixes down or resamples
before it. Training uses the same function: fast and medium training decode the file, cut the segment
at the native rate, then convert ([ADR 0008](0008-encoder-weights.md)).

It is called exactly once for each call that passes step 2 of the input order in D11, and not at all
otherwise (decision D-e).

**Reason**

If training and inference both use one conversion, they cannot drift apart. Mixing down before the seam
would make it something other than the shared train and inference conversion.

**Tests (`test_analyzer_inputs.py`)**

| Pins | Test |
|---|---|
| Native channels and rate reach the seam; mono 16 kHz comes out | `test_native_channels_and_rate_reach_the_shared_seam` (a spy at the seam) |
| A signal-sensitive backend agrees within 0.05 across 8, 16, 44.1 and 48 kHz, for arrays and files | `test_every_input_rate_is_resampled_to_the_same_scores` |
| Unequal stereo channels give the mix, not one channel | `test_stereo_is_mixed_by_the_canonical_conversion_not_by_dropping_a_channel` |
| Empty and out-of-range sources never reach the seam | `test_out_of_range_sources_are_classified_before_conversion` |
| Medium training feeds the encoder the seam's output for a 48 kHz stereo file, segment cut first | `test_encode_medium_sequence_feeds_canonical_16khz_audio_from_a_48khz_file`, `test_medium_segment_is_cut_before_canonical_conversion` (`test_medium_feature_dataset.py`) |

### D8. Inputs and misuse

**Rule**

`analyze(path)` takes a `str` or an `os.PathLike`. `analyze(samples, *, sample_rate_hz=...)` takes a
one-dimensional `float32` array and a positive `int` rate.

The following raise `AnalysisUsageError`:
- other dtypes (float64 included), other shapes and lists;
- a missing, non-positive, float or `bool` rate;
- a path given together with a rate.

`language` is `None`, `"en"`, `"es"` or `"pt"`, and any other value raises (lead ruling 8). The
normalised hint reaches the backend's `score(..., language=...)`.

**Reason**

Rejecting float64 leaves the precision loss to the caller. Rejecting an unknown hint keeps caller mistakes
visible; a caller that wants leniency can map unknown hints to `None`.

**Tests (`test_analyzer_inputs.py`)**

- `test_malformed_arguments_are_usage_errors`
- `test_unknown_language_hint_is_a_usage_error`
- `test_the_language_hint_reaches_the_backend`
- `test_wav_path_may_be_str_or_pathlike`
- `test_samples_and_float_wav_of_the_same_audio_give_the_same_record`
- `test_integer_pcm_wav_is_accepted`

### D9. The utterance record

**Rule**

`UtteranceRecord` describes records emitted as `ser.utterance/v2`.
`utterance_record_json_schema(version)` returns the closed Draft 2020-12 schema
(`additionalProperties: false`), defaulting to v2. An unknown version raises `ValueError`.

- **Changes.** Adding, removing or retyping a field requires a new `schema_version`.
- **Reading old records.** The v1 schema is unchanged. V2 adds the model policy and two statuses;
  validate stored v1 records by passing `"ser.utterance/v1"`.
- **Readers of v1 only.** Every record emitted from this version on declares `ser.utterance/v2`,
  `ok` and input-error records included. None validates against the v1 schema: the version constant
  differs and v1 is closed to the two policy fields. A consumer that accepts only v1 refuses all of
  them, so it must accept v2 before it upgrades.
- **`ser_version`.** This is `ser.__version__`. Its SemVer promise is that of `docs/api-stability.md`.
- **`dimensions`.** This remains `null`; real valence and arousal need a later record version.
- **Failure statuses.** Any status other than `ok` carries `null` for `labels`, `top_label`, `confidence`
  and `frames`. It still carries every identity field, `audio` as far as known, and `timing_ms`.
- **Model policy.** Every v2 record includes `confidence_floor` and `proven_language_set_id`. An
  undeclared value is `null`; legacy pickles declare neither. `inspect_model` exposes the floor, set
  identifier and member languages on `ModelManifest`.
- **Withheld output.** Only `language_unproven` and `low_confidence` carry `unaccepted_model_output`.
  It contains `scores` (validated, normalized utterance scores per label), `confidence` (the
  maximum of those scores) and `language` (the caller's hint, or `null`). It is not a verdict.
  Its type is exported as `ser.api.UnacceptedModelOutput`.
  The policy fields and the recorded confidence and hint support re-evaluation with the
  identified language set, without running inference again.
- **Timing (decision D-f).** The clock is `time.monotonic_ns`, floored to whole milliseconds.
  - `timing_ms.features` covers decode, conversion and extraction. `timing_ms.predict` covers scoring.
  - A stage that never started reports 0.
  - When the worker is killed or dies, a stage the worker reported finished keeps its time. The
    interrupted stage runs until the parent stopped waiting.

**Reason**

A closed, versioned schema lets consumers rely on the exact shape. Timing is the only field excluded from
determinism.

**Tests**

- `test_record_schema.py`, all of it. This includes:
  - a fixed v1 fixture;
  - every identity field;
  - every failure status, with each label field set wrongly;
  - integral floats as JSON integers but not as record ints.
- `test_analyzer_record.py::test_ok_record_meets_every_record_clause`
- `test_analyzer_record.py::test_timing_reports_features_and_predict_separately`
- `test_analyzer_record.py::test_records_of_two_models_on_the_same_audio_each_name_their_model`
- `test_analyzer_record.py::test_record_names_the_schema_and_ser_versions`

The in-repository schema validator is a tested subset of Draft 2020-12, and it adds no dependency (lead
ruling 10). Schema checks and Python-type checks are separate assertions.

### D10. Scores have one authority; frames are descriptive (lead ruling 9)

**Rule: scores (decision D-f)**

The backend's utterance scores are the one authority for `labels`, `top_label` and `confidence`. Ties go
to the alphabetically first label.

A backend's scores, for the utterance and for each frame, must meet all of these:
- the keys are exactly the label set;
- every value is finite and in `[0, 1]`, except that a value within 1e-9 of that range is rounding
  and is clamped into it before the sum is checked;
- the values sum to 1 within 1e-6.

The frames must not leave a gap from 0 to the duration, and must not lie outside it.

Anything else is `model_error`. Valid scores are clamped into `[0, 1]` and divided by their sum before
they are written, so every score in a record lies in `[0, 1]` and every record satisfies the schema.

**Rule: frames**

Frames are descriptive and together cover `[0, duration_s]`. A backend that scores the whole utterance
returns one frame.

For `fast`, frame `k` starts at `k × 1 s` and ends at `min(start + 3 s, duration_s)`. Frames are added
until one reaches the duration, so the tail frame is truncated. The 3 s size and 1 s stride come from
`artifact_envelope.py:27-28`.

**Rule: pooling for `fast`**

`fast` pools its frames with the coverage-weighted mean. Every instant of the utterance weighs the same,
so overlapping windows do not overweight the middle.

**Rule: calibration**

For a safe `fast` model with the ADR 0004 calibration extension, the backend scales each frame's
logits before computing its probabilities. The utterance probabilities pool those calibrated frames
using the same coverage weights. Existing safe artifacts without the extension and legacy `fast`
models return their original scores.

**Reason**

Pooled frame scores and separately calibrated utterance scores must not compete as authorities. A plain
duration-weighted mean would overweight audio that overlapping windows cover several times.
Renormalising only within 1e-6 removes rounding noise without hiding a broken backend. The 1e-9 margin
on each value is for rounding only: pooling a fully confident `fast` model over unevenly overlapping
frames gives `1.0000000000000002` for a 5.9 s clip, and the coverage-weighted mean's rounding stays below
1e-13 for any utterance up to the default 120 s limit.

**Tests (`test_analyzer_record.py`, unless named)**

| Pins | Test |
|---|---|
| The `fast` frame layout | `test_fast_frame_layout`, `test_fast_records_use_the_fast_frame_layout` |
| The pooling rule | `test_coverage_weighted_mean_weighs_every_instant_once`, `test_fast_utterance_scores_are_the_coverage_weighted_mean_of_its_frames` |
| The tie-break | `test_ties_go_to_the_alphabetically_first_label` |
| The backend is the authority | `test_backend_utterance_scores_are_the_authority_for_top_label` |
| Invalid scores are `model_error`, including a value above 1 within the sum tolerance | `test_analyzer_statuses.py::test_invalid_backend_scores_are_a_model_error` |
| Valid scores are renormalised | `test_valid_scores_are_renormalised_before_they_are_written` |
| Rounding outside `[0, 1]` is clamped; a fully confident model scores 1 | `test_scores_outside_unit_interval_by_rounding_are_clamped`, `test_fully_confident_fast_model_scores_one` |

### D11. Statuses, exceptions and their order

**Rule: input order (decision D-e)**

Each call goes through these steps in order. The first step that decides the outcome ends the call.

1. **Validation.** Type, dtype, shape and sample rate are checked. A violation raises
   `AnalysisUsageError` (D8).
2. **Duration.** A path is first decoded, in the worker. A file that is missing, empty or a directory,
   whose header or payload is truncated, or that is not audio, is `unreadable`. A valid-shape array with zero samples is `too_short`, without conversion. So is any
   source whose duration is below `min_duration_s`. A source above `max_duration_s` is `too_long`,
   without conversion. Both limits are inclusive.
3. **Conversion.** The source is converted exactly once through the seam (D7). A `ValueError` from the
   seam, as for NaN or infinite samples, is `unreadable`.
4. **Silence.** It is decided on the canonical mono signal, by strict less-than (D12).
5. **Scoring.** The backend scores the audio. If it raises, if the worker dies, or if the scores are
   invalid (D10), the status is `model_error`.
6. **Language eligibility.** With valid scores, a declared proven-language set gives
   `language_unproven` if the caller's hint is missing or not a member. There is no language detection
   or fallback. Malformed hints raise at validation (D8). An undeclared set skips this check.
7. **Confidence.** A declared floor gives `low_confidence` when the record's confidence is strictly
   below it (`<`). At equality the result is `ok`. There is no rounding or tolerance band: results near
   the floor can fall on different sides under different thread settings. An undeclared floor skips
   this check. If neither check withholds the verdict, the result is `ok`.

`timeout` takes precedence over steps 6 and 7: they apply only to a valid scoring outcome
received before the deadline (D3).

`audio.duration_s` and `audio.input_sample_rate_hz` are the source's values whenever they are known,
including on `too_short` and `too_long`. Otherwise they are `null`.

**Rule: exceptions**

Programming errors and unusable models raise. All exceptions derive from `AnalysisError`:

| Exception | When |
|---|---|
| `AnalysisUsageError` | a misuse (D8); an invalid config; a profile without a backend |
| `AnalysisClosedError`, a subclass of `AnalysisUsageError` | a call made, or still queued, when `close()` began (D3) |
| `AnalysisModelUnavailableError` | no model is configured, or the file is missing. SER never downloads one |
| `AnalysisModelLoadError` | the model cannot be read or started, or does not match its profile |
| `AnalysisModelNotConformingError`, a subclass of `AnalysisModelLoadError` | the cases in D4 and D6, or a safe model that records no feature subset. The latter is refused even with the opt-in. |

Errors are raised `from None`, and their messages contain no caller paths. A traceback therefore
reveals nothing through `__cause__`.

`ser analyze` exits 2 when it refuses a missing, unreadable, invalid or incompatible model,
including a digest mismatch or a baseline that requires opt-in. It writes one line,
`ser: error: <reason>`, to stderr and leaves stdout empty. Worker startup and other
operational failures exit 1.

`KeyboardInterrupt` and `MemoryError` propagate unchanged in inline mode. In worker mode they happen in
the child and are reported as `model_error`.

**Tests**

- `test_analyzer_statuses.py`, all of it
- `test_analyzer_config.py::test_limits_apply_exactly_at_their_boundaries`
- `test_analyzer_load.py`, from `test_missing_model_file_fails_at_load` to `test_a_second_backend_serves_its_own_profile`
- `test_analyzer_runtime.py::test_interrupts_and_memory_errors_propagate_inline`

### D12. Silence (lead ruling 7, provisional)

**Rule**

A record is `silent` when the RMS of the canonical mono samples is strictly less than `silence_rms_dbfs`.
The RMS is taken before any feature transform, with full scale 1.0, as `20·log10(rms)` dBFS. The default
is -60 dBFS, and it is configurable.

**Reason**

A threshold is needed so that silence does not produce confident labels. The number is provisional. It
must be validated on real quiet recordings before anything relies on it; this is not an owner decision.

**Tests**

`test_analyzer_config.py::test_limits_apply_exactly_at_their_boundaries` checks levels just above and just
below the configured threshold. Exact equality is an acceptance item (below).

### D13. Configuration: enforced limits apart from measured targets (lead ruling 4)

**Rule: limits**

`AnalysisConfig` holds the enforced limits. Their defaults are:
- `min_duration_s=0.3` and `max_duration_s=120.0`, both inclusive;
- `timeout_floor_s=10.0` seconds and `timeout_per_audio_second=2.0` seconds per second of audio.
  Both must be above 0 and at most 86400. `load` raises `AnalysisUsageError` naming the field
  and its bound for any other value.
- `silence_rms_dbfs=-60.0`;
- `isolation="worker"`;
- `max_threads=2`;
- `worker_nice=5`;
- `worker_start_timeout_s=60.0`, above 0 and at most 86400 (one day, a wait every supported
  platform accepts); `load` refuses any other value with `AnalysisUsageError`, as it refuses
  the other invalid values of the configuration.

**Rule: targets**

`AnalysisConfig.targets` (`AnalysisTargets`) holds targets that are measured by the performance harness
and never enforced:
- `p95_real_time_factor=0.5`;
- `cold_start_s=20.0`;
- `steady_memory_bytes=1_000_000_000`, which is 1.0 GB in decimal bytes.

**Rule: device and validation**

Analysis is CPU-only, and no field selects a device. An invalid value raises `AnalysisUsageError` at
`load`.

**Reason**

The plan's numbers stand as defaults until measured; that is the owner's decision of 2026-11-28. Keeping
targets apart from limits prevents a measurement goal from being read as a guarantee. Byte units remove
the MB/MiB ambiguity. `worker_start_timeout_s` is new here and proposed.

**Tests (`test_analyzer_config.py`)**

- `test_invalid_configuration_is_a_usage_error`: 23 cases
- `test_limits_apply_exactly_at_their_boundaries`
- `test_performance_targets_are_not_enforced`

### D14. Load once, quiet and offline

**Rule**

- **Loading.** The file is read once, at `load`. In worker mode the backend is deserialised once per
  worker start; the parent also unpickles a legacy baseline once, for its metadata. After that, `analyze`
  does not need the file.
- **Network.** No network access, during `load` or `analyze`.
- **Output.** Nothing goes to stdout or stderr, and no file is created or deleted, including temporary
  files, with two exceptions at `load`: the private compile cache described in D3 and D16,
  and in worker mode the named semaphore that multiprocessing creates and removes again in shared
  memory while the worker starts (`/dev/shm/sem.*`, mode 0600, on Linux). `analyze` writes nothing.
  The tests observe writes made through Python (an audit hook in the caller and in the worker) and
  list their own directories afterwards. They cannot see a native write outside those
  directories, the shared-memory semaphore, or pages a library maps.
  SER suppresses Numba's `FNV hashing is not implemented in Numba` warning for the lifetime of
  its CLI and analysis worker processes, and only during SER's own imports and feature extraction
  in a host process. A host's own use of Numba retains its warning behavior.
- **Logging (decision D-g).**
  - Analysis logs under `ser._internal.analysis`. SER sets no level and adds no handler, so the default
    effective level is WARNING.
  - A record at WARNING is written only for a worker eviction, death or failed restart, and at worker
    start for each compile-cache location or file not used (D3). Every other record is DEBUG; a
    healthy call writes nothing at WARNING or above.
  - No record at any level, no exception message and no metric carries audio, file contents,
    caller-supplied paths (except the compile-cache directory a D3 WARNING tells the user to
    delete or repair) or backend content (backend exception text, features, scores). This holds in
    the parent and in the worker.
  - Warning filters are preserved. Each opted-in legacy pickle open via `load` or `inspect_model` emits one path-free `FutureWarning` at the caller’s line in the caller’s process. Workers and `analyze` emit none. `ser analyze` prints the notice of its own model load as a stderr line instead; any other load, nested in, concurrent with or after that one, still warns.
- **Determinism.** For the same input, model, SER version and thread configuration, the record is
  identical apart from `timing_ms`. In worker mode the thread configuration is the worker's
  `max_threads`. Inline analysis uses the caller's native thread pools as configured by the caller
  (D3). Across thread configurations, every corresponding utterance label score, confidence and
  frame label score differs by at most 1e-6 in absolute value. All other fields except `timing_ms`
  and `top_label` are identical. If the reference record's highest score exceeds its runner-up by
  more than 2e-6, every configuration returns the reference record's top label. At or below that
  margin, each configuration returns the label of its own highest score.

**Reason**

The consumer embeds SER beside a voice-reply path and must see neither side effects nor reloads.
Section 2.2 sets the default level to warning and bans content from logs, errors and metrics. A
restart is the one event an operator needs to see.

**Tests (`test_analyzer_runtime.py`)**

- `test_the_model_is_read_and_started_once_for_many_analyses`: 100 calls
- `test_inline_loads_the_backend_once`
- `test_the_model_file_is_not_needed_after_load`
- `test_load_and_analysis_use_no_network`: an audit hook
- `test_nothing_is_printed_or_written`: read-only working directory and `TMPDIR`
- `test_logging_and_warnings_are_left_alone`
- `test_results_are_deterministic`

**Tests (`test_analyzer_startup.py`)**

One real start per mode. Each case runs a fresh interpreter with its own home, working, temporary
and cache directories, so nothing is compiled beforehand, and sets its own start budget. An audit
hook in that interpreter (and in the worker it spawns) records every write, and refuses those
outside the case's allowed directories.

- `test_a_worker_writes_compiled_code_only_to_its_private_cache_and_no_audio_data`: with
  `NUMBA_CACHE_LOCATOR_CLASSES=InTreeCacheLocator` and librosa's data cache on, at 16 and 22.05 kHz
- `test_inline_warms_up_at_load_so_the_first_analysis_compiles_and_writes_nothing`: no compile
  event and no new import in the 1st or 10th call; no write after `load`
- `test_inline_refuses_to_load_while_the_audio_cache_is_on`

**Tests (`test_analyzer_cache_policy.py`)**

No real start. Placement, earlier caches and the per-file check on temporary directories. The
trust decision in a fresh interpreter compiling one small function under the same audit hook,
through the inline session and through the worker's placement: cache hits are counted, so a test
fails if anything is read from a location others could write, from a file that fails the check,
from an earlier version's directory, or after the source changed. The worker's start order, the
timeout message and the inline budget with fake loaders and a fake clock.

`test_compile_cache_fixture.py` runs two test sessions with `NUMBA_CACHE_DIR` exported: each
compiles into its own private cache under its own temporary base, and the exported directory is
unchanged.

**Gaps**

The audit hook sees writes made through Python only. Each startup case also lists its own
directories at the end, which catches a write there by any means, but not one elsewhere. The
semaphore that multiprocessing creates in `/dev/shm` is not covered (D14, Output).

Memory growth of under 5% across many calls is measured by the C7 harness, not here. The audit hook sees
only the parent. The worker's load count, I/O, network and logs are acceptance items (below).

The parent-pipe watcher needs the Python interpreter lock. On POSIX, a job also arms a kernel
alarm through its deadline, rounded up to a whole second, plus one second of grace, when that
value fits the alarm's signed integer argument. This bounds
a job that holds the lock after its parent dies without changing the caller's deadline. Linux
also has a kernel parent-death signal. On other platforms, a lock-holding hang outside an active
job (for example during warm-up or shutdown), or on a platform without `signal.alarm`, has no
such backstop.

### D15. Synchronous and thread-safe; instances are independent

**Rule**

`analyze` is synchronous; async callers use `asyncio.to_thread`. Calls on one instance run one at a time,
and their results equal sequential results.

Separate instances share no lock or registry. Each has its own worker, and memory doubles.

**Reason**

The work is CPU-bound, and SER cannot size a hidden pool well for its caller.

**Tests (`test_analyzer_runtime.py`)**

- `test_one_analyzer_can_be_shared_by_threads`
- `test_two_analyzers_in_two_threads_are_independent`
- `test_inline_calls_on_one_instance_never_overlap_in_the_backend`
- `test_inline_instances_do_not_serialise_each_other`

### D16. A second backend (`medium`)

**Rule**

`AnalysisBackend` is a protocol with three methods:
- `extract(audio: CanonicalAudio, *, deadline_monotonic_s)`;
- `score(features, *, language, deadline_monotonic_s) -> BackendScores`;
- `close()`.

`backend_loaders()` maps each supported profile to a module-level loader, which pickles by reference
into the worker. `fast` and `medium` are registered; `accurate` and `accurate-research` raise
`AnalysisUsageError`.

**Rule: the `medium` backend**

- **Encoder loading.** The shared verified loader (ADR 0008) loads the frozen XLS-R encoder once per
  backend instance from the model's recorded repository and commit in the local cache. It reads
  `model.safetensors` and checks the default encoder's weights and configuration against their
  pinned digests. The files come from one snapshot. A missing or refused encoder raises
  `AnalysisModelLoadError` during `load` without network access. Medium requires `ser[medium]`.
- **Startup isolation.** Before importing the model libraries, the worker sets `TMPDIR`,
  Python's temporary directory and `TORCHINDUCTOR_CACHE_DIR` inside the private compile cache.
  It sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and caps the Torch CPU threads to
  `max_threads`. Inline startup uses the same private cache for `TORCHINDUCTOR_CACHE_DIR` and
  Python's temporary directory, then restores their previous values or absence. The caller's
  `TMPDIR` is untouched in both modes, and inline keeps the caller's Torch thread settings.
- **Audio and long clips.** Input enters through the canonical 16 kHz mono seam (D7) before reaching
  the encoder. Utterances above `max_duration_s` return `too_long` before conversion (D11). Within
  `[min_duration_s, max_duration_s]`, audio longer than the encoder's chunk window (default 30 s) is
  encoded in sequential bounded chunks by `XLSRBackend.encode_sequence` with contiguous timestamps.
  A final chunk shorter than the encoder's convolution input is zero-padded without changing its
  timestamps or the record's duration.
- **Frames and pooling.** Encoded frames are grouped into deterministic temporal windows (default
  1.0 s size, 1.0 s stride) and pooled with `mean_std_pool` (`2 * hidden_size` features). Per-window
  class probabilities are scored by the loaded head (`ser._internal.analysis.medium_head` seam) and
  combined into utterance-level scores with `coverage_weighted_mean` (D10).
- **Deadline and isolation.** `medium` uses the analyser's persistent worker and deadline (D3)
  rather than spawning a subprocess per call.
- **Core import isolation.** Importing `ser.api` does not import `torch` or `transformers`; both are
  loaded lazily inside the `medium` backend loader.

Use `UtteranceAnalyzer.load(profile="medium", model_path=...)`. A trusted legacy medium pickle
requires baseline opt-in (D4). The analyser passes the verified payload to the backend, which
deserialises the head from those bytes. Medium records use the same v2 record builder and
manifest reading policy as fast (D9 and D11). The safe-file reader serves fast today. The
medium contract tests supply a verified data-only head payload through a test format.

**Tests (`test_analyzer_load.py`, `test_medium_backend.py`, `test_medium_analyzer_offline.py`)**

- `test_a_second_backend_serves_its_own_profile`
- `test_profile_without_an_analysis_backend_is_a_usage_error`
- `test_medium_backend.py`: stand-in encoder contract, 48 kHz to 16 kHz conversion, chunking and
  record duration limits, missing-cache failure at `load` with no network, worker mode, and
  subprocess proof that `import ser.api` loads neither `torch` nor
  `transformers`
- `test_medium_startup.py`: private compiler-cache placement in both modes, restored inline
  environment and startup with an unwritable caller `TMPDIR`
- `test_medium_analyzer_offline.py`: opt-in integration test with the real cached XLS-R encoder and
  all socket operations blocked via `sys.addaudithook`

### D17. `infer()` is unchanged

`ser.api.infer()` keeps its behaviour, and this change does not deprecate it.

## Acceptance items for the implementation

The tests below cannot be proven tight while the analyser is a stub, because an expected failure hides
any other error. Brief A1-2 makes each one real against the actual analyser, and the adversarial review
checks each one.

1. **Gated events (D3).**
   - Inject the supervisor's clock.
   - Add controllable gates for a blocked decode, a queued call, blocked scoring and a blocked restart.
   - Assert each D3 transition, including the result-versus-deadline tie, idle death, a failed restart
     with nobody waiting, and arrival order.
   - Assert that the caller's return never waits on kill, reap or restart.
2. **One real-process smoke test (D3).** A hung child produces a `timeout` record before eviction
   completes. A call waiting for that eviction also returns `timeout`, and a later call succeeds
   after restart.
3. **Load count over 100 calls (D14).** The child's own model-load count, counted inside the worker, is
   1 over 100 healthy calls. A wrapper count does not satisfy this.
4. **Child isolation (D14).**
   - The child makes no network connection.
   - The child creates and deletes no files, with I/O observed in the child.
   - `TMPDIR` is redirected to an empty directory that is still empty afterwards.
5. **Content sentinels (D14, decision D-g).**
   - Put a sentinel in the path, the backend's exception text and the backend's scores.
   - Capture logs at every level, DEBUG included, in the parent and in the worker, plus exception
     messages.
   - Assert the sentinel appears in none of them.
6. **Samples at the seam and at the backend (D7, D11).**
   - Do this for array input and for an integer PCM file.
   - The seam receives the source samples and rate.
   - The backend receives exactly the seam's output.
7. **Stereo cancellation (D7).** Opposite-phase stereo channels mix to silence and give `silent`, which
   proves that the channels were mixed and not one dropped.
8. **Exact silence equality (D12).** A signal whose canonical RMS equals the threshold exactly (for
   example, full scale at 0 dBFS) is not `silent`.
9. **Scores (D10).**
   - Asymmetric frame windows, where the coverage-weighted mean differs from the plain mean.
   - A tie, observed through a public record.
   - Utterance and frame scores that disagree, so that the record follows the utterance scores.
   - An invalid frame probability alongside valid utterance scores.
10. **Context exit (D2).** Leaving a `with` block closes the analyser before any explicit `close()`; a
    later redundant `close()` is a no-op.

## Hand-offs to other work

- **The caller.** It schedules analysis off its reply path. A failed start is a typed exception from
  `load`; after that, every call yields exactly one status.
- **The consumer's adapter.** It translates any failure status or exception to "no emotion". It adds no
  fields to the record. This is pinned by the adapter's acceptance tests, which are external.
- **A1-3 (batch).** It owns atomic rows and restart keys, and relies on the bounded lifecycle of D3. U10
  is tested there.
- **External tests.** U12 (consumer integration) and U13 (licence records, on top of D4's hand-off) are
  tested outside this repository's unit suite.
- **Performance and memory (U7, U8).** The C7 harness measures these against the targets in D13.
- **Calibration (U11).** M5-2 provides it.

## Consequences

- Consumers get one call, one closed versioned record, and a hard time bound.
- Each analyser costs one extra process and its resident model.
- A conforming model needs the P2-4 safe artifact and M5-1 canonical training. Until both land, only a
  baseline loads, and only on explicit opt-in.

## Open questions

1. `worker_start_timeout_s=60.0` is proposed here and is not in the plan.
2. -60 dBFS awaits validation on real quiet recordings (D12).
3. Network and file isolation of the worker are pinned only through acceptance item 4.

## Opt-in `ser.utterance/v3` (continuous dimensions and uncertainty)

Existing callers stay on `ser.utterance/v2` by default (`AnalysisConfig.schema_version = "ser.utterance/v2"`,
`dimensions: null`, unchanged key set). Callers opt into `ser.utterance/v3` either via
`AnalysisConfig(schema_version="ser.utterance/v3")` or via `UtteranceAnalyzer.analyze_v3(...)`
(which returns a statically typed `UtteranceRecordV3`). The published Draft 2020-12 JSON Schema
is available from `utterance_record_json_schema("ser.utterance/v3")` and packaged at
`ser/schemas/utterance.v3.schema.json`.

- **Continuous `dimensions` (`UtteranceDimensions | None`):**
  - Populated **only** from a standalone bounded `vad_trunk` (`ln_gelu_tanh`, ADR 0004), never from
    a legacy unbounded shared-trunk `vad_head`.
  - Exact keys `{"valence", "arousal", "dominance"}`, each finite and bounded in `[-1.0, 1.0]`.
    Tiny floating-point rounding drift within `1e-9` of `[-1.0, 1.0]` is clamped; non-finite or
    further out-of-range values fail closed to `status == "model_error"`.
  - Utterance `dimensions` are pooled across frames using the exact same coverage weights `w_f` as
    `labels`.
  - Key presence is uniform across all three shapes: `dimensions` is always present (nullable) on
    top-level `UtteranceRecordV3`, on every `UtteranceFrameV3` (all-or-nothing: non-null on every
    frame iff top-level `dimensions` is non-null), and on `UnacceptedModelOutputV3` (present only
    for `low_confidence` and `language_unproven`).
- **Calibrated `uncertainty` (`UtteranceUncertainty | None`):**
  - Present on top-level `UtteranceRecordV3`; non-null when `status == "ok"` and `null` on every
    non-`ok` status.
  - Exact math from calibrated `labels` (length `K >= 1`, natural logarithm `ln` in **nats**, with
    `0 * ln(0) = 0`):
    - `entropy = max(0.0, -sum_{p_i > 0} p_i * ln(p_i))`
    - `normalized_entropy = 0.0` if `K <= 1` else `clamp(entropy / ln(K), 0.0, 1.0)`
    - `top2_margin = clamp(p_(1), 0.0, 1.0)` if `K == 1` else `clamp(p_(1) - p_(2), 0.0, 1.0)`
      where `p_(1) >= p_(2)` are the largest two label probabilities.
- **Non-`ok` verdict-null invariant:** Every status other than `"ok"` carries `None` in `labels`,
  `top_label`, `confidence`, `frames`, `dimensions`, and `uncertainty`.
