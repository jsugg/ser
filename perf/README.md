# SER performance harness

Measures how long `UtteranceAnalyzer` takes on one machine, for one model. It calls only the public
analyser (`ser.api`); the stand-in model builder is the one use of SER internals.

## Run

```bash
uv sync --frozen --extra dev --compile-bytecode
# tiny generated model: checks the harness, numbers mean nothing for any real model
uv run --frozen --extra dev python -B -m perf.run --stand-in
# a real model file (--profile accepts fast, medium or accurate; default: fast)
uv run --frozen --extra dev python -B -m perf.run --profile fast --model-path PATH [--allow-legacy]
# CI budget check: load + one 2 s clip must finish in the limit; exit code 1 otherwise
uv run --frozen --extra dev python -B -m perf.run --stand-in --budget 60
# Model path and SHA-256 come from the release record
uv run --frozen --extra dev python -B -m perf.run --release-check u7 --profile fast --model-path MODEL --model-sha256 DIGEST
uv run --frozen --extra dev python -B -m perf.run --release-check u8 --profile fast --model-path MODEL --model-sha256 DIGEST
# Contention: choose two allowed logical CPUs on distinct physical cores
taskset -c 2,3 uv run --frozen --extra dev python -B -m perf.run --stand-in --contention
# load to first result, 7 fresh processes on CPUs 0-3 (--cache empty: the worker compiles)
uv run --frozen --extra dev python -B -m perf.cold_start --runs 7 [--profile fast] [--cache empty]
# print the Markdown table of an existing result
uv run --frozen --extra dev python -B -m perf.run --render /path/to/RESULT.json
```

A full run (threads 1, 2, 4; clips of 2, 5, 10 and 30 s; 30 timed repeats after 3 warm-ups; 3 runs)
takes a long time on a slow model. On a shared machine use the local compute lock and log each run.
Use `--threads`, `--durations`, `--repeats` and `--runs` to shorten a trial; a run with fewer than
30 repeats or 3 runs is not a baseline.

### Release checks

`--release-check` writes one JSON verdict conforming to `release.schema.json` and exits 1
on failure. Both checks use two pinned CPUs and require at least three runs with 30 timed calls
per clip in each run. The release target reads the expected SHA-256 from the release record
and supplies it with `--model-sha256` and `--model-path`. The harness compares it with the digest
computed by model inspection and verifies that digest again at each worker load. It refuses
legacy pickles and artifacts marked as a baseline or stand-in in their identity or provenance.
A person who deliberately supplies a different artifact and its matching digest can still
measure that artifact. Consumers should compare the verdict's model digest to the release record.

`--worker-nice` and `--worker-start-timeout SECONDS` override the defaults of nice 5 and 60 s.
U7 takes the maximum p95 real-time factor across the fixed 2, 5, 10 and 30 s clips, pooling
repeats per length. It requires at most 0.5 and a slowest first result of at most 20 s.
U8 compares the largest sampled process-tree RSS against 1,000,000,000 bytes.
A pre-exec child that shares its parent's address space is counted once. A child with its
own address space, or one the kernel cannot compare, is counted in full. The U8 v2 verdict
includes both RSS peaks, the number of samples with deduplication, and the number of
unavailable address-space comparisons. The 20 ms sampler wait and worst-run rule are
unchanged.

When the model declares a proven-language set, every call passes its first member as the
language hint; otherwise calls pass none. A call returning `ok` or `low_confidence` counts as a
completed analysis: the whole computation ran and produced scores, and only the verdict was
withheld. A missing result or any other status, `language_unproven` included, invalidates either
check, and `failures` names its run, clip and status. Each run's `cells` give the count of every
status per clip, and `first_status` the status of its first result.
Warm-up calls follow the same status rule, and each cell reports their counts separately in
`warmup_status_counts`.

Before each run a release check waits, for up to 600 s, until the one-minute load average is at
most 1.0: each run keeps two cores busy for minutes, so without the wait the next run would start
above the threshold because of the run before it. A host that does not settle in that time still
gets the run, marked noisy. Each measurement records `load_before_wait` (the one-minute load when
the run was due), `settle_wait_s` (how long it waited) and `load_before` (the load when it
started), so a quiet host (no wait) can be told from one that was waited out.

Release evidence comes only from the machine class the project designates for release; a verdict
from any other machine is not release evidence.

For release evidence require both `passed: true` and `clean_host: true`. The first field is the
budget verdict. The second reports whether the host stayed within the fixed release noise
thresholds. Other modes can override the thresholds. The harness measures the `fast`, `medium`
and `accurate` profiles (`--profile` defaults to `fast`).
`--stand-in` returns `passed: false` and `error: stand_in_model` without a measurement.

### Contention

`--contention` requires a caller at nice 0. It defaults to two CPUs and compares nice 0, nice 5 (the analyser's default) and nice 19
with 0, 1, 2, 4 and 16 normal-priority CPU loops on the same CPUs. Use `--threads 1` for a single
shared core and `--worker-nice N` for a single priority. Each worker that starts receives at least
30 timed calls per clip per run. The harness waits for the load processes to start and stops them on
exit. The burners and measurement child exit on loss of their parent. The harness uses 2, 10, 30, 60
and 120 s mono PCM16 clips by default and decodes them to float32 before timing.

Cold ready time starts at caller process spawn. The OS disk cache is retained. Warm ready time
starts at the second `load` in the same caller, with a newly spawned worker, after the cold
worker reached ready. Otherwise the second start is a cold retry. Timed calls use the second
worker. `--worker-start-timeout` sets the deadline.
The public API uses
the same startup error for an early failure and a deadline, so the harness counts a not-ready
error as a timeout only if the load call took at least the deadline. An early failure is counted
separately. Call timeout rates only count timed calls that actually returned `timeout`; a failed
start does not count as an analysis. Estimated core share uses Linux nice weights for one worker
thread on the busiest shared CPU, assuming evenly spread neighbours and no background load.
For example, nice 19 beside one busy nice-0 neighbour gets an estimated 15/(15+1024), or 1.44%,
of that CPU. The synthetic loops model CPU contention for any busy process.

## What is measured

- Clips: generated, 16 kHz mono float32. Noise limited to 100-4000 Hz, with a syllable-rate and
  phrase-rate amplitude envelope, seed 0, -20 dBfs RMS. No real speech.
- One fresh child process per thread count and run, pinned to the first N allowed CPUs with
  `taskset`, with `AnalysisConfig(max_threads=N)` and the default worker isolation (nice 5).
- **Cold start**: from spawning the child to its first returned record (interpreter start,
  imports, model load, one analysis).
- **p50 / p95 / p99** wall time of `analyze` per clip, over the repeats, and **RTF** = time / audio
  seconds. The Markdown shows the median of the per-run percentiles. Use enough timed calls per
  run for tail percentiles; with only a few, they are descriptive rather than release evidence.
- **Idle memory**: resident set of the analyser's process tree 0.5 s after load.
- **Peak memory**: summed RSS of the analyser process tree, sampled every 20 ms. Clip and
  whole-run peaks are separate; the latter includes load and warm-up (short spikes can be missed).
- Machine: CPU model, core count, kernel, SER commit (and whether the tree was dirty), model id and
  SHA-256, every setting.

## Honesty marks

- **noisy**: the one-minute load average before a run exceeded 1.0, or during a run
  other processes used more than 0.5 cores (whole-machine CPU minus the analyser's own tree and
  the deliberate load). `uptime` and the busiest processes by `ps` lifetime CPU percentage are
  captured immediately before and after each run; the snapshots omit users and command arguments.
  A noisy result is still written, always with the mark and the reasons.
- **unstable**: for some clip length the 50th percentile of the repeated runs differs by more than
  10% of their median. With fewer than 3 runs stability is reported as not checked.
- Any analysis returning a status other than `ok` is counted and shown.

## Output

Full and contention runs write `<date>-<host>-<model id>.json` (schema `ser.perf/v1`) and a Markdown
table under `--out-dir`, which defaults to `ser-perf-results-<uid>` under the system temp directory.
Scratch lives in a separate temporary directory removed on normal exit. Full and contention runs
exit nonzero if a start fails or a result is missing or has a status other than `ok`.
Contention files add `-contention` to the stem. Raw times are kept while running; the JSON saves the
aggregates, per-run summaries and host snapshots. Results contain neither model paths nor process
command lines.

## A quiet run needs

- No other CPU-heavy process: load average under 1 before starting, nothing else on the pinned cores.
- The real model file, its SHA-256 recorded (the harness does it), a clean git tree.
- Final numbers repeated on the target server class; the CPU model is stored next to every number.
- 3 runs that agree within 10%, otherwise the result is marked unstable.
