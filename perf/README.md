# SER performance harness

Measures how long `UtteranceAnalyzer` takes on one machine, for one model. It calls only the public
analyser (`ser.api`); the stand-in model builder is the one use of SER internals.

## Run

```bash
uv sync --frozen --extra dev
# tiny generated model: checks the harness, numbers mean nothing for any real model
uv run --frozen --extra dev python -m perf.run --stand-in
# a real model file
uv run --frozen --extra dev python -m perf.run --profile fast --model-path PATH [--allow-legacy]
# CI budget check: load + one 2 s clip must finish in the limit; exit code 1 otherwise
uv run --frozen --extra dev python -m perf.run --stand-in --budget 60
# Release checks: omit --model-path to resolve the default fast model
uv run --frozen --extra dev python -m perf.run --release-check u7
uv run --frozen --extra dev python -m perf.run --release-check u8
# Contention: choose two allowed logical CPUs on distinct physical cores
taskset -c 2,3 uv run --frozen --extra dev python -m perf.run --stand-in --contention
# print the Markdown table of an existing result
uv run --frozen --extra dev python -m perf.run --render perf/results/RESULT.json
```

A full run (threads 1, 2, 4; clips of 2, 5, 10 and 30 s; 30 timed repeats after 3 warm-ups; 3 runs)
takes a long time on a slow model. On a shared machine use the local compute lock and log each run.
Use `--threads`, `--durations`, `--repeats` and `--runs` to shorten a trial; a run with fewer than
30 repeats or 3 runs is not a baseline.

### Release checks

`--release-check` writes one JSON object to stdout and exits 1 on failure. Both checks use two
pinned CPUs and the default worker priority. U7 takes the maximum p95 real-time factor across the
fixed 2, 5, 10 and 30 s clips, pooling repeats per length. This must be at most 0.5 and the
slowest first result at most 20 s. U8 compares the largest whole-run sampled tree RSS in bytes
against 1,000,000,000 bytes. A missing or non-`ok` timed result fails either check. An explicit
`--model-path` exercises a candidate; `--stand-in` only exercises the check, not the release model.
The JSON includes the noise mark separately from the measured budget verdict.

### Contention

`--contention` requires normal OS scheduling priority (nice 0) and uses exactly two CPUs. It runs
each priority (nice 0 and nice 19, the SER default) without added load and with 4, 8 and 16
normal-priority CPU loops on the same CPUs via `taskset`. The harness waits for every load process
to start and stops them on exit; each load process also watches for parent loss and has a one-hour
deadline. It prepares 2, 10, 30, 60 and 120 s mono PCM16 clips and converts them before timing to the
float32 buffer expected by `UtteranceAnalyzer.analyze`.

Cold ready time starts at caller process spawn; this does not flush the OS disk cache. Warm ready
time starts at the second `load` in the same caller, with a newly spawned worker. Timed calls use
that second worker. Starts use the public default deadline (currently 60 s). The public API uses
the same startup error for an early failure and a deadline, so the harness counts a not-ready
error as a timeout only if the load call took at least the deadline. An early failure is counted
separately. Call timeout rates only count timed calls that actually returned `timeout`; a failed
start does not count as an analysis. No synthetic condition represents a specific speech recognizer.

## What is measured

- Clips: generated, 16 kHz mono float32. Noise limited to 100-4000 Hz, with a syllable-rate and
  phrase-rate amplitude envelope, seed 0, -20 dBfs RMS. No real speech.
- One fresh child process per thread count and run, pinned to the first N allowed CPUs with
  `taskset`, with `AnalysisConfig(max_threads=N)` and the default worker isolation (nice 19).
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

`perf/results/<date>-<host>-<model id>.json` (schema `ser.perf/v1`) and a `.md` table generated from it.
Contention files add `-contention` to the stem. Raw times are kept while running; the JSON saves the
aggregates, per-run summaries and host snapshots. Results contain neither model paths nor process
command lines.

## A quiet run needs

- No other CPU-heavy process: load average under 1 before starting, nothing else on the pinned cores.
- The real model file, its SHA-256 recorded (the harness does it), a clean git tree.
- Final numbers repeated on the target server class; the CPU model is stored next to every number.
- 3 runs that agree within 10%, otherwise the result is marked unstable.
