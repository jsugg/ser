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
# print the Markdown table of an existing result
uv run --frozen --extra dev python -m perf.run --render perf/results/RESULT.json
```

A full run (threads 1, 2, 4; clips of 2, 5, 10 and 30 s; 30 timed repeats after 3 warm-ups; 3 runs)
takes a long time on a slow model. On a shared machine run it as
`flock ~/workspace/ser-agents/compute.lock nice -n 10 ...` in the background with a log.
Use `--threads`, `--durations`, `--repeats` and `--runs` to shorten a trial; a run with fewer than
30 repeats or 3 runs is not a baseline.

## What is measured

- Clips: generated, 16 kHz mono float32. Noise limited to 100-4000 Hz, with a syllable-rate and
  phrase-rate amplitude envelope, seed 0, -20 dBfs RMS. No real speech.
- One fresh child process per thread count and run, pinned to the first N allowed CPUs with
  `taskset`, with `AnalysisConfig(max_threads=N)` and the default worker isolation (nice 19).
- **Cold start**: from spawning the child to its first returned record (interpreter start,
  imports, model load, one analysis).
- **p50 / p95** wall time of `analyze` per clip, over the repeats, and **RTF** = time / audio seconds.
- **Idle memory**: resident set of the analyser's process tree 0.5 s after load.
- **Peak memory**: largest resident set of the process tree seen while analysing that clip length,
  sampled every 20 ms (a short spike between samples can be missed).
- Machine: CPU model, core count, kernel, SER commit (and whether the tree was dirty), model id and
  SHA-256, every setting.

## Honesty marks

- **noisy**: the one-minute load average before the harness started exceeded 1.0, or during a run
  other processes used more than 0.5 cores (whole-machine CPU minus the analyser's own tree).
  A noisy result is still written, always with the mark and the reasons.
- **unstable**: for some clip length the 50th percentile of the repeated runs differs by more than
  10% of their median. With fewer than 3 runs stability is reported as not checked.
- Any analysis returning a status other than `ok` is counted and shown.

## Output

`perf/results/<date>-<host>-<model id>.json` (schema `ser.perf/v1`) and a `.md` table generated from it.
Raw per-repeat times are kept in the child results only while running; the JSON keeps the aggregates
and the per-run medians. The harness refuses to write a result containing the home path or user name.

## A quiet run needs

- No other CPU-heavy process: load average under 1 before starting, nothing else on the pinned cores.
- The real model file, its SHA-256 recorded (the harness does it), a clean git tree.
- Final numbers repeated on the target server class; the CPU model is stored next to every number.
- 3 runs that agree within 10%, otherwise the result is marked unstable.
