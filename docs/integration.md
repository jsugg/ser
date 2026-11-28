# Integrating the utterance analyser

This guide is for an engineer who runs the analyser in its own process beside an application, at low
priority, and stores every reading. Each section starts with what to do. The reason comes after it.
`tests/suites/integration/docs/test_integration_guide.py` runs every example marked `example` against a
stand-in model. Behaviour is specified in the decision records under [`docs/adr/`](adr/README.md).

## Not on main yet

The following items describe work that is not on `main`. Treat them as planned, and do not build on
them until they land.

1. **Two new statuses, `low_confidence` and `language_unproven`.** See [Statuses that are coming](#statuses-that-are-coming).
2. **The batch command, `ser analyze`.** It is written and reviewed on a branch, but not merged. See [Stored recordings: the batch command](#stored-recordings-the-batch-command).
3. **Numbers for running under CPU contention.** They are not yet measured. See [Running beside a busy application](#running-beside-a-busy-application).

## Install the core

Install the package from Git and pin a commit. Use the release tag instead once `v1.1.0` is published.

<!-- not-run: needs network access -->
```bash
pip install "ser @ git+https://github.com/jsugg/ser.git@<commit>"
```

The base install contains the CPU-only `fast` profile and the utterance analyser. It does not install
PyTorch or speech-to-text, and the analyser needs neither ([ADR 0006](adr/0006-core-install-and-extras.md)).
Supported Pythons are 3.12 and 3.13. Import only from `ser.api`. Every other module is internal and can
change without notice ([api-stability.md](api-stability.md)).

## Load once, analyse many times

Keep one `UtteranceAnalyzer` for the life of the process, and call `analyze` once per utterance. The
following program does everything a storing consumer needs:

- it checks the model file against the digest you deployed it with;
- it refuses training data under a licence you do not accept;
- it loads the model once;
- it analyses a file and a raw 16-bit PCM turn;
- it appends one row per reading to a JSON Lines store.

<!-- example: service.py -->
```python
"""Analyse recordings with one long-lived analyser and store every reading."""

import json
import os
import sys
from pathlib import Path

import numpy as np

from ser.api import UtteranceAnalyzer, UtteranceRecord

ALLOWED_LICENCE_CLASSES = {"open"}


def open_analyzer(model_path: Path, expected_sha256: str) -> UtteranceAnalyzer:
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=model_path)
    if manifest.identity.model_sha256 != expected_sha256:
        raise SystemExit("model file is not the one this service was deployed with")
    if manifest.provenance is None:
        raise SystemExit("model has no licence record")
    refused = [
        dataset.name
        for dataset in manifest.provenance.datasets
        if dataset.licence_class not in ALLOWED_LICENCE_CLASSES
    ]
    if refused:
        raise SystemExit(f"training data licence not allowed: {refused}")
    return UtteranceAnalyzer.load(
        profile="fast", model_path=model_path, expected_sha256=expected_sha256
    )


def pcm16_to_float32(data: bytes) -> np.ndarray:
    """Little-endian signed 16-bit mono PCM to float32 in [-1, 1)."""
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def stored_row(source: str, record: UtteranceRecord) -> dict[str, object]:
    return {
        "source": source,
        "model_id": record["model_id"],
        "model_sha256": record["model_sha256"],
        "status": record["status"],
        "has_reading": record["status"] == "ok",
        "record": record,
    }


def main() -> None:
    model_path, out_path, *sources = sys.argv[1:]
    with (
        open_analyzer(Path(model_path), os.environ["SER_MODEL_SHA256"]) as analyzer,
        open(out_path, "a", encoding="utf-8") as out,
    ):
        for source in sources:
            if source.endswith(".pcm"):
                samples = pcm16_to_float32(Path(source).read_bytes())
                record = analyzer.analyze(samples, sample_rate_hz=16_000, language="en")
            else:
                record = analyzer.analyze(source, language="en")
            out.write(json.dumps(stored_row(source, record)) + "\n")


if __name__ == "__main__":
    main()
```

Run it as `SER_MODEL_SHA256=<digest> python service.py model.ser readings.jsonl a.wav turn.pcm`.

Why it is written this way:

- **Load once.** `load` reads the model file once and starts a worker process. After that, `analyze`
  does not touch the file ([ADR 0001](adr/0001-utterance-analysis.md) D14). Loading per call would
  pay the start-up cost every time (see [Start-up](#start-up-the-compile-cache-and-worker-versus-in-process)).
- **The `__main__` guard is required.** The worker is started with the `spawn` method, which re-imports
  your main module in the child.
- **The `with` block.** It closes the analyser and stops its worker. A call made after `close()` began
  raises `AnalysisClosedError` (D3, D11).
- **The digest.** Take the expected digest from a channel you trust, such as your deployment
  configuration, never from the file itself. `load(expected_sha256=...)` raises `AnalysisModelLoadError`
  on a mismatch ([ADR 0004](adr/0004-model-artifact-format.md)).
- **Threads.** `analyze` is synchronous and thread-safe. Calls on one instance run one at a time. An
  async caller uses `await asyncio.to_thread(analyzer.analyze, ...)`. Every instance has its own worker
  and its own memory, so a second instance doubles memory (D15).
- **Quiet.** The analyser prints nothing, uses no network, and logs at WARNING only when a worker is
  evicted, dies or fails to restart. No log line or exception message carries audio, paths or scores
  (D14).

Exceptions are for programming errors and unusable models. A bad recording is never an exception; it
comes back as a status. Every exception derives from `AnalysisError` (D11):

| Exception | Raised when | Do |
|---|---|---|
| `AnalysisUsageError` | wrong argument types, dtype, shape or rate; an unknown language hint; an invalid config | fix the caller |
| `AnalysisClosedError` (a usage error) | a call made, or still queued, after `close()` began | do not call a closed analyser |
| `AnalysisModelUnavailableError` | no model is configured, or the file is missing | deploy the model; SER never downloads one |
| `AnalysisModelLoadError` | the file cannot be read or started, the digest does not match, or the worker did not become ready | treat as a deployment failure |
| `AnalysisModelNotConformingError` (a load error) | the file does not meet the profile's contract, for example a legacy pickle without opt-in | convert the model (see [Model files](#model-files-and-licences)) |

## What to pass

Pass either a path to an audio file, or a one-dimensional `float32` NumPy array with its sample rate:

- `analyze(path)` accepts a `str` or an `os.PathLike`. The rate comes from the file. Any rate and any
  channel count are accepted, as are integer PCM and float WAV. A 44.1 kHz stereo 16-bit file was
  verified to give `ok` with `audio.input_sample_rate_hz` 44100.
- `analyze(samples, sample_rate_hz=16_000)` takes mono `float32` samples in [-1, 1] and a positive
  `int` rate.
- `language` is `None`, `"en"`, `"es"` or `"pt"`.

The analyser converts every source once to the canonical form the model was trained on, mono at the
model's rate (D7, D8). These raise `AnalysisUsageError` (D8):

- `float64` arrays, other shapes and lists;
- a missing, `bool` or float rate;
- a path together with a rate;
- any other language value.

The analyser rejects `float64` so that your code makes the precision cut, not SER. If your input can
carry unknown language hints, map them to `None` yourself.

**16-bit PCM.** Divide signed 16-bit samples by 32768, as `pcm16_to_float32` does above. The analyser
scales integer WAV samples the same way, so a raw turn and the same audio in a 16-bit WAV give the same
input (`to_canonical_audio`, D7). For stereo raw PCM, average the channels
before you pass it.

**Duration.** Send 0.3 s to 120 s; both limits are inclusive. Shorter audio returns `too_short` and
longer audio returns `too_long`. Neither is converted or scored. To read longer recordings, split them
yourself. Both limits can be changed through `AnalysisConfig(min_duration_s=..., max_duration_s=...)`
(D13).

## Statuses: what to do with each

Store every record, and decide what each status means for your application. Only `ok` is a reading.
Every other status is **no reading**, which is not the same as a neutral reading. Never store or display
it as `neutral`, and never as a score of zero. A failure status carries `null` in `labels`, `top_label`,
`confidence` and `frames`. Even so, it still carries every identity field, `audio` as far as known, and
`timing_ms` (D9).

| `status` | Meaning (D11, D12) | Do |
|---|---|---|
| `ok` | scored; `labels` sum to 1 and `top_label` is the highest | use the reading |
| `too_short` | under `min_duration_s`, or zero samples; `audio.duration_s` is kept | no reading; do not retry the same audio |
| `too_long` | over `max_duration_s`; `audio.duration_s` is kept | no reading; split and resend if you need one |
| `silent` | RMS of the canonical mono signal below -60 dBFS | no reading; do not treat as calm or neutral |
| `unreadable` | missing, empty, truncated or non-audio file, or NaN/infinite samples; `audio` fields are `null` | no reading; check your capture or storage |
| `timeout` | the call ran past its deadline and the worker was restarted | no reading; you may retry once later |
| `model_error` | the backend raised, the worker died, or the scores were invalid | no reading; count it and alert on a rising rate (see [Known limits today](#known-limits-today)) |

The checks run in that order: validation, duration, conversion, silence, then scoring. The first one
that decides the outcome ends the call (D11). The example above stores `has_reading` beside the record,
so that a query cannot mistake no reading for a neutral one.

### Statuses that are coming

**Not on main yet.** Two statuses are planned:

- `low_confidence`: the model's confidence is below the floor the model file declares;
- `language_unproven`: the hint names a language the model has not been shown to handle.

Both will be **no reading**, with `labels`, `top_label` and `confidence` all `null`. The model's raw
output will go in a separately named field, so that it cannot be mistaken for a verdict. The record will
carry the applied floor and the identifier of the proven-language set. The floor comparison will be
exact, with no tolerance band. The schema version that carries them has not been decided.

Write your status handling as "`ok` is a reading, everything else is not", so that it stays correct when
these statuses arrive. Pass one whole buffer per turn with an `"en"` or `"es"` hint.

## The record and what to store

Store the whole record as returned, plus your own key for the source. The record is the closed
JSON schema `ser.utterance/v1`, with exactly 13 fields (D9):

| Field | Store it because |
|---|---|
| `schema_version` | it tells you which schema to read the record with |
| `ser_version` | it is the package version that produced the record |
| `model_id`, `model_sha256` | readings are comparable only within one model file; key on both |
| `label_set_id`, `labels`, `top_label`, `confidence` | the reading; `confidence` is the top score |
| `frames` | descriptive per-window scores; for `fast`, 3 s windows every 1 s. Do not treat them as a second verdict (D10) |
| `dimensions` | `null` in v1 |
| `audio` | `duration_s` and `input_sample_rate_hz` of your source |
| `status` | whether this is a reading |
| `timing_ms` | `features` and `predict` milliseconds; the only field that varies between identical runs |

`labels` carries the model's scores, which sum to 1. The `fast` scores of a legacy model are not
calibrated, so do not read them as probabilities (D10). Fetch the schema with
`ser.api.utterance_record_json_schema("ser.utterance/v1")` if you validate on ingest.

## Deadlines and `timeout`

Do not wrap `analyze` in your own timeout. Every call returns by its deadline, whatever the model is
doing (D3). The deadline is

    max(timeout_floor_s, timeout_per_audio_second × duration_s) = max(10 s, 2 × duration)

For example, 5 s of audio has 10 s, and 120 s of audio has 240 s. For a path, the deadline starts at
the floor and is extended once the duration is known.

When the deadline passes, the call returns `timeout`, and the worker is killed and restarted on SER's
own thread. A call that arrives during the restart waits inside its own deadline. It gets its result if
the worker comes back in time, `timeout` if not, and `model_error` if the restart fails. A worker that
died while idle is restarted at the next call (D3). So a `timeout` costs one reading and one restart.
It does not need any action from you beyond counting it.

## Determinism and re-checking a stored reading

Compare a stored reading with a fresh analysis by score, not by equality, and compare labels only when
the reading had a clear winner. Measured on `main`:

- Within one thread setting, the same audio and model give an identical record apart from `timing_ms`
  (D14).
- Across 1, 2 and 4 threads, scores differed by up to about 1.6e-7. Treat scores as equal within 1e-6.
- `top_label` can therefore flip only when the two highest scores are within 2e-6 of each other.

This program re-analyses every stored `ok` reading and reports any that disagree. It reuses `service.py`
from above:

<!-- example: recheck.py -->
```python
"""Re-analyse stored readings and report any that disagree."""

import json
import os
import sys
from pathlib import Path

from service import open_analyzer

SCORE_TOLERANCE = 1e-6
LABEL_MARGIN = 2e-6


def agrees(stored: dict, fresh: dict) -> bool:
    if (stored["model_sha256"], stored["schema_version"]) != (
        fresh["model_sha256"],
        fresh["schema_version"],
    ):
        raise ValueError("compare readings of the same model and schema only")
    if stored["status"] != "ok" or fresh["status"] != "ok":
        return stored["status"] == fresh["status"]
    if any(
        abs(stored["labels"][label] - fresh["labels"][label]) > SCORE_TOLERANCE
        for label in stored["labels"]
    ):
        return False
    first, second = sorted(stored["labels"].values(), reverse=True)[:2]
    return first - second <= LABEL_MARGIN or stored["top_label"] == fresh["top_label"]


def main() -> None:
    model_path, store_path = sys.argv[1:]
    rows = [json.loads(line) for line in Path(store_path).read_text("utf-8").splitlines()]
    with open_analyzer(Path(model_path), os.environ["SER_MODEL_SHA256"]) as analyzer:
        for row in rows:
            if not row["has_reading"] or row["source"].endswith(".pcm"):
                continue
            fresh = analyzer.analyze(row["source"], language="en")
            print(row["source"], "agrees" if agrees(row["record"], fresh) else "DIFFERS")


if __name__ == "__main__":
    main()
```

Re-checking is meaningful only with the same `model_sha256` and `schema_version`. A different model
gives different scores by design, and the program refuses the comparison rather than reporting a
difference. Use the thread setting you stored with if you want exact equality.

## Start-up, the compile cache, and worker versus in-process

Keep the default `isolation="worker"`, and give the analyser a writable, persistent compile cache
directory. Set `NUMBA_CACHE_DIR` in the analyser process's environment to a directory that your service
owns, and keep it across restarts and deploys. Then load once at deploy time to fill the directory before
traffic arrives.

Why:

- **The compile cache.** The audio feature library compiles numerical code on first use, and caches it
  on disk next to the installed package, or under `$XDG_CACHE_HOME/numba` when the package directory is
  read-only. This is the one thing the analyser writes, and it writes it during `load`. Nothing is written
  during `analyze` in worker mode. If no location is writable, the worker does not start (see
  [Known limits today](#known-limits-today)).
- **What a cold cache costs.** On one busy test machine, a worker with an empty `NUMBA_CACHE_DIR` took
  37 s to become ready; with the cache filled, it took 5 to 11 s. One cold start with
  `worker_start_timeout_s=30` failed with `AnalysisModelLoadError`. The default limit is 60 s (D13).
  If you cannot fill the cache before start-up, raise `worker_start_timeout_s`.
- **Worker mode (the default).** `load` returns only after the worker has warmed up, by running one
  analysis of a 3 s tone. So the first `analyze` is as fast as later ones. In one run, `load` took 3.8 s
  and the first three one-second analyses took about 0.2 s each. The worker is the only way to get the
  hard deadline: an in-process call cannot be stopped. It also runs at nice 19 with a thread cap (D3,
  D13, D15).
- **In-process mode (`AnalysisConfig(isolation="inline")`).** It has no extra process and no
  start-up wait. In exchange, it has no hard deadline, it competes with your threads at your priority,
  and today its first `analyze` compiles (see [Known limits today](#known-limits-today)).

## Running beside a busy application

Leave the worker's priority and thread cap at their defaults unless you have measured otherwise. The
worker runs at nice 19 (`worker_nice`), so the operating system schedules it after your application. Its
native thread pools are capped at `max_threads=2`, and it sees no GPU (D13, D15). To give it less, pass
`AnalysisConfig(max_threads=1)`. Under contention, an analysis takes longer and can reach its deadline;
that returns `timeout`, never a late result (D3).

**Not on main yet: contention numbers.** How much a loaded machine slows an analysis, and how much the
analyser slows its neighbour, have not been measured. Until they are, size the deadline from your own
measurements. The targets the project measures against are a p95 real-time factor of 0.5, a 20 s cold
start and 1.0 GB steady memory (`AnalysisConfig.targets`). These are targets, not guarantees (D13).

## Model files and licences

Deploy models in the data-only `.ser` format. Record their SHA-256, and read their licence record before
loading. A `.ser` file contains no executable code, is at most 8 MiB, and states the extensions a
reader must understand in a `required` list. A reader refuses a file that lists an extension it does
not know ([ADR 0004](adr/0004-model-artifact-format.md)). The analyser loads `.ser` files by default. It
refuses a legacy pickle unless you pass `allow_legacy_baseline=True`, and you should do that only for a
file you built yourself.

Convert a trusted legacy pickle once, by giving it a licence record for its training data and the
form of audio it was trained on:

<!-- example: provenance.json -->
```json
{
  "datasets": [
    {"name": "stand-in", "licence": "MIT", "licence_class": "open", "source": "generated"}
  ],
  "training_audio": {"sample_rate_hz": 16000, "channels": 1, "canonical_conversion": true}
}
```

<!-- example: convert -->
```bash
ser models convert --trust-pickle --provenance provenance.json trusted.pkl model.ser
ser models show model.ser
sha256sum model.ser
```

`ser models show` prints the verified manifest: identity, labels, training audio and each dataset's
licence and licence class. `sha256sum` gives the digest to deploy with. It equals the
`model_sha256` in every record the model produces, and it changes with every conversion, because the
file records when it was created.

In code, `UtteranceAnalyzer.inspect_model(profile=..., model_path=...)` returns the same manifest
without starting a worker. `manifest.provenance.datasets` is a list of `LicenceRecord(name, licence,
licence_class, source)`, where `licence_class` is one of `open`, `non-commercial`, `research-only` and
`academic-only`. Check it against your allow-list before `load`, as `open_analyzer` does above.

## Stored recordings: the batch command

**Not on main yet.** The command below is reviewed on the branch `feat/analyze-batch-command`, but it
has not merged. Until it does, loop over your files with the [service example](#load-once-analyse-many-times).

For a backlog of stored recordings, use one manifest of at most 5,000 rows per run, and write the output
into its own directory:

<!-- not-run: the batch command is not on main yet -->
```bash
ser analyze --manifest recordings.jsonl --out results/readings.jsonl --summary
```

Each manifest line is `{"id": "<unique id>", "path": "<audio path>"}`, and relative paths resolve
against the manifest's directory. `--dir DIR` instead takes the `.wav` files in one directory, with the
filename as the ID. Each output line is `{"id": ..., "record": <the ser.utterance/v1 record>}`, in input
order. A missing or corrupt file gets its normal status and counts as done (ADR 0002).

Resume rules:

- **To resume, rerun the same command with the same inputs and options.** The existing output must be
  a complete prefix of the input IDs. Those rows are done, whatever their status. The first record's
  `model_sha256` pins the model for the rest of the run.
- **To retry a status, or after audio files change, write to a fresh output.** SER does not re-hash
  audio for IDs it has already done.
- **One writer per output.** The command holds a lock on `.<output>.lock` next to the output. A second
  writer exits 2 without writing. Leave the lock file in place.
- **Crash safety.** Rows are published in atomic chunks of 32, so a crash loses at most one chunk of
  work. Each chunk rewrites the whole output, which is why a manifest should stay at or under 5,000 rows.
- **Exit codes.** 0 means every row was committed, whatever its status. 2 means invalid arguments,
  input or existing output, or a held lock. 1 means an operational failure, such as a model that does
  not load.

Other options are `--model`, `--allow-legacy-baseline`, `--threads` (the worker's thread cap) and
`--progress`. Progress and summaries go to stderr and contain only counts.

## Versioning: what you can rely on

Key stored readings on `schema_version`, `model_id` and `model_sha256`. Pin the package version you
deploy.

- **Record shape.** Adding, removing or retyping a field requires a new `schema_version`.
  `utterance_record_json_schema(version)` keeps the schema of every published version, so a stored
  record stays readable through the version it carries (D9).
- **Python API.** From the first Git tag, the names exported by `ser.api` will not be removed or changed
  incompatibly without a major version ([api-stability.md](api-stability.md)). Anything under
  `ser._internal` is not a contract.
- **Scores.** Scores are comparable only within one `model_sha256`. A new model, or a new conversion of
  the same model, is a new identity.
- **Coming changes.** The two statuses in [Statuses that are coming](#statuses-that-are-coming) will
  change what a failure record can say. Code that treats only `ok` as a reading keeps working.

## Known limits today

Each limit below is being fixed. This guide will be updated when each fix lands.

### A fully confident score is reported as `model_error`

When a model is certain, rounding can make the pooled top score `1.0000000000000002`. The analyser
rejects any score above 1, so that utterance returns `model_error` instead of `ok` (D10;
`validated_scores` in `ser/_internal/analysis/pipeline.py`). With a stand-in model that is always
certain, one of eight clip lengths tried, 5.7 s, returned `model_error`, and the other seven returned
`ok` with confidence 1.0.

Meanwhile:

- treat `model_error` as no reading, as the status table says;
- do not alert on single cases;
- if `model_error` is frequent for a model that is otherwise healthy, it is likely this limit.

### Start-up needs a writable cache location

If neither the installed package's directory, nor `$XDG_CACHE_HOME`/`~/.cache`, nor `NUMBA_CACHE_DIR`
is writable, for example on a read-only image, the worker never becomes ready. `load` then raises
`AnalysisModelLoadError` ("The analysis worker did not become ready.") after `worker_start_timeout_s`.
This was reproduced in the project's verification runs.

Meanwhile, set `NUMBA_CACHE_DIR` to a writable directory that your service owns, as
[Start-up](#start-up-the-compile-cache-and-worker-versus-in-process) describes. Keep it
across restarts, so that start-up does not compile again.

### The first in-process analysis is slow

In `isolation="inline"` mode, `load` returns at once, but the first `analyze` compiles and writes the
compile cache. In one run, the first one-second analysis took 3.2 s and the next ones took 0.2 s. On a
cold machine it has been seen to take about 20 s and return `timeout`. The worker mode does not have
this limit, because it warms up during `load`.

Meanwhile, use the default worker mode. If you must run in-process, analyse one throwaway clip right
after `load`, and discard its record:

<!-- example: inline.py -->
```python
"""Load an in-process analyser and warm it up before real traffic."""

import sys

import numpy as np

from ser.api import AnalysisConfig, UtteranceAnalyzer

with UtteranceAnalyzer.load(
    profile="fast", model_path=sys.argv[1], config=AnalysisConfig(isolation="inline")
) as analyzer:
    tone = 0.25 * np.sin(2 * np.pi * 220 * np.arange(48_000) / 16_000)
    analyzer.analyze(tone.astype(np.float32), sample_rate_hz=16_000)
    record = analyzer.analyze(sys.argv[2])
    print(record["status"])
```
