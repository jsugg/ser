# Integrating the utterance analyser

This guide is for an engineer who runs the analyser in its own process beside an application, at low
priority, and stores every reading. Each section starts with what to do. The reason comes after it.
`tests/suites/integration/docs/test_integration_guide.py` follows the guide as each of the two readers
in [Get a model](#get-a-model), from an empty directory with a stand-in model, with exported shell
variables preserved between examples. It runs
every block marked `example` for that reader, in the order the guide gives them, and fails if any of
them exits with an error or is not run. It also checks that each skipped block gives an expected
reason. Behaviour is specified in the decision records under
[`docs/adr/`](adr/README.md).

## Before you upgrade: records are version 2

This revision returns every record as `ser.utterance/v2`, `ok` records included. A consumer that
accepts only `ser.utterance/v1`, by validating against the v1 schema or by comparing
`schema_version`, refuses every record it returns. Make your consumer accept version 2 before you
upgrade SER. Records you stored earlier stay version 1; validate them with
`utterance_record_json_schema("ser.utterance/v1")` (D9).

## Install the core

Create and activate a Python 3.12 or 3.13 virtual environment. Replace `<commit>` with the full Git
commit you deploy, or use a release tag such as `v1.6.1` in its place.

The example test does not run this command, because it needs network access.

<!-- not-run: needs network access -->
```bash
pip install "ser @ git+https://github.com/jsugg/ser.git@<commit>"
```

The analysis worker never writes bytecode, so it uses what the installer compiled: `pip` compiles it at install, while `uv` needs `--compile-bytecode`. Without it each start compiles the installed modules again; on one 8-core Linux machine, a start with a prepared compile cache took 5.6 s instead of 2.6 s, and a first start 30.4 s instead of 24.7 s.

The base install contains the CPU-only `fast` profile and the utterance analyser. It does not install
PyTorch or speech-to-text, and the analyser needs neither ([ADR 0006](adr/0006-core-install-and-extras.md)).
For this integration, import SER's analysis functions and types from `ser.api`; see the API stability
policy ([api-stability.md](api-stability.md)) for the full public surface. Anything under
`ser._internal` can change without notice.

For emotion-only `medium` analysis with an ONNX Int8 head, install `ser[medium-onnx]` instead of
`ser[medium]`. It adds CPU ONNX Runtime and no PyTorch or Transformers
([ADR 0009](adr/0009-medium-onnx-runtime.md)). Provision the pinned `medium-xlsr-int8.onnx` graph as a
local file at the path in `SER_MEDIUM_ONNX_PATH`, or by default at
`<SER_MODEL_CACHE_DIR>/onnx/medium-xlsr-int8.onnx`; SER never downloads it. Load verifies the graph's
size and SHA-256 against the head's pin and refuses a missing or mismatched graph. `ser doctor --json`
reports `medium-onnx runtime dependencies: available.` once ONNX Runtime is installed.

Linux ONNX Runtime wheels from 1.29.0 enable built-in usage telemetry by default. The locked
1.24.2 and 1.23.2 wheels are unaffected. When enabled, the runtime creates a device ID and a
queue database under the user's cache directory and can contact the runtime vendor's telemetry
collector shortly after import. In releases after 1.5.0, SER sets `ORT_DISABLE_TELEMETRY=1` in
the process environment before its first runtime import if the variable is unset. Child
processes the host starts inherit that setting. SER preserves explicit values, including an
empty value, which leaves telemetry enabled on affected builds. If the host has already
imported the runtime with the variable unset, SER warns once. Set the variable to `1` before
the host imports the runtime to disable telemetry in that case.

## Getting the medium ONNX graph

From the repository root at the revision you deploy, use Python 3.12 with network access. The
`medium` extra supplies the export dependencies and `medium-onnx` supplies ONNX Runtime for
quantisation and validation. Allow several GB of disk space for the dependencies, source
checkpoint and intermediate graph. Use `--download` to fetch the pinned checkpoint into the
cache. The exporter uses local files by default.

Two exports produced byte-identical graphs matching the pin on Linux x86_64 on 2026-12-03.
Other platforms are unverified. The example test skips this sequence because it downloads the
checkpoint and exports the graph.

<!-- not-run: downloads the checkpoint and exports the graph -->
```bash
scratch="$(mktemp -d)"
UV_PROJECT_ENVIRONMENT="$scratch/env" uv sync --python 3.12 --frozen --no-dev --extra medium --extra medium-onnx --no-install-project
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$scratch/env/bin/python" -B scripts/export_medium_onnx.py --download --cache-dir "$scratch/hf/hub" --out "$scratch/export"
sha256sum "$scratch/export/medium-xlsr-int8.onnx"
wc -c < "$scratch/export/medium-xlsr-int8.onnx"
```

Check for SHA-256 `fe9137fac2d62dc0bf17ba54e932b162fd621f9133ab3795821472c07326ba35`
and `354,940,738` bytes. Copy `medium-xlsr-int8.onnx` to `SER_MEDIUM_ONNX_PATH` or its default
location above, with `export-record.json` beside it. The production host needs only
`ser[medium-onnx]` for inference.

## Check deployment health

Run `ser doctor --json` for startup or deployment checks. It writes one JSON object to stdout
with the installed `ser_version`, a boolean `ok`, and a `findings` array. Each finding has a
`code`, `severity`, and `message`. The `summary` object counts `info`, `warning`, and `error`
findings, including zero counts.

`ok` is true when the exit code is 0. Errors or blocking findings return 2. With `--strict`,
warnings alone return 1. The checks include training readiness, so a deployment without training
data can report training findings. The existing `ser doctor --format json` report uses its own
schema.

Optional profile availability findings come from package discovery. When the selected profile's
training inventory passes validation, doctor runs the training backend smoke check, which can load
the selected backend and its dependencies.

The [consumer adapter example](../examples/consumer_adapter.py) verifies the model digest
and licence classes, then maps analyser statuses to application verdicts while retaining
the full record.

## Get a model

The package does not ship a model. There are two ways to get one, and the rest of the guide works the
same for both once `model.ser` is in your working directory and its digest is in the environment
variable `EXPECTED_MODEL_SHA256`. Keep the digest in a channel you trust, such as your deployment
configuration.

- **From a publisher.** You obtained a trusted, compatible `model.ser` and its whole-file digest from
  your publisher. Put the file in your working directory, skip the conversion below and set the digest
  (replace the placeholder with the digest you were given):

<!-- example: publisher-digest -->
```bash
export EXPECTED_MODEL_SHA256=<publisher-digest>
```

- **By converting your own model.** You have a trusted legacy envelope, `trusted.pkl`, and know its
  real dataset licences and training audio. Follow the rest of this section. The demonstration of a
  legacy model in the [batch section](#stored-recordings-the-batch-command) also applies only to you.

Fast training writes feature version 3 by default. Use `ser --train --fast-feature-version 2`
to train version 2. Pass the same flag when preparing features and when reusing the prepared plan.
Run `ser models show MODEL.ser` and read `manifest.features.version`.
A model trained with `mfcc_stats` requires the ser release that introduces the option or later,
since earlier releases refuse it with `Invalid safe model enabled features.`
Existing version 1 and 2 models keep their feature calculations and scores in the same environment.

The seventh spectral-contrast number covers 3300–3600 Hz in version 3 and 6400–8000 Hz in
versions 1 and 2. Compare that number only within the same feature version. At version 3,
telephone-band (8 kHz) audio still gives a different 3200–6400 Hz contrast number from
wide-band audio because the telephone-band source lacks content above 4 kHz.

The converter accepts a trusted fast handcrafted SER legacy envelope; it is not a generic pickle
converter. Convert only if you can verify the actual feature and audio contract. The conversion takes
a licence record for the training data and the form of audio the model was trained on. The JSON below
describes synthetic test weights only; do not use it for another model.

<!-- example: provenance.json -->
```json
{
  "datasets": [
    {"name": "stand-in", "licence": "MIT", "licence_class": "open", "source": "generated"}
  ],
  "training_audio": {"sample_rate_hz": 16000, "channels": 1, "canonical_conversion": true}
}
```

For CREMA-D, the corresponding entry in `datasets` is
`{"name": "crema-d", "licence": "odbl-1.0", "licence_class": "share-alike", "source": "https://github.com/CheyneyComputerScience/CREMA-D"}`.
[ODbL 1.0 licence text](https://opendatacommons.org/licenses/odbl/1-0/).

<!-- example: convert -->
```bash
ser models convert --trust-pickle --provenance provenance.json trusted.pkl model.ser
ser models show model.ser
sha256sum model.ser
```

Set the digest from the file you just converted, and record it in your deployment configuration:

<!-- example: convert-digest -->
```bash
export EXPECTED_MODEL_SHA256="$(sha256sum model.ser | cut -d ' ' -f 1)"
```

`ser models show` prints the manifest it verified: identity, labels, training audio and each dataset's
licence and licence class. `show` verifies the container and declared metadata, not the truth or legal
sufficiency of the declared licences. Safe format does not imply conformance: missing provenance or
noncanonical training audio can prevent default analysis even when `ser models show` verifies the file.
For example, a file converted without `--provenance` shows `"verified": true`, but `inspect_model`
raises `AnalysisModelLoadError` ("The model licence record is incomplete."), and so does `load`.

Compare the SHA-256 of the actual deployed bytes; a repeated conversion of the same envelope and
provenance can yield the same digest. That digest equals the `model_sha256` in every record the model
produces. The manifest's `model_id` does not identify the file. A model written by `fast` training carries
an id derived from its feature layout, such as `handcrafted-v2-16000hz-mfcc+chroma+mel+contrast+tonnetz`,
so two such models can share it. A converted model carries the revision its envelope declared, or
`fast-handcrafted` when it declared none. For every model, only the digest identifies the file.

`UtteranceAnalyzer.inspect_model(profile=..., model_path=...)` returns a typed analysis manifest without
starting a worker; it is not the full CLI JSON. `manifest.provenance.datasets` is a tuple of
`LicenceRecord(name, licence, licence_class, source)` values, where `licence_class` is one of `open`,
`non-commercial`, `research-only`, `academic-only` or `share-alike`. Check every dataset record
against your allow-list before `load`, as `open_analyzer` does below. If you already know the file's
SHA-256, pass it as `expected_sha256`: a file with another digest raises `AnalysisModelLoadError` before
anything in it is deserialised.

A `.ser` file contains no executable code, is at most 24 MiB, and states the extensions a reader must
understand in a `required` list. A reader refuses a file that lists an extension it does not know
([ADR 0004](adr/0004-model-artifact-format.md)). The analyser loads `.ser` files by default. It refuses a
legacy pickle unless you pass `allow_legacy_baseline=True`, and you should do that only for a file you
built yourself. Each opted-in `inspect_model` or `load` of a legacy pickle then emits one `FutureWarning`
at your call: "Loading a legacy pickle analysis model is deprecated; use a safe model artifact." If the
pickle was saved by another scikit-learn version, `load` also logs a `WARNING` record, "Legacy analysis
model was saved with a different scikit-learn version."; that is a log record, not a Python warning. A
`.ser` file emits neither. The [batch command](#stored-recordings-the-batch-command) prints the
deprecation instead as one stderr line starting `ser analyze:`, which a `FutureWarning` filter does not
silence; the version-mismatch record still goes to logging.

## Load once, analyse many times

Keep one `UtteranceAnalyzer` for the life of the process, and call `analyze` once per utterance. The
following program:

- checks the model file against the digest you deployed it with;
- refuses training data under a licence you do not accept;
- loads the model once;
- analyses audio files and raw 16-bit PCM turns;
- appends one row per source to a JSON Lines store, with what is needed to re-check it later.

<!-- example: service.py -->
```python
"""Analyse retained recordings with one long-lived analyser and store every reading."""

import json
import os
import sys
from pathlib import Path

import numpy as np

from ser.api import AnalysisConfig, UtteranceAnalyzer, UtteranceRecord

ALLOWED_LICENCE_CLASSES = {"open"}
CONFIG = AnalysisConfig(max_threads=2)
PCM_SAMPLE_RATE_HZ = 16_000
LANGUAGE = "en"


def open_analyzer(
    model_path: Path, expected_sha256: str, config: AnalysisConfig = CONFIG
) -> UtteranceAnalyzer:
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
        profile="fast", model_path=model_path, expected_sha256=expected_sha256, config=config
    )


def read_pcm16(path: str) -> np.ndarray:
    """Raw signed little-endian, headerless 16-bit mono PCM to float32 in [-1, 1)."""
    return np.frombuffer(Path(path).read_bytes(), dtype="<i2").astype(np.float32) / 32768.0


def source_input(source: str) -> dict[str, object]:
    """How the source is passed to SER; a re-check needs it to recreate the same input."""
    if source.endswith(".pcm"):
        return {"format": "pcm_s16le", "sample_rate_hz": PCM_SAMPLE_RATE_HZ, "language": LANGUAGE}
    return {"format": "file", "sample_rate_hz": None, "language": LANGUAGE}


def prepare(source: str, given: dict) -> np.ndarray | str:
    """The value passed to `analyze`; reading raw PCM can raise OSError or ValueError."""
    return read_pcm16(source) if given["format"] == "pcm_s16le" else source


def analyse(
    analyzer: UtteranceAnalyzer, prepared: np.ndarray | str, given: dict
) -> UtteranceRecord:
    if isinstance(prepared, np.ndarray):
        return analyzer.analyze(
            prepared, sample_rate_hz=given["sample_rate_hz"], language=given["language"]
        )
    return analyzer.analyze(prepared, language=given["language"])


def main() -> None:
    model_path, out_path, *sources = sys.argv[1:]
    with (
        open_analyzer(Path(model_path), os.environ["SER_MODEL_SHA256"]) as analyzer,
        open(out_path, "a", encoding="utf-8") as out,
    ):
        for source in sources:
            row = {"source": source, "input": source_input(source), "max_threads": CONFIG.max_threads}
            try:
                prepared = prepare(source, row["input"])
            except (OSError, ValueError) as error:
                row |= {"source_error": type(error).__name__, "status": None, "record": None}
            else:
                record = analyse(analyzer, prepared, row["input"])
                row |= {"source_error": None, "status": record["status"], "record": record}
            row["has_reading"] = row["status"] == "ok"
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
```

Save the Python block as `service.py`. Pass a writable output path and retained input paths. This
example expects raw signed little-endian, headerless 16-bit mono PCM at 16,000 Hz and uses `en` for its
sample inputs; supply the real source rate and actual hint, or `None` if unknown.

The examples analyse two sample inputs: two seconds of noise as a 16 kHz mono WAV, `a.wav`, and the
same samples as raw PCM, `turn.pcm`. Create them, or put your own recordings under these names:

<!-- example: sample-audio -->
```bash
python -c '
import numpy as np, soundfile as sf
samples = np.random.default_rng(1).uniform(-9_000, 9_000, 32_000).astype("<i2")
samples.tofile("turn.pcm")
sf.write("a.wav", samples, 16_000, subtype="PCM_16")
'
```

With `EXPECTED_MODEL_SHA256` set as in [Get a model](#get-a-model), run:

<!-- example: run-service -->
```bash
SER_MODEL_SHA256="$EXPECTED_MODEL_SHA256" python service.py model.ser readings.jsonl a.wav turn.pcm
```

The JSONL example assumes one writer and a normal shutdown; choose durable storage and a source-key
policy appropriate to your service.

Why it is written this way:

- **Load once.** `load` reads the file once per call; `inspect_model` is a separate read. After `load`,
  `analyze` does not touch the model file ([ADR 0001](adr/0001-utterance-analysis.md) D14). Loading per
  call would pay the start-up cost every time (see [Start-up](#start-up-the-compile-cache-and-worker-versus-in-process)).
- **The `__main__` guard.** In scripts, put worker start under a `__main__` guard. The worker is started
  with the `spawn` method, which re-imports your main module in the child.
- **The `with` block.** It closes the analyser and stops its worker. A call made after `close()` began
  raises `AnalysisClosedError` (D3, D11).
- **The digest.** Take the expected digest from a channel you trust, never from the file itself.
  `load(expected_sha256=...)` raises `AnalysisModelLoadError` on a mismatch ([ADR 0004](adr/0004-model-artifact-format.md)).
- **Threads.** `analyze` is synchronous and thread-safe. Calls on one instance run one at a time. An
  async caller uses `await asyncio.to_thread(analyzer.analyze, ...)`. In worker mode each instance owns
  a worker; a second instance adds a worker and its memory (D15).
- **Quiet.** Safe analysis is intended to be quiet and offline; worker warnings report
  eviction/death/restart failure. No log line or exception message carries audio, paths or scores
  (D14).
- **What the row keeps.** The input format, sample rate and hint, and the thread setting, are stored
  beside the record, because a [re-check](#determinism-and-re-checking-a-stored-reading) needs them.

The example appends every record SER returns. For raw PCM, the service must catch file I/O and
malformed-buffer errors itself and separately persist a source failure before continuing; the example
stores such a row with `source_error` set, `record` null and `has_reading` false. It catches them only
around its own read (`prepare`), because `AnalysisUsageError` is also a `ValueError`. Invalid API
arguments raise `AnalysisUsageError`; inline `KeyboardInterrupt` and `MemoryError` can propagate
unchanged (D11). A bad file passed as a path comes back as a status, not an exception. Every SER
exception derives from `AnalysisError` (D11):

| Exception | Raised when | Do |
|---|---|---|
| `AnalysisUsageError` | wrong argument types, dtype, shape or rate; an unknown language hint; an invalid config; an unsupported profile | fix the caller |
| `AnalysisClosedError` (a usage error) | a call made, or still queued, after `close()` began | do not call a closed analyser |
| `AnalysisModelUnavailableError` | no model is configured, or the file is missing | deploy the model; SER never downloads one |
| `AnalysisModelLoadError` | the file cannot be read or started, the digest does not match, the licence record is incomplete, or the worker did not become ready | treat as a deployment failure |
| `AnalysisModelNotConformingError` (a load error) | the file does not meet the profile's contract, for example a legacy pickle without opt-in | convert the model (see [Get a model](#get-a-model)) |

Unsupported analyser profiles also raise `AnalysisUsageError`; use `profile='fast'` on this revision.

## What to pass

Pass a `str` or a path-like object that resolves to a string for a regular audio file that the
installed decoder supports. PCM and float WAV work, including 44.1 kHz stereo. Arrays must be
one-dimensional NumPy `float32` with a positive built-in `int` rate; finite values outside `[-1, 1]` are
clipped. Sources that reach conversion are mixed to mono and resampled to 16,000 Hz; an opted-in
noncanonical baseline was not necessarily trained on that representation (D7, D8).
The model's feature version selects the conversion and extraction. Version 3 converts in float64
internally. Array callers supply float32.

- `analyze(path)` takes the rate from the file. Passing a rate with a path is a usage error.
- `analyze(samples, sample_rate_hz=16_000)` takes the samples and their rate.
- `language` is `None`, `"en"`, `"es"` or `"pt"`: the language you know the speaker used. SER does
  not detect language. After valid scores arrive within the deadline, a proven-language set withholds
  the reading as `language_unproven` if the hint is missing or outside the set (see
  [A model's reading policy](#a-models-reading-policy)). A model without such a set does not use the
  hint to decide whether to give a reading.

These raise `AnalysisUsageError` (D8):

- `float64` arrays, other shapes and lists;
- a missing, zero, `bool`, float or NumPy integer rate;
- a path together with a rate;
- any other language value, including `"EN"`.

The analyser rejects `float64` so that your code makes the precision cut, not SER. If your input can
carry unknown language hints, map them to `None` yourself.

**16-bit PCM.** Divide signed 16-bit samples by 32768, as `read_pcm16` does above. The analyser scales
16-bit WAV samples the same way (`to_canonical_audio`, D7). For stereo PCM, scale the interleaved
channels to float and average along the channel axis.

**Duration.** Send 0.3 s to 120 s; both limits are inclusive. Shorter audio returns `too_short` and
longer audio returns `too_long`. Neither is converted or scored. To read longer recordings, split them
yourself. To change the inclusive limits, pass `config=AnalysisConfig(...)` to `load`, for example
`AnalysisConfig(min_duration_s=..., max_duration_s=...)` (D13).

## Statuses: what to do with each

Store every record, and decide what each status means for your application. Only `ok` is a reading.
Every other status is **no reading**, which is not the same as a neutral reading. Never store or display
it as `neutral`, and never as a score of zero. Every status other than `ok` carries `null` in
`labels`, `top_label`, `confidence` and `frames`. Even so, it still carries every identity field,
`audio` as far as known, `timing_ms` and the model's policy fields (D9).

| `status` | Meaning (D11, D12) | Do |
|---|---|---|
| `ok` | scores are normalized to sum to 1 within floating-point precision; `top_label` is the highest, ties alphabetically first | use the reading |
| `too_short` | under `min_duration_s`, or zero samples; `audio.duration_s` is kept | no reading; do not retry the same audio |
| `too_long` | over `max_duration_s`; `audio.duration_s` is kept | no reading; split and resend if you need one |
| `silent` | canonical mono RMS strictly below `silence_rms_dbfs` (default −60 dBFS, full scale 1) | no reading; do not treat as calm or neutral |
| `unreadable` | the file cannot be decoded, or conversion rejects a non-finite value; source duration and rate are retained when known | no reading; check your capture or storage |
| `timeout` | the call's deadline expired before an outcome was available; active worker work may be evicted | no reading; you may retry once later |
| `model_error` | the backend raised, the worker died, or the scores were invalid | no reading; count it |
| `language_unproven` | after valid scores arrive within the deadline: the model declares a proven-language set, and the hint is missing or not in it | no reading; pass the real hint if you know it, or use a model proven for that language |
| `low_confidence` | after valid scores arrive within the deadline: the model declares a confidence floor, and the top score is strictly below it | no reading; re-scoring the same audio with the same model and settings gives the same decision |

The checks run in this order: validation, duration, conversion, silence, scoring, then the model's
two reading rules, language before confidence. The first one that decides the outcome ends the call
(D11). The two rules apply only to valid scores received before the deadline, so `timeout` and
`model_error` take precedence over them. Duration is checked before conversion, so out-of-range
NaN/Inf audio can be `too_short` or `too_long`. A missing or undecodable file has no known duration or
rate, so its `audio` fields are `null`. The example above stores `has_reading` beside the record, so
that a query cannot mistake no reading for a neutral one.

Treat `model_error` as no reading; count it, and investigate a rising rate. The status does not
identify its cause. Since the change merged in pull request #144 (commit `53aefc0`), SER clamps
rounding excursions of at most 1e-9 into [0, 1] before applying the model's reading rules. A fully
confident score can still be withheld by the language rule. A score further out, or a non-finite one,
is still `model_error` (D10). Records written by an earlier revision can hold `model_error` for such
utterances.

## A model's reading policy

A model can declare a confidence floor and a proven-language set, the languages it has been shown to
work for. `inspect_model` returns them as `confidence_floor`, `proven_language_set_id` and
`proven_languages` on the manifest, and every record carries `confidence_floor` and
`proven_language_set_id`, `null` when the model declares none. Legacy pickles declare neither. After
valid scores arrive within the deadline, SER applies the two rules in this order (D11). An earlier
stage that decides the call, such as `too_short`, `silent`, `unreadable`, `timeout` or `model_error`,
replaces them:

1. **Language.** If the model declares a proven-language set and the hint is missing or not in it, the
   status is `language_unproven`. There is no language detection or fallback.
2. **Confidence.** If the model declares a floor, a confidence equal to the floor is `ok`; only a
   confidence strictly below it is `low_confidence`. There is no tolerance band, so a result near the
   floor can fall on different sides under different thread settings.

If neither rule withholds the reading, the status is `ok`. A withheld record has no label: `labels`,
`top_label`, `confidence` and `frames` are `null`, and it carries `unaccepted_model_output` with the
validated `scores`, their maximum as `confidence`, and the `language` hint it was given, or `null`.
That is not a verdict. Store the record as no reading, as the service above does, and never show or
count the withheld scores as an emotion. They are kept so that, with the policy fields, you can
re-evaluate the record against the identified language set without running inference again. For
`language_unproven`, pass the speaker's real language if you know it; otherwise the model cannot give
a reading for that audio. Re-scoring the same audio with the same model, runtime and thread settings
gives the same policy decision if valid scores arrive before the deadline (D14).

If you converted your own model, you can see both statuses with the stand-in. This provenance file is
the one above with a floor and a proven-language set added; the converter adds their `required`
entries ([ADR 0004](adr/0004-model-artifact-format.md)):

<!-- example: policy-provenance.json -->
```json
{
  "datasets": [
    {"name": "stand-in", "licence": "MIT", "licence_class": "open", "source": "generated"}
  ],
  "training_audio": {"sample_rate_hz": 16000, "channels": 1, "canonical_conversion": true},
  "confidence_floor": 0.9,
  "proven_language_set": {"id": "stand-in-en", "languages": ["en"]}
}
```

<!-- example: policy.py -->
```python
"""Analyse one file with a model that declares a reading policy, under three language hints."""

import sys

from ser.api import UtteranceAnalyzer


def main() -> None:
    model_path, source = sys.argv[1:]
    manifest = UtteranceAnalyzer.inspect_model(profile="fast", model_path=model_path)
    print(f"floor {manifest.confidence_floor}, languages {manifest.proven_languages}")
    with UtteranceAnalyzer.load(profile="fast", model_path=model_path) as analyzer:
        for language in (None, "es", "en"):
            record = analyzer.analyze(source, language=language)
            withheld = record.get("unaccepted_model_output")
            print(
                f"{language}: {record['schema_version']} {record['status']},"
                f" top_label {record['top_label']},"
                f" withheld {sorted(withheld) if withheld else None}"
            )


if __name__ == "__main__":
    main()
```

<!-- example: run-policy -->
```bash
ser models convert --trust-pickle --provenance policy-provenance.json trusted.pkl policy.ser
python policy.py policy.ser a.wav
```

It prints:

- `floor 0.9, languages ('en',)`
- `None: ser.utterance/v2 language_unproven, top_label None, withheld ['confidence', 'language', 'scores']`
- `es: ser.utterance/v2 language_unproven, top_label None, withheld ['confidence', 'language', 'scores']`
- `en: ser.utterance/v2 low_confidence, top_label None, withheld ['confidence', 'language', 'scores']`

That is the output with the stand-in model of this guide. Its top score for `a.wav` is below the
floor, yet without a hint or with `es` the status is `language_unproven`, because language is checked
first. Only with `en` does the confidence rule decide. With your own model, `en` returns
`low_confidence` only if its top score falls below 0.9.

Training declares no policy, and a trained safe model has no pickle to convert. Choose the values
from the model's held-out results, then declare them on a copy of the finished model. The policy file
holds `confidence_floor`, `proven_language_set` or both, with the same rules as in the provenance file.
A floor does not protect a language the model was never shown, because a model can be confidently
wrong there; only the proven-language set withholds those readings.

<!-- example: policy.json -->
```json
{"confidence_floor": 0.9, "proven_language_set": {"id": "stand-in-en", "languages": ["en"]}}
```

<!-- example: run-set-policy -->
```bash
ser models set-policy --policy policy.json model.ser declared.ser
python policy.py declared.ser a.wav
```

Use [`ser bench eval-policy`](benchmark-harness.md#evaluating-a-reading-policy) to measure
coverage and selective accuracy on labelled clips before deploying a policy.

To check the confidence on your own audio, label some of your recordings in a copy of
`scripts/own_recordings_template.csv` and run `scripts/own_recordings_eval.py` with
`--calibration` (its `--help` explains the sheet). Per language and overall, the report adds the
model's digest, reading policy and recorded calibration; the expected calibration error over the
scored readings, with the count in each of 10 equal-width bins; and, for floors 0.5 to 0.9 and the
model's own, how many readings would be kept and their accuracy and UAR. The error uses the same ten
bins and bin-edge rule as the benchmark, applied to the confidence the library reports; the
benchmark renormalises probabilities over the scored labels first, so its figure can differ. The
sweep uses the scores of readings the model withheld too, so it shows what a different floor would
give. Figures from fewer than 50 readings, or fewer than 50 kept at a floor, are marked indicative
only. `--json-output PATH` writes the same aggregate figures as JSON. Neither output names a file
or recording.

`ser models set-policy` prints the SHA-256 of the input and of the copy as `input_sha256` and
`output_sha256`; then `policy.py` prints the same four lines as above. The copy has the same weights
payload, byte for byte, and gives the same scores for the same audio. Its other manifest fields are kept
byte for byte when the input was written by training or conversion; for any other valid manifest they
keep their values and the command says on stderr that it re-encoded the manifest. A changed policy
changes the digest, so take the new one wherever you pin one. The command never unpickles, never
writes over its input, and replaces an existing output only with `--overwrite`. A model that already
declares a policy is refused unless you pass `--replace-policy`; the copy then declares exactly the
file's policy, and a key absent from the file is absent from the copy. If the command is killed, it can
leave `.declared.ser.set-policy-partial` beside the output; that file is safe to delete, and the next
run for the same output deletes it.

## The record and what to store

Store the whole record as returned, plus your own key for the source and how you passed it. The record
is the closed JSON schema `ser.utterance/v2`, with 15 fields in every record and a sixteenth,
`unaccepted_model_output`, only on `language_unproven` and `low_confidence` (D9):

| Field | Store it because |
|---|---|
| `schema_version` | it tells you which schema to read the record with |
| `ser_version` | it is the package version that produced the record |
| `model_id` | a descriptive label the publisher gave the model (D5); two models written by `fast` training with the same feature layout share it, so store it, but use the digest as the model's identity |
| `model_sha256` | readings are comparable only within one model file; key on it |
| `label_set_id`, `labels`, `top_label`, `confidence` | the reading; `confidence` is the top score |
| `frames` | each frame has `start_s`, `end_s` and `labels`; `fast` starts frames every second, uses up to three seconds per frame and stops when a frame reaches the end. Do not treat them as a second verdict (D10) |
| `dimensions` | `null` in this version |
| `audio` | `duration_s` and `input_sample_rate_hz` of your source |
| `status` | whether this is a reading |
| `confidence_floor`, `proven_language_set_id` | the model's reading policy, `null` when the model declares none; they explain a `low_confidence` or `language_unproven` record |
| `unaccepted_model_output` | only on the two policy statuses: the withheld `scores`, their `confidence` and the `language` hint given. It is not a verdict |
| `timing_ms` | `features` is elapsed whole milliseconds for decode/conversion/extraction and `predict` for scoring; unstarted stages report zero. It is the only field that varies between identical runs |

`labels` carries the model's scores, which sum to 1. The `fast` scores of a legacy model are not
calibrated (D10). Do not interpret an uncalibrated score as a probability merely because it is in a
`.ser` file. Fetch the schema with `ser.api.utterance_record_json_schema("ser.utterance/v2")` if you
validate on ingest.

## Deadlines and `timeout`

Every call has a deadline of `max(timeout_floor_s, timeout_per_audio_second × duration_s)`, by default
`max(10 s, 2 × duration)`. For example, 5 s of audio has 10 s, and 120 s of audio has 240 s (D3, D13).

In worker mode the deadline includes queueing and is measured from entry to `analyze`. For a path, the
worker must report the duration before the floor expires; the longer deadline is still measured from
entry. A deadline that expires during active work can evict the worker and trigger an asynchronous
restart; one that expires waiting in the queue or for a restart does neither. Inline mode checks the
deadline between stages and can return late. An application-level timeout can stop the application
from waiting, but it does not cancel an already-running call.

After an eviction, the worker restarts from the model bytes `load` kept, without reading the file again
(D3):

- A call that arrives during the restart waits inside its own deadline. It gets its result if the worker
  comes back in time, `timeout` if not, and `model_error` if the restart fails.
- A worker that died while idle is restarted at the next call.
- A failed restart with no caller waiting leaves the analyser failed. The next call makes one new start
  attempt and returns `model_error` if that attempt fails too.
- Within `worker_start_timeout_s` of an eviction, calls either succeed again or return `model_error`.

So in worker mode a `timeout` during active work costs that reading and one restart; count it.

## Determinism and re-checking a stored reading

Keep, besides the record, everything that decides what a re-analysis sees: the audio as stored, the
model file by its digest, the SER version and deployed commit, and the thread setting. Then compare by
score within a tolerance, not by equality.

Re-analyse each stored `ok` row from the same retained audio, recreating PCM inputs with the recorded
format and sample rate and passing the original hint. Require the same model digest, schema and label
set; compare per-label utterance scores at an absolute tolerance of `1e-6`. If both analyses agree
within that tolerance, a reference winner leading by more than `2e-6` must stay the winner. This script
compares utterance labels and scores, not frames or timing. For exact reproducibility of successful
analyses, retain the SER version, dependency versions, platform and thread setting, and hold those and
the input metadata fixed. Runtime failures such as timeouts need not repeat.

The tolerance is a margin over a measurement, not a guarantee for arbitrary deployments: on one Linux
machine, 30 random clips of 0.5 to 8 s analysed with a stand-in model at 1, 2 and 4 threads differed by
at most about 1.8e-8 per score, and no winner changed. Within one thread setting,
the same audio and model gave an identical record apart from `timing_ms` (D14). Identity across
dependency builds or machines is not promised ([ADR 0004](adr/0004-model-artifact-format.md), parity).

For feature version 2, re-check a stored reading on the platform that produced it when the input
rate differs from 16 kHz. Between Linux x86_64 and Intel macOS, 16 kHz audio gave identical scores.
Single-precision resampling rounds differently on the two platforms. On 60 held-out speech clips
at 48 kHz, a version 2 fast model gave the same status and top label on both, and per-label scores
that differed by 5.9e-5 at the median and 2.9e-3 at most. Version 3 reference feature vectors agree
within 1e-9 on Linux x86_64 and Intel macOS at 8, 16, 22.05, 44.1 and 48 kHz.
See [ADR 0007](adr/0007-feature-versions.md).

This program re-analyses every stored `ok` row and reports any that disagree. It reuses `service.py`
from above, and loads the analyser with the thread setting the rows were stored with:

<!-- example: recheck.py -->
```python
"""Re-analyse stored readings from the retained audio and report any that disagree."""

import json
import os
import sys
from pathlib import Path

from ser.api import AnalysisConfig
from service import analyse, open_analyzer, prepare

SCORE_TOLERANCE = 1e-6
WINNER_MARGIN = 2e-6
IDENTITY = ("model_sha256", "schema_version", "label_set_id")


def compare(stored: dict, fresh: dict) -> str:
    if any(stored[field] != fresh[field] for field in IDENTITY):
        raise ValueError("compare readings of the same model, schema and label set only")
    if fresh["status"] != "ok":
        return f"not compared ({fresh['status']})"
    if stored["labels"].keys() != fresh["labels"].keys():
        return "DIFFERS"
    if any(
        abs(score - fresh["labels"][label]) > SCORE_TOLERANCE
        for label, score in stored["labels"].items()
    ):
        return "DIFFERS"
    first, second = sorted(stored["labels"].values(), reverse=True)[:2]
    if first - second > WINNER_MARGIN and fresh["top_label"] != stored["top_label"]:
        return "DIFFERS"
    return "agrees"


def main() -> None:
    model_path, store_path = sys.argv[1:]
    rows = [json.loads(line) for line in Path(store_path).read_text("utf-8").splitlines()]
    readings = [row for row in rows if row["has_reading"]]
    settings = {row["max_threads"] for row in readings}
    if len(settings) > 1:
        raise SystemExit("re-check rows stored with one thread setting at a time")
    config = AnalysisConfig(max_threads=settings.pop()) if settings else AnalysisConfig()
    with open_analyzer(Path(model_path), os.environ["SER_MODEL_SHA256"], config) as analyzer:
        for row in readings:
            fresh = analyse(analyzer, prepare(row["source"], row["input"]), row["input"])
            print(row["source"], compare(row["record"], fresh))


if __name__ == "__main__":
    main()
```

With `service.py` and `recheck.py` in the same directory, run
`SER_MODEL_SHA256="$EXPECTED_MODEL_SHA256" python recheck.py model.ser readings.jsonl`; the environment
variable must contain the trusted digest.

<!-- example: run-recheck -->
```bash
SER_MODEL_SHA256="$EXPECTED_MODEL_SHA256" python recheck.py model.ser readings.jsonl
```

A different model gives different scores by design, so the program refuses the comparison rather than
reporting a difference.

## Start-up, the compile cache, and worker versus in-process

Do the first load at deploy time, wait for `load` to return before you send any request, and give the
service a writable compile cache directory. Keep the default `isolation="worker"`.

Set `NUMBA_CACHE_DIR` to a persistent writable directory for the service user, and keep it across
restarts and deploys. After a deploy or stack change, start the same worker with the same runtime and
cache before admitting traffic; gate readiness on a successful `load` and representative input. Measure
empty-cache latency on the deployment host and budget the startup probe and `worker_start_timeout_s`
separately from the first `analyze` deadline. `worker_start_timeout_s` and `timeout_floor_s` take
seconds above 0 and at most 86400 (one day). `timeout_per_audio_second` takes seconds per second of
audio, also above 0 and at most 86400. `load` raises `AnalysisUsageError` for any other value.
A warm cache reduces compilation but does not eliminate startup time or guarantee that all input
paths have been warmed.

Why:

- **The compile cache.** The audio feature library compiles numerical code on first use, and caches it
  on disk: next to the installed package, in the user cache directory (`$XDG_CACHE_HOME`), or in
  `NUMBA_CACHE_DIR`. If none of the Numba cache locations is writable, `load` can raise
  `AnalysisModelLoadError: The analysis worker did not become ready.` A startup failure may return
  before `worker_start_timeout_s`; the message does not identify permissions as the cause.
- **What a cold cache costs.** These are measurements on one busy shared machine, not guarantees:
  three worker loads with an empty `NUMBA_CACHE_DIR` took 43.3 s, 68.9 s and 50.5 s to return, and the
  same loads with the cache filled took 4.8 s, 6.3 s and 3.4 s (1-minute load average 21 to 31 on 16
  cores, two-core affinity, `worker_start_timeout_s=120`). One cold load took longer than the default
  60 s start limit (D13). With no writable cache location, `load` failed after 3.0 s with
  `worker_start_timeout_s=60`.
- **Worker mode (the default).** `load` returns only after the worker has warmed up: it extracts and
  scores a canonical 3 s, 440 Hz tone at 16 kHz. Medium workers prepare the resampling path for
  44.1 and 48 kHz audio before reporting ready. Decoding, resampling and other input shapes can
  still cost more on first use. Only worker mode has a hard deadline (D3, D13, D15).
- **In-process mode (`AnalysisConfig(isolation="inline")`).** It has no extra process. It loads the model
  synchronously without worker warm-up. Inline `load` does not warm the feature path. The first
  `analyze` can compile and write cache files when the cache is cold (see
  [Known limits today](#known-limits-today)). It has no hard deadline, and it competes with your threads
  at your priority.

## Running beside a busy application

Leave the worker's priority and thread cap at their defaults unless you have measured otherwise. Where
supported, workers use nice 5 by default and cap their native pools at two threads; this lowers CPU
scheduling priority, not a strict execution order or latency guarantee. A nice value can only be
raised, so the worker runs at the larger of `worker_nice` and your process's nice value. The worker sees
no GPU (D3, D13, D15). To give it less, pass `AnalysisConfig(max_threads=1)`. Under contention, an
analysis takes longer and can reach its deadline, which in worker mode returns `timeout`.

Inline runs at the priority and native pool limits you set, loads the model synchronously without
worker warm-up, and cannot preempt a running stage.

The table uses the fast v1.3.0 model, feature version 3, on Linux with eight logical CPUs
across four physical cores and 16 GB of RAM. SER ran at nice 19 with two threads pinned
to distinct cores. The contender was a local `faster-distil-whisper-large-v3` CPU decode
with two threads at nice 10, int8, beam size 1 and VAD off. In **separate** it could use
the other two physical cores. In **shared** it could use all eight logical CPUs.

Each row measures ten calls after one warm-up. Both programs received the same 16 kHz
mono buffer of synthesized English speech. SER time runs from buffer handoff to the
returned reading. RTF is wall time divided by clip length. Idle RSS is the SER worker's
RSS after model load. Peak RSS is the worker's maximum sampled every 20 ms during the
timed calls. The solo worker populated the compile cache before the paired workers loaded.

| Clip | CPU layout | SER p50 / p95 (s) | RTF p50 / p95 | Idle / peak RSS (MiB) | Decode p50 / p95 (s) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 5 s | SER alone | 0.63 / 0.65 | 0.127 / 0.131 | 406.8 / 420.0 | — |
| 5 s | Separate | 0.73 / 0.76 | 0.147 / 0.152 | 278.2 / 288.8 | 15.54 / 15.95 |
| 5 s | Shared | 0.75 / 0.86 | 0.149 / 0.172 | 278.0 / 288.8 | 15.50 / 17.04 |
| 15 s | SER alone | 2.79 / 2.91 | 0.186 / 0.194 | 406.8 / 422.4 | — |
| 15 s | Separate | 3.17 / 3.45 | 0.211 / 0.230 | 278.2 / 291.1 | 16.25 / 17.21 |
| 15 s | Shared | 3.36 / 3.76 | 0.224 / 0.251 | 278.0 / 291.8 | 16.57 / 18.53 |
| 30 s | SER alone | 5.93 / 6.23 | 0.198 / 0.208 | 406.8 / 426.6 | — |
| 30 s | Separate | 6.59 / 6.93 | 0.220 / 0.231 | 278.2 / 294.2 | 17.49 / 18.37 |
| 30 s | Shared | 6.40 / 6.84 | 0.213 / 0.228 | 278.0 / 295.1 | 17.38 / 18.01 |
| 60 s | SER alone | 11.83 / 12.52 | 0.197 / 0.209 | 406.8 / 434.7 | — |
| 60 s | Separate | 13.30 / 14.07 | 0.222 / 0.234 | 278.2 / 303.8 | 50.54 / 51.43 |
| 60 s | Shared | 13.44 / 14.50 | 0.224 / 0.242 | 278.0 / 303.9 | 51.12 / 53.20 |

To repeat the run use `python -m perf.contention --model MODEL.ser --contender whisper
--whisper-model SNAPSHOT --audio SPEECH.wav --output RESULTS.json` with the `transcript`
extra installed. `SNAPSHOT` is the cached model directory containing the weights and
tokenizer. The JSON records the model digest, CPU placement and measured overlap between
each decode and SER call. Use `--contender cpu-burn` and `--burn-s` to set a fixed
CPU load per call without a decoder.

Set deadlines from measurements on your host. `AnalysisConfig.targets` gives the
project's targets of p95 RTF 0.5, 20 s cold start and 1.0 GB steady memory (D13).

## Stored recordings: the batch command

For a backlog of stored recordings, `ser analyze` runs one analyser over a list of files and writes one
output line per file, in input order. It is specified in [ADR 0002](adr/0002-batch-analysis.md).

Write a manifest with one `{"id": ..., "path": ...}` line per recording, create an output directory
that holds no input audio, and name the model explicitly. The example below lists 62 recordings: the
non-silent `a.wav` from above 60 times, then one second of silence, `silent.wav`, which it creates, and
`missing.wav`, which must not exist. It runs the command over the first 32 recordings only; the output
is then what a run stopped after its first chunk leaves:

<!-- example: batch-first -->
```bash
python -c 'import numpy as np, soundfile as sf; sf.write("silent.wav", np.zeros(16_000, np.float32), 16_000, subtype="PCM_16")'
test ! -e missing.wav
for i in $(seq -w 1 60); do printf '{"id": "call-%s", "path": "a.wav"}\n' "$i"; done > recordings.jsonl
printf '{"id": "call-61", "path": "silent.wav"}\n{"id": "call-62", "path": "missing.wav"}\n' >> recordings.jsonl
mkdir results
head -n 32 recordings.jsonl > first-32.jsonl
ser analyze --model model.ser --manifest first-32.jsonl --out results/readings.jsonl --summary
```

With the policy-free stand-in model of this guide, this exits 0 and prints on stderr
`{"analyzed": 32, "read": 32, "skipped": 0, "statuses": {"ok": 32}}`. The summary is the last line
on stderr; a library may print its own warnings before it. A publisher model can give
different statuses. With a proven-language set, successfully scored rows without a hint are
`language_unproven`.
Then run the same command over the full list:

<!-- example: batch-resume -->
```bash
ser analyze --model model.ser --manifest recordings.jsonl --out results/readings.jsonl --summary
```

The 32 rows already written are a complete prefix of the full list, so this run keeps them, analyses
the other 30 and exits 0. With the stand-in model of this guide it prints on stderr
`{"analyzed": 30, "read": 62, "skipped": 32, "statuses": {"ok": 60, "silent": 1, "unreadable": 1}}`;
with another model the `ok` count can be split among other statuses.
A run interrupted at any moment leaves the rows of the chunks it had published, possibly none: a prefix
of whole rows whose length depends on when it stopped. Running it again resumes from there in the same
way.

The missing file is not an error: it gets its normal `unreadable` record and counts as done. The run
exits 0 when every row is written, whatever the statuses. It exits 2 for invalid arguments, input or
existing output, a held lock, or a refused model. A model refusal writes one line,
`ser: error: <reason>`, to stderr and leaves stdout empty. Operational failures such as worker
startup or batch input and output I/O errors exit 1.
A list that does not start with the rows already written exits 2:

<!-- example: batch-changed-input -->
```bash
printf '{"id": "other", "path": "a.wav"}\n' > changed.jsonl
status=0; ser analyze --model model.ser --manifest changed.jsonl --out results/readings.jsonl || status=$?
[ "$status" -eq 2 ]
```

It prints `ser analyze: The existing output is not an ordered input prefix.` If you converted your own
model, you can also see how the command treats a legacy model: passing `trusted.pkl` without
`--allow-legacy-baseline` exits 2.

<!-- example: batch-legacy -->
```bash
status=0; ser analyze --model trusted.pkl --manifest recordings.jsonl --out results/legacy.jsonl || status=$?
[ "$status" -eq 2 ]
[ ! -e results/legacy.jsonl ]
```

It prints `ser: error: The legacy model requires baseline opt-in.` and writes no output,
only its lock file, `results/.legacy.jsonl.lock`. Diagnostics name no paths or IDs.

Use `--language en` when the recordings are in English. A manifest row can supply its own hint.
In this example, the first row gives `en` and the second uses the command-line hint.
The model in [A model's reading policy](#a-models-reading-policy) is proven for English and applies
a confidence floor of 0.9.

<!-- example: batch-language -->
```bash
printf '{"id": "en-1", "path": "a.wav", "language": "en"}\n{"id": "en-2", "path": "a.wav"}\n' > hinted.jsonl
ser analyze --model policy.ser --manifest hinted.jsonl --out results/hinted.jsonl --language en --summary
```

With the stand-in model of this guide it prints
`{"analyzed": 2, "read": 2, "skipped": 0, "statuses": {"low_confidence": 2}}`, and each record's
`unaccepted_model_output.language` is `"en"`.

What you must know before you run it on your own backlog:

- **Inputs.** Each manifest line is a JSON object with a unique string `id` and a non-empty string
  `path`. A `language` of `"en"`, `"es"` or `"pt"` overrides `--language`. A missing or null
  value falls back to `--language` if given, and any other value invalidates the row. Other keys are
  ignored, and relative paths resolve against the manifest's directory. An invalid row or a repeated
  ID exits 2 before output is written. `--dir DIRECTORY` takes the `.wav` files directly in that
  directory, matched case-insensitively, in filename order, with the filename as ID and the
  command-line hint if given.
- **Output.** Each line is `{"id": ..., "record": <the ser.utterance/v2 record>}`; a `medium` or
  `accurate` run also writes `"profile"` on each line, and a rerun with another `--profile` exits 2
  with `ser analyze: The existing output was written with another profile.` The output's
  directory must exist and must not be the directory of any input file. On POSIX a new output file has
  mode `0600`.
- **Reserved names.** On platforms with `fcntl`, next to `results/readings.jsonl` the command keeps a
  lock file, `results/.readings.jsonl.lock`, which stays after the run. It creates staging files named
  `.readings.jsonl.ser-batch-` followed by eight ASCII lowercase letters, digits or underscores. An
  `--out` with either form of name, in any letter case, exits 2.
- **A rerun keeps every row already written.** Resume accepts a newline-terminated prefix in input-ID
  order. It checks record keys and version, status, withheld-output presence and a consistent model
  digest. It counts existing statuses but does not retry them or
  re-read their audio. A finished checkpoint is read and checked without loading the model. To retry a
  status, or after audio files change, write to a fresh output. A checkpoint must hold records of the
  current version; an output written with `ser.utterance/v1` records needs a fresh output. While work
  remains, the model digest in the first written record must match the model you pass, or the run
  exits 2. Resume compares the current hint to the withheld language of every `language_unproven`
  or `low_confidence` record, including null. An `ok` record with a proven-language set ID requires a
  hint. If work remains and the loaded model declares a set, every checkpoint `ok` row's hint must
  belong to it. Failure of any of these checks exits 2 and leaves the checkpoint unchanged.
  If the command reports `The existing output was written with another language hint.`, rerun with
  the hints originally used for those rows or choose a new `--out` path.
- **One writer.** A second run on the same output while the first holds the lock exits 2 without
  writing. On platforms without `fcntl`, you must make sure there is only one writer yourself.
- **Crash safety.** This example simulates a process crash. Each successful atomic replacement
  publishes up to 32 more rows; after a process crash at most one chunk is recomputed. Keep each
  manifest to at most 5,000 rows; split larger jobs. This is a recommendation from ADR 0002, not an
  enforced limit.
- **Profile.** `--profile fast|medium|accurate` selects the analysis profile, `fast` by default.
  `--model` overrides that profile's configured model. `accurate` accepts only safe `.ser` models,
  even with `--allow-legacy-baseline`: it refuses a `.pkl`, `.pickle` or `.skops` file without
  opening it and any other legacy pickle without unpickling it, and exits 2. A model whose head
  does not fit its encoder also exits 2. Without the profile's extra installed, the command prints
  ``ser: error: Install `ser[accurate]` to use accurate analysis.`` and exits 2.
- **The worker.** The command analyses one file at a time in the same worker mode as the API, with
  a native thread cap of `--threads` (default 2), the worker's idle priority and its deadline of
  `max(10 s, 2 × audio duration)` ([ADR 0002](adr/0002-batch-analysis.md)). `--progress` and
  `--summary` write to stderr; stdout stays empty.
- **Worker start.** The worker gets `--worker-start-timeout SECONDS` to start, by default
  `worker_start_timeout_s` of `AnalysisConfig` (60 s). A first start compiles the feature code (see
  [Start-up, the compile cache, and worker versus in-process](#start-up-the-compile-cache-and-worker-versus-in-process)),
  and on a busy machine it can take longer than that. If the first start does not finish in time,
  the command exits 1 with
  `ser analyze: the analysis worker did not start within 60 s; raise --worker-start-timeout.`
  If the worker dies later in the run, it is restarted with the same limit. A restart that fails,
  including one that runs out of time, logs the warning `Analysis worker restart failed.`; the row
  waiting on it gets `model_error`, or `timeout` if its own deadline passed first. A row that arrives
  while that restart is still running shares it, and its failure; a row that arrives after it has
  failed tries one more start. The run exits 0 once every row is written. The option takes seconds above 0
  and at most 86400 (one day); any other value exits 2.

## Versioning: what you can rely on

Key stored readings on `schema_version` and `model_sha256`, and store `model_id` beside them. Before a
Git release exists, pin and retain the deployed source commit separately; the `ser_version` field is
package metadata and can be the same for different commits.

- **Record shape.** Adding, removing or retyping a field requires a new `schema_version`; this revision
  moved from version 1 to version 2 (see
  [Before you upgrade](#before-you-upgrade-records-are-version-2)).
  `utterance_record_json_schema(version)` keeps the schema of every published version, so a stored
  record stays readable through the version it carries (D9).
- **Python API.** From the first Git tag, the supported public names will not be removed or changed
  incompatibly without a major version ([api-stability.md](api-stability.md)).
- **Scores.** Scores are comparable only within one `model_sha256`. A file with a different digest is a
  different model identity, even when it was converted from the same envelope.

## Known limits today

These are limits of this revision.

### Start-up needs a writable cache location

If none of the Numba cache locations is writable, for example on a read-only image, the worker does not
become ready, and `load` raises `AnalysisModelLoadError` ("The analysis worker did not become ready.").
In one measurement it did so after 3.0 s, well before `worker_start_timeout_s`.

Set `NUMBA_CACHE_DIR` to a persistent writable directory for the service user, as
[Start-up](#start-up-the-compile-cache-and-worker-versus-in-process) describes.

### The first in-process analysis is slow

In `isolation="inline"` mode, `load` returns at once. Inline `load` does not warm the feature path.
The first `analyze` can compile and write cache files when the cache is cold. In one measurement with
an empty cache on a busy machine, `load` took 0.02 s, the first one-second analysis took 27.5 s and
returned `timeout`, and the next two took 0.16 s each and returned `ok`. A cold call can finish late
with `timeout`, because inline mode cannot preempt a running stage.

Use the default worker mode. If you must run in-process, analyse a warm-up clip right after
`load`, check its status, and measure before you accept traffic. Save this as `inline.py`, then run
`python inline.py model.ser a.wav` using a model you have already verified. Treat `ok`,
`language_unproven` and `low_confidence` as successful scoring for warm-up. The proven-language set and
confidence floor determine which status you get.

<!-- example: inline.py -->
```python
"""Load an in-process analyser and warm it up before real traffic."""

import sys

import numpy as np

from ser.api import AnalysisConfig, UtteranceAnalyzer

WARM_UP_ATTEMPTS = 3
SCORED = {"ok", "language_unproven", "low_confidence"}

with UtteranceAnalyzer.load(
    profile="fast", model_path=sys.argv[1], config=AnalysisConfig(isolation="inline")
) as analyzer:
    tone = (0.25 * np.sin(2 * np.pi * 220 * np.arange(48_000) / 16_000)).astype(np.float32)
    for _ in range(WARM_UP_ATTEMPTS):
        if analyzer.analyze(tone, sample_rate_hz=16_000)["status"] in SCORED:
            break
    else:
        raise SystemExit("the in-process analyser did not warm up")
    record = analyzer.analyze(sys.argv[2])
    print(record["status"])
```

<!-- example: run-inline -->
```bash
python inline.py model.ser a.wav
```
