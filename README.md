<div align="center">
    <img src="https://raw.githubusercontent.com/jsugg/ser/main/.github/assets/header.png" width="600">
</div>

# Speech Emotion Recognition (SER)
[![CI](https://github.com/jsugg/ser/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jsugg/ser/actions/workflows/ci.yml)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](https://github.com/jsugg/ser/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/license/mit)

## Project Overview
`ser` is a Python package and CLI for speech emotion recognition from audio.

Core capabilities:
- Emotion prediction from audio files.
- Profile-based inference lanes: `fast` (default), `medium`, `accurate`, `accurate-research`.
- Optional transcript extraction and timeline-style output.

## Pipeline Overview
Illustrative diagrams; prediction requires a trained artifact for the selected profile.

```mermaid
graph TD;
    A[Audio Input] --> B[Preprocessing and Features];
    B --> C[Profile Runtime Backend];
    C --> D[Emotion Prediction];
    A --> E[Transcript Extraction];
    D --> F[Timeline Integration];
    E --> F;
    F --> G[Output];
```

```mermaid
sequenceDiagram;
    participant U as User
    participant C as CLI
    participant R as Runtime Profile
    participant O as Output
    U->>C: ser analyze --dir recordings/ --out results/readings.jsonl --profile medium
    C->>R: Load matching artifact and backend
    R->>O: Predict labels and timestamps
    O-->>U: Emotion result (+ transcript if enabled)
```

## Quickstart
### 1) Install
Requirements: Python `3.12` or `3.13` and Git. The base Git install is core-only:
it includes the `fast` profile and does not install transcription or the `medium`
and `accurate` encoder dependencies. Install into an active virtual environment:

```bash
pip install "git+https://github.com/jsugg/ser.git@v1.2.0"
```

```bash
uv pip install --compile-bytecode "git+https://github.com/jsugg/ser.git@v1.2.0"
```

The analysis worker never writes bytecode, so it uses what the installer compiled: `pip` compiles it at install, while `uv` needs `--compile-bytecode`. Without it each start compiles the installed modules again; on one 8-core Linux machine, a start with a prepared compile cache took 5.6 s instead of 2.6 s, and a first start 30.4 s instead of 24.7 s.

This project is not published on PyPI. The PyPI package named `ser` is a
different project. The repository's Git tags are the supported release source.

Install the optional features from the same tag with a requirement such as
`"ser[transcript] @ git+https://github.com/jsugg/ser.git@v1.2.0"`.
Transcription is requested by default for batch inference; install the
`transcript` extra and put `ffmpeg` on `PATH`, or pass `--no-transcript`
(`include_transcript=False` in Python). Install the `medium` extra for the
`medium` and `accurate` profiles, or `full` for all profiles and transcription.
`all` is an alias for `full`.
For emotion-only `medium` inference with an ONNX Int8 head, install `medium-onnx`
instead: it adds CPU ONNX Runtime without PyTorch, and reads the encoder graph from
`SER_MEDIUM_ONNX_PATH`.
Follow the [medium ONNX graph recipe](docs/integration.md#getting-the-medium-onnx-graph) to export and verify it.

For development, with uv and Make installed, clone the repo and run `make setup`
to install the runtime and development dependencies and configure Git hooks:

```bash
git clone https://github.com/jsugg/ser.git
cd ser
make setup
```

### 2) Compatibility Snapshot
No trained SER classifier ships with the repository or the package. Pretrained
encoders are not substitutes for a trained SER classifier.

| Profile | How it works | Trained SER classifier on real data | What you need to use it |
|---|---|---|---|
| `fast` (default) | Handcrafted features v3 and a scikit-learn neural classifier; dev-set temperature calibration is recorded when eligible dev data is available | No classifier ships with the package | Train it. Training writes a safe `.ser` artifact by default; no extra or backend consent required. |
| `medium` | Frozen XLS-R 300M encoder (`facebook/wav2vec2-xls-r-300m`, pinned revision `13c621bf60edceade45b15915ef17bfbe73e4979`), pooled embeddings, and a classifier | No classifier ships with the package | Select `medium` and train it. Install the `medium` or `full` extra; no backend consent required. |
| `accurate` | Frozen Whisper large-v3 encoder (`openai/whisper-large-v3`, pinned revision `06f233fe06e710322aca913c1bc4249a0d71fce1`), pooled embeddings, and a classifier; canonical audio is 16 kHz mono | No classifier ships with the package | Select `accurate` and train it. Install the `medium` or `full` extra; no backend consent required. |
| `accurate-research` | emotion2vec+ large embeddings via FunASR and a classifier | None documented | Select `accurate-research` and train it. Install the `full` extra for FunASR and ModelScope, and explicitly opt in to the restricted backend. |

The only reported result on real data is for acted English speech. The historical
`fast` model used 48 kHz audio. Its results at other sample rates are unvalidated.

Darwin Intel policy shorthand:
- `darwin-x86_64-macos13-python3.12` -> full-profile support.
- `darwin-x86_64-macos13-python3.13` -> partial support (fast profile only).

GitHub-hosted macOS validation uses `macos-15` and `macos-15-intel` runners.

### 3) Predict
Illustrative: run with an artifact trained for the same profile and backend.
`sample.wav` is included in the source checkout. It is a 16 kHz smoke-test
input for the canonical `fast` workflow.

```bash
ser analyze --dir recordings/ --model ser_model.ser --out results/readings.jsonl --profile fast
ser models show ser_model.ser
ser doctor --profile fast --json
```

Use `ser models convert` to convert a trusted legacy pickle, and
`ser models set-policy` to declare a reading policy on a safe model. See each
command's `--help` for its required options. Batch readings use the packaged
`ser.utterance/v2` schema, available through
`ser.api.utterance_record_json_schema("ser.utterance/v2")`.

Use `ser bench make-card` to prepare a model card for a classifier benchmark and
`ser bench eval-policy` to measure coverage and accuracy after withholding.
See the [benchmark guide](docs/benchmark-harness.md).

### 4) Train
Illustrative: prepare a dataset and review and acknowledge its applicable
policies and licenses before training. See [training readiness](docs/training-readiness.md).
For `accurate-research`, review the [backend license](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)
before using the consent flag.

```bash
ser --train
ser --train --profile medium
ser --train --profile accurate
ser --train --profile accurate-research --accept-restricted-backends
```

Fast training defaults to feature v3 and writes `ser_model.ser` in the models directory.
Eligible speaker-isolated dev data is used for temperature calibration. The file records
the dataset licences, feature subset, canonical 16 kHz mono audio and split
digest. Inspect it with `ser models show ser_model.ser` from that directory.

For an existing trusted fast pickle, pass `--allow-legacy-baseline` when
predicting or set `SER_ALLOW_LEGACY_BASELINE=true`. Python callers can set
`ModelsConfig.allow_legacy_baseline` in the settings passed to `infer`. This
setting applies to `ser --file` and `infer`; `UtteranceAnalyzer.load` takes its
own `allow_legacy_baseline` argument. Retrain with `ser --train` to move a fast
model to the safe format. A fast pickle trained on canonical 16 kHz audio can
instead be converted into the models directory with
`ser models convert --trust-pickle --provenance FILE OLD.pkl ser_model.ser`; the
command says when that applies. If `SER_MODEL_FILE_NAME` is set or
`ser_model.ser` exists, convert to a new name and set `SER_MODEL_FILE_NAME` to it.
Medium and accurate training also write safe `.ser` artifacts; the medium artifact
can be loaded with `UtteranceAnalyzer`.

After `make setup`, prefix `ser` commands with `uv run --no-sync` if the checkout's
environment is not activated.

## Python API
`ser.api` is the sole supported Python workflow entry point. Import package
metadata from `ser`, but call inference, training, dataset, profile, and
diagnostics operations through `ser.api`. Everything else — including modules
under public-looking paths that are not exported from `ser`, `ser.api`,
`ser.config`, `ser.domain`, `ser.profiles`, or `ser.utils` — is implementation
detail and may change without notice.

Minimal inference example (illustrative; requires `sample.wav` and a trained
`fast` artifact):

```python
import ser
import ser.api

print(ser.__version__)

execution = ser.api.infer("sample.wav", profile="fast", include_transcript=False)
for segment in execution.emotions:
    print(segment.emotion, segment.start_seconds, segment.end_seconds)
```

The supported exports are reviewed for compatibility changes. See
[docs/api-stability.md](docs/api-stability.md).

## Boundary Checks (Contributors)
If your change touches `ser/api.py`, `ser/_internal/api/*`, or `ser/__main__.py`, run:

```bash
make import-lint
uv run --frozen --extra dev pytest -q \
  tests/suites/integration/architecture/test_import_lint_policy.py \
  tests/suites/integration/architecture/test_api_import_boundary.py \
  tests/suites/integration/api/test_api.py \
  tests/suites/integration/cli/test_cli.py
```

## Acknowledgments
- **Libraries and Frameworks**: Thanks to the developers and maintainers of `librosa`, `openai-whisper`, `stable-ts`, `numpy`, `scikit-learn`, `soundfile`, and `tqdm`.
- **Datasets**: Thanks to the creators of RAVDESS, the dataset used to train the `fast` model. SER supports EmoDB 2.0 for dataset preparation, but it was not used for that model.
- **Inspirational Sources**: Inspired by [Models-based representations for speech emotion recognition](https://arxiv.org/abs/2311.00394)

## Links
- Architecture guide: [docs/architecture.md](https://github.com/jsugg/ser/blob/main/docs/architecture.md)
- Contributor guide: [CONTRIBUTING.md](https://github.com/jsugg/ser/blob/main/CONTRIBUTING.md)
- Compatibility details: [docs/compatibility-matrix.md](https://github.com/jsugg/ser/blob/main/docs/compatibility-matrix.md)
- Public API stability: [docs/api-stability.md](docs/api-stability.md)
- Integrating the utterance analyser: [docs/integration.md](https://github.com/jsugg/ser/blob/main/docs/integration.md)
- Running the benchmark (`ser bench`): [docs/benchmark-harness.md](docs/benchmark-harness.md)
- Hardware validation workflows: [docs/ci/hardware-validation.md](https://github.com/jsugg/ser/blob/main/docs/ci/hardware-validation.md)
- Security policy: [SECURITY.md](https://github.com/jsugg/ser/blob/main/SECURITY.md)
- Architecture decisions index: [docs/adr/README.md](https://github.com/jsugg/ser/blob/main/docs/adr/README.md)
- License: [LICENSE](https://github.com/jsugg/ser/blob/main/LICENSE)
