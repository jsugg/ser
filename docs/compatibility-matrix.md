# Compatibility Matrix (Live Snapshot)

Date initialized: 2026-02-19
Last updated: 2026-12-02
Purpose: Track compatibility coverage across Python versions, install extras, and runtime profiles.
Evidence source:
1. `.github/workflows/darwin-x86_64-validation.yml`
2. `.github/workflows/linux-python-3_13-cli-validation.yml`
3. `README.md`

## Matrix

Platform policy note:
1. Darwin Intel (`x86_64`) + Python `3.13` is currently **partial compatibility** (fast-profile oriented) and is not an officially supported full runtime lane.
2. Darwin Intel (`x86_64`) non-fast runtime (`medium`, `accurate`, `accurate-research`) on Python `3.13` is constrained by upstream wheel availability for `torch`/`transformers`; non-fast smoke evidence is captured on Darwin `3.12` and Linux `3.13`.
3. The supported local setup path is `./scripts/setup_compatible_env.sh`.
4. GitHub Darwin validation remains a Python `3.12` smoke lane (`.github/workflows/darwin-x86_64-validation.yml`) for hosted-runner parity and artifact capture.
5. Darwin Intel CI lane now has branch evidence from `.github/workflows/darwin-x86_64-validation.yml`:
   - run `22403895369` (`completed/success`, `synth_test_data_creation`, head SHA `aee2c3cd1b2373c6a8079af79fe02e938b868dda`).
   - `main` evidence:
     - run `22414637382` (`completed/success`, `main`, head SHA `27618a56eb9514d5df5553f7f1885c7d4f640689`).
6. Non-Darwin Python `3.13` CLI train/predict evidence lane is `.github/workflows/linux-python-3_13-cli-validation.yml`.
7. Non-Darwin Python `3.13` lane now has branch evidence:
   - run `22403895371` (`completed/success`, `synth_test_data_creation`, head SHA `aee2c3cd1b2373c6a8079af79fe02e938b868dda`).
   - `main` evidence with accurate-research enabled:
     - run `22414258948` (`completed/success`, `main`, head SHA `27618a56eb9514d5df5553f7f1885c7d4f640689`).
8. Runtime default policy is ratified:
   - `fast` is default (no selection flag needed; `--profile fast` selects it explicitly).
   - `medium`, `accurate`, and `accurate-research` are selected via `--profile <name>` on the CLI
     or via environment variables `SER_ENABLE_MEDIUM_PROFILE=true`,
     `SER_ENABLE_ACCURATE_PROFILE=true`, and `SER_ENABLE_ACCURATE_RESEARCH_PROFILE=true`
     respectively.
   - Restricted-backend consent is separate from profile selection: `handcrafted`, `hf_xlsr`, and
     `hf_whisper` are unrestricted, while `emotion2vec` (`accurate-research`) requires explicit
     opt-in via an interactive TTY prompt, persisted consent (`--accept-all-restricted-backends`,
     or `--accept-restricted-backends` when profile routing is active via `--profile`, `--file`, or
     `SER_ENABLE_PROFILE_PIPELINE=true`), or per-run environment opt-in
     (`SER_ENABLE_RESTRICTED_BACKENDS=true` or `SER_ALLOWED_RESTRICTED_BACKENDS` containing
     `emotion2vec` or `*`). Persisted consents are stored in `restricted_backend_consents.json`
     under `<SER_DATA_DIR>` (override: `SER_RESTRICTED_BACKENDS_CONSENT_FILE`).

Install extras are independent of profile selection: the base install is core-only
(`fast`); `transcript` adds transcription, `medium` adds the Transformer-backed
`medium` and `accurate` encoders, and `full` combines these with
`accurate-research`. `uv pip install` supports `--compile-bytecode` to precompile
installed modules.

The default fast artifact is safe `.ser`, trained with feature version 3 and
speaker-isolated dev-set temperature calibration when the dev partition is eligible.
Medium and accurate training also write safe `.ser` artifacts. Medium uses the
revision-pinned XLS-R encoder `facebook/wav2vec2-xls-r-300m@13c621bf60edceade45b15915ef17bfbe73e4979`;
accurate uses `openai/whisper-large-v3@06f233fe06e710322aca913c1bc4249a0d71fce1` and
canonical 16 kHz mono audio. Legacy pickle loading remains a compatibility path and
is not the default for fast artifacts.

The run IDs and commit SHAs in the matrix are historical evidence snapshots; they do not
claim that those checks were run against the current source revision.

| Python | Install Mode | Profile | CLI Train | CLI Predict | Tests | Type/Lint | Notes |
|---|---|---|---|---|---|---|---|
| 3.12 | base | fast | pass | pass | pass | pass | Closeout refresh in Iteration 42: `uv run ruff check ser tests` pass, `uv run mypy ser tests` pass, `uv run --extra dev pyright ser tests` `0 errors/0 warnings`, `uv run --extra dev pytest -q` `204 passed`, `uv build` pass, `uvx twine check dist/*` pass. Benchmark evidence remains from Iteration 18 (`mean=1.544s`, `p95=2.963s`). |
| 3.13 | base | fast | pass | pass | pass | pass | `main` evidence captured in run `22414258948` (`.github/workflows/linux-python-3_13-cli-validation.yml`, head SHA `27618a56eb9514d5df5553f7f1885c7d4f640689`). Warning policy from Iteration 43 remains unchanged (optional-import warnings non-blocking when `errors=0`). |
| 3.12 | medium extras | medium | pass | blocked | pass | pass | Runtime path uses profile-matched safe `.ser` artifacts; prediction is blocked when no compatible trained artifact is available. |
| 3.13 | medium extras | medium | pass | pass | pass | pass | `main` evidence captured in run `22414258948` with train+predict smoke passing for `--profile medium`; warning-policy posture unchanged. Darwin x86_64 Python 3.13 remains partial/fast-oriented and not an officially supported non-fast runtime lane. |
| 3.12 | medium extras | accurate | pass | blocked | pass | pass | Accurate uses the revision-pinned Whisper encoder and safe `.ser` artifacts; prediction is blocked when no compatible trained artifact is available or runtime budgets/timeouts are exceeded. |
| 3.13 | medium extras | accurate | pass | pass | pass | pass | `main` evidence captured in run `22414258948` with train+predict smoke passing for `--profile accurate`; 3.13 warning policy remains finalized (`pyright` warnings non-blocking when `errors=0`). Darwin x86_64 Python 3.13 remains partial/fast-oriented and not an officially supported non-fast runtime lane. |
| 3.12 | full extras | accurate-research | blocked | blocked | pass | pass | CLI/profile plumbing and `emotion2vec` backend/runtime/training paths are implemented with restricted-license gating. CLI profile mode now uses metadata-aware artifact selection, but promotion remains blocked until at least one compatible accurate-research artifact and dedicated rollout/e2e evidence are captured. |
| 3.13 | full extras | accurate-research | pass | pass | pass | pass | `main` evidence captured in run `22414258948` (`.github/workflows/linux-python-3_13-cli-validation.yml`, head SHA `27618a56eb9514d5df5553f7f1885c7d4f640689`). Profile selection (`--profile accurate-research` or `SER_ENABLE_ACCURATE_RESEARCH_PROFILE=true`) is separate from restricted-backend consent for `emotion2vec`, which can be granted via the interactive TTY prompt, `--accept-all-restricted-backends`, `--accept-restricted-backends` (when profile routing is active via `--profile`, `--file`, or `SER_ENABLE_PROFILE_PIPELINE=true`), `SER_ENABLE_RESTRICTED_BACKENDS=true`, or `SER_ALLOWED_RESTRICTED_BACKENDS` containing `emotion2vec` (or `*`); persisted consent is recorded in `restricted_backend_consents.json`. Darwin x86_64 Python 3.13 remains partial/fast-oriented; accurate-research runtime evidence is Linux 3.13-backed. |

## Required Checks Per Row

1. `uv run ruff check ser tests`
2. `uv run mypy ser tests`
3. `uv run pyright ser tests`
4. `uv run pytest -q`
5. CLI smoke:
   - `uv run ser --train` (as applicable for environment constraints)
   - `uv run ser --file sample.wav`

## Status Values

Use one of:
- `pending`
- `pass`
- `fail`
- `blocked` (include reason in Notes)
