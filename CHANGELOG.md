# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project will follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
after its first published distribution.

## [Unreleased]

### Added

- Public API stability policy for tier-1 modules.
- README Python API example coverage through a contract test.
- Changelog discipline before first publish.
- Internal masked uncertainty-weighted multitask loss for auxiliary training
  heads, combining only the targets each sample actually carries.
- Internal hierarchical utterance sampling primitives: square-root corpus mass,
  inverse-square-root class mass, and bounded seeded window selection.
- Feature backends resolve and expose the exact model revision they loaded, and
  accept a `repository@revision` model identifier to pin it.
- Manifest schema v2: categorical emotion is now optional, and rows can carry
  normalized VAD, social attitude, binary affect, language, transcript, per
  target source/confidence, speaker/session identity, native split, segment
  bounds, normalized-PCM SHA-256, dataset revision, license, and provenance.
  Schema v1 manifests remain readable.
- Versioned dataset recipes selected with `--dataset-recipe` or
  `SER_DATASET_RECIPE`, including the built-in `research-v1`. Recipes declare
  per-corpus label and task routing, and are audited into a leakage-safe split
  ledger with reproducible recipe, manifest, and ledger digests.
  Strictness is controlled by `--strict-dataset-audit` / `SER_STRICT_DATASET_AUDIT`.
- Model artifact envelope v3, persisting recipe and split-ledger digests, model
  revision, task heads, sampling policy, seed, and evaluation summary. Envelope
  v2 artifacts still load, and the public eight-emotion inference schema is
  unchanged.
- Mandatory training readiness contract on every CLI and library training
  entrypoint, with `--dry-run`, `--prepare-only`, `--prepared-plan`, and
  `--repair` modes documented in `docs/training-readiness.md`.
- Bias-aware quarantine budgets through `SER_MAX_FAILED_FILES`,
  `SER_MAX_FAILED_FILE_RATIO_PER_CORPUS`, `SER_MAX_FAILED_FILE_RATIO_PER_CLASS`,
  `SER_MAX_FAILURES_PER_REASON`, `SER_MIN_REMAINING_PER_CLASS_SPLIT`, and
  `SER_STRICT_QUARANTINE`.
- `SER_DEV_SIZE` (default `0.10`) reserves a deterministic, speaker-isolated
  development partition before windowing.

### Changed

- Fast training writes `ser_model.ser` with verified provenance. Fast prediction
  and the release quality gate score it with the canonical analysis backend.
  A model named by `SER_MODEL_FILE_NAME` is used or refused with its file name,
  never replaced by another file. Without a name, `ser_model.ser` is used; if it
  is absent or cannot be scored, a single other `ser_model*.ser` is used with a
  warning that names it. Several other candidates, or one that fails
  verification, are refused with their file names.
- The default fast model file (`ModelsConfig.model_file_name`,
  `SER_MODEL_FILE_NAME`) is now `ser_model.ser`. `UtteranceAnalyzer.load(profile="fast")`
  without `model_path` no longer opens `ser_model.pkl`; pass `model_path=` or set
  `SER_MODEL_FILE_NAME=ser_model.pkl` for an existing pickle.
- A fast `training_report.json` now lists `model_artifacts` as `{"safe": ...}`
  instead of `{"pickle": ...}`, and its `artifact_version` is the safe format's
  version.
- **Breaking:** Fast prediction loads a legacy fast pickle only with
  `--allow-legacy-baseline`, `SER_ALLOW_LEGACY_BASELINE=true` or
  `ModelsConfig.allow_legacy_baseline`. Medium and accurate pickles load as
  before.
- **Breaking:** A plain install now provides the CPU-only `fast` core.
  Install `ser[transcript]` and put `ffmpeg` on `PATH` for transcription.
  The `medium` and `accurate` profiles need `ser[medium]`. The
  `accurate-research` profile and corpus tooling need `ser[full]`
  (`ser[all]` is an alias). Batch inference still requests transcripts by
  default. For emotion-only predictions, pass `--no-transcript` on the CLI
  or `include_transcript=False` in Python.
- Audio read failures now raise the typed `AudioIntegrityError` and
  `AudioDecodeError` instead of a bare `OSError`, and preserve the underlying
  cause. Both subclass `OSError`, so existing handling keeps working.
- Preparing CREMA-D now requires Git and Git LFS up front and fails with an
  actionable message when either is missing.
- Training validation and policy failures now exit `2`; unexpected internal
  failures continue to exit `1` with a traceback.
- `ser doctor` and the training preflight now include training readiness checks.
- README Python API guidance now directs workflow users to `ser.api`.
- scikit-learn is now required at `>=1.9.0,<1.10.0`. scikit-learn 1.8 fixed how
  `StratifiedGroupKFold(shuffle=True)` assigns groups to folds, so grouped
  cross-validation folds, and the quality-gate metrics computed from them,
  shift once relative to earlier runs with the same seed. Compare gate results
  across this upgrade as a new baseline rather than as a regression.
- When grouped cross-validation is infeasible (more folds than speakers), the
  quality gate now logs a WARNING with the requested fold count and the speaker
  and sample counts before falling back to a single grouped holdout. The
  fallback behavior and the reported `fold_strategy` are unchanged.
- Model artifacts now record the scikit-learn version they were saved with.
  Loading an artifact pickled under a different scikit-learn version logs one
  WARNING with re-train or re-save guidance instead of silently suppressing the
  version warning; other unpickling warnings stay suppressed.

### Fixed

- `UtteranceAnalyzer` no longer returns `model_error` for a fully confident
  model whose pooled score rounds just past 1: scores within 1e-9 of `[0, 1]`
  are clamped into it, and values further out are still rejected.
- Unmaterialized Git LFS pointer files are now reported as a dataset integrity
  problem naming the repair steps, instead of surfacing as an opaque audio
  decode failure during feature extraction.
- CREMA-D audio is validated before manifest registration, so an incomplete
  checkout fails during dataset preparation rather than mid-training.
- Speaker partitioning during dataset splitting is now linear rather than
  quadratic, so large inventories no longer appear to hang.
- Import lint path collection now works on shells without `mapfile`, such as the
  Bash 3.2 that ships with macOS.

[Unreleased]: https://github.com/jsugg/ser/compare/HEAD...HEAD
