# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.7.1] - 2026-12-17

### Changed

- Emit continuous VAD `dimensions` (and streaming `ema_dimensions`) on eligible
  `low_confidence` `ser.utterance/v3` and `ser.stream/v1` outputs (proven language,
  valid duration, active speech) when a decoupled `vad_trunk` is present, while
  keeping categorical `labels`, `top_label`, `confidence`, `frames`, and
  `uncertainty` `null`.

### Fixed

- Trim `WhisperBackend` padded 30 s `max_length` encoder outputs to the active
  chunk frames before building timestamps, normalize multi-chunk FastConformer
  log-mel features with streaming utterance-wide statistics, emit exact tail
  frame counts in `OnnxStreamNemotronBackend.flush_raw_tail`, weight rolling
  streaming EMA updates by frame count, default `utterance_sampling` to
  instance-uniform within-corpus weighting (with optional `corpus_max_share`),
  support single-letter codes, `Test1`/`Test2`/`Test3` splits, and optional
  VAD-only rows in the MSP-Podcast adapter, and allow explicit `device`/`dtype`
  selection on `BackendLoadRequest` (keeping worker GPU hiding when `cpu`).

## [1.7.0] - 2026-12-16

### Added

- Add backward-compatible safe `.ser` artifact support, pure-NumPy `SafeClassifier` inference,
  residual bias folding, and deterministic PyTorch training for decoupled ResNet (`LN+GELU`)
  categorical heads (`head_architecture: "res_ln_gelu"`) and standalone `LN+GELU -> tanh`
  continuous VAD trunks (`vad_trunk: "ln_gelu_tanh"`), gated by fail-closed `required` manifest
  extensions while keeping default MLP `.ser` artifacts byte-identical.
- Add digest-pinned FastConformer ONNX Runtime backends for offline (`onnx-fastconformer-int8`,
  Parakeet-TDT-v3) and strictly causal streaming (`onnx-stream-fastconformer-int8`,
  Nemotron-3.5-Streaming) emotion recognition backed by a pure-NumPy 128-mel frontend.
- Add optional terminal `language` override to `StreamSession.finalize()` so live streaming callers (such as TheraPy's `IngestHub` subscriber) can open a stream with `language=None` and supply the STT-verified language at utterance end without a redundant offline pass.
- Add opt-in `ser.stream/v1` stateful O(1) incremental utterance streaming (`StreamingAnalyzer`,
  `StreamSession`, `StreamConfig`, `StreamPartialEvent`, `StreamFinalEvent`, `StreamCapacityError`,
  `StreamClosedError`, and `stream_event_json_schema`) backed by digest-pinned `onnx-stream-int8`
  ONNX graphs, strict chunk-size invariance, multiplexed bounded concurrency, and nested unmodified
  `ser.utterance/v3` terminal records (`ser/schemas/stream.v1.schema.json`, ADR 0010).
- Add opt-in `ser.utterance/v3` analysis records (`AnalysisConfig(schema_version="ser.utterance/v3")`
  and `UtteranceAnalyzer.analyze_v3(...)`) with packaged JSON Schema (`ser/schemas/utterance.v3.schema.json`),
  continuous bounded `[-1.0, 1.0]` valence/arousal/dominance `dimensions` populated exclusively from
  standalone `vad_trunk` heads (coverage-weighted identically to `labels`), and natural-log `uncertainty`
  (`entropy`, `normalized_entropy`, `top2_margin`), while keeping default `ser.utterance/v2` records unchanged.

### Changed

- Pin the Static `A16W8` QDQ (opset 21) `Parakeet-TDT-0.6b-v3` (`wide_10_22`) ONNX graph for
  offline FastConformer `medium` analysis to clear the 420-clip perturbation invariance gate, and
  teach the release-gate graph verifier to check `onnx-fastconformer-int8` heads against
  `PINNED_FASTCONFORMER_ONNX_GRAPHS`.

### Fixed

- Harden `ser.stream/v1` against leading-silence gain overshoot and KV-cache noise pollution by adding a `-50 dBFS` (`1e-5`) variance floor to `StreamingCausalNorm` and skipping encoder/normalizer updates on pre-speech silent hops in `StreamSession`.
- Reduce Linux/glibc analysis worker peak RSS and startup latency for medium ONNX models by pinning worker-only `mallopt` thresholds (`M_MMAP_THRESHOLD=128 KiB`, `M_TRIM_THRESHOLD=128 KiB`, `M_ARENA_MAX=2`), calling `malloc_trim(0)` immediately after worker ONNX encoder load, and lazily importing `ser._internal.heads` so safe medium ONNX workers do not eagerly import `scikit-learn`.
- Make the consumer contract suite respect model-declared reading policies (`proven_languages`, `confidence_floor`), variable medium pooling windows, and decoupled `residual_head` / `vad_trunk` safe payloads in `ser models show` weight-leakage checks.

## [1.6.1] - 2026-12-14

### Changed

- Refresh the `medium` ONNX release model bundle to Wave 7 (`seed-2026`, `sha256: 96c26231…`)
  targeting the same pinned `layers:18,19,20,21` Static `A16W8` opset-21 XLS-R encoder
  (`a3018885…`), improving natural English (`MSP-Podcast` UAR `+1.45 pp`, Valence CCC `+0.035`,
  ECE `−29%`), Spanish (`MESD` `+4.07 pp`), Brazilian Portuguese (`EmoUERJ` `+2.07 pp`), and
  youth recall with zero runtime or ONNX graph changes.

## [1.6.0] - 2026-12-13

### Added

- Add opt-in `SER_ABLATION_FIT_THREADS` environment variable (defaulting to `1`) to configure
  CPU thread limits during ablation arm fitting and final-frozen scoring without altering
  ablation run or completion record hashes.
- Add opt-in post-hoc per-class logit bias calibration (`SER_CALIBRATE_CLASS_BIAS=true`, default off)
  that optimizes zero-sum per-class logit offsets on speaker-disjoint dev calibration utterances
  using L-BFGS-B over class-balanced cross-entropy with L2 regularization and folds the offsets
  directly into the final MLP layer's intercept before `.ser` export, keeping the `.ser` format and
  inference latency unchanged.
- Add per-class precision and F1 breakdowns, risk–coverage (abstention) summaries at
  `100%`, `80%`, and `60%` coverage, and optional `natural_corpora` / `natural_uar`
  reporting to ablation evaluation reports without altering frozen-final schemas.
- Add the `perf.invariance` perturbation invariance gate (`ser.perf.invariance/v1`): scores
  dev clips under gain 0.999, PCM16 rounding, -90 dBFS dither and a one-sample delay, judges
  only `noise_floor` clips against fixed `max_dp` p95 and wide-margin flip-rate ceilings,
  reports `digital_silence` clips without failing on them, and refuses `test` split rows by
  default.
- Pin the statically calibrated `A16W8` opset 21 ONNX Int8 XLS-R encoder graph for
  `layers:18,19,20,21` in `PINNED_ONNX_LAYER_GRAPHS` and verify layer-policy graph pins in the
  release gate.
- Expose the optional trained continuous VAD linear head on `TorchHeadTrainResult` and allow
  retaining it opt-in inside safe `.ser` artifacts via `encode_model(..., vad_head=...)` with
  `SafeClassifier.predict_vad(...)` inference and byte-identical output when omitted.

## [1.5.1] - 2026-12-06

### Added

- Dataset adapters, strategies, and catalog entries for `emouerj` (Brazilian Portuguese, Zenodo
  5427549), `meld` (conversational English), `basis-global-emotions` (EN/ES/PT-BR/multilingual;
  validated on synthetic fixtures only), and `emovome` (natural Spanish; validated on synthetic
  fixtures only), plus the built-in `en-es-pt-v1` dataset recipe.
- Opt-in hierarchical corpus × class × utterance-length sample weighting for medium and accurate
  training via `SER_SAMPLE_WEIGHTING=hierarchical` (defaults to `unweighted`, preserving
  byte-identical output when unset), recorded in the training report and provenance.
- Opt-in PyTorch MLP head trainer (`SER_HEAD_TRAINER=torch`) with AdamW, cosine LR decay,
  dropout, label smoothing, embedding-space noise/Mixup augmentation, grouped early stopping
  (isolated from calibration `dev` rows), and low-level `MaskedUncertaintyWeightedLoss`
  auxiliary-head support in `ser._internal.heads.torch_trainer` (not wired to production CLI
  targets yet), exporting directly to the safe data-only `.ser` format without requiring
  PyTorch at inference time.
- Opt-in encoder hidden-layer selection (`SER_ENCODER_LAYER_POLICY`) for XLS-R and Whisper
  encoders, bound into frame and pooled embedding cache keys, recorded in the `.ser` manifest,
  checked at analysis load time, and refused for the pinned last-layer-only medium ONNX Int8
  runtime.
- Opt-in logit-adjusted softmax (`SER_TORCH_HEAD_LOGIT_ADJUST_TAU`) and multi-seed ensemble
  distillation into a single `.ser` student head (`SER_TORCH_HEAD_ENSEMBLE_SEEDS`,
  `SER_TORCH_HEAD_DISTILL_TEMP`, `SER_TORCH_HEAD_DISTILL_ALPHA`) for `SER_HEAD_TRAINER=torch`
  (defaults preserve single-seed cross-entropy).
- Add per-arm, per-corpus confusion counts and rates (`count`, `rate`) to ablation `compare` JSON
  output and render a compact `### Per-Class Recall & Top Confusions` section in the Markdown
  comparison report so negative-class collapse is immediately visible.
- Add a head ablation runner with deterministic development splits, separate calibration and selection clips, and benchmark scoring with paired group bootstrap. Each fit names one arm and seed and reads the current pooled cache. A complete comparison report authorizes one held-out evaluation of its winning arm.
- Wire opt-in `SER_POOLING_STRATEGY=mean_std_q10_q90` through training, medium noise
  filtering, pooled feature caching, prepared plans, `.ser` artifacts, and encoder analysis
  inference, serializing enriched-pooling weights as `float32` while keeping the default
  `mean_std` path byte-identical.
- Add `mean_std_q10_q90` temporal pooling with the mean, standard deviation, and 10th and
  90th percentiles per feature. The pooling strategy resolver reads `SER_POOLING_STRATEGY`
  and defaults to `mean_std`.
- The `medium-onnx` clean-install check (`scripts/workflows/check_medium_onnx_install.sh`) now
  loads a small medium ONNX model through `UtteranceAnalyzer.load(profile="medium")`, analyses a
  generated WAV inline and in a worker process, and fails if any audited process imports PyTorch,
  Transformers or another heavy runtime besides ONNX Runtime. `make test-release-gate` runs it
  for a medium release record, as the new pinned release check
  `test_a_clean_medium_onnx_install_analyses_without_torch_for_a_medium_release`.
- Opt-in `--layer-policy` for `scripts/export_medium_onnx.py` (default `last`, byte-identical
  export and `export-record.json`). Non-default policies (for example `12:19`) export the mean of
  the selected encoder hidden states using standard ONNX ops only, truncate the transformer layers
  above the deepest selected one to shrink the graph, and record the canonical policy as
  `layer_policy` in `export-record.json`.
- The medium ONNX Int8 runtime can now train and score a non-default layer-policy graph (for
  example `layers:12,13`) once a release pins one; no such graph is pinned yet. `export-record.json`
  must record the pinned `layer_policy` (and must omit it for `last`), `.ser` heads may combine
  `encoder_runtime` with `encoder_layer_policy`, and any explicit `SER_ENCODER_LAYER_POLICY` that
  conflicts with the graph is refused. Existing `last` graphs and models are unchanged.
- `scripts/own_recordings_eval.py --calibration` adds the model's digest, reading policy and
  recorded calibration, expected calibration error in 10 equal-width bins over scored readings, and
  a confidence-floor sweep (0.5 to 0.9 and the model's own floor) over every model reading, overall
  and per language. The error uses the benchmark's ten bins and bin-edge rule on the confidence the
  library reports; the benchmark renormalises probabilities over the scored labels first, so its
  figure can differ. Figures from fewer than 50 readings, or fewer than 50 kept at a floor, are
  marked indicative only. `--json-output` writes the same figures as aggregate JSON
  (`ser.own-recordings.report/v1`); it and `--status-output` are published together or not at all.
  Default output is unchanged.
- Versioned, parameterised release-gate scripts (`scripts/release/setup_reference_host.sh` and `scripts/release/run_release_gate.sh`) with strict error checking (`set -euo pipefail`), `--dry-run` planning, UTC blocked-window and duration-cap refusal, pre-start clean-host checks, and verified SHA-256 evidence manifests.
- Set `SER_TORCH_HEAD_AUX_TASKS` to `vad`, `binary_affect`, or both to supervise the
  shared torch trunk in medium and accurate training. The `.ser` export keeps the
  primary emotion head. Leaving the variable unset preserves the default training path.
- ESCorpus-PE manifests store valence, arousal and dominance from filename ratings
  scaled to `[-1, 1]`. CORAA-SER manifests store `neutral` or `non_neutral` from the
  provider's labels. Regenerate existing manifests with
  `ser data download --dataset <id> --skip-download`.
- Auxiliary-only rows enter the fit set after the early-stopping holdout is carved.
  Their targets feed the auxiliary heads, and the training report records fitted
  auxiliary utterances and windows by corpus.
- Add opt-in Exponential Moving Average (EMA) weight averaging (`SER_TORCH_HEAD_EMA_DECAY`)
  and linear learning-rate warmup (`SER_TORCH_HEAD_WARMUP_EPOCHS`) to the PyTorch MLP head
  trainer, keeping default training byte-identical when unset and exporting standard `.ser`
  artifacts with zero inference overhead.

### Changed

- `make fmt`, `make lint`, and `make type` include `scripts/`.
- Medium and accurate training now reject an explicit `train`/`dev`/`test` manifest when the same
  speaker (resolved per corpus) appears in more than one partition (raising `Explicit manifest
  split leaks speaker '<id>' across '<partA>' and '<partB>'`); previously such manifests were
  accepted (fast training keeps its existing `fast_split_digest` refusal). Fix the manifest's
  split assignments so each speaker belongs to a single partition before retrying.
- Prepared manifests whose rows carry stale policy or licence fields that conflict with the
  current dataset catalog (for example, older `escorpus-pe` manifests) are now rejected during
  manifest loading/preflight with the exact `ser data download --dataset <corpus> --skip-download`
  rebuild command; previously they failed later during model persistence.
- Changelog entries go in `changelog.d/` as one file per change, so parallel pull requests no
  longer conflict on `CHANGELOG.md`; `scripts/assemble_changelog.py` checks them, previews the
  unreleased section and writes them into `CHANGELOG.md` at release.
- Training from a manifest that omits a `dev` split or leaves rows unassigned now logs a single
  warning per run across all profiles (`fast`, `medium`, `accurate`) reporting how many declared
  `train` clips (and speaker groups, when grouped) were moved into `dev` and how to avoid it by
  supplying an explicit `dev` split and assigning every manifest row. Benchmark harness
  documentation also covers bundle training manifests, `NUMBA_CACHE_DIR` warm-up, and
  selection-plan language entries.

### Fixed

- Corrected catalog metadata for `escorpus-pe` (`research_only` / `custom-research-only`) and
  `asvp-esd` (multilingual summary noting no dedicated Spanish code).
- Speed up the benchmark harness's exact bootstrap on large test sets without changing reported metrics or confidence intervals.
- Benchmark provenance now checks fit, early-stopping and calibration rows for test overlap and can verify training on outside audio using the bundle's hash format. Reports identify older inventories that omitted calibration rows.
- Analysis now refuses a medium ONNX model whose graph this library does not know. The graph the
  model names must match the project's pinned digest and size for its encoder layer policy,
  including the default `last` policy, and the graph is verified against that pin rather than the
  model's own record, as ADR 0009 requires. `SER_ENCODER_LAYER_POLICY` can no longer admit an
  unpinned graph. Training through `ser.api.train` follows the same rule: a caller-supplied graph
  record is checked against the pin and the graph is verified against the pin's digest and size.
  This is a deliberate tightening: heads trained on an unpinned custom graph are now refused and
  must be retrained on a pinned graph (only graphs pinned by the installed release load; see
  `docs/adr/0009-medium-onnx-runtime.md`). Models built on the pinned `last` graph are unaffected.
- Disable ONNX Runtime's built-in usage telemetry by default before SER imports it. Preserve
  explicit `ORT_DISABLE_TELEMETRY` values and warn if the host already imported the runtime with
  the variable unset.
- Medium training readiness now estimates disk and memory requirements from pooled window counts (derived from clip durations, pooling window size/stride, pooling strategy width, and post-pooling row caps) plus runtime and artifact headroom when `SER_MEDIUM_POOLED_CACHE` is enabled, instead of assuming uncached frame-level features. Default uncached estimates and all other profiles are unchanged.

## [1.5.0] - 2026-12-06

### Added

- The consumer contract suite also runs against a generated medium ONNX model in CI, and the
  release gate runs it against the head and graph a release record names.
- Fast feature version 3 supports opt-in MFCC statistics via `FeatureFlags(mfcc_stats=True)`.
  The option adds 30 columns to the 193-column base layout and is recorded in the safe model.
- `SER_TRAIN_ON_TEST_ONLY_DATASETS=true` lets training fit MESD, which it otherwise leaves out.
  Its rows join the training partition whole on every profile (rows marked `dev` stay a
  calibration holdout), and the training report and the model's dataset licences name it.
- `SER_MEDIUM_POOLED_CACHE=true` makes medium training cache the pooled windows the head is fitted
  on instead of encoder frames, about a twelfth of the disk, with a byte-identical model.

### Changed

- `soxr` is now a direct dependency (`soxr>=1.0.0,<2.0.0`); it was already installed through the
  audio library, and resampling now calls it directly.
- Reduced peak memory for medium ONNX analysis by disabling weight prepacking, calling SoXR
  directly for canonical audio resampling, and releasing unused heap pages before worker extraction.
- `ser bench make-card` lists the model's recorded training datasets in `provenance.named`, so the
  card of a model trained on a test-only dataset is assessed as `test_overlap` on it; a card made
  without an inventory is now flagged on every dataset it names.

### Fixed

- Medium ONNX analysis workers on glibc release unused heap pages between encoder chunks,
  reducing peak memory on long clips. The reference diagnostic measured 111 MB less
  peak RSS and 4.4% higher p95 real-time factor.
- Medium ONNX workers import the SciPy scorer before opening the encoder graph. The
  first SciPy import can still launch NumPy's one-time CPU probe in an inline analyser.
- The U8 memory check counts a process that shares its parent's address space once.
  The 1 GB limit and worst-run rule remain unchanged.
  U8 verdicts use schema v2 with `memory_metric: rss_per_address_space`.

## [1.4.0] - 2026-12-04

### Added

- A strict Draft 2020-12 JSON Schema for `ser.utterance/v2` records is packaged with `ser`.
- CI checks that a clean `ser[medium-onnx]` wheel install has ONNX Runtime and no Torch or
  Transformers, and that `ser doctor --json` reports the medium-onnx runtime available.
- `ser doctor` reports optional runtime dependency availability for `medium`,
  `accurate`, and `medium-onnx` as informational findings.
- `ser analyze --profile fast|medium|accurate` selects the analysis profile (default `fast`).
  A missing `ser[medium]` or `ser[accurate]` extra, or a head whose input width does not match
  its encoder, exits 2. Medium and accurate output lines record `"profile"`, and resuming an
  output with another profile exits 2.
- `ser --train --profile medium --encoder-runtime onnx_int8` fits and calibrates the medium
  head on embeddings from the ONNX Int8 graph, with only `ser[medium-onnx]` installed.
  `--onnx-model PATH` overrides the graph location. The graph must match the project's pinned
  Int8 export of the ADR 0008 checkpoint, and its `export-record.json` must sit beside it and
  agree with that pin. The head and training report record the graph digest and size, and the
  report also records the pinned opset and quantisation options. Embedding caches and prepared
  plans are bound to the graph digest. Other profiles, an invalid path, an unpinned, missing or
  tampered graph and a missing or disagreeing record exit with status 2.
- `UtteranceAnalyzer` scores safe `accurate` artifacts in inline and worker modes
  using the pinned Whisper encoder from the local cache. Install `ser[accurate]`
  for its runtime dependencies.
- `UtteranceAnalyzer(profile="medium")` scores ONNX Int8 heads, inline or in the worker,
  without importing Torch or Transformers. Install `ser[medium-onnx]` and place the pinned
  graph at `SER_MEDIUM_ONNX_PATH` (default `<SER_MODEL_CACHE_DIR>/onnx/medium-xlsr-int8.onnx`).
  A missing, resized or tampered graph or missing `onnxruntime` refuses the load. The CLI
  prediction loader refuses ONNX heads for now.
- Add verified single-read ONNX Runtime Int8 XLS-R encoder loader (`ser._internal.repr.onnx_xlsr`)
  with non-blocking regular-file SHA-256/size verification, CPU session arena/pattern disabled,
  10 s chunking with short-tail padding, and medium-only `encoder_runtime` manifest extension
  validation in safe `.ser` artifacts (`ser models show` and `ser models set-policy` preserve it).
- `scripts/export_medium_onnx.py --cache-dir DIR --out DIR [--force]` exports the
  pinned XLS-R 300M encoder offline to a self-contained Dynamic Int8 ONNX graph
  (`medium-xlsr-int8.onnx`) and companion `export-record.json` after refusing external
  tensor references and verifying CPU inference on short and full 10 s chunks.
- `python -B -m perf.run` and `python -B -m perf.cold_start` accept
  `--profile {fast,medium,accurate}` (default `fast`), forwarding the requested profile
  through benchmark, budget, cold-start, and release-check paths and recording `"profile"`
  in non-`fast` `perf.cold_start --json` output while preserving the five-key `fast` shape.
- [ADR 0009](docs/adr/0009-medium-onnx-runtime.md) proposes an offline ONNX Runtime
  Int8 encoder for medium.
- `ser bench make-card --model PATH --out PATH` inspects a safe `.ser` artifact and writes
  a validated model card; `--inventory PATH` verifies the training-row digest and `--force`
  replaces an existing card.
- `ser bench eval-policy` reports coverage, withholding reasons, selective accuracy,
  UAR, macro-F1 and calibration error for a safe model on a bundle's test or dev split.
- `python -m perf.summarize_release DIR` validates paired U7/U8 release verdicts and prints a readiness summary.
- `ModelManifest.calibration` exposes the verified calibration metadata of safe model artifacts.
- Medium training writes a data-only `.ser` head with its pinned XLS-R encoder and
  training provenance. Inspect it with `ser models show`, declare its reading
  policy with `ser models set-policy`, and score it with `UtteranceAnalyzer`,
  `ser --file --profile medium`, or the release quality gate.
  `ser models convert --trust-pickle` also accepts pinned legacy medium heads.
- Accurate training writes a data-only `.ser` head with the pinned Whisper encoder,
  dataset licences, split digest and optional fitted-row inventory digest.
  `ser models` can inspect it, set its reading policy and convert a trusted pinned head.
- `SER_MODEL_CREATED_AT` overrides `provenance.created_at` with a fixed RFC 3339 / ISO-8601 UTC
  timestamp (for example `2026-12-03T00:00:00Z`) during training, so repeated deterministic fast,
  medium and accurate trainings produce byte-identical safe `.ser` model files. Blank or unset
  values keep the current UTC timestamp; malformed values (including surrounding whitespace or
  newlines) are refused with `ValueError`.
- `examples/consumer_adapter.py` shows a product-agnostic consumer pattern for PCM input,
  checked analyser loading, no-reading statuses and re-analysis with another model.
- `ser analyze --summary-out PATH` writes an atomic, privacy-clean summary over the
  complete batch JSONL output, including resumed rows.
- `ser doctor --json` prints a machine-readable health report for startup and deployment checks.
- `python -m perf.contention` measures the fast analyser at nice 19 beside an offline
  Whisper decode or a CPU burner. The JSON report records latency, worker RSS and decode overlap.
- Fast training fits temperature scaling by default on eligible held-out dev utterances.
  Set `SER_FAST_CALIBRATE=false` to disable it. Safe fast models apply the saved temperature
  when scoring, and `ser models show` displays the temperature and dev calibration metrics.
- Medium training fits temperature scaling on eligible held-out dev utterances by default.
  Set `SER_MEDIUM_CALIBRATE=false` to disable it. The safe model and training report record
  the temperature and dev calibration metrics.
- Accurate training fits temperature scaling on eligible held-out dev utterances by default.
  Set `SER_ACCURATE_CALIBRATE=false` to disable it. The safe Whisper head and training
  report record the temperature and dev calibration metrics, and inference uses the saved
  temperature when scoring.
- MSP-Podcast mirror preparation supports offline rebuilds from existing local
  `repo/data/*.parquet` shards via `HF_HUB_OFFLINE=1` or `local_only=True`, skipping Hugging
  Face API and `snapshot_download` calls and failing closed when shards or `pyarrow` are missing.
- `scripts/export_medium_onnx.py --download` fetches the pinned encoder files itself, and
  `docs/integration.md` shows how to export and verify the pinned medium ONNX Int8 graph. The
  `medium` extra now installs the ONNX exporter dependency.
- `ser bench make-card` reads the profile from the safe artifact, so `medium` (including
  `onnx-int8`) and `accurate` models get cards; `--profile` is optional and refused with
  `model_mismatch` when it differs. Medium cards record ONNX runtime details when present,
  and medium and accurate cards record calibration when present.

### Changed

- `ser --file --profile accurate` refuses legacy pickles unopened and exits 2 (`.pkl`, `.pickle`
  and `.skops` files are not even read); it loads only
  the safe `.ser` model and never falls back to discovered pickles. Convert a trusted pickle
  with `ser models convert --trust-pickle`. Its missing-dependency error names `ser[accurate]`.
- `python -m perf.contention` accepts `--profile {fast,medium,accurate}` and records the
  selected profile in its JSON report. It defaults to `fast`. Accurate measurements
  require an `UtteranceAnalyzer` backend for that profile.
- `scripts/own_recordings_eval.py` accepts `--profile {fast,medium,accurate}` and records the
  selected profile in its JSON export. `--language CODE` supplies a hint for rows without a language.
- GitHub Actions workflows pin external actions to reviewed commit SHAs, disable
  checkout credential persistence, and verify publish CI against the tagged commit.
- Fast training defaults to a 256-unit MLP with stronger regularization, early stopping
  when the training split supports it, and sample weights that balance classes and
  normalize each utterance by its window count. The training report records the fit settings.
- Medium training fits its unweighted 300-unit MLP in float32 with `alpha=0.01` and
  uses early stopping with a patience of 10 iterations when the training windows support
  stratified validation.
- Accurate training and inference use 16 kHz mono audio and a commit-pinned Whisper
  encoder. Custom encoders require a repository and full commit hash. The loader
  verifies the safetensors digest before loading encoder weights.
- Accurate and medium training reports omit dataset paths and globs and identify
  model files by name.
- `ser models convert` now prints its trust warning only after a successful conversion, so
  refusals across `ser models show`, `convert` and `set-policy` consistently exit 2 with one
  stderr line.
- Fast data-only workers skip unused audio kernels at startup and use the same harmonic
  filters without importing the general decomposition module.

### Fixed

- PyArrow imports work with NumPy 1.26 in the `full` extra.
- `ser --train` now exits 2 for dataset consent (`DatasetConsentError`) and restricted-backend
  policy (`BackendLicensePolicyError`) refusals on every profile, and for an invalid
  `SER_TRAINING_INVENTORY_FILE` on `medium`, `accurate` and `accurate-research` (previously only
  `fast`).
- A medium worker prepares the resampling path for 44.1 and 48 kHz audio before it reports
  ready, so its first call on such audio no longer runs out of time (it took about 25 s).
- Loading the accurate profile's encoder verifies the checkpoint while streaming it and keeps
  only the encoder's tensors, so peak memory falls by about 45% (6.5 GB to 3.5 GB measured in one
  process). A file that is shorter than its header says is refused before a large allocation.

## [1.3.0] - 2026-12-01

### Added

- `ser bench` runs the benchmark of `docs/benchmark-protocol.md` on a bundle: `audit` (the
  leakage audit alone), `run` (audit, observe a model through the public analyser, archive
  the predictions, report), `replay` (the report again from a run's archives, byte for byte),
  `compare` and `select`. A failed audit prints the audit block and exits 2; any other
  refusal exits 1 with one `ser-bench: error: <code>` line, and the troubleshooting table
  of `docs/benchmark-harness.md` says what to do about the common codes. The harness takes
  model cards, not model files, and refuses a model that declares a reading policy.
- `scripts/build_bench_bundle.py` builds a benchmark bundle from the RAVDESS, CREMA-D and
  MESD roots: canonical audio hashes, the exclusions and the speaker split of the protocol,
  both ledgers, the dataset cards and listings. The same sources give the same bytes. It
  refuses a dataset tree that is not its pinned release, a source file whose bytes change
  between listing and reading, and a source policy (`--source-policy`, required) other than
  the pinned one. MESD enters through its
  qualification record, `benchmarks/datasets/records/mesd.json`.
- A bundle manifest records `source_policy_sha256` and each dataset's `source_revision`;
  `ser bench` refuses a bundle naming another source policy or whose qualification record
  does not admit its dataset.
- The benchmark protocol (section 5.1) says that rows in no speaker group have the same
  speaker group when duplicate audio is resolved, so byte-identical rows of a dataset without
  speaker identity keep one copy.
- `SER_TRAINING_INVENTORY_FILE=PATH` makes fast training write the list of rows it fitted to
  `PATH` and record its SHA-256 in the model as `provenance.training_rows_sha256`
  (`ModelProvenance.training_rows_sha256`). A model card whose inventory is that list, every
  row a bundle row, gets provenance level `verified` in `ser bench`.
- `UtteranceAnalyzer.inspect_model(expected_sha256=...)` refuses a file with
  another digest before anything in it is deserialised, as `load` does.
- `ser analyze --worker-start-timeout SECONDS` sets how long the analysis worker may take to
  start (default: `AnalysisConfig.worker_start_timeout_s`, 60 s; at most 86400). A first
  start that runs out of time now prints a message naming the option instead of
  `analysis could not complete; check the model and settings.`
- `python -B -m perf.cold_start` times the analyser from `load` to the return of its first
  `analyze` call in fresh processes pinned to four CPUs, split into the parent's part of
  `load`, the worker's start and the first call, with an empty or a prepared compile cache.
- `ser doctor` warns `slower start: install with compiled bytecode` when a top-level librosa or
  numba source file has no current bytecode.
- `make test-release-gate` checks whether the analysis worker compiles any source files outside
  the editable package before reporting ready.

### Changed

- `make test-release-gate` syncs with `--compile-bytecode` before pytest and clears inherited
  `UV_NO_SYNC`. `scripts/setup_compatible_env.sh` (`make setup`) also installs with
  `--compile-bytecode`.
- Fast training writes feature version 3 by default. `ser --train --fast-feature-version 2`
  still trains version 2. Existing models keep the feature version they were trained with,
  and analysis takes it from the model.
- A medium encoder set with `SER_MEDIUM_MODEL_ID` must name a full commit, as
  `repository@<40-character commit hash>`; without one, loading is refused with a
  line that says how to pin it. A local directory is no longer accepted. The
  encoder loads only from its `model.safetensors`, and no other weight file is
  tried, and only the wav2vec2 classes are built, from the fields the pinned
  files use; any other field is refused. The model envelope and the training
  report of a medium model record under `encoder` in their provenance the commit
  the weights came from and the SHA-256 of `config.json`,
  `preprocessor_config.json` and `model.safetensors`; the optional `.skops`
  classifier export does not. Medium inference refuses a model whose recorded
  encoder differs from the one it loaded.
- When training readiness fails, each blocking finding is printed on the
  console, one line each, before the line that points to the readiness report.
- `ser analyze` returns exit status 2 with one `ser: error: <reason>` line on stderr when
  it refuses a model. Unexpected failures still exit 1.
- `docs/release-and-rollback.md`: each tag may have a GitHub Release page carrying its changelog
  section, wheel and source archive with their SHA-256, published only after checking that both
  package-index workflows are `disabled_manually` and both `SER_ALLOW_*_PUBLISH` variables are
  unset. Re-enabling a workflow is for the owner alone. A Release page can be deleted without
  touching its tag. `SECURITY.md` ships security fixes as patch tags by that procedure.

### Fixed

- The cold-start timing tool reports a child failure in one line with the exit status and
  the final stderr line, with private paths and user names removed.
- Bound per-call analysis timeout settings, reject out-of-range timeouts when loading a
  benchmark bundle, and let the own-recordings evaluation set `--worker-start-timeout`.
- Medium training reads every clip as 16 kHz mono through the same conversion
  as fast training and analysis, so 48 kHz corpora such as RAVDESS and MESD
  train; before, the first 48 kHz clip stopped training. Medium inference reads
  audio the same way, and the XLS-R encoder refuses any other rate. Media the
  primary decoder cannot read, such as AAC in M4A, still decode through the
  fallback decoder when ffmpeg is installed. Medium audio is no longer
  peak-normalised.
- The default medium encoder is pinned to the commit that publishes its
  `model.safetensors`, and the file's SHA-256 is checked before every load, so
  it loads offline from the cache and records the commit its weights came from.
  The configuration and preprocessor files are checked against recorded digests
  too.
  Medium models trained before this change record the wrong encoder commit and
  were trained on peak-normalised audio; they no longer load, so retrain them.
  Earlier embedding cache entries under
  `<tmp_folder>/medium_embeddings/hf_xlsr/facebook__wav2vec2-xls-r-300m/` are no
  longer read and can be deleted. Prepared plans from earlier versions are
  refused as stale; prepare again.
- `ser bench`: at provenance level `verified`, a card naming a dataset or its source collection
  no longer sets `test_overlap` on it when every listed row of that dataset is a train or dev row
  of the bundle (protocol 6.1). A model trained by protocol 5.6 could never be selected there.
- Fresh CREMA-D downloads verify the pinned v1.0 commit before fetching audio, and dataset
  discovery treats glob characters in configured folder names literally.
- `AnalysisConfig.worker_start_timeout_s` above 86400 seconds is refused with
  `AnalysisUsageError`; such a value made `load` raise `OverflowError`.

## [1.2.0] - 2026-11-30

### Added

- Fast training can opt into feature version 3 with `ser --train --fast-feature-version 3`.
  Version 2 is the default. Version 3 reference vectors agree within 1e-9 per feature group
  on Linux x86_64 and Intel macOS at 8, 16, 22.05, 44.1 and 48 kHz. Existing version 1 and 2
  models keep their calculations and scores in the same environment. Version 3 uses 3300–3600 Hz
  for the seventh spectral-contrast number, compared with 6400–8000 Hz in versions 1 and 2.
  Compare that number only within the same feature version. For telephone-band (8 kHz) audio,
  the 3200–6400 Hz contrast number still differs from wide-band audio in version 3 because
  the source lacks frequencies above 4 kHz.
- Language hints for `ser analyze` via `--language` or a manifest row, with checkpoint validation.
  The command now reads the previously ignored manifest `language` key and refuses the input
  if the value is invalid.

### Changed

- `ser models show` and `ser models convert` exit with code 2, not 1, when they refuse
  their input (a missing, unreadable or invalid model, invalid provenance, a path that
  cannot be resolved, such as a symbolic-link loop, or an output that cannot be written),
  as `ser models set-policy` does. The messages are unchanged; a path that cannot be
  resolved, which used to fail with a logged error and exit 1, now gets one line.
- A fast `training_report.json` records the model's file name in `model_artifacts`, not
  its absolute path. It no longer records `dataset_glob_pattern`, at the top level or in
  `provenance`, which named the RAVDESS pattern whatever datasets were used;
  `provenance.dataset_ids` lists the datasets the training read.
- `provenance.dependency_manifest_fingerprint`, in training reports and in the metadata of
  `medium` and `accurate` models, is the SHA-256 of `uv.lock`. It looked for the lock in the
  package directory, never found it and recorded `"unavailable"`. Without a lock, a
  training report records it as `null`, with `dependency_manifest_fingerprint_reason`
  beside it; model metadata omits both.
- The integration guide and ADR 0004 state that two models written by `fast` training with
  the same feature layout share a `model_id`, that a converted model carries the revision
  its envelope declared, and that only `model_sha256` identifies a model file.

### Fixed

- Fast training gave a different model for the same data and seed when the
  number of native maths threads differed, and the report did not record it.
  The fit and the held-out scoring now run on one thread, so on the same CPU
  and libraries the model is the same at any thread count; the training report
  records `data_controls.fit_thread_limit`. Another CPU or another build of
  the maths library can still give a model that differs in the last bits.
- Suppress Numba's FNV hashing warning during analysis while preserving host warning filters.

## [1.1.0] - 2026-11-29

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
- Utterance analysis can now decline to give a reading. Two statuses,
  `language_unproven` and `low_confidence`, are returned when the model
  declares a proven-language set that does not include the caller's language
  hint (or no hint is given), or declares a confidence floor that the result
  does not reach. Language is checked before confidence. Such records carry
  `unaccepted_model_output` (`scores`, `confidence`, `language`; typed as
  `ser.api.UnacceptedModelOutput`) so a consumer can re-evaluate without
  running inference again. It is not a verdict.
- Every utterance record now carries the model's policy: `confidence_floor`
  and `proven_language_set_id`, `null` when the model declares none.
  `UtteranceAnalyzer.inspect_model` exposes the floor, the set identifier and
  its languages.
- Safe model files may declare `confidence_floor` and `proven_language_set` as
  required manifest extensions. A reader that does not know an extension
  refuses the file instead of ignoring the model's policy.
- `ser models set-policy --policy FILE MODEL.ser OUT.ser` declares a reading
  policy on a copy of a verified safe model, such as one written by training,
  without retraining. The copy keeps the weights payload byte for byte and the
  other manifest fields byte for byte for a manifest written by training or
  conversion, or equal in value otherwise; both digests are printed. A model
  that already declares a policy is replaced only with `--replace-policy`, and
  an existing output only with `--overwrite`.

### Changed

- The analysis worker now runs at nice 5 by default (`AnalysisConfig.worker_nice`), not 19.
  At the lowest priority a worker sharing one core with a single busy process could not start
  within the 60 s limit; at 5 it starts and answers, and the other process keeps most of the
  core. Pass `worker_nice=19` to keep the old behaviour. The start limit stays 60 s.
- Safe model provenance records CREMA-D (`odbl-1.0`) as `share-alike` in new
  training artifacts. Conversion accepts the same class. Each dataset keeps
  its own class. Historical CREMA-D records marked `open` still load and
  display as written. Older readers refuse files containing `share-alike`.
- Fast training writes `ser_model.ser` with verified provenance. Fast prediction
  and the release quality gate score it with the canonical analysis backend.
  A model named by `SER_MODEL_FILE_NAME` is used or refused with its file name,
  never replaced by another file. Without a name, `ser_model.ser` is used; if it
  is absent or cannot be scored, a single other `ser_model*.ser` is used with a
  warning that names it and says why `ser_model.ser` was not used. Several
  other candidates, or one that fails verification, including `ser_model.ser`,
  are refused with their file names. An empty `SER_MODEL_FILE_NAME` is not a name.
  With process isolation the worker loads exactly the file chosen before it
  starts and refuses it if it changed.
- The `medium`, `accurate` and `accurate-research` profiles, and the release
  quality gate's `--medium-model-file-name`, follow the same rule: a named model
  is used or refused with exit code 2, its file name and the reason, never
  replaced by another file, inline and with process isolation. Without a name a
  discovered file other than the profile's default is named in a warning. A
  model whose feature vector size differs from the encoder's is refused with
  exit code 2 and its file name instead of failing with exit code 1. With
  process isolation the caller never unpickles the model; without a name the
  worker discovers it once and reports it before it scores.
- A model file is read once and deserialized from the bytes whose digest was
  checked. Before, an isolated worker reopened a named model's path after the
  check, so a file replaced in between was scored; this affected the `fast`
  profile's named legacy pickles as well as `medium` and `accurate`.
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
- **Breaking:** Utterance records are now emitted as `ser.utterance/v2`,
  including `ok` and input-error records. A consumer that accepts only
  `ser.utterance/v1`, by validating against the v1 schema or by comparing
  `schema_version`, refuses every record from this version and must be updated
  to read v2. The v1 schema is unchanged and still returned by
  `utterance_record_json_schema("ser.utterance/v1")` for records stored
  earlier. `ser analyze` refuses to resume an output file written with the
  other record version.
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

- New fast models use handcrafted feature version 2, with magnitude-based
  contrast and vectors that agree within 1e-9 across tested NumPy versions
  and BLAS thread counts. Existing models retain version 1. Inspect a safe
  model's version with `ser models show`. Between Linux x86_64 and Intel
  macOS the vectors are identical for 16 kHz audio; audio at other rates
  differs slightly through resampling (ADR 0007 gives the measured size).
- The core-install score comparison is a required CI step. Its stored
  reference is a feature version 2 model. Clean installs must reproduce the
  locked environment's scores for a 16 kHz clip within 1e-9 on every
  platform, and for an 8 kHz clip within 1e-9 on Linux x86_64 and within 0.1,
  with the same top label, elsewhere, where the resampler rounds differently.
- Size the fast training memory check from the audio windows and classifier so large clip
  inventories can train on machines with enough available memory.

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

[Unreleased]: https://github.com/jsugg/ser/compare/v1.7.1...HEAD
[1.7.1]: https://github.com/jsugg/ser/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/jsugg/ser/compare/v1.6.1...v1.7.0
[1.6.1]: https://github.com/jsugg/ser/compare/v1.6.0...v1.6.1
[1.6.0]: https://github.com/jsugg/ser/compare/v1.5.1...v1.6.0
[1.5.1]: https://github.com/jsugg/ser/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/jsugg/ser/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/jsugg/ser/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/jsugg/ser/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/jsugg/ser/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/jsugg/ser/tree/v1.1.0
