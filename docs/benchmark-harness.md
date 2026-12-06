# Running the benchmark

`ser bench` runs the benchmark of [the protocol](benchmark-protocol.md) on a bundle. The file
formats and the reasons behind each rule are in [ADR 0003](adr/0003-benchmark-harness.md).

```text
ser bench audit  --bundle DIR
ser bench run    --bundle DIR --model CARD [--comparator CARD] [--selection-plan COMMIT:PATH]
                 [--own-recordings FILE] [--native-archive FILE] [--attempt ID] --out DIR
ser bench make-card --model PATH --out PATH [--profile {fast,medium,accurate}] [--inventory PATH] [--card-id ID] [--notes TEXT] [--force]
ser bench eval-policy --bundle DIR --model PATH --out DIR [--split {test,dev}] [--force]
ser bench replay --bundle DIR --run DIR --out DIR
ser bench compare --bundle DIR --run-a DIR --run-b DIR --basis {reference,common}
                  --run-log COMMIT:PATH --out DIR
ser bench select --bundle DIR --plan COMMIT:PATH --cost-evidence FILE --run-log COMMIT:PATH
                 --run DIR [--run DIR ...] --out DIR
```

For `run`, both `--model` and `--comparator` take a model card (`ser.bench.model-card/v1`).

The bundle's `preprocessing.call.analysis_config` must keep `worker_start_timeout_s`,
`timeout_floor_s` and `timeout_per_audio_second` above 0 and at most 86400, as the analysis
API requires. A value above its bound yields `bundle_invalid` at load (L2).
The protocol also pins the floor to 120 seconds and caps the deadline at 120 seconds for audio
within the bundle's duration range.

## Building a bundle

`scripts/build_bench_bundle.py` builds a bundle from the dataset roots:

```text
python scripts/build_bench_bundle.py --source-policy FILE --ravdess DIR --crema-d DIR
                                     [--mesd DIR --mesd-record FILE] [--workers N] --out DIR
```

`--source-policy` is the private source policy file of protocol section 3; the build refuses a
file other than the pinned one, a dataset its entry does not bind, and a dataset tree that is not
the pinned release. MESD enters only with
its qualification record (`benchmarks/datasets/records/mesd.json`, whose digest the builder pins);
without it, or when the record fails a check, MESD is left out and the script prints it under `not_admitted`. The same sources
give the same bytes.

## Training on a benchmark bundle

Build a manifest with `train`, `dev` and `test` splits using rows from the bundle's `train`
and `dev` ledger partitions only; never include rows from the bundle's `test` partition.
Omitting a `dev` split or leaving any row unassigned causes training to move declared `train`
clips into `dev` and emit a warning. Select the manifest with `SER_DATASET_MANIFESTS`, and
write each row's `audio_path` as an absolute path or a path relative to the manifest file
pointing into the bundle's `audio/` directory. Set `DATASET_FOLDER` to the bundle's `audio/`
directory (or bundle root) so the audio files sit under an allowed media root, and set
`SER_TRAINING_INVENTORY_FILE` to an inventory path. This lets `ser --train` record the rows it
actually fitted and lets the model card reach provenance level `verified`.

## Before the first run

Warm `NUMBA_CACHE_DIR` with one `ser` analysis before `ser bench run`. A cold Numba cache can
make worker startup exceed the 60-second start timeout.

## The comparator

Without `--comparator`, `run` derives the comparator from the installed `fast` model file, which
must be the pinned legacy pickle (SHA-256 `90f925f1…68a0`). The default model file name is
`ser_model.ser`, a safe model, which the comparator check refuses with `comparator_invalid`. Either
put the pinned pickle in the models folder (`SER_MODELS_DIR`) and set
`SER_MODEL_FILE_NAME=ser_model.pkl`, or write a card for it and pass `--comparator CARD`.

## Evaluating a reading policy

Pass the safe model artifact directly. For example, to inspect a policy on development data, run

```sh
ser bench eval-policy --bundle ./bench-v1 --model ./models/candidate.ser --split dev --out ./policy-dev
```

The default split is `test`. The command audits the bundle, verifies each evaluated clip
against its source and PCM digests, and passes its ledger language to the public analyser.
The model applies its own confidence floor and proven-language set. The audit covers
bundle leakage only. Evaluating training overlap requires a model card and inventory.

`policy-eval.json` and `policy-eval.md` give counts for each dataset and for all rows pooled.
Coverage is the fraction of labelled split rows with status `ok`. Each other status has
a count under `withheld_by_status`. Selective accuracy uses the public top label on kept rows.
UAR and macro-F1 average over labels with kept ground-truth rows. ECE compares confidence to
accuracy in ten equal-width bins, weighted by kept-row count. A score with no kept rows
is `null` in JSON, as is coverage for a dataset with no rows in the split.

Use a new or empty output directory, or pass `--force` to replace the two reports in an
existing directory. On success stdout gives the SHA-256 of `policy-eval.json`.

## Creating a model card

Run `ser bench make-card --model ./models/candidate.ser --out ./candidate.card.json` for a
safe classifier artifact without a reading policy. The card pins the artifact's SHA-256 and records the
profile the artifact declares (`fast`, `medium` or `accurate`); `--profile` is optional and, when given, must match it
(`model_mismatch` otherwise). A `medium` artifact with an `onnx-int8` encoder runtime records it in
`artifact.encoder_runtime`. Calibrated `medium` and `accurate` artifacts record their temperature scaling in
`artifact.calibration`.
No encoder or ONNX runtime is imported.
Pass the card to `ser bench run --model`. For a model with a reading policy, pass the artifact
directly to `ser bench eval-policy`.

## A verified model

Set `SER_TRAINING_INVENTORY_FILE` to a path before training a fast, medium or accurate model.
Training writes a JSON Lines inventory with one record per utterance and stage. The model file records
the inventory's SHA-256. Stages include fitting, early stopping and calibration when used.

Pass that inventory to `ser bench make-card --inventory`. At benchmark time, the run checks the digest
and verifies a nonempty inventory when every row has a bundle sample ID or a normalized audio hash,
and no row matches a test row by ID or hash. Outside rows can be verified using hashes from the same
audio normalization used by the bundle's split ledger. The report includes the number of overlapping
inventory rows and gives a reason when the inventory is empty or a row lacks a usable identity.

Older fit-only inventories retain their previous verdict. Cards generated from them and benchmark reports
carry the qualifier `calibration_rows_not_recorded`.

## Run archives

`ser bench run` copies the full inventories to `inputs/model-inventory.jsonl` and
`inputs/comparator-inventory.jsonl` for replay when those inventories are supplied. The archive
contains training row sample IDs and audio hashes, including rows from outside the bundle. Treat
the archive of a model trained on private data as private. The run's output gives the archived
row count for each inventory.

Audio hashes detect exact copies after the ledger's normalization. Trimming, padding or re-encoding
a clip can change the normalized samples and evade the hash check. `verified` means the check
found no identified overlap.

Hashing 3.5-second 48 kHz stereo clips averaged 18 ms per clip in one measurement, about 30 minutes
per 100,000 clips. Training recomputes the hashes each time it exports an inventory.

## Selection plans

A selection plan needs entries for both `en` and `es`. Set `required_datasets: []` for a
language when the bundle has no dataset for it.

## Output

On success a command prints its result on stdout and exits 0. When the leakage audit fails,
`audit`, `run` and `eval-policy` print the audit block and the offending ids on stdout and exit 2, writing
nothing. Any other refusal exits 1 with nothing on stdout and one line on stderr:

```text
ser-bench: error: <code>
```

A malformed command line prints the usage before that line, with the code `usage`.

## Troubleshooting

| code | what it means | what to do |
|---|---|---|
| `usage` | A flag is unknown, missing, repeated or malformed, or `--native-archive` was given although the comparator took every native rate. | Correct the command line. `COMMIT:PATH` needs the full 40-digit commit id. |
| `output_exists` | `--out` or `<out>.incomplete` exists. | Choose another `--out`, or delete the leftover staging directory of an interrupted run. |
| `output_unwritable` | `--out` names no new directory (`.`, `..`, `/`), or the output cannot be created, written or renamed there: a parent is a file, permission is denied, or the filesystem is read-only or full. | Choose an `--out` in a writable directory with free space. |
| `comparator_invalid` | The comparator is not the pinned legacy `fast` artifact, or its card does not have profile `fast` and `allow_legacy_baseline` true, or its label set is not the one the bundle names for those labels. | See [The comparator](#the-comparator). |
| `model_card_required` | `--model` or `--comparator` names a model file instead of a card. | Pass the card. |
| `model_card_invalid` | A card breaks its schema or rules, for example an absolute `artifact.path` (it is relative to the card), or a label set id that the bundle gives other labels. | Fix the card; ADR 0003 decision 3 lists the rules. |
| `model_reading_policy` | The model declares a confidence floor or a set of proven languages. | Use `eval-policy` to evaluate withholding. To benchmark the underlying classifier, run the copy of the same weights without a reading policy. |
| `model_mismatch` | `make-card --profile` names a profile other than the artifact's, or a card's fields differ from the artifact it pins. | Omit `--profile`, or pass the artifact's own profile; regenerate the card for the artifact. |
| `model_load_failed` | The analyser could not load the model. | Check the model path, artifact and profile dependencies. |
| `analysis_failed` | The analyser raised an error while evaluating a policy. | Check the analyser installation and retry. |
| `environment_mismatch` | The installed `soundfile`, `libsndfile`, `librosa` or `soxr` is not the version the bundle pins. | Install the pinned versions. |
| `audio_identity_mismatch` | A scored file does not decode to the audio the ledger records, or it changed during the run. | Check the bundle's audio files and the decoder versions. |
| `plan_uncommitted` | The plan is not read from its designated commit, or the checkout is not clean at the scoring revision: uncommitted or untracked files, files rewritten by line-ending conversion (`core.autocrlf` or an `eol` attribute), or a filesystem that does not keep Git's executable bit. | Commit or remove the changes; clone again with `git -c core.autocrlf=false clone`; use a filesystem that keeps the executable bit. |
| `native_probe_inconclusive` | The comparator failed the 16 kHz control probe, gave an answer that says nothing about the rate, or a scored file's rate is above 384 kHz, which is not probed. | Check that the comparator loads and analyses a 16 kHz tone; a rate above 384 kHz cannot be benchmarked at its native rate. |
| `native_rate_unsupported` | The comparator refused a native rate and this version pins no revision to take a fallback archive from. | Report it: the harness needs a pinned fallback revision. |
