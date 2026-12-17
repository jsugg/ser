# Versioned cross-domain dataset recipes

Training can opt into an explicit recipe instead of concatenating every configured manifest:

```bash
ser --train --dataset-recipe research-v1 --strict-dataset-audit
```

The equivalent configuration is `SER_DATASET_RECIPE=research-v1`. Strict auditing defaults to
enabled whenever a recipe is configured; use `SER_STRICT_DATASET_AUDIT=false` only for exploratory
data repair, never benchmark generation.

## Manifest schema v2

Schema v2 keeps v1 JSONL readable and makes categorical emotion optional. Records can carry
normalized VAD, social attitude, binary affect, language, transcript, per-target source/confidence,
speaker/session identity, native split, segment bounds, normalized-PCM SHA-256, dataset revision,
license, policy, and source provenance.

Strict recipe training requires:

- a dataset revision and normalized-PCM SHA-256 on every row;
- unique sample IDs and content hashes across all corpora;
- at least two populated exact primary-emotion classes;
- zero speaker/session component or content overlap across train/dev/test; and
- exhaustive accepted/remapped/weak/dropped/missing/quarantined accounting.

The default fast training contract uses handcrafted feature version 3 and writes
a safe `.ser` model. When the speaker-isolated dev partition has eligible classes,
training also fits temperature calibration on that partition; dev examples are not
used to fit the classifier. Legacy fast pickles remain supported only through the
explicit legacy opt-in or safe conversion workflow.

The `medium` profile uses the frozen XLS-R 300M encoder pinned to
`facebook/wav2vec2-xls-r-300m@13c621bf60edceade45b15915ef17bfbe73e4979`.
Its default MLP head fits pooled windows in float32 without sample weights. It uses 300 hidden
units, `alpha=0.01`, and early stopping with a patience of 10 iterations when the training
windows can support a stratified validation split.
The `accurate` profile uses the frozen Whisper large-v3 encoder pinned to
`openai/whisper-large-v3@06f233fe06e710322aca913c1bc4249a0d71fce1` and canonical
16 kHz mono audio. Both training paths write safe `.ser` artifacts.

Rows without a defensible speaker/session group are assigned `ssl_only`; they cannot enter
supervised validation or test. Approximate mappings are routed to `raw_emotion`, never the public
eight-class primary head. The `calm` output remains part of the runtime contract and is not inferred
from neutral or sleepy labels.

## MESD v5: Spanish test only

Run `ser data download --dataset mesd` to install the pinned Mendeley release
(`10.17632/cy34mh68j9.5`, CC BY 4.0). Run the same command with `--skip-download` to
rebuild from the extracted release; external labels and audio paths are not accepted.
The dataset is the release's 862 human recordings; its 288 naturalness-reduced files are
derived from them by processing and are not source recordings of the dataset.
The manifest contains 861 distinct human recordings,
including child voices (`voice_type: C`, alongside adult `F` and `M`). The six source
emotions map to the same emotions in SER's ontology. There are no per-clip speaker IDs.
The dataset root's `mesd-dispositions.csv` accounts for every source file, including the
288 naturalness-reduced WAVs, one byte-identical copy, and two non-audio files.
`mesd-SHA256SUMS` records raw-file hashes relative to `raw/mesd-v5`; the manifest records
normalized PCM hashes separately. Preparation verifies the extracted inventory against
a pinned SHA-256 before writing these artifacts. The disposition ledger is authoritative:
the download-time `labels.csv` lists filename labels before deduplication, and
`source_manifest.json` reports acquisition counts, not test-set membership.

The training loader excludes MESD unless `SER_TRAIN_ON_TEST_ONLY_DATASETS=true`. With it, every
MESD row joins the training partition whole on every profile, except rows a manifest marks `dev`,
which stay a calibration holdout. A model trained that way lists MESD in its dataset licences and
in the training report (`test_only_datasets_in_training`), its `ser bench make-card` card names
MESD so the benchmark reports `test_overlap`, and its MESD scores are not zero-shot.
Load its JSONL with the MESD dataset root as
`base_dir` to resolve the relative audio paths. Every row
has the project-assigned `split: test`, not a source `native_split`. The recipe audit
honors a complete explicit split assignment even without speaker IDs; without it, these
rows land in `ssl_only`. MESD alone cannot satisfy strict training audit requirements.

## MSP-Podcast offline rebuild

When local mirror parquet shards already exist under `<dataset_root>/repo/data/*.parquet`,
run `HF_HUB_OFFLINE=1 ser data download --dataset msp-podcast --dataset-root <dataset_root> --accept-license`
(or pass `local_only=True` to `ser._internal.api.data.prepare_msp_podcast_mirror` /
`ser._internal.data.msp_podcast_mirror.prepare_msp_podcast_from_hf_mirror`) to rebuild
`audio/`, `metadata.jsonl`, `labels.csv`, and `manifest.json` with zero Hugging Face API or
`snapshot_download` calls. Extracted WAV files, `metadata.jsonl`, and `labels.csv` are
byte-identical across rebuilds (while `manifest.json` retains `generated_at_utc` for
backwards compatibility and preserves an existing `source.commit_sha` pin when `repo_id`
matches). Offline mode fails closed if `repo/data/*.parquet` is missing or invalid, or if
`pyarrow` cannot be imported; Parquet extraction requires a `pyarrow`-compatible runtime
(current `pyarrow` wheels require NumPy >= 2.0).

## Reproducibility artifacts

The audit emits canonical recipe, manifest, and split-ledger SHA-256 digests. Artifact envelope v3
can persist those digests with model revision, task heads, hierarchical sampling policy, seed, and
evaluation summary. The loader remains compatible with v2 envelopes; the public eight-emotion
inference schema is unchanged.

Frozen-encoder experiments can use the sampling primitives in
`ser._internal.models.utterance_sampling`: corpora receive mass proportional to the square root of
their utterance count (with optional `corpus_max_share` caps), utterances are instance-uniform
within each corpus by default (`class_weighting="uniform"`, pairing with logit-adjusted CE; optional
`"tempered_sqrt"` or legacy `"inverse_sqrt"` are also available), and long utterances
use a bounded seeded window subset per epoch. Evaluation should continue aggregating all windows to
one utterance prediction.
