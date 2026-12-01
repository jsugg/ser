# ADR 0008: Encoder weights and medium training audio

Status: Accepted.

## Decision

### Weights

A pretrained encoder loads only from a `model.safetensors` file, a data-only
format. No pickle-based weight file (`pytorch_model.bin`) is loaded, and a
failed load is never retried with another file. A pickle is read only under an
explicit trusted-input opt-in, as for model files in
[ADR 0004](0004-model-artifact-format.md); the encoder has no such opt-in.

The encoder id names a full 40-character commit, `repository@commit`. An id
without one, or with a branch, tag or short hash, is refused before anything is
downloaded:

> org/encoder@: the encoder is not pinned to a commit; set it as org/encoder@<40-character commit hash>.

The weights file is read once. Its SHA-256 is computed on those bytes and, when
the project records a digest for that repository and commit, compared with it;
the model is built from the same bytes and the file is not opened again. A
missing file or a digest that differs stops the load with one line, and nothing
else is tried:

> facebook/wav2vec2-xls-r-300m@13c621bf60edceade45b15915ef17bfbe73e4979: model.safetensors has SHA-256 digest e13e…, not the pinned 683c….

`config.json` and `preprocessor_config.json` are read once from the same commit
and parsed as JSON. Only the wav2vec2 configuration, model and feature-extractor
classes are built, by name; the model library's class registry and its
`from_pretrained` are not used. `config.json` must declare `model_type`
`wav2vec2` and `preprocessor_config.json` the `Wav2Vec2FeatureExtractor`, and a
field outside the fields of the pinned files is refused with one line, so no
field can name a backbone, checkpoint, repository or path. The model is built
without initialising weights, and its tensors are views over the one verified
buffer; nothing is copied. Each of the three files must be a regular file: it is
opened without blocking and refused before a byte is read if it is a FIFO,
device or directory. A final symbolic link is followed, because the hub cache
links each snapshot file to its blob. The weights file is refused unless it is at
least as well formed as the reference reader requires: a header of at most
100,000,000 bytes, no repeated JSON key at any level, metadata of strings only,
a supported dtype, a shape of non-negative 64-bit integers whose product, times
the dtype's size, is the tensor's byte length, an aligned start, and byte ranges
that, sorted, tile the data section from its first byte to its last with no
overlap, gap or trailing byte. No two tensors may give the same encoder name
once the `wav2vec2.` prefix and the weight-norm names are normalised;
pretraining-head tensors under `project_hid.`, `project_q.` and `quantizer.` are
discarded, and the remaining names must be exactly the encoder's. Tensor data is read as little-endian; on a
big-endian host it is converted, which copies it.

For the default encoder all three files are checked against recorded digests
(`PINNED_FILE_SHA256`). An encoder set with `SER_MEDIUM_MODEL_ID` has no recorded
digests; it is trusted by whoever configured it, and its three digests are
recorded like the default's.

The model envelope and the training report of a medium model record under
`encoder` in their provenance the repository, the commit the weights came from,
and the SHA-256 of these three files. The optional `.skops` classifier export
holds the fitted classifier only and does not carry this record. The prepared
plan records the same commit as `model_revision`. Inference refuses a model whose
recorded encoder (repository, commit or any of the three digests) is not the
encoder it loaded, in process and in the isolated worker:

> The medium model was trained with encoder revision '1a640f32…', but '13c621bf…' is loaded.

The one loading path is `load_verified_encoder(repo_id, revision, *, cache_dir=None, local_files_only=False)`
in `ser/_internal/repr/hf_xlsr.py`; it returns the model, its preprocessor, the
weights' commit and the file digests. With `local_files_only=True`, all three files
must already be in the cache. The analyser uses this option for every load.

### The medium encoder

The default medium encoder is
`facebook/wav2vec2-xls-r-300m@13c621bf60edceade45b15915ef17bfbe73e4979`, with
`model.safetensors` of 1,269,615,400 bytes and SHA-256
`683ca455157e8c9da75a67eb0c7737768f3db9f0876e3ca1fec53320babdfe6b`
(`PINNED_FILE_SHA256` in `ser/_internal/repr/hf_xlsr.py`, with the digests of
its `config.json`, `0bffa0d0…`, and `preprocessor_config.json`, `a2254a5b…`).

- **Where it comes from.** The repository's `main` branch (commit
  `1a640f32ac3e39899438a2931f9924c02f080a54`, last changed 2022-08-10) publishes
  only `pytorch_model.bin` (1,269,737,156 bytes, SHA-256
  `d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0`). Commit
  `13c621bf…` is the single commit of the repository's open pull request #36,
  "Adding `safetensors` variant of this model", on top of `1a640f32`. Its
  `config.json` and `preprocessor_config.json` are the same blobs as on `main`.
- **Who produced it.** The hub's automated safetensors conversion account, not
  the repository's publisher. The pull request was never merged. 33 such pull
  requests (#2 and #5 to #36, 2024-03-27 to 2025-02-20) each add a file with the
  same digest.
- **How it was checked.** On 2026-11-30 the publisher's `pytorch_model.bin` at
  `1a640f32` was downloaded into an isolated directory, its SHA-256 matched the
  hub's record, and it was read with the restricted tensor loader
  (`torch.load(weights_only=True)`). Both files hold the same 429 tensor names,
  all float32 with equal shapes, 317,390,592 parameters, and no tensor differs
  (`torch.equal`). The pickle was then deleted. The converted file holds exactly
  the publisher's weights; the commit and digest make every later load use
  those bytes.
- **If the hub drops the commit.** Loading fails with one line and nothing else
  is tried. Pin another of the conversion pull requests whose
  `model.safetensors` has the same digest: change the commit in
  `ser/profile_defs.yaml` and in `PINNED_FILE_SHA256`; the digests stay. If
  none remains, convert the publisher's `pytorch_model.bin` once as a documented
  trusted-input step, host the result where the project controls it, and pin its
  digest. Its bytes may differ from `683ca455…` while holding the same tensors.

Without the pin, the model library loaded the same weights from the pull
request's commit while the project recorded `1a640f32` as the revision, failed
offline even with the weights cached, and could ask a remote service to convert
the model.

### Medium training audio

Medium training, its readiness check and medium inference decode the file, cut
the segment at the native rate, and convert it with
`audio_utils.to_canonical_audio` to 16 kHz mono, as fast training and analysis
do ([ADR 0001](0001-utterance-analysis.md), D7). Media the primary decoder
cannot read and that are not WAV (for example AAC in M4A) are decoded through
the model library's audio loader with ffmpeg, GStreamer or Core Audio, whichever
is installed, keeping native channels and rate, then converted the same way; a
damaged WAV stays refused. The XLS-R encoder refuses any other rate. Medium audio is no longer peak-normalised; on one CREMA-D clip with
the real encoder this changed no embedding value by more than 1.13e-4 (largest
value 1.24), because the preprocessor standardises each chunk.

Medium embedding cache keys include the audio form `canonical-16k-mono`, and
the prepared-plan version is `ser-training-preparation-v3`, so nothing computed
from the earlier peak-normalised, native-rate audio is reused.

## Measurements

Not limits. Pinned weights on one 8-CPU machine, CPU float32, 2 threads,
ten generated 5 s clips at 48 kHz, each converted, encoded and pooled in 1 s
windows; two runs, load excluded:

| | Run 1 | Run 2 |
|---|---|---|
| Compute per second of audio, mean / p95 / max | 0.353 / 0.514 / 0.651 | 0.361 / 0.507 / 0.603 |
| First call | 0.651 | 0.603 |
| Peak resident memory | 2.36 GB | 2.36 GB |
| Resident memory after load | 0.83 GB | 0.83 GB |

Those runs loaded the weights through the model library's memory-mapped path.

Peak resident memory when the loader returns, fresh processes, CPU float32, two
CPUs, the default encoder from a warm cache, two runs each, machine load about
10 from other work:

| Loader | Load time | Peak at return | Peak after one 10 s clip |
|---|---|---|---|
| Model library, memory-mapped file (before this decision) | 7.8 s | 0.90 GiB | 2.08 to 2.11 GiB |
| Verified bytes, library decode (copy) | 12.7 to 16.5 s | 2.92 GiB | |
| Verified bytes, views over the buffer (chosen) | 10.6 to 12.3 s | 1.89 GiB | 2.12 GiB |

Importing the model library and touching its model classes takes 0.70 GiB, and
the encoder's weights are 1.18 GiB once in memory, so a loader that holds every
verified byte peaks at about 1.9 GiB. The memory-mapped loader's lower figure at
return comes from pages not yet read; it reaches the same level while encoding.
