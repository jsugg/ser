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
and parsed as JSON. Medium models and training reports record under `encoder` in
their provenance the repository, the commit the weights came from, and the
SHA-256 of these three files. The prepared plan records the same commit as
`model_revision`.

The one loading path is `load_verified_encoder(repo_id, revision, *, cache_dir=None)`
in `ser/_internal/repr/hf_xlsr.py`; it returns the model, its preprocessor, the
weights' commit and the file digests. With the hub offline it reads a populated
cache and opens no connection.

### The medium encoder

The default medium encoder is
`facebook/wav2vec2-xls-r-300m@13c621bf60edceade45b15915ef17bfbe73e4979`, with
`model.safetensors` of 1,269,615,400 bytes and SHA-256
`683ca455157e8c9da75a67eb0c7737768f3db9f0876e3ca1fec53320babdfe6b`
(`PINNED_WEIGHTS_SHA256` in `ser/_internal/repr/hf_xlsr.py`).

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
  `ser/profile_defs.yaml` and in `PINNED_WEIGHTS_SHA256`; the digest stays. If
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
do ([ADR 0001](0001-utterance-analysis.md), D7). The XLS-R encoder refuses any
other rate. Medium audio is no longer peak-normalised; on one CREMA-D clip with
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
Loading from the verified in-memory bytes, as this decision requires, peaked at
3.06 GB during load and 3.22 GB after encoding one 1 s clip. The encoder file
is 1.27 GB.
