# ADR 0004: Data-only model artifacts

## Decision

Use a single binary file with a fixed `SER-MODEL` magic, a big-endian
32-bit format version and manifest length, a UTF-8 JSON manifest, a UTF-8
JSON weights payload, and a 32-byte SHA-256 trailer. The trailer covers
every preceding byte, including the header and manifest. The manifest also
binds the weights payload by SHA-256. These hashes detect corruption, not
tampering by someone who can recompute them. This includes edits to the
declared feature version. Compare the entire file's SHA-256 against a digest
received through a trusted channel to verify the selected bytes.

The analyser reads this format by default. Only regular files up to 24 MiB are accepted.

The manifest records the model and label-set ids, ordered class labels, the
handcrafted feature set and version, dimension and training audio form,
and provenance: dataset identifiers, licence ids, classes and sources,
encoder licence or `none`, split ledger digest, SER version and creation
time. Fast and medium conversions without a provenance file leave the training audio form
null and the dataset list empty. The weights remain available for parity
checks. A conforming analysis model requires complete dataset licences,
canonical training audio and a feature subset that matches the weights.

The `fast` trainer fits a `Pipeline` with `StandardScaler` then
`MLPClassifier`. The converter also supports a bare `MLPClassifier`, which
the legacy loader accepted. The scaler stores its enabled transforms and
the fitted mean and scale it uses. The MLP stores ordered classes, layer
coefficients and intercepts, hidden activation and output activation.
Arrays are base64-encoded little-endian float32 or float64 bytes with an
explicit shape; their binary values and dtype survive conversion. No
training state, arbitrary import names, or executable objects are stored.

The trainer fits and scores its held-out windows with every native thread
pool limited to one thread. Matrix products in the fit sum in an order set by
the thread count, so without the limit the weights differed in the last bits
at 1, 2 and 4 threads, and on real data held-out predictions differed for up
to 23% of clips. With it, the same inputs and seed give the same file bytes
(apart from `provenance.created_at`, or including it when
`SER_MODEL_CREATED_AT` pins the timestamp) whatever the caller's thread
settings, on the same CPU and libraries. Another CPU or another build of the maths library can
still differ in the last bits. The training report records the limit as
`data_controls.fit_thread_limit`; the manifest has no field for it.

When `SER_MODEL_CREATED_AT` is unset or blank, training stamps the current UTC
time (`datetime.now(UTC).isoformat()`) as `provenance.created_at` (legacy
conversion preserves an explicit `created_at_utc` from the envelope when
present). When set, `SER_MODEL_CREATED_AT` must be a valid RFC 3339 / ISO-8601
UTC timestamp without surrounding whitespace or newlines
(`YYYY-MM-DDTHH:MM:SSZ` or `YYYY-MM-DDTHH:MM:SS+00:00` with optional fractional seconds, for example `2026-12-03T00:00:00Z`);
malformed values are refused with `ValueError` (and `ser --train` exits with
code 2 before startup preflight). Version 1 readers keep their existing
`datetime.fromisoformat` UTC offset check so earlier version 1 files continue
to load. Pinning `SER_MODEL_CREATED_AT` lets repeated deterministic fast,
medium and accurate trainings produce byte-identical `.ser` artifacts.

The limit applies to the whole process while the fit and the scoring run, not
to the training thread alone: other threads of a host process that use the
maths libraries during that time also run on one thread. The guarantee, and
the restoring of the caller's settings afterwards, hold only if nothing else
changes the thread settings meanwhile; two trainings overlapping in one
process, or a host that changes its own limits during a fit, can break both.

The reader validates framing, both digests, the schema, and tensor
dimensions before constructing an inference model. It uses NumPy and
SciPy for the same dense operations, in the same order and dtype as the
supported scikit-learn estimators, including the same tie-breaking. On the same stack the
converted model must reproduce labels and probabilities exactly on seeded
inputs. This is not a promise of bitwise identity across BLAS, hardware or
scikit-learn versions. A change to these operations must re-run the parity
tests.

Version 1 rejects unknown versions, including newer ones, and malformed
or inconsistent state. The manifest must include a `required` list. Readers reject
unknown entries. A manifest with `confidence_floor` (a number in `[0, 1]`) or
`proven_language_set` (an object with a nonempty, whitespace-free `id` and a
nonempty `languages` list of unique `en`, `es`, or `pt` codes) must list that key
in `required` exactly once. Required extensions must be present and valid; omit
undeclared extensions rather than setting them to null. An older reader refuses
files that declare capabilities it cannot apply.

## Probability calibration

A calibrated model lists `"calibration"` in `required` once. Its `calibration`
object has exactly these keys.

| Key | Value |
| --- | --- |
| `method` | `"temperature_scaling"` |
| `temperature` | Finite number greater than zero |
| `fitted_on` | `"dev"` |
| `n_samples` | Integer of at least 1 |
| `pre_ece`, `post_ece` | Finite numbers in `[0, 1]` |

Version 1 readers reject a mismatch between the object and its required entry.
Version 1 files without either continue to score with the original activation.
`ser models show` prints the object, and `ser models set-policy` preserves it.

Fast, medium, and accurate training calibrate by default. Set
`SER_FAST_CALIBRATE=false`, `SER_MEDIUM_CALIBRATE=false`, or
`SER_ACCURATE_CALIBRATE=false` to disable calibration for that profile.
An eligible dev split contains at least ten utterances and two classes, with
every dev label present in the fitted model. Training warns and skips calibration
when the dev split is ineligible. It uses only train rows to fit the classifier
and only dev utterances to fit temperature. Dataset licence records cover both
stages when calibration runs. The optional training-row inventory continues to
describe the classifier fit.

Fast calibration reuses dev feature rows and resolves frame spans from the
audio. Medium and accurate calibration pool the encoder's dev windows and
save their spans in prepared plans. Prepared training reuses the verified dev
payload. Medium and accurate skip calibration when replaying an older plan
without dev window spans.

Training searches temperatures in `[0.05, 50.0]` for minimum mean dev utterance
negative log-likelihood. For each temperature it divides the frame logits by
that temperature, applies logistic or softmax activation, then pools frame
probabilities by coverage as in ADR 0001. Fast and medium analysis use the
same sequence. The accurate runtime uses the scaled frame probabilities and
their confidences in its frame and segment predictions.
The artifact and training report record top-label expected calibration error
before and after scaling, using the benchmark's ten equal-width confidence bins.
The fit minimizes negative log-likelihood.

## Model identity

The reader verifies `label_set_id` as `labels:` followed by the SHA-256
of the sorted labels encoded as compact ASCII-escaped JSON.

The analyser's `model_id` is the publisher's name, not a content address.
A model written by `fast` training carries a `model_id` derived from its
feature layout, for example
`handcrafted-v2-16000hz-mfcc+chroma+mel+contrast+tonnetz`, so two such models
can share it. A converted model carries the revision its envelope declared,
or `fast-handcrafted` when it declared none. For every model, only
`model_sha256` identifies the file.
Its `model_sha256` hashes the entire file, including the trailer. The
explicit baseline opt-in retains ADR 0001's baseline identity and licence
rules. Pickle conversion is an explicit trusted-input operation; it
deserializes the legacy envelope. Safe inspection and loading read only data.
Use `ser models convert --trust-pickle --provenance FILE OLD.pkl NEW.ser` only with a
trusted legacy envelope, and `ser models show NEW.ser` to inspect it. Once the
arguments are parsed, `show`, `convert` and `set-policy` refuse invalid inputs
with exit code 2 and one line on stderr; successful conversion prints the trust
warning. An argument error also exits 2, with the parser's usage lines.

The provenance JSON contains `datasets` (an array of records with `name`,
`licence`, `licence_class` and `source`) and `training_audio` (an object
with `sample_rate_hz`, `channels` and `canonical_conversion`). It may also include
the two policy keys above; the converter adds their `required` entries. Conversion
without this file preserves weights for inspection. The legacy feature
dimension identifies the enabled handcrafted subset. Fast analysis uses
the ADR 0001 three-second frames and one-second stride. The manifest's
`features.version` selects the computation described in ADR 0007. The reader
accepts feature versions 1, 2 and 3 and rejects unknown feature versions. The
file format version is independent of the feature version.

Training writes no reading policy; its values are chosen afterwards from the
model's held-out results. `ser models set-policy --policy FILE MODEL.ser OUT.ser`
declares them on a finished safe model. The policy file holds only the two keys
above, at least one, with the same validation as conversion provenance. The
command reads the input once, verifies it, and builds the output from those
verified bytes. The weights payload is copied byte for byte, and `required` lists
the declared keys as conversion does. Every other manifest field is kept byte for
byte when the input manifest is in this writer's canonical encoding, which is
what training and conversion produce. Any other valid manifest is written in the
canonical encoding with every retained field equal as a parsed value, and the
command says on stderr that it re-encoded the manifest. An input that fails
verification, including one with an unknown `required` entry, is refused, and so
is any input without the safe magic; nothing is unpickled. An input that already
declares a policy is refused unless `--replace-policy` is given; the output then
declares exactly the file's policy.

The output's directory is opened once, and the look-up of an existing output, the
comparison of its device and inode with the input's, the staging file and the
publication all go through that directory descriptor. The identities are compared
again just before publication, so an output that is the input is refused however
its path was redirected. The copy is staged as `.OUT.set-policy-partial` beside
`OUT`, then linked into place, or renamed over an existing output only with
`--overwrite`; an output that appears in between is kept and the command refuses.
The staging file is removed on an error, SIGINT or SIGTERM. A kill can leave it;
it is safe to delete, and the next run for the same output deletes a file of
exactly that name. Both whole-file digests are printed; a changed policy changes
the digest, so a caller that pins one must take the new one. Every refusal,
including a path that cannot be resolved or inspected, exits with code 2 and one
line on stderr.

## Training rows

With `SER_TRAINING_INVENTORY_FILE=PATH`, fast, medium and accurate training record the SHA-256 of the inventory of the rows they fitted as
`provenance.training_rows_sha256` and write that inventory to `PATH`. The rows are the included `train` windows that
entered the fit, never a dropped window of a prepared plan; training refuses to publish when their count differs from
the fitted windows or when they name a sample outside the fitted train partition. The inventory holds one line per
distinct `sample_id`, in code-point order: the UTF-8 bytes of `json.dumps({"audio_sha256": None, "sample_id": ID,
"stage": "fit"}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))` followed by LF on every platform. That
is a `ser.bench.training-inventory/v1` file, which a model card can name to reach the `verified` level (ADR 0003,
decision 3). Without the variable, or with it blank, the key is absent and nothing else changes.
When `SER_TRAINING_INVENTORY_FILE` names a directory or an output path training also writes,
`ser --train` refuses before training with exit code 2 across `fast`, `medium`, `accurate` and `accurate-research`.

`PATH`, with its parent directory resolved, may not be the model file or the training report; training refuses a conflicting destination. The inventory is staged beside `PATH`, the model is published, and only then does the
inventory replace `PATH`. If publishing the model fails, the staged file is removed and an existing inventory at
`PATH` is left as it was.

The digest binds the model to the list of `sample_id`s fitted from its training manifest, and to nothing else.
Training does not read a benchmark bundle: a manifest row's audio file and segment are trusted to be what its
`sample_id` says. Making a manifest's audio and segment bounds match a bundle's rows is the job of whatever produces
the manifest from the bundle.

The key records what the model was fitted on, not how it reads audio, so it takes no `required` entry and the format
version stays 1. Every reader ignores `provenance` keys it does not read, so older readers load these files; a reader
that knows the key refuses a value that is not 64 lowercase hexadecimal characters. `ser models set-policy` keeps it.
`ModelProvenance.training_rows_sha256` reports it, `None` when the file has none.

## Dataset licence classes

Each dataset record has one class: `open`, `non-commercial`, `research-only`,
`academic-only` or `share-alike`. Fast training maps CREMA-D's catalogue policy
`share_alike` to the manifest class `share-alike` and records its licence as
`odbl-1.0`. Use the same pair in conversion provenance for CREMA-D.
[ODbL 1.0 licence text](https://opendatacommons.org/licenses/odbl/1-0/).

The manifest carries each dataset's class independently. A mix containing
`share-alike` and any of the other four classes records both classes on
their respective datasets. The format defines no overall class or precedence.
A caller's allow-list checks every dataset record.

Readers preserve historical records that declare CREMA-D as `open`. Older
readers refuse a manifest that declares `share-alike` because the class is
outside their known set. The class needs no `required` entry.

## Fast training and command-line migration

Fast training publishes `ser_model.ser` atomically in the configured model
directory. The manifest takes its feature subset from the extractor settings
and its split digest from the run's split ledger, including for prepared runs.
It records canonical mono 16 kHz audio after the training feature contract has
been checked. Since 2026-11-30 it writes feature version 3 unless
`--fast-feature-version 2` is given (ADR 0007). Dataset provenance comes from the utterances used for fitting,
with known catalogue records as defaults. Missing or conflicting licence
information stops publication. The encoder is `none`. Fast training emits
the safe artifact and training report. Accurate-research keeps its pickle and optional skops writers.

The old prediction command and release quality gate load safe artifacts with
the analyser's verification and fast backend. They use the scores from the
same canonical analysis pipeline. The old prediction command uses its existing
output schema and display. The quality gate uses the pooled utterance label.
Safe files are identified by their magic, and a
verified manifest must declare canonical audio and enabled features. A
configured or discovered safe model that fails verification is refused.
Legacy skops support keeps its existing trust checks.

## A named model

This rule holds for every profile and for the release quality gate. A model is
named when `SER_MODEL_FILE_NAME` is set, or when the configured file name
differs from the defaults: the built-in `ser_model.ser` and the profile's own
file name (for example `ser_model_medium_<model id>.pkl`). Setting the variable
to a default name makes that file a named model, which is then used or refused
like any other. An empty or blank value counts as unset, not as a name. A named
model is used or the command refuses with exit code 2; it never gives way to
another file, so a mistyped name cannot produce results from a different model.
The refusal gives the file name and the reason, never a directory the user did
not give or the file's content. The file is chosen once. With process
isolation the caller never unpickles a model: it reads and hashes a named file
and hands the worker its path and digest, and the worker loads exactly that
file. A model file is read once: its digest is compared before anything is
deserialized, and the object scored is made from those same bytes; the path is
not opened again. If the file is gone or its bytes changed in between, the
command refuses with its name. The reasons of the
medium and accurate profiles are [listed with them](#medium-accurate-and-accurate-research);
those of the fast profile are:

> mine.ser: The model file does not exist.

> mine.ser: The model file could not be read.

> mine.ser: The configured model does not use the safe model format.

> mine.ser: The safe model digest does not match.

That one stands for any verification failure, each with its own reason.

> mine.ser: This command scores only safe fast models trained on canonical 16 kHz audio. Retrain with `ser --train` to replace this one.

> mine.pkl: Legacy fast pickle models load only with --allow-legacy-baseline or SER_ALLOW_LEGACY_BASELINE=true. Retrain with `ser --train` to move to the safe model format.

A named file that is not in the safe format and is not a `.ser` goes to the
legacy path, which then loads only that file, as skops when it is a `.skops`
file (with skops's trust checks) and as a pickle otherwise. A `.ser` file is
never unpickled. Under the opt-in, a named pickle that cannot be loaded is refused
the same way:

> mine.pkl: The legacy pickle could not be unpickled.

> mine.pkl: The legacy pickle does not hold a fast model artifact.

With no name, the command uses `ser_model.ser` by its exact name. If it fails
verification, the command refuses with its name and reason, as for a named
model (for example `ser_model.ser: The safe model digest does not match.`). A
verified safe model there that this command cannot score (training audio not
canonical, or unknown) gives way, so it never hides a scorable safe model or a
pickle that works with the opt-in. If it is absent or gives way, a single
scorable other `ser_model*.ser` file in the models directory is used, and a
warning naming it reaches stderr inline, with the profile pipeline and process
isolation, and at `--log-level WARNING`:

> Using the discovered safe fast model ser_model_new.ser; set SER_MODEL_FILE_NAME to choose another.

When `ser_model.ser` gave way, the warning also says why:

> Using the discovered safe fast model ser_model_new.ser; set SER_MODEL_FILE_NAME to choose another. ser_model.ser was not used: This command scores only safe fast models trained on canonical 16 kHz audio. Retrain with `ser --train` to replace this one.

When it gives way to a legacy pickle under the opt-in, the warning names the
pickle in the same way:

> Using the discovered legacy model ser_model.pkl; set SER_MODEL_FILE_NAME to choose another. ser_model.ser was not used: This command scores only safe fast models trained on canonical 16 kHz audio. Retrain with `ser --train` to replace this one.

A file that changed between its choice and the worker's load is refused:

> ser_model.ser: The model file changed after it was selected.

The other candidates are never ranked by name or age, so a backup, a partial
file or a file from another run is never chosen over another. With several
scorable candidates, or any that fails verification, the command refuses with
exit code 2 and lists them by file name:

> Several safe fast models could be used: ser_model_a.ser, ser_model_b.ser. Set SER_MODEL_FILE_NAME to the file name of the one to use.

> These safe fast models cannot be verified: ser_model_partial.ser (REASON). Set SER_MODEL_FILE_NAME to the file name of the one to use: ser_model_good.ser.

With no scorable candidate the second message ends "Replace or remove them, or
retrain with `ser --train`." When nothing else is usable, a skipped safe model
gives:

> This command scores only safe fast models trained on canonical 16 kHz audio. Retrain with `ser --train` to replace this one.

and a models directory with no model file gives:

> Model not found. Train it first with `ser --train`.

On upgrade, an existing `ser_model.pkl` stays in place and is still found by
discovery. A fast pickle is refused before it is opened, in default and
isolated mode, with exit code 2:

> Legacy fast pickle models load only with --allow-legacy-baseline or SER_ALLOW_LEGACY_BASELINE=true. Retrain with `ser --train` to move to the safe model format.

The flag and the environment variable resolve into
`ModelsConfig.allow_legacy_baseline`. The setting governs legacy fast models
on `ser --file`, `infer` and the release quality gate; `UtteranceAnalyzer.load`
takes its own `allow_legacy_baseline` argument. It is part of the public
config snapshot so callers and isolated workers carry the same choice. The
opt-in emits the analyser's path-free warning once per load.

Each instruction leads to a working state. A historical fast pickle, trained
on native-rate features, is scored with those features under the opt-in, as
before. The refusal does not advise conversion: conversion cannot make such a
model canonical, and the command would skip the result. Retraining is what
moves it to the safe format. A fast pickle that records a feature contract was
trained on canonical audio; under the opt-in the command asks for conversion
with matching provenance:

The advice names a destination that works when followed, checked when the
message is printed. With the default setting and no `ser_model.ser`:

> This fast pickle records a feature contract. Convert it with matching training provenance into the models directory: `ser models convert --trust-pickle --provenance FILE OLD.pkl ser_model.ser`.

The converted file is then configured and scored. Conversion refuses an
existing destination, and a custom file name keeps selecting the pickle, so
otherwise the advice names the first free `converted.ser`, `converted-2.ser`,
... and selects it:

> This fast pickle records a feature contract. Convert it with matching training provenance into the models directory: `ser models convert --trust-pickle --provenance FILE OLD.pkl converted.ser`, then set SER_MODEL_FILE_NAME=converted.ser.

When the models directory cannot be written, the advice points elsewhere; an
absolute `SER_MODEL_FILE_NAME` selects a file outside the models directory:

> This fast pickle records a feature contract. The models directory cannot be written: convert it with matching training provenance into a writable directory you choose, `ser models convert --trust-pickle --provenance FILE OLD.pkl DIR/converted.ser`, then set SER_MODEL_FILE_NAME to the full path of DIR/converted.ser.

## Medium, accurate and accurate-research

Medium and accurate training publish the fitted scaler and MLP in the v1 envelope. Each
profile-specific default file ends in `.ser`. The `features` object records
`backend_id` (`hf_xlsr` for medium, `hf_whisper` for accurate), the encoder `model_id` as a repository and full
40-character lowercase hexadecimal commit separated by `@`, `mean_std` pooling,
the window size and stride in seconds, the pooled `expected_feature_dim`, and
training audio. Both window lengths must be finite and span at least one sample at
16 kHz. The stride cannot exceed the window size. The pooled width must match the first weight matrix and be
twice the encoder output width. The file contains only the head weights. The
analyser loads the pinned encoder from its verified local cache.

The encoder licence record, fitted datasets, split ledger digest and optional
training inventory digest are in `provenance`. The same reading-policy keys
and `ser models` commands apply to all three production profiles. Conversion requires a pinned
encoder in the legacy metadata. For accurate conversion, supply canonical 16 kHz mono training audio and dataset licences
in the provenance JSON. For an encoder outside the profile catalogue,
supply its licence record as `encoder` in the conversion provenance JSON.
Readers that predate a profile refuse its head.

After `ser --train --profile medium`, `ser --file FILE --profile medium` loads
the safe head by its profile-specific filename in both inline and worker modes.
The release gate accepts the same file with `--medium-model-file-name`.
Both use the pinned encoder and the head's recorded pooling window and stride.
Without a safe default, medium prediction still discovers historical model files.
Accurate prediction also discovers its profile-specific safe head.

A named model follows [the rule above](#a-named-model). Besides a missing,
unreadable or changed file, prediction refuses a safe model from another
profile, a safe model with invalid provenance, a legacy file that does not unpickle, when the pickle is not a current model envelope (an older
bare estimator, or an unsupported artifact version), when it was trained for
another profile or encoder, and when its feature vector size differs from
what the encoder gives:

> mine.ser: The model does not match the requested profile.

> mine.pkl: The pickle could not be unpickled.

> mine.pkl: The pickle does not hold a model artifact for the medium profile.

> mine.pkl: No compatible model artifact is available for backend_id='hf_xlsr', profile='medium', backend_model_id='facebook/wav2vec2-xls-r-300m'. Train/select a matching artifact and retry.

> mine.pkl: Feature vector size mismatch for medium-profile model. Expected 20, got 16.

A named `.skops` file is opened as skops, with its trust checks, never as a
pickle. Legacy discovery tries the profile's default skops
file and pickle, then other `ser_model*.skops` and `ser_model*.pkl` files,
the first that loads and matches the profile and encoder. Telling which
pickle matches needs its metadata, so with process isolation this discovery
runs in the worker, once: the worker sends the chosen file's name and digest
with its setup message, before it scores, and scores with the model it found.
A file other than the profile's default is named on stderr at WARNING level,
inline and with process isolation:

> Using the discovered medium model ser_model_backup.pkl; set SER_MODEL_FILE_NAME to choose another.

The release quality gate's `--medium-model-file-name` always names its model.

## Decoupled residual heads and standalone VAD trunks

An artifact may replace the default sequential MLP head with a ResNet-style LayerNorm+GELU
categorical head (`"head_architecture": "res_ln_gelu"`), and/or attach an independent
LayerNorm+GELU continuous VAD trunk (`"vad_trunk": "ln_gelu_tanh"`). Both extensions are
omitted from default MLP artifacts (leaving their bytes unchanged). When present, each key
must be listed in `required` once and match its corresponding payload block (`residual_head`
or `vad_trunk`), so older readers fail closed instead of misinterpreting the weights. A
standalone `vad_trunk` applies a final `tanh` activation returning values bounded in `[-1, 1]`,
whereas the legacy shared-trunk `vad_head` is an unbounded linear projection; the two are
mutually exclusive.

## Alternatives

- **NPZ plus JSON:** NumPy can read arrays with `allow_pickle=False`, but
  NPZ introduces ZIP headers, member and decompression validation, and an
  extra manifest pairing convention. A fixed frame fits this small model
  without compression or external files.
- **ONNX:** Adds exporter and inference dependencies to the core and uses
  a different numerical engine. The export path does not give the same
  bitwise parity guarantee.
- **Skops:** Keeps scikit-learn's object graph and a type-trust interface,
  needs an extra dependency, and does not by itself define SER's manifest
  and licence verification rules.

## U13 verification

`ser models show` prints verified manifest and licence records without
printing or executing weights. The caller applies its own allow-list to
the inspected manifest before it loads a model, passing the inspected
whole-file digest to prevent a file substitution (ADR 0001). A consumer
adapter must reject a disallowed licence class; SER validates the record
but does not decide which classes an application is allowed to use.
