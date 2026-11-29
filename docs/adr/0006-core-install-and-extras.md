# ADR 0006: Core install and extras

Status: Accepted (D15).

The base package installs the CPU-only `fast` emotion workflow, including the
utterance analyser and batch CLI. It does not install PyTorch or speech-to-text.
`transcript` installs the transcription stack, `medium` adds the Torch and
Transformers emotion backends, and `full` includes both plus the research backend
and corpus tooling.
`all` aliases `full`; `dev` adds development tools to `all`.
The shared fast CLI and training-readiness path still uses `psutil`.

Extras can only add dependencies. The first tagged release will be `v1.1.0`
with the core as the default install. Existing transcription calls still request
transcripts by default and fail with an install hint if the extra is absent.
For emotion-only inference, pass `--no-transcript` or
`include_transcript=False`.

The core trains and reads data-only fast models. Legacy fast pickle loads through
the prediction workflow require `ModelsConfig.allow_legacy_baseline`, which
the CLI resolves from `--allow-legacy-baseline` or `SER_ALLOW_LEGACY_BASELINE`.
The `ser.api` exports are unchanged.

The Intel macOS constraints remain: the Torch-based paths use the Intel Torch
pin and NumPy 1 on Python 3.12. On Intel Python 3.13, use the `fast` emotion
profile and, if needed, the faster-whisper transcription backend.

## CI check

`scripts/workflows/check_core_install.sh` builds the wheel with the requested
interpreter and installs it into a fresh environment on that interpreter, with its
core dependencies resolved from the package index, not from `uv.lock`, which pins
older NumPy and Numba than a consumer gets. It never downloads an interpreter: a
version that is not installed fails the check. It writes a data-only stand-in
model and a generated clip, analyses the clip twice in an inline and in a worker
analyser, and runs `ser doctor`. An import audit loaded at start-up by every
process of the environment records import statements and `importlib.import_module`
calls; the check fails if any process, the analysis worker included, tried to import
torch, transformers or a speech-to-text module, or if no analysis worker started.
The `medium` profile and `ser doctor` must name `ser[medium]` and `ser[transcript]`.
It prints the resolved NumPy, Numba, SciPy and scikit-learn versions. The
`core-install` job runs it on Python 3.12 and 3.13, with the interpreter that
setup-python installed, as part of `required-ci`.

With `--reference`, the script instead analyses the stored clip in
`scripts/workflows/core_install_reference/` with the stored model and requires the
status, top label and label scores (within 1e-6) that the locked Python 3.12
environment gives. The comparison is allowed to fail until the open defect on
features that change with the NumPy version is fixed; the allowance is removed in the
change that fixes it, which also regenerates the expectation. The clip is stored
rather than generated because generated audio is not guaranteed to be bit-identical
across NumPy versions and CPUs. `scripts/workflows/generate_core_install_reference.py`
regenerates the clip, the model and the expected scores in the locked environment,
with one thread per native thread pool so that the result does not depend on the
machine, and writes their digests into the check, which refuses any file that does
not match; rerun it when the feature code or `uv.lock` changes on purpose. The job
summary states whether the comparison passed.
