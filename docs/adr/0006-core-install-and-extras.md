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

With `--reference`, the script instead analyses two stored clips in
`scripts/workflows/core_install_reference/` with the stored model and compares the
status, top label and label scores with those the locked Python 3.12 environment on
Linux x86_64 gives. The model is a handcrafted feature version 2 model
([ADR 0007](0007-feature-versions.md)), and the check refuses any other version.

- The 16 kHz clip needs no resampling and must match within 1e-9 on every platform.
  At 16 kHz, version 2 features agree within 3.6e-15 across the measured NumPy
  versions, BLAS thread counts, Linux x86_64 and Intel macOS, and an Intel Mac gave
  the same audio, features and scores to 1e-16.
- The 8 kHz clip goes through the single-precision resampler, whose rounding differs
  by platform: on an Intel Mac the resampled audio differed by up to 8.9e-8, MFCC and
  mel by about 1e-5, and spectral contrast by 0.08 to 0.6, almost all in the bands
  above the source's content that hold only the resampler's roll-off. It must match
  within 1e-9 on Linux x86_64. Elsewhere its status and top label must match and its
  largest per-label difference must stay under 0.1. The Intel Mac gave 9.4e-3, and
  random audio changes of up to 8.9e-8 moved its scores by up to 3.3e-2. The bound
  holds for this stand-in model and clip only and is not a product guarantee. It
  still catches losing the MFCC or contrast group (0.32 and 0.85), but not the chroma,
  mel or tonnetz group (0.02 to 0.035), which the 16 kHz clip catches.

On the generating machine the clean installs on Python 3.12 and 3.13, which resolve
NumPy 2, gave the locked scores exactly. Scores move about as much as the features:
the version 1 MFCC drift of 1.9e-6 between CI runners moves these scores by 6.5e-7,
which 1e-9 rejects. A failure within the exact comparisons asks for the reference to
be regenerated if the change is intended; a failure of the 8 kHz clip off Linux
x86_64 says the reference is still valid. The comparison is a required step of the
`core-install` job. The clips are stored rather than generated because generated
audio is not guaranteed to be bit-identical across NumPy versions and CPUs.
`scripts/workflows/generate_core_install_reference.py` regenerates the clips, the model
and the expected scores in the locked environment and writes their digests into the
check, which refuses any file that does not match; rerun it when the feature code or
`uv.lock` changes on purpose. Its `--verify` mode reproduces the files byte for byte
in the locked environment on the machine that generated them; on another CPU the
fitted weights can differ in their last bits. The job summary states whether the
comparison passed.
