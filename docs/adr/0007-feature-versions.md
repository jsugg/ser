# ADR 0007: Fast handcrafted feature versions

Status: Accepted.

## Decision

Each fast model uses the handcrafted feature version it was trained with.
Existing models keep version 1 and score as they did before this change in the
same environment. Version 1 still depends on the NumPy major version. Moving a
version 1 model between NumPy majors changed 39 of 791 held-out window labels
in the measured RAVDESS fit. Retrain to move to version 2.

New training writes a version 2 safe model. Spectral contrast uses the STFT
magnitude. Tonnetz uses a float64 harmonic signal for the constant-Q transform.
Mel and chroma use fixed-order filter-bank reductions, and MFCC uses the same
mel spectrogram. Extraction leaves the BLAS thread pool alone. Version 2
vectors agree within 1e-9 across the tested NumPy versions and BLAS thread
counts. This guarantee compares runs with the same versions of the other
audio dependencies.

Both versions have the same feature groups, order and dimensions. Version 2
requires 1,536 samples because harmonic filtering is unreliable
with fewer than four STFT frames. At the canonical rate that is 96 ms. The
analyser's default minimum is 0.3 s, or 4,800 canonical samples.

Use `ser models show MODEL.ser` and read `manifest.features.version`.
For a trusted pickle, the `vN` in its `model_revision` gives its version.
Older pickle envelopes without a versioned revision use version 1. Use
`ser models convert` and then `ser models show` to inspect the converted
version. Training reports record `data_controls.feature_version` and
`data_controls.feature_contract`. Older reports use the contract prefix.
Readers refuse unknown versions and cache keys include the version.

## Reason

Version 1 feeds a decibel spectrogram into a magnitude-based contrast
calculation. It produces rounding residue under NumPy 1 and zeros under NumPy
2. NumPy's scalar promotion also changes tonnetz. Changing the inputs under
existing weights reduced the measured RAVDESS model to chance on its held-out
split.

Freezing either historical output preserves a meaningless contrast group and
changes inputs for models trained with the other output. Dropping the group
changes the input width. NumPy 2 alone still leaves contrast at zero and
conflicts with the Intel macOS Torch extras on Python 3.12.
