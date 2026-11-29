# ADR 0007: Fast handcrafted feature versions

Status: Proposed.

## Decision

Each fast model uses the handcrafted feature version it was trained with.
Existing models use version 1, including older pickle envelopes without a
handcrafted revision. Version 1 preserves the original computation and its
dependence on the NumPy version. Retrain to use version 2.

New training uses version 2. Spectral contrast uses the STFT magnitude, as
librosa specifies. Tonnetz uses a float64 harmonic signal for the constant-Q
transform so scalar promotion gives the same results under NumPy 1 and 2.
Both versions have the same feature groups, order and dimensions. Version 2
requires at least 1,024 samples for tonnetz because harmonic filtering is
unreliable with fewer than three STFT frames. The single-file CLI uses the
same canonical audio and frame layout as training for version 2.

Use `ser models show MODEL.ser` and read `features.version`. In a training
report, read `data_controls.feature_version` or the version prefix of
`data_controls.feature_contract` (`handcrafted-v1-…` or `handcrafted-v2-…`). Conversion records the trusted pickle's feature version in
the safe manifest. Readers refuse unsupported feature versions. Feature cache
keys include the version.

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
