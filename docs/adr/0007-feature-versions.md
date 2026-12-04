# ADR 0007: Fast handcrafted feature versions

Status: Accepted.

## Decision

Each fast model uses the handcrafted feature version it was trained with.
Existing models keep their feature version and score as before in the same
environment. Version 1 still depends on the NumPy major version. Moving a
version 1 model between NumPy majors changed 39 of 791 held-out window labels
in the measured RAVDESS fit. Retrain to move to version 2.

In version 2, spectral contrast uses the STFT
magnitude. Mel and chroma use fixed-order filter-bank reductions. MFCC uses
the same mel spectrogram and performs decibel conversion and the DCT in
float64. Tonnetz uses float64 for harmonic separation and the constant-Q
transform and selects SoXR VHQ for double-precision resampling between
octaves. These steps avoid amplifying float32 rounding differences in the
math library. Extraction leaves the BLAS thread pool alone.

On a given platform, version 2 vectors agree within 1e-9 across the tested
NumPy versions and BLAS thread counts, with the other audio dependencies
held fixed. The version 2 reference test uses the same tolerance on all
platforms. Version 1 retains platform-specific rounding and its reference
vectors apply to the platforms that generated them. Its MFCC, chroma and mel
groups also pass through single-precision BLAS kernels chosen per CPU, so the
version 1 reference test compares those groups at single-precision rounding
(1e-6 relative, 1e-5 absolute) and tonnetz at 1e-6. Version 1 contrast is
rounding residue that differs between CPUs of one platform (zero on one,
2.86 on another for the same signal), so no reference is compared for it;
a separate test pins that version 1 computes contrast from the decibel
spectrogram, on every platform.

Across platforms, version 2 gives the same vectors for audio that is already
at the canonical 16 kHz: at most 3.6e-15 between Linux x86_64 and Intel macOS
in the reference signals. Audio at any other rate is first resampled to
16 kHz by a single-precision kernel whose rounding differs between those
platforms, by up to 8.9e-8 per sample in the measurement. MFCC and mel then
move by about 1e-5, and spectral contrast by 0.08 to 0.6 in its 6400-8000 Hz
band (for 8 kHz sources also in 3200-6400 Hz), because that band holds the
resampler's roll-off and its valley is rounding residue. With a fast model
trained on version 2, 60 held-out speech clips recorded at 48 kHz gave the
same status and the same top label on both platforms; per-label scores
differed by 5.9e-5 at the median and 2.9e-3 at most. Two Linux x86_64
machines with different CPU families agreed exactly on a resampled clip.
Version 3 changes four parts of extraction:

- Mix and resample the canonical waveform in float64 with SoXR VHQ.
- Compute the STFT magnitude and mel and chroma reductions in float64, and use
  the double-precision waveform for harmonic separation.
- Floor contrast magnitudes at 1e-5 times each frame's maximum before computing peaks and valleys.
- Compute the seventh contrast slot over 3300 Hz up to, but excluding, 3600 Hz.

Versions 1 and 2 use 6400–8000 Hz for that slot. Compare the seventh number
only within the same feature version. The 3200–6400 Hz contrast number
still differs between telephone-band (8 kHz) and wide-band audio in version 3
because the telephone-band source lacks the part of that band above 4 kHz.

Version 3 vectors agree within 1e-9 for the reference signals at 8, 16, 22.05,
44.1 and 48 kHz on Linux x86_64 and Intel macOS. The largest measured
difference was 2.3e-13. The fixture test and `--verify` use an absolute tolerance
of 1e-9 per group. Verification prints the largest difference for each group.
Writing the fixture requires the pinned platform and dependency set.

Training writes a version 3 safe model by default. Use
`ser --train --fast-feature-version 2` to train version 2. Specify the same version
when preparing and reusing a training plan. The opened artifact selects
canonical conversion and extraction for all scoring paths. Versions 1 and 2
keep their existing conversion and extraction byte for byte in the same environment.

All three versions share a 193-column layout with the five base feature groups
enabled. Versions 2 and 3 require 1,536 samples because harmonic filtering
is unreliable with fewer than four STFT frames. At the canonical rate that is 96 ms. The
analyser's default minimum is 0.3 s, or 4,800 canonical samples.

Use `ser models show MODEL.ser` and read `manifest.features.version`.
For a trusted pickle, the `vN` in its `model_revision` gives its version.
Older pickle envelopes without a versioned revision use version 1. Use
`ser models convert` and then `ser models show` to inspect the converted
version. Training reports record `data_controls.feature_version` and
`data_controls.feature_contract`. Older reports use the contract prefix.
Readers refuse unknown versions. Training feature cache keys include the version,
and version 3 keys also include the resampler distribution version.

2026-12-04: version 3 accepts `FeatureFlags(mfcc_stats=True)` in the settings
passed to `ser.api.train` when MFCCs are enabled. It appends the standard
deviation and the 10th and 90th percentiles of the first ten MFCCs in each
window. The full layout is 223 columns. Fresh training uses the base layout
by default. The artifact records the option in `features.enabled`, and the
feature contract and cache key carry `+mfcc_stats`. Prepared plans retain
their recorded layout when the option is omitted. An explicit setting must
match the plan. Earlier readers refuse an artifact with the option with
`Invalid safe model enabled features.`

2026-11-30: version 3 replaced version 2 as the training default. Over 25
speaker-disjoint splits of the RAVDESS and CREMA-D fast model, the mean clip
UAR difference (version 3 minus version 2) was -0.0003, with a 95% interval of
-0.007 to +0.007. Version 3 also removes the sample-rate marker in the seventh
contrast slot. Inference still takes the version from the model, so models
of every version keep scoring as before.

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
