# SER benchmark report: toy-v1

- protocol: ser-bench-protocol version 1, document `04c1c6a9f1cfd5ed950a7b17839c8511daffac64ddf813d7d1cc305531d7e062`
- bundle manifest: `a86209a1bf1943d82952346bfbd28ab10edc93b02ffdd37fe009da8d80fbfc6e`
- split ledger: `ec120a9d63135996aaf48d7004f3fe11de24b64f7548441d181869fec9d7b66b`
- identity ledger: `c62907d207560e079bc1a1bb6d5255e5b658b7fa4d85a3827277b28bd52e17f2`
- code: commit `9505cacb7c710ed17125fcc6cb3669e8ddca6c8c`, clean tree yes, ser 0.0.0, numpy 2.2.6, python 3.12.11
- model: toy-model, artifact `cbb2fcd53d749ead041321dd13da7f27d74b1999efa168641e62985939abc7a9`, profile medium, label set toy-3-v1, public label set `toy-3-v1`, provenance declared, distribution private, card `caa8a7629525454cb13eb866f2c524326a474ca2d2ab9da2b707faaf2216606e`, inventory `97e0161ae2f6882b277069cb13bb14cf6135e639e2a2163b03e13ba499e66a33`
- comparator: toy-fast, artifact `d3e8c044f1a0c6f75ef6fad1ff13485bf092da2e87a45a8cec8c50871918b2c3`, profile fast, label set toy-3-v1, public label set `labels:c4fa0fca2d3f70f6225262f8f0670d7120454ca2dc4d9cc6e7d927ff704e7e1b`, provenance declared, distribution private, card `d7788613ae349401e09aa911c75f6ba6b30afd796d67e0669039fe027fc69a73`, inventory `—`
- replay manifest: `42737ab24d7f7bf4ca526dff3b977e7e410eef4dfba01dcffff5323d80722740`

## Configurations

| configuration | artifact | input rate | rates fed (Hz) | code revision | predictions | flags |
|---|---|---|---|---|---|---|
| model | `cbb2fcd53d749ead041321dd13da7f27d74b1999efa168641e62985939abc7a9` | 16k | 16000 | `9505cacb7c710ed17125fcc6cb3669e8ddca6c8c` | `64381127e2826714a42f938dfbad94db22a26988db16b3dfb271f73e19ea558b` | — |
| fast@16k | `d3e8c044f1a0c6f75ef6fad1ff13485bf092da2e87a45a8cec8c50871918b2c3` | 16k | 16000 | `9505cacb7c710ed17125fcc6cb3669e8ddca6c8c` | `0ac106364e92940998d9ffb0d9044424213f5a0d906284e2bd9b04064bed0273` | — |
| fast@native | `d3e8c044f1a0c6f75ef6fad1ff13485bf092da2e87a45a8cec8c50871918b2c3` | native | 16000 | `9505cacb7c710ed17125fcc6cb3669e8ddca6c8c` | `779a43c1aaa707162af7933c8438b71eaf3d5b76957961efd18882df8e9290b5` | — |

## Leakage audit

```text
ser-bench leakage-audit protocol=1 bundle=toy-v1
ledger_sha256=ec120a9d63135996aaf48d7004f3fe11de24b64f7548441d181869fec9d7b66b recomputed=ec120a9d63135996aaf48d7004f3fe11de24b64f7548441d181869fec9d7b66b match=true
identity_ledger_sha256=c62907d207560e079bc1a1bb6d5255e5b658b7fa4d85a3827277b28bd52e17f2 recomputed=c62907d207560e079bc1a1bb6d5255e5b658b7fa4d85a3827277b28bd52e17f2 match=true
manifest_rows=20 ledger_rows=20 missing_from_ledger=0 missing_from_manifest=0
rows=20 train=0 dev=0 test=20 excluded=0
shared_speakers train/dev=0 train/test=0 dev/test=0 unresolved_pairs=0
shared_audio train/dev=0 train/test=0 dev/test=0
duplicate_audio_scored=0
model_provenance=declared test_overlap_datasets=0
result=PASS
```

## Acceptance

- accepted: no
- selection plan: `—`
- comparator frozen: no
- label set is the reference set: no
- Portuguese own recordings: —, turns —

| language | UAR | chance | fast@16k UAR | ECE | failed rows | own turns | UAR ≥ 2·chance | UAR ≥ fast + 0.10 | ECE ≤ 0.10 | no failed rows | own ≥ 100 | model flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | — | — | — | — | — | — | no | no | no | no | no | — |
| es | — | — | — | — | — | — | no | no | no | no | no | — |

## Languages

### en

- required datasets: —
- chance: —
- flags: —

| result | UAR | UAR 95% CI | macro-F1 | macro-F1 95% CI | ECE | ECE 95% CI | rows | failed | coverage | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| model | — | — | — | — | — | — | — | — | — | — |
| fast@16k | — | — | — | — | — | — | — | — | — | — |
| fast@native | — | — | — | — | — | — | — | — | — | — |
| majority | — | — | — | — | — | — | — | — | — | — |

### es

- required datasets: —
- chance: —
- flags: —

| result | UAR | UAR 95% CI | macro-F1 | macro-F1 95% CI | ECE | ECE 95% CI | rows | failed | coverage | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| model | — | — | — | — | — | — | — | — | — | — |
| fast@16k | — | — | — | — | — | — | — | — | — | — |
| fast@native | — | — | — | — | — | — | — | — | — | — |
| majority | — | — | — | — | — | — | — | — | — | — |

## Datasets

### toy

- language und, role test_only, label set toy-3-v1
- resampling unit speaker_group, units 4, speakers 4
- reference labels: angry, happy, neutral
- reference labels without test rows: —
- flags: underpowered

| result | scored labels | UAR | UAR 95% CI | macro-F1 | macro-F1 95% CI | accuracy | ECE | ECE 95% CI | rows | failed | coverage | out-of-set mass | label not in model | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | angry, happy, neutral | 0.694444 | [0.623810, 0.791667] | 0.714646 | [0.634921, 0.797721] | 0.700000 | 0.052632 | [0.052632, 0.225000] | 20 | 1 | 0.950000 | 0.000000 | 0 | provenance_declared |
| fast@16k | angry, happy, neutral | 0.694444 | [0.623810, 0.791667] | 0.714646 | [0.634921, 0.797721] | 0.700000 | 0.052632 | [0.052632, 0.225000] | 20 | 1 | 0.950000 | 0.000000 | 0 | provenance_declared |
| fast@native | angry, happy, neutral | 0.694444 | [0.623810, 0.791667] | 0.714646 | [0.634921, 0.797721] | 0.700000 | 0.052632 | [0.052632, 0.225000] | 20 | 1 | 0.950000 | 0.000000 | 0 | provenance_declared |
| chance | angry, happy, neutral | 0.333333 | — | 0.331738 | — | 0.333333 | — | — | 20 | — | — | — | 0 | — |
| majority | angry, happy, neutral | 0.333333 | [0.333333, 0.333333] | 0.190476 | [0.190476, 0.190476] | 0.400000 | 0.600000 | [0.600000, 0.600000] | 20 | 0 | 1.000000 | 0.000000 | 0 | majority_from_test |

#### toy · model

| label | support | recall | precision | F1 |
|---|---|---|---|---|
| angry | 8 | 0.750000 | 0.750000 | 0.750000 |
| happy | 6 | 0.666667 | 0.666667 | 0.666667 |
| neutral | 6 | 0.666667 | 0.800000 | 0.727273 |

| true \ predicted | angry | happy | neutral | no_prediction |
|---|---|---|---|---|
| angry | 6 | 1 | 1 | 0 |
| happy | 1 | 4 | 0 | 1 |
| neutral | 1 | 1 | 4 | 0 |

| bin | range | count | accuracy | confidence |
|---|---|---|---|---|
| 1 | [0.000000, 0.100000) | 0 | — | — |
| 2 | [0.100000, 0.200000) | 0 | — | — |
| 3 | [0.200000, 0.300000) | 0 | — | — |
| 4 | [0.300000, 0.400000) | 0 | — | — |
| 5 | [0.400000, 0.500000) | 0 | — | — |
| 6 | [0.500000, 0.600000) | 3 | 0.333333 | 0.500000 |
| 7 | [0.600000, 0.700000) | 5 | 0.600000 | 0.600000 |
| 8 | [0.700000, 0.800000) | 0 | — | — |
| 9 | [0.800000, 0.900000) | 5 | 0.800000 | 0.800000 |
| 10 | [0.900000, 1.000000] | 6 | 1.000000 | 0.916667 |

#### toy · fast@16k

| label | support | recall | precision | F1 |
|---|---|---|---|---|
| angry | 8 | 0.750000 | 0.750000 | 0.750000 |
| happy | 6 | 0.666667 | 0.666667 | 0.666667 |
| neutral | 6 | 0.666667 | 0.800000 | 0.727273 |

| true \ predicted | angry | happy | neutral | no_prediction |
|---|---|---|---|---|
| angry | 6 | 1 | 1 | 0 |
| happy | 1 | 4 | 0 | 1 |
| neutral | 1 | 1 | 4 | 0 |

| bin | range | count | accuracy | confidence |
|---|---|---|---|---|
| 1 | [0.000000, 0.100000) | 0 | — | — |
| 2 | [0.100000, 0.200000) | 0 | — | — |
| 3 | [0.200000, 0.300000) | 0 | — | — |
| 4 | [0.300000, 0.400000) | 0 | — | — |
| 5 | [0.400000, 0.500000) | 0 | — | — |
| 6 | [0.500000, 0.600000) | 3 | 0.333333 | 0.500000 |
| 7 | [0.600000, 0.700000) | 5 | 0.600000 | 0.600000 |
| 8 | [0.700000, 0.800000) | 0 | — | — |
| 9 | [0.800000, 0.900000) | 5 | 0.800000 | 0.800000 |
| 10 | [0.900000, 1.000000] | 6 | 1.000000 | 0.916667 |

#### toy · fast@native

| label | support | recall | precision | F1 |
|---|---|---|---|---|
| angry | 8 | 0.750000 | 0.750000 | 0.750000 |
| happy | 6 | 0.666667 | 0.666667 | 0.666667 |
| neutral | 6 | 0.666667 | 0.800000 | 0.727273 |

| true \ predicted | angry | happy | neutral | no_prediction |
|---|---|---|---|---|
| angry | 6 | 1 | 1 | 0 |
| happy | 1 | 4 | 0 | 1 |
| neutral | 1 | 1 | 4 | 0 |

| bin | range | count | accuracy | confidence |
|---|---|---|---|---|
| 1 | [0.000000, 0.100000) | 0 | — | — |
| 2 | [0.100000, 0.200000) | 0 | — | — |
| 3 | [0.200000, 0.300000) | 0 | — | — |
| 4 | [0.300000, 0.400000) | 0 | — | — |
| 5 | [0.400000, 0.500000) | 0 | — | — |
| 6 | [0.500000, 0.600000) | 3 | 0.333333 | 0.500000 |
| 7 | [0.600000, 0.700000) | 5 | 0.600000 | 0.600000 |
| 8 | [0.700000, 0.800000) | 0 | — | — |
| 9 | [0.800000, 0.900000) | 5 | 0.800000 | 0.800000 |
| 10 | [0.900000, 1.000000] | 6 | 1.000000 | 0.916667 |

#### toy · chance

| label | support | recall | precision | F1 |
|---|---|---|---|---|
| angry | 8 | 0.333333 | 0.400000 | 0.363636 |
| happy | 6 | 0.333333 | 0.300000 | 0.315789 |
| neutral | 6 | 0.333333 | 0.300000 | 0.315789 |

#### toy · majority

| label | support | recall | precision | F1 |
|---|---|---|---|---|
| angry | 8 | 1.000000 | 0.400000 | 0.571429 |
| happy | 6 | 0.000000 | 0.000000 | 0.000000 |
| neutral | 6 | 0.000000 | 0.000000 | 0.000000 |

| true \ predicted | angry | happy | neutral | no_prediction |
|---|---|---|---|---|
| angry | 8 | 0 | 0 | 0 |
| happy | 6 | 0 | 0 | 0 |
| neutral | 6 | 0 | 0 | 0 |

| bin | range | count | accuracy | confidence |
|---|---|---|---|---|
| 1 | [0.000000, 0.100000) | 0 | — | — |
| 2 | [0.100000, 0.200000) | 0 | — | — |
| 3 | [0.200000, 0.300000) | 0 | — | — |
| 4 | [0.300000, 0.400000) | 0 | — | — |
| 5 | [0.400000, 0.500000) | 0 | — | — |
| 6 | [0.500000, 0.600000) | 0 | — | — |
| 7 | [0.600000, 0.700000) | 0 | — | — |
| 8 | [0.700000, 0.800000) | 0 | — | — |
| 9 | [0.800000, 0.900000) | 0 | — | — |
| 10 | [0.900000, 1.000000] | 20 | 0.400000 | 1.000000 |
