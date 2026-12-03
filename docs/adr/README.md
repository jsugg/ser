# Architecture Decisions

This directory is the stable index point for architecture-decision records in `ser`.

## Current state

The repository currently keeps its architecture guidance in these maintained documents:

- [`../architecture.md`](../architecture.md): entry point for architecture references
- [`../codebase-architecture.md`](../codebase-architecture.md): narrative codebase analysis
- [`../subsystem-dependency-map.md`](../subsystem-dependency-map.md): subsystem dependency directions and soft-boundary policy
- [`../refactor-hotspot-checks.md`](../refactor-hotspot-checks.md): hotspot inventory for careful refactors

## Records

- [ADR 0001: Utterance analysis interface](0001-utterance-analysis.md)
- [ADR 0002: Resumable batch analysis](0002-batch-analysis.md)
- [ADR 0003: Benchmark harness](0003-benchmark-harness.md)
- [ADR 0004: Data-only fast model artifacts](0004-model-artifact-format.md)
- [ADR 0006: Core install and extras](0006-core-install-and-extras.md)
- [ADR 0008: Encoder weights and medium training audio](0008-encoder-weights.md)
- [ADR 0009: Offline ONNX Runtime encoder for medium](0009-medium-onnx-runtime.md)

## How this directory should be used

When a future change materially alters architectural direction, add a numbered ADR Markdown file here and link it from this index. Until then, the documents above are the authoritative architecture references for contributors.
