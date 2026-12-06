# ADR 0009: Offline ONNX Runtime encoder for medium

Status: Proposed.

## Decision

Add a CPU-only ONNX Runtime Dynamic Int8 encoder for medium, using the pinned
XLS-R 300M checkpoint from [ADR 0008](0008-encoder-weights.md). A data-only
`.ser` head selects the encoder it was fitted with. The ONNX graph is
provisioned separately as a local file. The `medium-onnx` extra and graph
together support offline, emotion-only medium inference.

## Measurements

C7-3 measured XLS-R 300M on `lex` with two CPU threads. RTF is wall time
divided by audio duration.

| Measurement | PyTorch FP32 | ONNX FP32 | ONNX Dynamic Int8 |
|---|---:|---:|---:|
| Encoder on disk | 1210.8 MiB | | 338.5 MiB |
| Cold encoder load | 12.94 s | | 1.26 s |
| Peak RSS | | 2.90 GiB | 0.676 GiB with clips up to 30 s |
| Peak RSS on 5 s clips | | | 0.536 GiB |
| RTF | | 0.554 | ~0.35 p50, 0.405 on 30 s clips |

Empty cells have no figure in the C7-3 summary. The Int8 run used 10 s chunks
and disabled the CPU memory arena and memory pattern. It loaded without
importing `torch` or `transformers`. ONNX FP32 missed both TheraPy limits,
1.0 GiB peak RSS and 0.50 RTF. Dynamic Int8 came in under both in the spike.
These are encoder measurements. The release check measures the complete
analyser and uses p95 latency and whole-process-tree RSS.

## Dependencies and execution

`ser[medium-onnx]` supplies CPU `onnxruntime` and NumPy, using the core NumPy
constraints. It has no dependency on `ser[medium]`, PyTorch, Transformers,
the ONNX exporter or transcription extras. `ser[medium]` supplies the
existing Torch path. Export is a separate developer operation.

Select the encoder from the validated head before probing optional dependencies
or doing any Torch setup. An ONNX head uses the data-only classifier loader.
The ONNX path uses `CPUExecutionProvider` and creates one session per loaded
analyser, inside the worker when using worker isolation.

| Option | Value |
|---|---|
| `intra_op_num_threads` | `max_threads` |
| `inter_op_num_threads` | `1` |
| `enable_cpu_mem_arena` | `False` |
| `enable_mem_pattern` | `False` |

Both isolation modes pass `AnalysisConfig.max_threads` to their ORT session.
Pass that cap separately from the worker-only thread setting in the load
request. Inline uses a session-local pool and leaves process-wide thread
settings alone. The analyser releases the session on close.

Decode and canonicalise audio as in ADR 0008. Feed consecutive chunks of at
most 160,000 samples (10 s at 16 kHz) to the encoder, including the final
partial chunk. Pad an input shorter than the convolutional minimum, using
the pinned preprocessing rules. Use the unpadded span for timestamps.
The ONNX adapter applies the pinned chunk normalisation in NumPy and returns
float32 hidden states in the existing `EncodedSequence` shape. Keep the
existing chunk-relative timestamp calculation and concatenate frames before
mean/std pooling. The head's window and stride still control pooling, including
windows that span a chunk join. The 10 s chunk layout is part of the fitted
feature contract.

## Encoder files and head provenance

Provision the graph at the local path supplied by `SER_MEDIUM_ONNX_PATH`,
or by default at `onnx/medium-xlsr-int8.onnx` under `SER_MODEL_CACHE_DIR`.
Make the path absolute when loading the analyser and send the path and
validated encoder spec to the worker. The loader uses no Hub lookup or
download and refuses a missing dependency, file or incompatible graph.
A failed load ends there.

Use the non-blocking regular-file open from ADR 0008. Open once, check the open
descriptor with `fstat` before allocating or reading, and check the exact
exported size. A symlink can resolve to a regular file. Refuse a non-regular
file or a short or growing read. Read the file once into an immutable byte
buffer and compute SHA-256 from those bytes. Compare it with the pin before
creating the session. Pass those same bytes to ORT and release the buffer when
session creation returns. Use a self-contained graph with embedded initialisers,
standard operators and no custom libraries. The exporter checks the final graph
for external tensor data before recording its pin.

For this backend, the project records the graph SHA-256 and byte length
alongside the source files' pins. The head must match that record. The loader
takes its expected graph digest from the pin, never from a sidecar next to the
local graph. As in [ADR 0004](0004-model-artifact-format.md), consumers can
authenticate the selected `.ser` with a whole-file digest obtained through a
trusted channel.

Keep `features.backend_id` as `hf_xlsr`, the pinned source repository and
commit in `features.model_id`, and the licence in `provenance.encoder`.
Add a medium-only `encoder_runtime` object to the v1 manifest and list it
exactly once in `required` for every ONNX head. It records:

| Key | Value |
|---|---|
| `kind` | `onnx-int8` |
| `onnx_sha256` | SHA-256 of the complete ONNX file |
| `onnx_size_bytes` | Exact size of that file in bytes |
| `source_sha256` | ADR 0008 digests by name for `model.safetensors`, `config.json` and `preprocessor_config.json` |
| `max_chunk_seconds` | `10` |

The graph digest selects one entry of the project's graph pins, which also
fix the opset and quantisation options. The head does not repeat them; the
training report records them.

Readers refuse a malformed or undeclared extension. Older readers refuse the
unknown required extension before scoring. Existing medium heads without it
select `torch-fp32` and use their existing loader. An ONNX path setting
only locates the declared graph. It cannot switch an FP32 head to Int8.
Fit a new head on embeddings from the verified Int8 graph with the same 10 s
chunking and refit any calibration using its dev embeddings. A conversion or
policy edit cannot mark FP32 weights as having been fitted on ONNX embeddings.

### Amendment: policy-aware pinned graphs

`PinnedOnnxGraph` carries a `layer_policy` (default `last`). Graphs exported
with a non-default `--layer-policy` are pinned per `(repo, revision, policy)`
and looked up with `pinned_onnx_graph`; the `last` pins and `.ser` models are
unchanged. The policy lives in the graph, so the digest selects it.

`export-record.json` is checked against the pin for the active
`SER_ENCODER_LAYER_POLICY`. A `last` record must not carry `layer_policy`;
any other policy must record exactly the pinned value, and a policy with no
pinned graph is refused. A `.ser` head may combine `encoder_runtime` with a
non-`last` `encoder_layer_policy`; both stay required extensions. At load, the
head's recorded policy decides which pinned graph is required. An explicit
`SER_ENCODER_LAYER_POLICY` that differs from the head's is refused; one that
agrees, or none, changes nothing and never admits an unpinned graph. A head
whose policy has no pinned graph, or whose digest or size differs from that
pin, is refused, and the loader verifies the graph against the pin, not the
head's record.

## Implementation plan

1. Add `scripts/export_medium_onnx.py --cache-dir DIR --out DIR`. Use the
   ADR 0008 verified loader with `local_files_only=True` and the default pinned
   checkpoint. In a separate export environment, put the model in CPU FP32
   evaluation mode and export the last hidden state with variable input and
   frame lengths. Use float32 input `input_values` of shape `[1, samples]` and
   output `last_hidden_state` of shape `[1, frames, 1024]`. Reproduce C7-3's
   opset and dynamic quantisation recipe, then lock the exporter versions
   and options. Check the final graph and its local CPU inference on short
   inputs and full chunks. Publish `medium-xlsr-int8.onnx` and a companion
   export record with source id and file digests, graph digest and size, and
   the exporter versions, opset and quantisation options. Stage both outputs
   in a sibling directory and rename it into place after validation. Pin the
   approved graph using that record. Re-exporting with a changed graph digest
   creates a new pairing.
2. Extend the reader and writer in `ser/_internal/models/artifact_safe.py`
   and carry the validated runtime spec in `BackendLoadRequest`. Keep
   `ser models show` able to inspect it offline and `ser models set-policy`
   able to preserve it. Add the encoder behind `encode_sequence` in
   `ser/_internal/analysis/medium.py` and reuse the NumPy head and pooling in
   inline and worker modes. Route emotion-only medium CLI inference through
   the same verified loader for ONNX heads. Refusals name the missing extra
   or the mismatched artifact. Add regression cases for existing heads,
   wrong and missing pins, non-regular files, changing files, invalid graph
   input or output, and unknown or missing required extensions. The exporter
   must refuse external tensor references, including those in subgraphs. A file-swap
   test must show that session creation receives the verified bytes.
3. Fit and calibrate the head on embeddings from the same adapter used in
   inference. Bind the graph digest, runtime kind and chunk cap to embedding
   cache keys and prepared-plan identity. Record the encoder spec in the
   head, training report and benchmark evidence. Check that an FP32 cache
   entry or plan cannot be reused for Int8. Exercise clips shorter than the
   convolutional minimum, at the chunk cap, and past it. Check frame width,
   timestamp coverage and window scores in inline and worker modes.
4. Extend the clean wheel install check from
   [ADR 0006](0006-core-install-and-extras.md) for `ser[medium-onnx]`. Run
   offline with a small checked ONNX graph and matching safe head. Assert
   that `torch` and `transformers` are absent from the environment and audit
   attempted imports in the caller and a real worker, including startup,
   inference and teardown. Check the `ser[medium-onnx]` install hint when ORT
   is missing. Cover the local graph refusal cases with network access blocked
   and assert that failures never try the Torch loader.

## Acceptance gates

- **C7-4.** Run the full [`bench-v1` protocol](../benchmark-protocol.md) on
  paired FP32 and Int8 medium heads fitted on the same pinned splits, using
  the same label set and scoring protocol. Run the leakage audit and archive
  both prediction sets and their model cards. Record UAR, macro-F1, per-class
  recall, ECE and failures with the protocol's paired intervals where
  applicable. Judge parity against the tolerances set by C7-4 before scoring.
  Keep the protocol's pinned fast comparator for the standard runs and
  compare the medium candidate archives on the same rows.
- **U7 and U8.** `perf.run --release-check` currently accepts only `fast`.
  Extend the harness and release record to select the verified medium head and
  bind its graph pin in the verdicts. Preserve the fast release checks.
  Run U7 and U8 for the candidate on two pinned physical cores on the
  designated release machine. U7 requires p95 RTF at most 0.50 at each of
  2, 5, 10 and 30 s and a first result within 20 s. U8 requires sampled
  whole-process-tree RSS at most 1,000,000,000 bytes, including load.
  Require clean-host verdicts for the same commit, head digest and graph
  digest. Report TheraPy's 1.0 GiB limit alongside the decimal U8 limit.
