# ADR 0010: Stateful `ser.stream/v1` Incremental Utterance Analysis

## Context

`UtteranceAnalyzer` (ADR 0001) scores an utterance only after the full turn audio is available.
Live conversational hosts such as `TheraPy` receive incremental 20–100 ms PCM frames during
speech and require sub-100 ms turn-boundary availability plus low-latency incremental emotional
signals without sacrificing CPU or memory budgets.

## Decision

Introduce an opt-in, load-once `StreamingAnalyzer` and multiplexed `StreamSession` API backed by
digest-pinned O(1) stateful `chunk_causal_0ms` ONNX graphs (`frontend.onnx` + `step_dyn_int8.onnx`),
emitting `ser.stream/v1` events whose terminal event embeds an unmodified `ser.utterance/v3` record.

### Core Contract Invariants

1. **Artifact & runtime isolation:**
   - Streaming `.ser` artifacts declare `encoder_runtime.kind == "onnx-stream-int8"` pinning
     `frontend_onnx_sha256`, `frontend_onnx_size_bytes`, `step_onnx_sha256`,
     `step_onnx_size_bytes`, `source_sha256`, `layer`, `chunk_frames`, and `left_frames`.
   - `UtteranceAnalyzer` refuses `onnx-stream-int8` artifacts fail-closed; `StreamingAnalyzer`
     refuses batch (`onnx-int8` or absent) artifacts fail-closed.
   - `StreamingAnalyzer.load` accepts `expected_sha256` on the `.ser` file (single-hash root of
     trust covering both ONNX graphs via single-read private staging) and routes all ORT imports
     through `import_onnxruntime` (`ORT_DISABLE_TELEMETRY=1`, CPU-only, `max_threads` intra-op,
     `1` inter-op).
2. **Multiplexed O(1) concurrency & lifecycle:**
   - One `StreamingAnalyzer` serves up to `StreamConfig.max_concurrent_streams` concurrent
     `StreamSession` instances (exceeding capacity raises `StreamCapacityError`).
   - Opening/closing sessions is thread-safe on `StreamingAnalyzer`; each `StreamSession` is
     single-threaded and holds its own O(1) KV cache, positional conv buffer, causal norm filter,
     and parallel Welford running statistics.
   - `cancel()` / `close()` drops state immediately without running the classifier head and frees
     the concurrency slot. `finalize(reset=False)` transitions to finalized state where further
     `push_pcm`/`finalize` raises `StreamClosedError` until `reset()` zeroes all state;
     `finalize(reset=True)` resets immediately for next-turn reuse.
3. **Chunk-size invariance & input safety:**
   - `push_pcm(samples, sample_rate_hz=16_000)` requires finite 1D `float32` 16 kHz PCM
     (`AnalysisUsageError` otherwise) and synchronously copies incoming frames so callers can
     reuse buffers immediately.
   - Identical 16 kHz audio fed in 20 ms, 100 ms, 320 ms, or arbitrary irregular chunks yields
     identical hop sequences and `StreamFinalEvent.record` within `1e-6`.
   - Exceeding `max_duration_s` stops ORT execution immediately, emits a `status="too_long"`
     partial on the breaching `push_pcm`, refuses subsequent pushes with `StreamClosedError`,
     and produces a terminal `status="too_long"` verdict-null record on `finalize()` with frozen
     `elapsed_s`. Empty or `< min_duration_s` turns yield `status="too_short"` (on both partials
     and `finalize()`); all-silent turns yield `status="silent"`. Any mid-turn hop exception or
     invalid hop score marks the session failed so subsequent pushes raise `StreamClosedError`
     and `finalize()` emits `status="model_error"` (never `status="ok"` with corrupted/gapped
     state) until `reset()`. Dropped unclosed sessions release their concurrency slot on GC via
     `weakref.finalize`.
4. **Event schema (`ser/schemas/stream.v1.schema.json`):**
   - `oneOf` discriminates `StreamPartialEvent` (`kind: "partial"`, `is_final: false`) and
     `StreamFinalEvent` (`kind: "final"`, `is_final: true`).
   - `StreamFinalEvent.record` is an unmodified `ser.utterance/v3` record.
   - On `status == "low_confidence"` (proven language, valid duration, active speech), categorical
     `labels`, `top_label`, `confidence`, and `uncertainty` (and `frames` on final `v3` records) are
     `null`, while decoupled continuous `dimensions` (and `ema_dimensions` on partials) are emitted
     when available so continuous VAD is not discarded by the categorical confidence floor. On
     `"language_unproven"` and all failure statuses, `dimensions` and `ema_dimensions` are also
     `null`. `unaccepted_model_output` appears strictly on `"low_confidence"` and
     `"language_unproven"`.
   - `ema_dimensions` is `null` until the first `"ok"` or `"low_confidence"` hop with bounded
     `vad_trunk` dimensions, updates via `alpha * dim_t + (1 - alpha) * ema_{t-1}` on those hops,
     preserves its internal accumulator across `"language_unproven"` / failure hops (while emitting
     `null`), and resets
     to `None` on `reset()`.
