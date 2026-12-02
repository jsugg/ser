# ADR 0002: Resumable batch analysis

## Input and output

`ser analyze --manifest in.jsonl --out out.jsonl` reads UTF-8 JSON Lines. Each line
must be an object with a unique, opaque string `id` and a nonempty string `path`.
Relative paths are relative to the manifest's directory. Fields other than `id`,
`path` and `language` are ignored.
`--dir` instead selects direct `.wav` files (case-insensitive extension), sorted
by filename, using the full filename including extension as the ID. It follows
symlinked `.wav` files and skips symlink loops.

Each output line is `{"id": <input ID>, "record": <unchanged ser.utterance/v2 record>}`.
`--language {en,es,pt}` supplies a default hint for both manifest and directory inputs.
A manifest row can override it with a `language` of `"en"`, `"es"` or `"pt"`.
A null or omitted value uses the command-line hint if given, and other language values
invalidate the row.
On resume, `language_unproven` and `low_confidence` records must have the same
withheld language as the current hint, including null.
An `ok` record with a proven-language set ID requires a hint, and when work remains,
every `ok` row's hint must belong to the loaded model's set if it declares one.
Rows are written in input order. Missing, corrupt and other per-file analysis
failures get their normal analysis status and count as completed. Malformed input
rows and duplicate IDs cannot be mapped unambiguously to results: the entire input
list is validated before writing anything.

## Resume and publication

Resume from a checkpoint produced by this command. Existing output must be a
complete, newline-terminated prefix of the current input IDs in order. Those IDs
are done, regardless of record status. Resume with unchanged inputs and options.
Checkpoints must use the current record version; start a new output for older versions.
SER does not hash the audio or verify the source path for an existing ID. Use a
fresh output when files change or to retry a terminal status. If there is
unfinished work, the first record's model digest pins the
resume load; a completed output needs no model load.

If the command reports `The existing output was written with another language hint.`,
rerun with the hints originally used for those rows or choose a new `--out` path.
The refusal leaves the existing output unchanged.

For a finished output, SER skips model loading because no rows remain, so a hint outside the
model's proven set can pass the resume checks and leave the existing rows as they are.

On platforms with `fcntl`, SER acquires an exclusive, non-blocking `flock` on
`.<output name>.lock` in the output directory before reading the checkpoint or
loading the model. A competing writer exits 2 without writing output or loading
a model. The lock lasts through the run. The sidecar stays in place so future
writers lock the same file. Leave the sidecar in place while a writer may run.
SER opens it with `O_NOFOLLOW` and refuses a symlink with exit 2.
On platforms without `fcntl`, the caller must ensure
one writer per output. SER skips stale staging cleanup on those platforms.

Publish each chunk of up to 32 rows by writing the prior output plus new rows to
a staging file in the output directory. Its name is the literal prefix
`.<output name>.ser-batch-` followed by eight random characters from
`[a-z0-9_]` (ASCII lowercase letters, digits and underscore). SER flushes it with `fsync` and atomically
replaces the output. On POSIX a new output has mode `0600`, and a replacement
inherits the existing output's mode. A reader sees a complete snapshot, and
after SIGKILL at most one chunk is recomputed. At startup with the lock held,
SER removes only regular files whose entire name matches this output’s staging
name. It checks the directory entry without following symlinks and leaves
directories, symlinks, lock files and other outputs’ staging files in place.
SER reserves `.<output name>.lock` and the exact staging name form above for
every output, case-insensitively. Using either form as `--out` exits 2 before any files are written.
The durability guarantee covers process
crashes. Put the output in an existing directory separate from the input audio
directories. SER refuses an `--out` symlink.

Copying the prefix at every checkpoint makes total bytes written grow with the
square of the row count. A write-only probe used 32-row chunks and 1,134-byte
JSONL lines.

| Rows | Final size (MB) | Total written (MB) | Seconds |
| ---: | ---: | ---: | ---: |
| 1,000 | 1.1 | 19.1 | 0.33 |
| 5,000 | 5.7 | 450.1 | 3.46 |
| 20,000 | 22.7 | 7,098.8 | 46.80 |

Use at most 5,000 rows per manifest. Split larger jobs into separate manifests
with separate outputs.

## Execution and exit

One public `UtteranceAnalyzer` handles pending files sequentially. `--model`
overrides the configured model for the `fast` profile; `--allow-legacy-baseline`
is required for trusted legacy pickles. `--threads` sets the worker's native
thread cap (default 2). The worker keeps its lowered priority (nice 5) and its
analysis deadline (`max(10 s, 2 × audio duration)`); the caller is not reniced.

Exit 0 means every input has a committed row, regardless of row status. Exit 2
means invalid arguments, input, or existing output, a held output lock, or a
refused model (which writes one `ser: error: <reason>` line to stderr and leaves
stdout empty). Exit 1 means an operational failure such as I/O after path
validation or worker startup failure. Before loading a model, SER creates and removes a staging file to check
that the output directory is writable. It holds the lock during this check on
platforms with `fcntl`.

| Path condition | Exit |
| --- | --- |
| `--manifest` missing or other than a regular file | 2 |
| `--dir` missing or other than a directory | 2 |
| `--out` parent missing or other than a directory | 2 |
| Existing `--out` symlink or other than a regular file | 2 |
| Reserved lock or staging name as `--out`, or symlink at the lock path on a platform with `fcntl` | 2 |
| Output directory cannot be written | 1 |

An absent `--out` file is created on the first successful publish.
Diagnostics never include paths, IDs, exception text, or audio. `--progress`
reports count-only progress, which can include rows not yet committed.
`--summary` reports rows read, analysed this run, skipped, and status totals
across both groups. Both write to stderr, not stdout.

`--summary-out PATH` writes an atomic `ser.batch.summary/v1` JSON document after
the batch completes. It scans the complete JSONL output, including rows from a
resumed checkpoint. The summary contains model provenance, observed status counts,
successful label counts, confidence percentiles for `ok` rows, and total timing
percentiles for rows with timing. It omits IDs, paths, audio details and content.
Confidence and timing are `null` when no qualifying rows exist. The option requires
batch input (`--manifest` or `--dir`) and exits 2 otherwise.

An opted-in legacy pickle load emits a one-line deprecation notice on stderr.
Safe-format loads emit no legacy notice. The notice is a diagnostic of the
command, like its other `ser analyze:` lines, so a `FutureWarning` filter does
not silence it. Python's filters govern every other warning.
