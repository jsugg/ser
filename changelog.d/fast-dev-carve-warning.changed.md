- Fast training from a two-split (`train`/`test`) manifest now logs a single warning per run
  reporting how many training clips and speaker groups were moved into a carved `dev` split
  (`manifest_split+dev`) and how to avoid it by supplying an explicit `dev` split. Benchmark
  harness documentation also covers bundle training manifests, `NUMBA_CACHE_DIR` warm-up, and
  selection-plan language entries.
