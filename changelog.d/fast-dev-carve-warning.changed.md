- Training from a manifest that omits a `dev` split or leaves rows unassigned now logs a single
  warning per run across all profiles (`fast`, `medium`, `accurate`) reporting how many declared
  `train` clips (and speaker groups, when grouped) were moved into `dev` and how to avoid it by
  supplying an explicit `dev` split and assigning every manifest row. Benchmark harness
  documentation also covers bundle training manifests, `NUMBA_CACHE_DIR` warm-up, and
  selection-plan language entries.
