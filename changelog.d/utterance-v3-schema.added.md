- Add opt-in `ser.utterance/v3` analysis records (`AnalysisConfig(schema_version="ser.utterance/v3")`
  and `UtteranceAnalyzer.analyze_v3(...)`) with packaged JSON Schema (`ser/schemas/utterance.v3.schema.json`),
  continuous bounded `[-1.0, 1.0]` valence/arousal/dominance `dimensions` populated exclusively from
  standalone `vad_trunk` heads (coverage-weighted identically to `labels`), and natural-log `uncertainty`
  (`entropy`, `normalized_entropy`, `top2_margin`), while keeping default `ser.utterance/v2` records unchanged.
