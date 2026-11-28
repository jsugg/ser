"""Benchmark harness of ``docs/benchmark-protocol.md``; design in ADR 0003.

Internal: nothing here is public API. The package is importable without audio or model
dependencies; only ``preprocess`` imports the decoder and resampler, and only
``observe`` imports the analyser.
"""
