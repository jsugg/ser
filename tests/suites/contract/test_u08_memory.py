"""U8: peak memory of the default model is at most 1.0 GB (decimal).

The limit is the plan's (section 2.3), not the implementation's target. Here the
worker of a stand-in with every feature group, the default feature set, is
measured after scoring a six-second clip, as a data-only model and as a legacy
pickle, and what the caller's memory grew by during that call is added to it.

That leaves out what the caller holds from ``load`` on, so a fresh process also
measures the whole tree from before the public ``load``: its own peak above its
resident memory just before ``load``, plus the lifetime peak of every descendant
alive after the six-second call (each started after that point). The release default
model on the machine class the project designates for release is a release check
(``release_pending``): the harness's own ``perf.run --release-check u8`` on the model the
release record names.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.suites.contract._release_checks import check_release_verdict
from tests.suites.contract._support import (
    WorkerWatch,
    clean_environment,
    observed_spawns,
    peak_and_current_rss_bytes,
    probe_lines,
    samples_of,
)
from tests.suites.contract.conftest import ContractModel, Served

from ser.api import UtteranceAnalyzer

PEAK_MEMORY_LIMIT_BYTES = 1_000_000_000


@pytest.mark.skipif(sys.platform != "linux", reason="checks the Linux ONNX worker startup")
def test_medium_worker_spawns_no_children_from_graph_load_until_first_result(
    generated_medium: ContractModel, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    graph = generated_medium.graph
    assert graph is not None
    watch = WorkerWatch(tmp_path / "tap", tmp_path / "probe", tmp_path / "cache")
    watch.cache_home.mkdir()
    monkeypatch.setenv("SER_CONTRACT_SPAWN_GRAPH", str(graph.path))
    with observed_spawns(watch, tmp_path), generated_medium.load() as analyzer:
        assert analyzer.analyze(samples_of(2.0), sample_rate_hz=16_000)["status"] == "ok"
        audit = probe_lines(watch.probe.read_text(), "AUDIT")
        assert any(line.endswith("ser.contract.graph_start") for line in audit)
        assert not [line for line in audit if "ser.contract.graph_child" in line]


_TREE_PEAK_FROM_LOAD = """
import json, os, sys
from pathlib import Path
import psutil
from ser.api import UtteranceAnalyzer
from tests.suites.contract._support import peak_and_current_rss_bytes, samples_of

Path("/proc/self/clear_refs").write_text("5")
_, before = peak_and_current_rss_bytes(os.getpid())
analyzer = UtteranceAnalyzer.load(
    profile=sys.argv[2], model_path=sys.argv[1], expected_sha256=sys.argv[3]
)
proven = analyzer.model_manifest.proven_languages
language = proven[0] if proven else None
status = analyzer.analyze(samples_of(6.0), sample_rate_hz=16_000, language=language)["status"]
descendants = {
    child.pid: peak_and_current_rss_bytes(child.pid)[0]
    for child in psutil.Process().children(recursive=True)
}
caller = peak_and_current_rss_bytes(os.getpid())[0] - before
analyzer.close()
print(json.dumps({"status": status, "caller": caller, "descendants": descendants}))
"""


def _caller_growth_while_scoring(analyzer: UtteranceAnalyzer) -> int:
    """How far this process's peak resident memory rose above its resident memory at
    the start of one six-second analysis (writing 5 to ``clear_refs`` resets the peak)."""
    Path("/proc/self/clear_refs").write_text("5")
    _, before = peak_and_current_rss_bytes(os.getpid())
    assert analyzer.analyze(samples_of(6.0), sample_rate_hz=16_000)["status"] == "ok"
    return peak_and_current_rss_bytes(os.getpid())[0] - before


@pytest.mark.skipif(sys.platform != "linux", reason="reads worker memory from Linux /proc")
def test_a_worker_of_every_feature_group_peaks_within_the_limit(served: Served) -> None:
    peaks: dict[str, tuple[int, int]] = {}
    for name, background in (("data-only", "default-features"), ("legacy", "legacy-default")):
        analyzer, pid = served.background(background)
        caller = _caller_growth_while_scoring(analyzer)
        peaks[name] = (peak_and_current_rss_bytes(pid)[0], caller)
    print(f"U8 (worker peak, caller growth) {peaks} (limit {PEAK_MEMORY_LIMIT_BYTES} B)")
    assert {
        name: sum(peak) for name, peak in peaks.items() if sum(peak) > PEAK_MEMORY_LIMIT_BYTES
    } == {}


@pytest.mark.skipif(sys.platform != "linux", reason="reads process memory from Linux /proc")
def test_the_process_tree_from_before_load_peaks_within_the_limit(
    request: pytest.FixtureRequest, contract_model: ContractModel
) -> None:
    model = contract_model
    if model.graph is None:
        # Fast peak memory includes all handcrafted feature groups.
        models = request.getfixturevalue("models")
        model = ContractModel(models.default_features)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _TREE_PEAK_FROM_LOAD,
            str(model.artifact.path),
            model.profile,
            model.artifact.sha256,
        ],
        env=model.environment(clean_environment()),
        cwd=Path(__file__).parents[3],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    measured = json.loads(result.stdout.splitlines()[-1])
    total = measured["caller"] + sum(measured["descendants"].values())
    print(f"U8 tree from before load {measured} = {total} B (limit {PEAK_MEMORY_LIMIT_BYTES} B)")
    assert measured["status"] in model.scored_statuses
    assert measured["descendants"], "no worker was measured"
    assert total <= PEAK_MEMORY_LIMIT_BYTES


@pytest.mark.release_pending
def test_the_release_default_model_peaks_within_one_gigabyte(
    request: pytest.FixtureRequest,
) -> None:
    verdict = check_release_verdict(request.config, "u8")
    print(
        f"U8 release model peak RSS per address space {verdict['measured']} bytes (limit {verdict['limit']})"
    )
