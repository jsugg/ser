"""What the analysis worker imports before it reports ready, for a data-only fast model.

The worker reaches ready and serves its first call without the packages below; each would
add one to three seconds to every start (``perf/cold_start.py`` times the start).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.topology_contract

NOT_NEEDED_AT_START = ("librosa.decompose", "librosa.effects", "sklearn", "torch", "transformers")
UNUSED_KERNELS = (
    "audio._zc_wrapper",
    "utils.__peak_pick",
    "utils._cabs2",
    "utils._localmax",
    "utils._localmin",
)

_RECORDER = """
import os
import sys

if "--multiprocessing-fork" in sys.orig_argv:
    from multiprocessing import connection

    _send = connection.Connection.send

    def _recording_send(self, obj):
        if getattr(obj, "kind", None) == "ready":
            with open(os.environ["SER_TEST_WORKER_MODULES"], "w", encoding="utf-8") as sink:
                sink.write("\\n".join(sorted(sys.modules)))
        return _send(self, obj)

    connection.Connection.send = _recording_send
"""

_START = """
import sys

import numpy as np

from ser.api import UtteranceAnalyzer

with UtteranceAnalyzer.load(profile="fast", model_path=sys.argv[1]) as analyzer:
    result = analyzer.analyze(np.full(8000, 0.25, dtype=np.float32), sample_rate_hz=16000)
    assert result["status"] == "ok", result["status"]
"""


def test_the_worker_start_does_not_import_packages_it_does_not_need(
    repo_root: Path, tmp_path: Path
) -> None:
    recorder = tmp_path / "recorder"
    recorder.mkdir()
    (recorder / "sitecustomize.py").write_text(_RECORDER, encoding="utf-8")
    modules = tmp_path / "worker-modules.txt"
    cache = tmp_path.resolve() / "numba"
    model = repo_root / "scripts/workflows/core_install_reference/model.ser"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(recorder), str(repo_root)]),
        "SER_TEST_WORKER_MODULES": str(modules),
        "NUMBA_CACHE_DIR": str(cache),
    }

    completed = subprocess.run(
        [sys.executable, "-c", _START, str(model)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    loaded = set(modules.read_text(encoding="utf-8").split())
    assert "librosa" in loaded
    unexpected = loaded.intersection(NOT_NEEDED_AT_START)
    if hasattr(os, "getuid"):
        indices = {path.name.removeprefix("guf-").split("-")[0] for path in cache.rglob("*.nbi")}
        assert "pitch._pi_wrapper" in indices
        unexpected.update(indices.intersection(UNUSED_KERNELS))
    assert sorted(unexpected) == []
