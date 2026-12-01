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
from tests.suites.contract._safe_model import write_safe_model

pytestmark = pytest.mark.topology_contract

NOT_NEEDED_AT_START = ("sklearn", "torch", "transformers")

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
from ser.api import UtteranceAnalyzer

with UtteranceAnalyzer.load(profile="fast", model_path=sys.argv[1]):
    pass
"""


def test_the_worker_start_does_not_import_packages_it_does_not_need(
    repo_root: Path, tmp_path: Path
) -> None:
    recorder = tmp_path / "recorder"
    recorder.mkdir()
    (recorder / "sitecustomize.py").write_text(_RECORDER, encoding="utf-8")
    modules = tmp_path / "worker-modules.txt"
    model = write_safe_model(tmp_path / "model.ser").path
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(recorder), str(repo_root)]),
        "SER_TEST_WORKER_MODULES": str(modules),
    }

    completed = subprocess.run(
        [sys.executable, "-c", _START, str(model)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    loaded = {name.split(".")[0] for name in modules.read_text(encoding="utf-8").split()}
    assert "librosa" in loaded
    assert sorted(loaded.intersection(NOT_NEEDED_AT_START)) == []
