"""U7: the release run's environment holds bytecode for every installed module the worker starts with.

The worker never writes bytecode (ADR 0001, D14), so an environment installed without it
(``uv sync`` without ``--compile-bytecode``) compiles every installed module from source on
each start: measured once on an 8-core Linux machine, 5.7 s instead of 2.9 s with a prepared
compile cache. The release numbers would then depend on how the environment was made.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest
from tests.suites.contract._release_gate import in_release_gate
from tests.suites.contract._safe_model import write_safe_model

_RECORDER = """
import os
import sys

if "--multiprocessing-fork" in sys.orig_argv:
    from multiprocessing import connection

    _send = connection.Connection.send

    def _recording_send(self, obj):
        if getattr(obj, "kind", None) == "ready":
            files = (getattr(module, "__file__", None) for module in list(sys.modules.values()))
            with open(os.environ["SER_TEST_WORKER_FILES"], "w", encoding="utf-8") as sink:
                sink.write("\\n".join(sorted({f for f in files if isinstance(f, str)})))
        return _send(self, obj)

    connection.Connection.send = _recording_send
"""

_START = """
import sys
from ser.api import UtteranceAnalyzer

with UtteranceAnalyzer.load(profile="fast", model_path=sys.argv[1]):
    pass
"""


def _without_current_bytecode(source: Path) -> bool:
    """Whether the interpreter would have to compile ``source`` instead of reading its cache."""
    try:
        header = Path(importlib.util.cache_from_source(str(source))).read_bytes()[:16]
    except OSError:
        return True
    if len(header) < 16 or header[:4] != importlib.util.MAGIC_NUMBER:
        return True
    if int.from_bytes(header[4:8], "little") & 1:
        return header[8:16] != importlib.util.source_hash(source.read_bytes())
    info = source.stat()
    return (
        int.from_bytes(header[8:12], "little") != int(info.st_mtime) & 0xFFFFFFFF
        or int.from_bytes(header[12:16], "little") != info.st_size & 0xFFFFFFFF
    )


@pytest.mark.release_pending
def test_the_installed_modules_the_worker_starts_with_have_current_bytecode(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    if not in_release_gate(request.config):
        pytest.skip("a property of the release environment; runs only in make test-release-gate")
    recorder = tmp_path / "recorder"
    recorder.mkdir()
    (recorder / "sitecustomize.py").write_text(_RECORDER, encoding="utf-8")
    files = tmp_path / "worker-files.txt"
    model = write_safe_model(tmp_path / "model.ser").path
    root = Path(__file__).resolve().parents[3]
    completed = subprocess.run(
        [sys.executable, "-B", "-c", _START, str(model)],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(recorder), str(root)]),
            "SER_TEST_WORKER_FILES": str(files),
        },
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout

    installed = {Path(sysconfig.get_paths()[name]).resolve() for name in ("purelib", "platlib")}
    sources = [
        Path(name).resolve()
        for name in files.read_text(encoding="utf-8").split("\n")
        if name.endswith(".py")
    ]
    third_party = [s for s in sources if any(s.is_relative_to(base) for base in installed)]
    print(f"U7 worker start: {len(third_party)} installed modules")
    assert any(s.parts[-3:-1] == ("librosa", "core") for s in third_party)
    missing = [str(s) for s in third_party if _without_current_bytecode(s)]
    assert missing == [], (
        f"{len(missing)} of {len(third_party)} installed modules have no current bytecode;"
        " install with `uv sync --frozen --extra dev --compile-bytecode`. First: " + missing[0]
    )
