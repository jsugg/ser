"""U7 checks for source compilation in the worker before it reports ready.

The worker never writes bytecode (ADR 0001, D14). The check excludes the project's own
package by path because an editable checkout has no installer-made bytecode for it.
"""

from __future__ import annotations

import getpass
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.suites.contract._release_gate import in_release_gate
from tests.suites.contract.conftest import ContractModel

_RECORDER = """
import os
import sys

if "--multiprocessing-fork" in sys.orig_argv:
    compiled = set()
    checkout = os.path.realpath(os.environ["SER_TEST_WORKER_CHECKOUT"]) + os.sep

    def _record_compilation(event, args):
        if event == "compile":
            _, name = args
            if isinstance(name, str) and name.endswith(".py") and os.path.isfile(name):
                if not os.path.realpath(name).startswith(checkout):
                    compiled.add(os.path.abspath(name))

    sys.addaudithook(_record_compilation)

    from multiprocessing import connection

    _send = connection.Connection.send

    def _recording_send(self, obj):
        if getattr(obj, "kind", None) == "ready":
            with open(os.environ["SER_TEST_WORKER_FILES"], "w", encoding="utf-8") as sink:
                sink.write("\\n".join(sorted(compiled)))
        return _send(self, obj)

    connection.Connection.send = _recording_send
"""

_START = """
import sys
from ser.api import UtteranceAnalyzer

with UtteranceAnalyzer.load(
    profile=sys.argv[2], model_path=sys.argv[1], expected_sha256=sys.argv[3]
):
    pass
"""


def _check_worker_start_compilation(tmp_path: Path, model: ContractModel) -> None:
    recorder = tmp_path / "recorder"
    recorder.mkdir()
    (recorder / "sitecustomize.py").write_text(_RECORDER, encoding="utf-8")
    files = tmp_path / "worker-files.txt"
    root = Path(__file__).resolve().parents[3]
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            _START,
            str(model.artifact.path),
            model.profile,
            model.artifact.sha256,
        ],
        cwd=root,
        env=model.environment(
            {
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(recorder), str(root)]),
                "SER_TEST_WORKER_FILES": str(files),
                "SER_TEST_WORKER_CHECKOUT": str(root / "ser"),
            }
        ),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout

    assert files.is_file(), "worker reached ready without recording source compilations"
    compiled = files.read_text(encoding="utf-8").splitlines()
    summary = f"U7 worker start: {len(compiled)} source files compiled outside the checkout"
    if compiled:
        user = getpass.getuser()
        examples = [
            os.path.relpath(name, sys.prefix).replace(user, "<user>") for name in compiled[:20]
        ]
        pytest.fail("\n".join([summary, *examples]), pytrace=False)
    print(summary)


@pytest.mark.release_pending
def test_the_installed_modules_the_worker_starts_with_have_current_bytecode(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    if not in_release_gate(request.config):
        pytest.skip("a property of the release environment; runs only in make test-release-gate")
    model: ContractModel = request.getfixturevalue("release_model")
    _check_worker_start_compilation(tmp_path, model)
