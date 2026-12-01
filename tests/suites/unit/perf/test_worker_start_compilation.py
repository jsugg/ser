from __future__ import annotations

import importlib.util
import os
import py_compile
import subprocess
import sys
from pathlib import Path

import pytest
from tests.suites.contract.test_u07_start_environment import _RECORDER

_PROBE = """
from multiprocessing import Pipe
from types import SimpleNamespace

import bytecode_probe.core

compile(b"pass", "<generated>", "exec")
compile(b"pass", "missing.py", "exec")

reader, writer = Pipe(duplex=False)
with reader, writer:
    writer.send(SimpleNamespace(kind="ready"))
    import bytecode_probe.late
"""


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        ("compiled", set()),
        ("uncached", {"__init__.py", "core.py"}),
        ("reserved-flag", {"core.py"}),
        ("symlink", set()),
        ("outside-site-packages", {"__init__.py", "core.py"}),
        ("checkout", set()),
    ],
    ids=["compiled", "uncached", "reserved-flag", "symlink", "off-site", "checkout"],
)
def test_recording_compilations_before_worker_ready(
    tmp_path: Path, layout: str, expected: set[str]
) -> None:
    site = tmp_path / "env" / "site-packages"
    checkout_package = tmp_path / "checkout" / "bytecode_probe"
    import_dir = {
        "outside-site-packages": tmp_path / "external",
        "checkout": checkout_package.parent,
    }.get(layout, site)
    package = import_dir / "bytecode_probe"
    package.mkdir(parents=True)
    init = package / "__init__.py"
    core = package / "core.py"
    init.write_text("", encoding="utf-8")
    if layout == "symlink":
        target = tmp_path / "core_target.py"
        target.write_text("VALUE = 1\n", encoding="utf-8")
        core.symlink_to(target)
    else:
        core.write_text("VALUE = 1\n", encoding="utf-8")
    (package / "late.py").write_text("", encoding="utf-8")
    if layout in {"compiled", "reserved-flag", "symlink"}:
        for source in (init, core):
            py_compile.compile(str(source), doraise=True)
    if layout == "reserved-flag":
        cache = Path(importlib.util.cache_from_source(str(core)))
        data = cache.read_bytes()
        cache.write_bytes(data[:4] + b"\x04" + data[5:])

    recorder = tmp_path / "recorder"
    recorder.mkdir()
    (recorder / "sitecustomize.py").write_text(_RECORDER, encoding="utf-8")
    files = tmp_path / "worker-files.txt"
    result = subprocess.run(
        [sys.executable, "-B", "-c", _PROBE, "--multiprocessing-fork"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(recorder), str(import_dir)]),
            "SER_TEST_WORKER_FILES": str(files),
            "SER_TEST_WORKER_CHECKOUT": str(checkout_package),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    recorded = [Path(name) for name in files.read_text(encoding="utf-8").splitlines()]
    assert {path.name for path in recorded if path.is_relative_to(tmp_path)} == expected
