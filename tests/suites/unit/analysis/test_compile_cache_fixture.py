"""Every test session compiles into its own private cache, whatever the environment says."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from tests.suites.unit.analysis._disk_probe import tree

_REPOSITORY = Path(__file__).resolve().parents[4]

_INNER = r"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, os.environ["SER_TEST_SOURCE"])
import tiny


def test_record(tmp_path_factory):
    assert tiny.plus_one(1) == 2
    Path(os.environ["SER_TEST_OUT"]).write_text(json.dumps({
        "cache": os.environ["NUMBA_CACHE_DIR"],
        "basetemp": str(tmp_path_factory.getbasetemp()),
    }))
"""

_TINY = "from numba import njit\n\n\n@njit(cache=True)\ndef plus_one(x):\n    return x + 1\n"


def _listing(root: Path) -> list[tuple[str, int, int, int]]:
    return [
        (name, (info := (root / name).lstat()).st_mode, info.st_size, info.st_mtime_ns)
        for name in tree(root)
    ]


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="private modes need POSIX")
def test_sessions_do_not_share_a_cache_and_an_exported_one_is_not_touched(
    tmp_path: Path,
) -> None:
    exported = tmp_path / "exported"
    (exported / "librosa_abc").mkdir(parents=True, mode=0o700)
    (exported / "librosa_abc" / "kept.nbi").write_bytes(b"kept")
    source = tmp_path / "src"
    source.mkdir()
    (source / "tiny.py").write_text(_TINY)
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "test_inner.py").write_text(_INNER)
    (inner / "pytest.ini").write_text("[pytest]\n")
    temp = tmp_path / "temp"
    temp.mkdir(mode=0o700)
    before = _listing(exported)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("NUMBA_", "COVERAGE_", "PYTEST_", "SER_"))
    }
    env |= {
        "NUMBA_CACHE_DIR": str(exported),
        "TMPDIR": str(temp),
        "PYTHONDONTWRITEBYTECODE": "1",
        "SER_TEST_SOURCE": str(source),
    }

    sessions = []
    for index in range(2):
        out = tmp_path / f"session-{index}.json"
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
            + ["-p", "tests.fixtures.settings", "-c", str(inner / "pytest.ini"), str(inner)],
            cwd=_REPOSITORY,
            env=env | {"SER_TEST_OUT": str(out)},
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert completed.returncode == 0, completed.stdout[-4000:] + completed.stderr[-4000:]
        sessions.append(json.loads(out.read_text()))

    first, second = (Path(session["cache"]) for session in sessions)
    assert first != second
    for session in sessions:
        cache, basetemp = Path(session["cache"]), Path(session["basetemp"])
        assert cache.parent == basetemp
        assert stat.S_IMODE(cache.lstat().st_mode) == 0o700
        assert any(name.endswith(".nbi") for name in tree(cache))
    assert _listing(exported) == before
