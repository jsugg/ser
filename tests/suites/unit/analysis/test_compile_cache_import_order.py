"""No entry path reads compiled code before the trust policy is in force (ADR 0001, D3).

numba's own reader opens cache files with the built-in ``open``; the analyser's checked
reader opens them with ``os.open``. A probe in each fresh process records every built-in
open of a cache file, so a read attempted outside the policy, even of a file that does
not exist, fails the test. ``EAGER_IMPORT`` makes librosa import, and so compile, its
submodules when it is itself imported, as at ``import ser.api``.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.suites.unit.analysis._stand_ins import CANONICAL_RATE_HZ, tone, write_wav

_REPOSITORY = Path(__file__).resolve().parents[4]
_RUN_TIMEOUT_S = 900

_PROBE = r"""
import os, sys

_LOG = os.environ.get("SER_IMPORT_PROBE_LOG")


def _hook(event, args):
    if event != "open" or not isinstance(args[1], str):
        return
    path = os.fsdecode(args[0]) if isinstance(args[0], (str, bytes, os.PathLike)) else ""
    if path.endswith((".nbi", ".nbc")) and "r" in args[1]:
        with open(_LOG, "a") as log:
            log.write(f"{os.getpid()} {path}\n")


if _LOG:
    sys.addaudithook(_hook)

if os.environ.get("EAGER_IMPORT"):
    # Eager librosa imports librosa.display, which needs matplotlib; a stand-in lets
    # the import finish where matplotlib is not installed. A real one is found first.
    import importlib.abc, importlib.machinery, types

    class _Stand_in(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            if name == "matplotlib" or name.startswith("matplotlib."):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            module = types.ModuleType(spec.name)
            module.__path__ = []
            module.__getattr__ = lambda attr: type(attr, (), {})
            return module

        def exec_module(self, module):
            pass

    sys.meta_path.append(_Stand_in())
"""

_LOAD = r"""
import sys
import numpy as np
from ser.api import AnalysisConfig, UtteranceAnalyzer

config = AnalysisConfig(isolation=sys.argv[2], worker_start_timeout_s=600.0)
t = np.arange(16_000) / 16_000
clip = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
with UtteranceAnalyzer.load(
    profile="fast", model_path=sys.argv[1], allow_legacy_baseline=True, config=config
) as analyzer:
    assert analyzer.analyze(clip, sample_rate_hz=16_000)["status"] == "ok"
"""

_IMPORTS = {
    "public-api": "ser.api",
    "audio-utils": "ser._internal.utils.audio_utils",
    "dsp": "ser._internal.utils.dsp",
    "feature-extractor": "ser._internal.features.feature_extractor",
}


def _argv(path: str, tmp_path: Path, model: Path) -> list[str]:
    if path in _IMPORTS:
        return [sys.executable, "-c", f"import {_IMPORTS[path]}"]
    if path in ("inline", "worker"):
        return [sys.executable, "-c", _LOAD, str(model), path]
    recordings = tmp_path / "recordings"
    write_wav(recordings / "a.wav", tone(1.0), sample_rate_hz=CANONICAL_RATE_HZ)
    return [sys.executable, "-m", "ser", "analyze", "--dir", str(recordings)] + [
        "--out",
        str(tmp_path / "out" / "records.jsonl"),
        "--model",
        str(model),
        "--allow-legacy-baseline",
        "--worker-start-timeout",
        "600",
    ]


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="the worker caches only where it can check")
@pytest.mark.parametrize("eager", [False, True], ids=["lazy", "eager"])
@pytest.mark.parametrize("path", [*_IMPORTS, "inline", "worker", "batch"])
def test_no_entry_path_reads_compiled_code_before_the_policy(
    tmp_path: Path, fast_model_path: Path, path: str, eager: bool
) -> None:
    probe = tmp_path / "probe"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text(_PROBE)
    log = tmp_path / "reads.log"
    (tmp_path / "out").mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COVERAGE_", "PYTHON", "EAGER_IMPORT", "LIBROSA_"))
    }
    env |= {"PYTHONPATH": str(probe), "SER_IMPORT_PROBE_LOG": str(log)}
    if eager:
        # librosa's eager import order follows string hashing, and some orders end in a
        # circular import inside librosa itself; a fixed seed keeps the run reproducible.
        env |= {"EAGER_IMPORT": "1", "PYTHONHASHSEED": "0"}

    completed = subprocess.run(
        _argv(path, tmp_path, fast_model_path),
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=_RUN_TIMEOUT_S,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr[-4000:]
    assert not log.exists(), log.read_text()[:2000]


_NUMERICAL = ("librosa", "numba")


def _runtime_nodes(tree: ast.AST) -> list[ast.AST]:
    """Every node outside ``if TYPE_CHECKING:`` blocks, which never run."""
    nodes: list[ast.AST] = []
    pending = [tree]
    while pending:
        node = pending.pop()
        nodes.append(node)
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and ast.unparse(child.test) == "TYPE_CHECKING":
                pending.extend(child.orelse)
            else:
                pending.append(child)
    return nodes


def test_the_numerical_libraries_are_imported_only_through_the_policy() -> None:
    # The import goes through utils.numerical; cache_policy imports numba's caching
    # module itself, after the policy is chosen.
    allowed = {
        _REPOSITORY / "ser" / "_internal" / "utils" / "numerical.py",
        _REPOSITORY / "ser" / "_internal" / "analysis" / "cache_policy.py",
    }
    found = []
    for source in sorted((_REPOSITORY / "ser").rglob("*.py")):
        for node in _runtime_nodes(ast.parse(source.read_text(), str(source))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for name in names:
                if name.split(".")[0] in _NUMERICAL and source not in allowed:
                    found.append(
                        f"{source.relative_to(_REPOSITORY)}:{getattr(node, 'lineno', 0)} {name}"
                    )
    assert found == []
