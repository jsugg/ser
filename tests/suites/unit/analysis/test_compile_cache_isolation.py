"""The trust policy touches only SER's own compiled functions, waits for imports in other
threads, and refuses to run on a compiler interface it does not know (ADR 0001, D3).

Each case runs a fresh interpreter: what is checked is process-wide state.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.suites.unit.analysis._disk_probe import tree

_RUN_TIMEOUT_S = 600
_FRESH = pytest.mark.skipif(not hasattr(os, "getuid"), reason="the policy caches only on POSIX")

_HOST_MODULE = "from numba import njit\n\n\n@njit(cache=True)\ndef double(x):\n    return 2 * x\n"
_TINY = "from numba import njit\n\n\n@njit(cache=True)\ndef plus_one(x):\n    return x + 1\n"
# Compiles while it is imported, as eager librosa does.
_EAGER = _TINY + "\nplus_one(1)\n"


def _environment(tmp_path: Path, **extra: str) -> dict[str, str]:
    caller = tmp_path / "caller"
    caller.mkdir(mode=0o700, exist_ok=True)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("NUMBA_", "COVERAGE_", "PYTHON", "SER_", "LIBROSA_", "EAGER_"))
    }
    return env | {"NUMBA_CACHE_DIR": str(caller), "PYTHONDONTWRITEBYTECODE": "1", **extra}


def _run(tmp_path: Path, script: str, *args: str, **extra: str) -> dict[str, Any]:
    source = tmp_path / "src"
    source.mkdir(exist_ok=True)
    modules = (("host_module", _HOST_MODULE), ("tiny", _TINY), ("eager_mod", _EAGER))
    for name, text in (*modules, ("lazy_mod", "VALUE = 1\n")):
        # Written once: a new modification time would make numba's cache stale.
        if not (source / f"{name}.py").exists():
            (source / f"{name}.py").write_text(text)
    completed = subprocess.run(
        [sys.executable, "-c", script, str(source), *args],
        cwd=tmp_path,
        env=_environment(tmp_path, **extra),
        capture_output=True,
        text=True,
        timeout=_RUN_TIMEOUT_S,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result: dict[str, Any] = json.loads(completed.stdout.splitlines()[-1])
    return result


# Ruling: a module another thread is importing ---------------------------------------

_PAUSED_IMPORT = r"""
import importlib, importlib.abc, importlib.machinery, json, sys, threading

from ser._internal.utils import numerical

entered, release = threading.Event(), threading.Event()


class Pausing(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        entered.set()
        assert release.wait(60)
        self.loader.exec_module(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "librosa":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        spec.loader = Pausing(spec.loader)
        return spec


sys.meta_path.insert(0, Finder())
host = threading.Thread(target=importlib.import_module, args=("librosa",))
host.start()
assert entered.wait(30)
got = []
guard = threading.Thread(target=lambda: got.append(numerical.import_numerical("librosa")))
guard.start()
guard.join(2)
waited = guard.is_alive()
release.set()
host.join(120)
guard.join(120)
module = got[0]
print(json.dumps({
    "waited": waited,
    "initializing": bool(getattr(module.__spec__, "_initializing", False)),
    "resample": hasattr(module, "resample"),
}))
"""


@_FRESH
def test_a_library_another_thread_is_importing_is_returned_only_once_it_is_initialised(
    tmp_path: Path,
) -> None:
    result = _run(tmp_path, _PAUSED_IMPORT)

    assert result == {"waited": True, "initializing": False, "resample": True}


_REENTRY = r"""
import importlib, importlib.abc, importlib.machinery, json, sys

from ser._internal.utils import numerical

out = {}


class Reentering(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        try:
            got = numerical.import_numerical("librosa")
            out["reentry"] = ["returned", hasattr(got, "resample")]
        except ImportError as error:
            out["reentry"] = ["refused", str(error)]
        self.loader.exec_module(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "librosa":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        spec.loader = Reentering(spec.loader)
        return spec


sys.meta_path.insert(0, Finder())
importlib.import_module("librosa")
after = numerical.import_numerical("librosa")
out["after"] = [bool(getattr(after.__spec__, "_initializing", False)), hasattr(after, "resample")]
print(json.dumps(out))
"""


@_FRESH
def test_a_library_this_thread_is_still_importing_is_refused_not_handed_out(
    tmp_path: Path,
) -> None:
    result = _run(tmp_path, _REENTRY)

    assert result["reentry"][0] == "refused", result
    assert "still being imported" in result["reentry"][1]
    assert result["after"] == [False, True]


# Ruling: functions the host compiles ------------------------------------------------

_HOST = r"""
import json, os, sys, threading
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
mode = sys.argv[2]
out = {}


def host():
    import host_module

    function = host_module.double
    assert function(3) == 6
    return {
        "cache": type(function._cache).__name__,
        "path": getattr(function._cache, "cache_path", None),
        "hits": sum(function.stats.cache_hits.values()),
    }


if mode == "control":
    out["host"] = host()
else:
    if mode == "before-api":
        out["host"] = host()
    from ser._internal.analysis import analyzer

    if mode == "after-api":
        out["host"] = host()

    class Backend:
        def warm_up(self, *, deadline_monotonic_s):
            if mode == "thread":
                worker = threading.Thread(target=lambda: out.__setitem__("host", host()))
                worker.start()
                worker.join(300)

        def close(self):
            pass

    from ser._internal.analysis.backend import BackendLoadRequest

    manifest = SimpleNamespace(identity=SimpleNamespace(labels=()))
    request = BackendLoadRequest("safe", b"", manifest, None)
    analyzer._InlineSession(request, lambda request: Backend(), 600.0)
    if mode == "after-load":
        out["host"] = host()
    function = sys.modules["host_module"].double
    out["after"] = {
        "cache": type(function._cache).__name__,
        "path": getattr(function._cache, "cache_path", None),
    }
print(json.dumps(out))
"""


def _host_files(tmp_path: Path) -> list[str]:
    caller = tmp_path / "caller"
    return [name for name in tree(caller) if not name.startswith("ser-compiled")]


@_FRESH
def test_the_hosts_own_compiled_functions_behave_as_without_the_analyser(tmp_path: Path) -> None:
    cold = _run(tmp_path, _HOST, "control")["host"]
    warm = _run(tmp_path, _HOST, "control")["host"]
    files = _host_files(tmp_path)
    assert (cold["cache"], cold["hits"], warm["hits"]) == ("FunctionCache", 0, 1)

    for mode in ("thread", "before-api", "after-api", "after-load"):
        result = _run(tmp_path, _HOST, mode)

        assert result["host"] == warm, mode
        assert result["after"] == {"cache": warm["cache"], "path": warm["path"]}, mode
        assert _host_files(tmp_path) == files, mode


# Ruling: an interface the analyser does not know ------------------------------------

_DRIFT = r"""
import json, os, sys
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
case = sys.argv[2]
from ser._internal.utils import numerical

numerical.PACKAGES = (*numerical.PACKAGES, "tiny", "eager_mod")
out = {}


def constructor():
    from numba.core import caching

    return caching.Cache.__dict__.get("__new__")


if case in ("missing-class", "missing-class-eager"):
    from numba.core import caching

    del caching.IndexDataCacheFile
if case == "missing-name-before-numba":
    numerical.INTERFACE = (*numerical.INTERFACE, ("numba.core.caching", "NotThere", ()))
if case == "missing-dispatcher":
    from numba.core import dispatcher

    del dispatcher.Dispatcher
if case == "missing-ufunc-dispatcher":
    from numba.np.ufunc import ufuncbuilder

    del ufuncbuilder.UFuncDispatcher
if case in ("missing-class-eager", "missing-name-before-numba"):
    os.environ["EAGER_IMPORT"] = "1"
    try:
        numerical.import_numerical("eager_mod")
    except ImportError as error:
        out["import"] = str(error)
    out["constructor"] = repr(constructor())
    out["policies"] = len(numerical._policies)
    print(json.dumps(out))
    raise SystemExit

if case == "install-fails":
    from ser._internal.analysis import cache_policy

    def fail(policy):
        raise RuntimeError("injected")

    cache_policy._rebind = fail
numerical.import_numerical("lazy_mod")
from ser._internal.analysis import analyzer
from ser.api import AnalysisModelLoadError


class Backend:
    def warm_up(self, *, deadline_monotonic_s):
        import tiny

        tiny.plus_one(1)

    def close(self):
        pass


from ser._internal.analysis.backend import BackendLoadRequest

manifest = SimpleNamespace(identity=SimpleNamespace(labels=()))
request = BackendLoadRequest("safe", b"", manifest, None)
try:
    analyzer._InlineSession(request, lambda request: Backend(), 600.0)
except AnalysisModelLoadError as error:
    out["load"] = str(error)
out["constructor"] = repr(constructor())
out["policies"] = len(numerical._policies)
if case == "install-fails":
    import host_module

    host_function = host_module.double
    host_function(1)
    out["host"] = [type(host_function._cache).__name__, host_function._cache.cache_path]
print(json.dumps(out))
"""


def _numba_version() -> str:
    from importlib.metadata import version

    return version("numba")


@_FRESH
@pytest.mark.parametrize(
    "case", ["missing-class", "missing-dispatcher", "missing-ufunc-dispatcher"]
)
def test_an_unknown_compiler_interface_refuses_the_load_and_changes_nothing(
    tmp_path: Path, case: str
) -> None:
    result = _run(tmp_path, _DRIFT, case)

    assert f"numba {_numba_version()}" in result["load"]
    assert "cannot guarantee" in result["load"]
    assert result["constructor"] == "None"
    assert result["policies"] == 0
    assert tree(tmp_path / "caller") == []


@_FRESH
@pytest.mark.parametrize("case", ["missing-class-eager", "missing-name-before-numba"])
def test_an_unknown_compiler_interface_refuses_an_import_that_would_compile(
    tmp_path: Path, case: str
) -> None:
    result = _run(tmp_path, _DRIFT, case)

    assert f"numba {_numba_version()}" in result["import"]
    assert "cannot guarantee" in result["import"]
    assert result["constructor"] == "None"
    assert tree(tmp_path / "caller") == []


@_FRESH
def test_an_installation_that_fails_midway_is_undone(tmp_path: Path) -> None:
    result = _run(tmp_path, _DRIFT, "install-fails")

    assert "load" in result
    # CPython cannot give a class back an inherited __new__ once one was assigned
    # (deleting it breaks construction), so the undo leaves a pass-through.
    assert result["constructor"] == "None" or "_plain_new" in result["constructor"]
    assert result["policies"] == 0
    assert result["host"][0] == "FunctionCache"
    assert not result["host"][1].startswith(str(tmp_path / "caller" / "ser-compiled"))
