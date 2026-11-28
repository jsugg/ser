"""Where start-up may write, decided without a real start (ADR 0001, D3, D14).

The placement and privacy cases run in this process on temporary directories. The
locator cases compile one tiny function in a fresh interpreter under the disk probe,
which is where numba is first imported. The order, deadline and refusal cases use
fake loaders. None of them compiles the analyser's feature code.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.suites.unit.analysis._disk_probe import PROBE, read_log, tree, under

import ser._internal.analysis.analyzer as analyzer_module
import ser._internal.analysis.worker as worker_module
from ser._internal.analysis import cache_policy
from ser._internal.analysis.backend import AnalysisBackend, BackendLoadRequest
from ser.api import AnalysisModelLoadError, AnalysisUsageError

_POSIX = pytest.mark.skipif(not hasattr(os, "getuid"), reason="ownership checks need POSIX")
_RUN_TIMEOUT_S = 300


@contextmanager
def _umask(mask: int) -> Iterator[None]:
    previous = os.umask(mask)
    try:
        yield
    finally:
        os.umask(previous)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


def _private(path: Path, mode: int = 0o700) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(mode)
    return path


def _choose(
    tmp_path: Path, caller: Path | None, *, uid: int | None = None
) -> cache_policy.Placement:
    environ = {} if caller is None else {"NUMBA_CACHE_DIR": str(caller)}
    default = tmp_path / "user-cache" / "ser" / "numba"
    return cache_policy.choose_compile_cache(
        environ, str(default), uid=os.getuid() if uid is None else uid
    )


# Placement and privacy ------------------------------------------------------------


@_POSIX
def test_a_private_caller_location_is_used_below_a_worker_only_directory(tmp_path: Path) -> None:
    caller = _private(tmp_path / "caller")

    placement = _choose(tmp_path, caller)

    assert placement.root == str(caller / cache_policy.WORKER_SUBDIRECTORY)
    assert _mode(caller / cache_policy.WORKER_SUBDIRECTORY) == 0o700
    assert placement.warnings == ()


@_POSIX
@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (lambda p: _private(p, 0o755), "accessible to the group or to other users"),
        (lambda p: _private(p, 0o770), "accessible to the group or to other users"),
        (lambda p: _private(_private(p.parent, 0o775) / p.name), "a parent directory"),
        (lambda p: _private(_private(p.parent, 0o757) / p.name), "a parent directory"),
    ],
    ids=["world-readable", "group-writable", "group-writable-parent", "world-writable-parent"],
)
def test_a_caller_location_others_can_read_or_replace_is_not_used(
    tmp_path: Path, make: Any, reason: str
) -> None:
    caller = _private(tmp_path / "shared") / "caller"
    make(caller)

    placement = _choose(tmp_path, caller)

    assert placement.root == str(tmp_path / "user-cache" / "ser" / "numba")
    assert len(placement.warnings) == 1
    assert placement.warnings[0].startswith("NUMBA_CACHE_DIR is not used")
    assert reason in placement.warnings[0]
    assert str(tmp_path) not in placement.warnings[0]
    assert tree(caller) == []


@_POSIX
def test_a_caller_location_reached_through_a_link_is_not_used(tmp_path: Path) -> None:
    target = _private(tmp_path / "target")
    link = tmp_path / "link"
    link.symlink_to(target)

    placement = _choose(tmp_path, link)

    assert placement.root == str(tmp_path / "user-cache" / "ser" / "numba")
    assert "symbolic link" in placement.warnings[0]
    assert tree(target) == []


@_POSIX
def test_locations_owned_by_another_user_are_not_used(tmp_path: Path) -> None:
    caller = _private(tmp_path / "caller")

    placement = _choose(tmp_path, caller, uid=os.getuid() + 1)

    assert placement.root is None
    assert [warning.split(":")[0] for warning in placement.warnings] == [
        "NUMBA_CACHE_DIR is not used for compiled code",
        "The analyser's own compile cache location is not used",
    ]
    assert tree(caller) == []


@_POSIX
@pytest.mark.skipif(not Path("/usr").is_dir(), reason="needs a directory owned by root")
def test_a_caller_location_owned_by_someone_else_is_not_used(tmp_path: Path) -> None:
    placement = cache_policy.choose_compile_cache(
        {"NUMBA_CACHE_DIR": "/usr"}, str(tmp_path / "default"), uid=os.getuid() or 1
    )

    assert placement.root == str(tmp_path / "default")
    assert "not owned by the current user" in placement.warnings[0]


@_POSIX
def test_missing_locations_are_created_private_under_a_permissive_umask(tmp_path: Path) -> None:
    with _umask(0o002):
        placement = _choose(tmp_path, None)

    assert placement.root == str(tmp_path / "user-cache" / "ser" / "numba")
    for created in ("user-cache", "user-cache/ser", "user-cache/ser/numba"):
        assert _mode(tmp_path / created) == 0o700
    assert placement.warnings == ()


@_POSIX
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere")
def test_an_unwritable_caller_location_falls_back_without_a_warning(tmp_path: Path) -> None:
    caller = _private(tmp_path / "caller", 0o500)

    placement = _choose(tmp_path, caller)

    assert placement.root == str(tmp_path / "user-cache" / "ser" / "numba")
    assert placement.warnings == ()


@_POSIX
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere")
def test_no_cache_when_no_private_location_is_writable(tmp_path: Path) -> None:
    _private(tmp_path / "user-cache", 0o500)

    placement = _choose(tmp_path, None)

    assert placement.root is None


def test_no_cache_where_ownership_cannot_be_checked(tmp_path: Path) -> None:
    placement = cache_policy.choose_compile_cache(
        {"NUMBA_CACHE_DIR": str(_private(tmp_path / "caller"))}, str(tmp_path / "d"), uid=None
    )

    assert placement.root is None
    assert tree(tmp_path / "caller") == []


@_POSIX
def test_the_default_location_is_not_used_below_a_shared_parent(tmp_path: Path) -> None:
    _private(tmp_path / "user-cache" / "ser", 0o775)

    placement = _choose(tmp_path, None)

    assert placement.root is None
    assert placement.warnings[0].startswith("The analyser's own compile cache location is not used")
    assert "a parent directory" in placement.warnings[0]


@_POSIX
@pytest.mark.skipif(sys.platform != "linux", reason="the user cache comes from XDG_CACHE_HOME")
@pytest.mark.parametrize("case", ["caller", "user-cache", "nowhere"])
def test_the_worker_installs_the_location_it_chose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    base = _private(tmp_path / "base")
    xdg = _private(base / "xdg", 0o500 if case == "nowhere" else 0o700)
    caller = _private(base / "caller")
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    if case == "caller":
        monkeypatch.setenv("NUMBA_CACHE_DIR", str(caller))
    else:
        monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    installed: list[str | None] = []
    monkeypatch.setattr(cache_policy, "install_compile_cache", installed.append)

    worker_module._place_compile_cache()

    expected = {
        "caller": str(caller / cache_policy.WORKER_SUBDIRECTORY),
        "user-cache": str(xdg / "ser" / "numba"),
        "nowhere": None,
    }[case]
    assert installed == [expected]


# The locator, in a fresh interpreter -----------------------------------------------

_COMPILE = r"""
import json, os, sys

from ser._internal.analysis import cache_policy

root = sys.argv[1] or None
sys.path.insert(0, sys.argv[2])
if os.environ.get("SER_TEST_DECORATE_FIRST"):
    import tiny
cache_policy.install_compile_cache(root)
import tiny

result = {"value": tiny.plus_one(1), "cache": type(tiny.plus_one._cache).__name__}
result["hits"] = sum(tiny.plus_one.stats.cache_hits.values())
print(json.dumps(result))
"""

_TINY = "from numba import njit\n\n\n@njit(cache=True)\ndef plus_one(x):\n    return x + 1\n"


class _Compile:
    def __init__(self, tmp_path: Path) -> None:
        self.dirs = {
            name: _private(tmp_path / name)
            for name in ("home", "cwd", "tmpdir", "xdg", "src", "probe", "caller", "librosa")
        }
        (self.dirs["src"] / "tiny.py").write_text(_TINY)
        (self.dirs["probe"] / "sitecustomize.py").write_text(PROBE)
        self.driver = self.dirs["probe"] / "compile.py"
        self.driver.write_text(_COMPILE)
        self.log = tmp_path / "probe.log"
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("NUMBA_", "COVERAGE_", "PYTHON", "XDG_", "SER_", "LIBROSA_"))
        }
        self.env |= {
            "HOME": str(self.dirs["home"]),
            "TMPDIR": str(self.dirs["tmpdir"]),
            "XDG_CACHE_HOME": str(self.dirs["xdg"]),
            "PYTHONPATH": str(self.dirs["probe"]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "SER_PROBE_LOG": str(self.log),
            "NUMBA_CACHE_LOCATOR_CLASSES": "InTreeCacheLocator",
            "NUMBA_CACHE_DIR": str(self.dirs["caller"]),
        }

    def run(self, root: Path | None, *, allow: list[Path]) -> dict[str, Any]:
        env = self.env | {"SER_PROBE_ALLOW": os.pathsep.join(str(path) for path in allow)}
        completed = subprocess.run(
            [sys.executable, str(self.driver), "" if root is None else str(root)]
            + [str(self.dirs["src"])],
            cwd=self.dirs["cwd"],
            env=env,
            capture_output=True,
            text=True,
            timeout=_RUN_TIMEOUT_S,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr[-4000:]
        result: dict[str, Any] = json.loads(completed.stdout.splitlines()[-1])
        return result

    def accepted(self) -> list[str]:
        return [
            path
            for entry in read_log(self.log)
            if "event" in entry and not entry["refused"]
            for path in entry["paths"]  # type: ignore[attr-defined]
        ]

    def refused(self) -> list[str]:
        return [
            path
            for entry in read_log(self.log)
            if "event" in entry and entry["refused"]
            for path in entry["paths"]  # type: ignore[attr-defined]
        ]

    def untouched(self, *names: str) -> None:
        for name in names:
            assert tree(self.dirs[name]) == (["tiny.py"] if name == "src" else []), name


@_POSIX
@pytest.mark.skipif(sys.platform != "linux", reason="the probe's O_TMPFILE refusal is Linux")
def test_compiled_code_goes_only_to_the_chosen_location_whatever_the_locator_setting(
    tmp_path: Path,
) -> None:
    case = _Compile(tmp_path)
    root = _private(tmp_path / "root")

    with _umask(0o002):
        first = case.run(root, allow=[root])
        second = case.run(root, allow=[root])

    assert (first["value"], first["cache"], first["hits"]) == (2, "FunctionCache", 0)
    assert (second["cache"], second["hits"]) == ("FunctionCache", 1)
    assert case.refused() == []
    assert case.accepted()
    assert [path for path in case.accepted() if not under(path, root)] == []
    written = [root / name for name in tree(root)]
    assert any(path.suffix == ".nbi" for path in written)
    for path in written:
        assert _mode(path) == (0o700 if path.is_dir() else 0o600), path
    case.untouched("src", "home", "cwd", "tmpdir", "xdg", "caller")


@_POSIX
@pytest.mark.skipif(sys.platform != "linux", reason="the probe's O_TMPFILE refusal is Linux")
@pytest.mark.parametrize("blocker", ["file", "shared-directory", "unwritable-directory"])
def test_an_unusable_subdirectory_turns_caching_off_and_nothing_is_written_elsewhere(
    tmp_path: Path, blocker: str
) -> None:
    case = _Compile(tmp_path)
    root = _private(tmp_path / "root")
    subpath = f"src_{hashlib.sha1(str(case.dirs['src']).encode()).hexdigest()}"
    if blocker == "file":
        (root / subpath).write_text("")
    else:
        _private(root / subpath, 0o775 if blocker == "shared-directory" else 0o500)
    before = tree(root)

    result = case.run(root, allow=[])

    assert (result["value"], result["cache"]) == (2, "NullCache")
    assert case.accepted() == []
    assert tree(root) == before
    case.untouched("src", "home", "cwd", "tmpdir", "xdg", "caller")


@_POSIX
@pytest.mark.skipif(sys.platform != "linux", reason="the probe's O_TMPFILE refusal is Linux")
def test_no_location_turns_caching_off_whatever_the_environment_says(tmp_path: Path) -> None:
    case = _Compile(tmp_path)

    result = case.run(None, allow=[])

    assert (result["value"], result["cache"]) == (2, "NullCache")
    assert case.accepted() == []
    assert case.refused() == []
    case.untouched("src", "home", "cwd", "tmpdir", "xdg", "caller")


@_POSIX
@pytest.mark.skipif(sys.platform != "linux", reason="the probe's O_TMPFILE refusal is Linux")
def test_functions_decorated_before_the_policy_is_installed_follow_it(tmp_path: Path) -> None:
    # A spawned worker re-imports the caller's main module first, which may import numba.
    case = _Compile(tmp_path)
    case.env.pop("NUMBA_CACHE_LOCATOR_CLASSES")
    case.env["SER_TEST_DECORATE_FIRST"] = "1"
    root = _private(tmp_path / "root")
    caller = case.dirs["caller"]

    first = case.run(root, allow=[root, caller])
    second = case.run(root, allow=[root, caller])

    assert (first["cache"], first["hits"]) == ("FunctionCache", 0)
    assert second["hits"] == 1
    assert any(name.endswith(".nbi") for name in tree(root))
    assert [name for name in tree(caller) if name.endswith((".nbi", ".nbc"))] == []
    case.untouched("src", "home", "cwd", "tmpdir", "xdg")


@_POSIX
@pytest.mark.skipif(sys.platform != "linux", reason="the probe's O_TMPFILE refusal is Linux")
def test_no_location_switches_off_caching_of_functions_already_decorated(tmp_path: Path) -> None:
    case = _Compile(tmp_path)
    case.env.pop("NUMBA_CACHE_LOCATOR_CLASSES")
    case.env["SER_TEST_DECORATE_FIRST"] = "1"
    caller = case.dirs["caller"]

    result = case.run(None, allow=[caller])

    assert (result["value"], result["cache"]) == (2, "NullCache")
    assert [name for name in tree(caller) if name.endswith((".nbi", ".nbc"))] == []


# The audio data cache -------------------------------------------------------------


def test_the_worker_switches_the_audio_cache_off_before_librosa_loads_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environ = {"LIBROSA_CACHE_DIR": "/somewhere", "LIBROSA_CACHE_LEVEL": "50", "KEEP": "1"}
    monkeypatch.delitem(sys.modules, "librosa._cache", raising=False)

    cache_policy.disable_audio_cache(environ)

    assert environ == {"LIBROSA_CACHE_LEVEL": "50", "KEEP": "1"}


def test_the_worker_refuses_an_audio_cache_that_is_already_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = SimpleNamespace(cache=SimpleNamespace(memory=SimpleNamespace(location="/x")))
    monkeypatch.setitem(sys.modules, "librosa._cache", loaded)

    with pytest.raises(RuntimeError):
        cache_policy.disable_audio_cache({})


@pytest.mark.parametrize(
    ("environ", "location", "enabled"),
    [
        ({}, None, False),
        ({"LIBROSA_CACHE_DIR": "/x"}, None, True),
        ({"LIBROSA_CACHE_DIR": ""}, None, False),
        ({}, "/x", True),
        ({"LIBROSA_CACHE_DIR": "/x"}, "unloaded-none", False),
    ],
)
def test_the_audio_cache_is_seen_whether_or_not_librosa_loaded_it(
    monkeypatch: pytest.MonkeyPatch,
    environ: dict[str, str],
    location: str | None,
    enabled: bool,
) -> None:
    if location is None:
        monkeypatch.delitem(sys.modules, "librosa._cache", raising=False)
    else:
        memory = SimpleNamespace(location=None if location == "unloaded-none" else location)
        monkeypatch.setitem(
            sys.modules, "librosa._cache", SimpleNamespace(cache=SimpleNamespace(memory=memory))
        )

    assert cache_policy.audio_cache_enabled(environ) is enabled


# Worker start order ---------------------------------------------------------------


class _Connection:
    def __init__(self) -> None:
        self.sent: list[object] = []

    def send(self, message: object) -> None:
        self.sent.append(message)

    def recv(self) -> None:
        return None

    def close(self) -> None:
        pass


def test_the_worker_places_the_caches_after_priority_and_limits_and_before_the_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(worker_module.mp, "parent_process", lambda: None)

    def nice(increment: int) -> int:
        calls.append(f"nice({increment})")
        return 0

    monkeypatch.setattr(worker_module.os, "nice", nice)
    monkeypatch.setattr(worker_module.signal, "signal", lambda *a: None)
    monkeypatch.setattr(worker_module.signal, "pthread_sigmask", lambda *a: None)

    @contextmanager
    def limits(limits: int) -> Iterator[None]:
        calls.append(f"limits({limits})")
        yield

    def place() -> tuple[str, ...]:
        calls.append("compile-cache")
        return ("a notice",)

    class Backend:
        def warm_up(self, *, deadline_monotonic_s: float) -> None:
            calls.append("warm-up")

        def close(self) -> None:
            calls.append("close")

    def loader(request: object) -> Backend:
        calls.append("loader")
        return Backend()

    monkeypatch.setattr(worker_module, "threadpool_limits", limits)
    monkeypatch.setattr(worker_module, "_place_compile_cache", place)
    monkeypatch.setattr(
        worker_module.cache_policy, "disable_audio_cache", lambda env: calls.append("audio-cache")
    )
    connection = _Connection()
    request = SimpleNamespace(manifest=SimpleNamespace(identity=SimpleNamespace(labels=())))

    worker_module._worker_main(
        connection,  # type: ignore[arg-type]
        request,  # type: ignore[arg-type]
        loader,  # type: ignore[arg-type]
        worker_module.WorkerSettings(max_threads=1, nice=19, start_timeout_s=60.0),
        time.monotonic() + 60.0,
    )

    assert calls[calls.index("limits(1)") :] == [
        "limits(1)",
        "compile-cache",
        "audio-cache",
        "loader",
        "warm-up",
        "close",
    ]
    assert calls.index("nice(19)") < calls.index("limits(1)")
    ready = connection.sent[0]
    assert isinstance(ready, worker_module.WorkerEvent)
    assert (ready.kind, ready.notices) == ("ready", ("a notice",))


def _never_ready(request: BackendLoadRequest) -> AnalysisBackend:
    time.sleep(60)
    raise AssertionError("unreachable")


def _crashes(request: BackendLoadRequest) -> AnalysisBackend:
    raise RuntimeError("boom")


def _request() -> BackendLoadRequest:
    manifest = SimpleNamespace(identity=SimpleNamespace(labels=()))
    return BackendLoadRequest("x", b"", manifest, 1)  # type: ignore[arg-type]


def test_a_worker_start_out_of_budget_says_what_to_do() -> None:
    settings = worker_module.WorkerSettings(max_threads=1, nice=0, start_timeout_s=0.5)

    with pytest.raises(AnalysisModelLoadError) as raised:
        worker_module.WorkerSupervisor(_request(), _never_ready, settings)

    message = str(raised.value)
    assert "worker_start_timeout_s" in message
    assert "NUMBA_CACHE_DIR" in message
    assert "one worker load at deployment" in message
    assert "private" in message


def test_a_worker_that_fails_to_start_does_not_blame_the_budget() -> None:
    settings = worker_module.WorkerSettings(max_threads=1, nice=0, start_timeout_s=120.0)

    with pytest.raises(AnalysisModelLoadError) as raised:
        worker_module.WorkerSupervisor(_request(), _crashes, settings)

    assert "worker_start_timeout_s" not in str(raised.value)


# Inline start ---------------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


class _FakeBackend:
    def __init__(self, clock: _Clock, calls: list[str], warm_up_s: float) -> None:
        self._clock, self._calls, self._warm_up_s = clock, calls, warm_up_s

    def warm_up(self, *, deadline_monotonic_s: float) -> None:
        self._calls.append("warm-up")
        self._clock.now += self._warm_up_s

    def close(self) -> None:
        self._calls.append("close")


def _inline(
    monkeypatch: pytest.MonkeyPatch, *, load_s: float, warm_up_s: float, budget_s: float = 10.0
) -> tuple[list[str], Any]:
    clock, calls = _Clock(), []
    monkeypatch.setattr(analyzer_module.time, "monotonic", clock.monotonic)

    def loader(request: object) -> _FakeBackend:
        calls.append("loader")
        clock.now += load_s
        return _FakeBackend(clock, calls, warm_up_s)

    try:
        session = analyzer_module._InlineSession(_request(), loader, budget_s)  # type: ignore[arg-type]
    except AnalysisModelLoadError as error:
        return calls, error
    return calls, session


def test_inline_warms_up_before_load_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, session = _inline(monkeypatch, load_s=1.0, warm_up_s=1.0)

    assert isinstance(session, analyzer_module._InlineSession)
    assert calls == ["loader", "warm-up"]


@pytest.mark.parametrize(("load_s", "warm_up_s"), [(11.0, 0.0), (10.0, 0.0), (5.0, 6.0)])
def test_inline_start_past_its_budget_fails_and_closes_the_backend(
    monkeypatch: pytest.MonkeyPatch, load_s: float, warm_up_s: float
) -> None:
    calls, outcome = _inline(monkeypatch, load_s=load_s, warm_up_s=warm_up_s)

    assert isinstance(outcome, AnalysisModelLoadError)
    assert calls[-1] == "close"
    assert "warm-up" not in calls or warm_up_s > 0


def test_inline_load_refuses_while_the_audio_cache_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIBROSA_CACHE_DIR", "/anywhere")
    monkeypatch.delitem(sys.modules, "librosa._cache", raising=False)
    calls: list[str] = []

    with pytest.raises(AnalysisUsageError) as raised:
        analyzer_module._InlineSession(
            _request(), lambda request: calls.append("loader"), 10.0  # type: ignore[arg-type,return-value]
        )

    assert calls == []
    assert "LIBROSA_CACHE_DIR" in str(raised.value)
    assert "/anywhere" not in str(raised.value)
