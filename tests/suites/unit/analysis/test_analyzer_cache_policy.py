"""Where start-up may write, decided without a real start (ADR 0001, D3, D14).

The placement and per-file cases run in this process on temporary directories. The
trust cases compile one tiny function in a fresh interpreter under the disk probe,
through the inline session and through the worker's placement, which is where numba is
first imported. The order, deadline and refusal cases use fake loaders. None of them
compiles the analyser's feature code.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import weakref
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


def _faked_ancestors(base: Path, owners: dict[Path, int] | None = None) -> Any:
    """``os.lstat`` for the placement checks: every directory above ``base`` appears as a
    root-owned 0755 directory, and each path in ``owners`` with that owner, so no test
    depends on who owns the directories of the machine it runs on."""
    real = os.lstat
    above = str(base)
    faked = {str(path): uid for path, uid in (owners or {}).items()}

    def lstat(path: Any) -> os.stat_result:
        name = os.path.abspath(os.fspath(path))
        if name in faked:
            info = tuple(real(name))
            return os.stat_result(info[:4] + (faked[name],) + info[5:10])
        if name != above and (name == os.sep or above.startswith(name.rstrip(os.sep) + os.sep)):
            return os.stat_result((stat.S_IFDIR | 0o755, 0, 0, 2, 0, 0, 0, 0, 0, 0))
        return real(path)

    return lstat


@pytest.fixture(autouse=True)
def _own_hierarchy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache_policy, "_lstat", _faked_ancestors(tmp_path))


def _choose(
    tmp_path: Path, caller: Path | None, *, uid: int | None = None
) -> cache_policy.Placement:
    environ = {} if caller is None else {"NUMBA_CACHE_DIR": str(caller)}
    return cache_policy.choose_compile_cache(
        environ, str(tmp_path / "user-cache"), uid=os.getuid() if uid is None else uid
    )


def _default(tmp_path: Path) -> str:
    return str(tmp_path / "user-cache" / cache_policy.NAMESPACE)


def _content(path: Path, info: os.stat_result) -> str:
    if stat.S_ISLNK(info.st_mode):
        return os.readlink(path)
    if stat.S_ISREG(info.st_mode):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return ""


def _snapshot(root: Path) -> list[tuple[str, int, int, int, str]]:
    """Name, mode, size, modification time and content digest of everything below ``root``."""
    return [
        (
            name,
            (info := (root / name).lstat()).st_mode,
            info.st_size,
            info.st_mtime_ns,
            _content(root / name, info),
        )
        for name in tree(root)
    ]


def _entries(root: Path) -> dict[int, tuple[int, int, int, int, str]]:
    """Every file or link below ``root`` by inode, whatever its name now."""
    found = {}
    for name in tree(root):
        info = (root / name).lstat()
        if not stat.S_ISDIR(info.st_mode):
            found[info.st_ino] = (
                info.st_mode,
                info.st_nlink,
                info.st_size,
                info.st_mtime_ns,
                _content(root / name, info),
            )
    return found


# Placement ------------------------------------------------------------------------


@_POSIX
def test_a_private_caller_location_gets_a_new_private_namespace(tmp_path: Path) -> None:
    caller = _private(tmp_path / "caller", 0o755)

    placement = _choose(tmp_path, caller)

    assert placement.root == str(caller / cache_policy.NAMESPACE)
    assert _mode(caller / cache_policy.NAMESPACE) == 0o700
    assert placement.warnings == ()


@_POSIX
@pytest.mark.parametrize(
    "make",
    [
        lambda p: _private(p, 0o770),
        lambda p: _private(p, 0o777),
        lambda p: _private(_private(p.parent, 0o775) / p.name),
        lambda p: _private(_private(p.parent, 0o757) / p.name),
    ],
    ids=["group-writable", "world-writable", "group-writable-parent", "world-writable-parent"],
)
def test_a_caller_location_others_can_change_is_refused_and_left_alone(
    tmp_path: Path, make: Any
) -> None:
    caller = _private(tmp_path / "shared") / "caller"
    make(caller)

    placement = _choose(tmp_path, caller)

    assert placement.root == _default(tmp_path)
    assert len(placement.warnings) == 1
    assert "can be changed by another user" in placement.warnings[0]
    assert str(caller / cache_policy.NAMESPACE) in placement.warnings[0]
    assert tree(caller) == []


@_POSIX
def test_a_caller_location_reached_through_a_link_is_refused(tmp_path: Path) -> None:
    target = _private(tmp_path / "target")
    link = tmp_path / "link"
    link.symlink_to(target)

    placement = _choose(tmp_path, link)

    assert placement.root == _default(tmp_path)
    assert "symbolic link" in placement.warnings[0]
    assert tree(target) == []


@_POSIX
def test_locations_owned_by_another_user_are_refused(tmp_path: Path) -> None:
    caller = _private(tmp_path / "caller")

    placement = _choose(tmp_path, caller, uid=os.getuid() + 1)

    assert placement.root is None
    assert len(placement.warnings) == 2
    assert all("can be changed by another user" in warning for warning in placement.warnings)
    assert tree(caller) == []


@_POSIX
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere")
def test_a_root_owned_location_that_cannot_hold_the_namespace_falls_back_silently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    system = _private(tmp_path / "system", 0o555)
    monkeypatch.setattr(cache_policy, "_lstat", _faked_ancestors(tmp_path, {system: 0}))

    placement = _choose(tmp_path, system)

    assert placement.root == _default(tmp_path)
    assert placement.warnings == ()


@_POSIX
def test_a_root_owned_ancestor_is_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    system = _private(tmp_path / "system", 0o755)
    caller = _private(system / "caller")
    monkeypatch.setattr(cache_policy, "_lstat", _faked_ancestors(tmp_path, {system: 0}))

    placement = _choose(tmp_path, caller)

    assert placement.root == str(caller / cache_policy.NAMESPACE)
    assert placement.warnings == ()


@_POSIX
@pytest.mark.parametrize("kind", ["overflow-uid", "other-account"])
def test_an_ancestor_owned_by_any_other_account_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # 65534 is how a user namespace shows the real root's files.
    owner = 65534 if kind == "overflow-uid" and os.getuid() != 65534 else os.getuid() + 1
    system = _private(tmp_path / "system", 0o755)
    caller = _private(system / "caller")
    monkeypatch.setattr(cache_policy, "_lstat", _faked_ancestors(tmp_path, {system: owner}))

    placement = _choose(tmp_path, caller)

    assert placement.root == _default(tmp_path)
    assert len(placement.warnings) == 1
    assert "can be changed by another user" in placement.warnings[0]
    assert str(system) in placement.warnings[0]
    assert tree(caller) == []


@_POSIX
def test_missing_locations_are_created_private_under_a_permissive_umask(tmp_path: Path) -> None:
    with _umask(0o002):
        placement = _choose(tmp_path, None)

    assert placement.root == _default(tmp_path)
    for created in ("user-cache", f"user-cache/{cache_policy.NAMESPACE}"):
        assert _mode(tmp_path / created) == 0o700
    assert placement.warnings == ()


@_POSIX
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere")
def test_an_unwritable_caller_location_falls_back_without_a_warning(tmp_path: Path) -> None:
    caller = _private(tmp_path / "caller", 0o500)

    placement = _choose(tmp_path, caller)

    assert placement.root == _default(tmp_path)
    assert placement.warnings == ()


@_POSIX
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere")
def test_no_cache_when_no_private_location_is_writable(tmp_path: Path) -> None:
    _private(tmp_path / "user-cache", 0o500)

    placement = _choose(tmp_path, None)

    assert placement == cache_policy.Placement(None, ())


def test_no_cache_where_ownership_cannot_be_checked(tmp_path: Path) -> None:
    placement = cache_policy.choose_compile_cache(
        {"NUMBA_CACHE_DIR": str(_private(tmp_path / "caller"))}, str(tmp_path / "d"), uid=None
    )

    assert placement.root is None
    assert tree(tmp_path / "caller") == []


@_POSIX
def test_the_default_location_is_refused_below_a_shared_parent(tmp_path: Path) -> None:
    _private(tmp_path / "user-cache", 0o775)

    placement = _choose(tmp_path, None)

    assert placement.root is None
    assert "can be changed by another user" in placement.warnings[0]
    assert tree(tmp_path / "user-cache") == []


@_POSIX
@pytest.mark.parametrize("mode", [0o750, 0o755, 0o770, 0o777])
def test_a_namespace_found_with_wider_permissions_is_refused_and_never_modified(
    tmp_path: Path, mode: int
) -> None:
    namespace = _private(_private(tmp_path / "user-cache") / cache_policy.NAMESPACE, mode)
    (namespace / "entry.nbi").write_bytes(b"x")
    before = _snapshot(namespace)

    placement = _choose(tmp_path, None)

    assert placement.root is None
    assert len(placement.warnings) == 1
    assert str(namespace) in placement.warnings[0]
    assert "Delete it; a new private one is created on the next run." in placement.warnings[0]
    assert _mode(namespace) == mode
    assert _snapshot(namespace) == before


@_POSIX
@pytest.mark.parametrize(
    ("caller", "legacy"),
    [(False, ("ser", "numba")), (True, (cache_policy.LEGACY_CALLER_SUBDIRECTORY,))],
    ids=["user-cache", "caller"],
)
def test_an_earlier_versions_directory_is_named_once_and_never_used_or_modified(
    tmp_path: Path, caller: bool, legacy: tuple[str, ...]
) -> None:
    base = _private(tmp_path / ("caller" if caller else "user-cache"))
    old = _private(base.joinpath(*legacy), 0o775)
    (old / "entry.nbi").write_bytes(b"x")
    (old / "entry.nbi").chmod(0o666)
    before = _snapshot(base / legacy[0])

    first = _choose(tmp_path, base if caller else None)
    second = _choose(tmp_path, base if caller else None)

    assert first.root == second.root == str(base / cache_policy.NAMESPACE)
    assert len(first.warnings) == 1
    assert str(old) in first.warnings[0]
    assert "delete it" in first.warnings[0]
    assert second.warnings == ()
    assert _snapshot(base / legacy[0]) == before
    assert tree(base / cache_policy.NAMESPACE) == []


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
    monkeypatch.setattr(cache_policy, "install", lambda cache, **_: installed.append(cache.root))

    worker_module._place_compile_cache()

    expected = {
        "caller": str(caller / cache_policy.NAMESPACE),
        "user-cache": str(xdg / cache_policy.NAMESPACE),
        "nowhere": None,
    }[case]
    assert installed == [expected]


# Each file, checked on the open file before it is read ------------------------------


def _fifo(path: Path) -> bool:
    os.mkfifo(path, 0o600)
    return True


def _trusted_tree(tmp_path: Path) -> tuple[cache_policy.CompileCache, Path]:
    root = _private(tmp_path / "root")
    sub = _private(root / "sub")
    entry = sub / "entry.nbc"
    entry.write_bytes(b"payload")
    entry.chmod(0o600)
    return cache_policy.CompileCache(str(root), os.getuid(), ()), entry


@_POSIX
def test_a_private_regular_file_is_read(tmp_path: Path) -> None:
    cache, entry = _trusted_tree(tmp_path)

    assert cache.read(str(entry)) == b"payload"
    assert cache.notices() == ()


@_POSIX
@pytest.mark.parametrize(
    ("spoil", "reason"),
    [
        (lambda e: e.chmod(0o620), "can be changed by the group or other users"),
        (lambda e: e.chmod(0o666), "can be changed by the group or other users"),
        (lambda e: os.link(e, e.with_name("other")), "has more than one name"),
        (
            lambda e: (e.rename(e.with_name("real")), e.symlink_to(e.with_name("real"))),
            "symbolic link",
        ),
        (lambda e: (e.unlink(), _fifo(e)), "not a regular file"),
        (
            lambda e: (
                e.parent.rename(e.parent.with_name("moved")),
                e.parent.symlink_to(e.parent.with_name("moved")),
            ),
            "symbolic link",
        ),
        (lambda e: e.parent.chmod(0o770), "accessible to the group or to other users"),
    ],
    ids=[
        "group-writable",
        "world-writable",
        "hard-link",
        "link",
        "fifo",
        "linked-directory",
        "shared-directory",
    ],
)
def test_a_file_that_fails_the_check_is_not_read_and_said_once(
    tmp_path: Path, spoil: Any, reason: str
) -> None:
    cache, entry = _trusted_tree(tmp_path)
    spoil(entry)
    root = tmp_path / "root"
    before = _entries(root)
    parent = entry.parent.lstat()
    in_directory = stat.S_ISLNK(parent.st_mode) or bool(parent.st_mode & 0o077)

    with pytest.raises(OSError) as raised:
        cache.read(str(entry))
    assert not isinstance(raised.value, FileNotFoundError)
    # A rejected file is set aside under a name numba never reads; one in a rejected
    # directory stays where it is. Neither is changed.
    if in_directory:
        with pytest.raises(OSError) as again:
            cache.read(str(entry))
        assert not isinstance(again.value, FileNotFoundError)
        assert entry.name in os.listdir(entry.parent)
    else:
        with pytest.raises(FileNotFoundError):
            cache.read(str(entry))
        assert [n for n in os.listdir(entry.parent) if n.startswith(f"{entry.name}.rejected.")]
    assert _entries(root) == before
    assert len(cache.notices()) == 1
    assert reason in cache.notices()[0]
    assert str(root) in cache.notices()[0]


@_POSIX
def test_a_file_owned_by_another_user_fails_the_check(tmp_path: Path) -> None:
    _, entry = _trusted_tree(tmp_path)

    assert cache_policy.untrusted_file(entry.lstat(), os.getuid()) is None
    reason = cache_policy.untrusted_file(entry.lstat(), os.getuid() + 1)

    assert reason is not None and "not owned by the current user" in reason


@_POSIX
def test_a_missing_file_is_an_ordinary_miss(tmp_path: Path) -> None:
    cache, entry = _trusted_tree(tmp_path)

    with pytest.raises(FileNotFoundError):
        cache.read(str(entry.with_name("absent")))
    assert cache.notices() == ()


@_POSIX
def test_a_path_outside_the_namespace_is_not_read(tmp_path: Path) -> None:
    cache, _ = _trusted_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.write_bytes(b"x")
    outside.chmod(0o600)

    with pytest.raises(OSError):
        cache.read(str(outside))


# The trust decision in a fresh interpreter, inline and in the worker ----------------

_COMPILE = r"""
import json, logging, os, sys
from types import SimpleNamespace

mode, root_hint, source = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, source)
notices = []
above = os.environ["SER_TEST_ABOVE"]
if above:
    import stat

    from ser._internal.analysis import cache_policy as _policy

    _real = os.lstat

    def _above(path):
        name = os.path.abspath(os.fspath(path))
        if name != above and (name == os.sep or above.startswith(name.rstrip(os.sep) + os.sep)):
            return os.stat_result((stat.S_IFDIR | 0o755, 0, 0, 2, 0, 0, 0, 0, 0, 0))
        return _real(path)

    _policy._lstat = _above


class _Keep(logging.Handler):
    def emit(self, record):
        notices.append(record.getMessage())


logging.getLogger("ser").addHandler(_Keep())
if os.environ.get("SER_TEST_DECORATE_FIRST"):
    import tiny

if mode == "worker":
    from ser._internal.analysis import worker

    placed = worker._place_compile_cache()
    import tiny

    value = tiny.plus_one(1)
    notices.extend(placed.notices())
else:
    from ser._internal.analysis import analyzer

    class Backend:
        def warm_up(self, *, deadline_monotonic_s):
            self.value = tiny.plus_one(1)

        def close(self):
            pass

    def loader(request):
        global tiny
        import tiny

        return Backend()

    request = SimpleNamespace(manifest=SimpleNamespace(identity=SimpleNamespace(labels=())))
    session = analyzer._InlineSession(request, loader, 600.0)
    value = session._backend.value
    if os.environ.get("SER_TEST_DECORATE_AFTER"):
        import later

        print(json.dumps({"later": later.plus_one(1), "cache": type(later.plus_one._cache).__name__}))

function = tiny.plus_one
print(json.dumps({
    "value": value,
    "cache": type(function._cache).__name__,
    "hits": sum(function.stats.cache_hits.values()),
    "notices": notices,
}))
"""

_TINY = "from numba import njit\n\n\n@njit(cache=True)\ndef plus_one(x):\n    return x + 1\n"


class _Compile:
    def __init__(self, tmp_path: Path) -> None:
        self.dirs = {
            name: _private(tmp_path / name)
            for name in ("home", "cwd", "tmpdir", "xdg", "src", "probe", "caller")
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
            # Directories above the case's own are not the test's to judge.
            "SER_TEST_ABOVE": str(tmp_path),
        }

    @property
    def namespace(self) -> Path:
        return self.dirs["caller"] / cache_policy.NAMESPACE

    def run(
        self, mode: str = "worker", *, allow: list[Path], watch: list[Path] = ()  # type: ignore[assignment]
    ) -> dict[str, Any]:
        self.log.unlink(missing_ok=True)
        env = self.env | {
            "SER_PROBE_ALLOW": os.pathsep.join(str(path) for path in allow),
            "SER_PROBE_READS": os.pathsep.join(str(path) for path in watch),
        }
        completed = subprocess.run(
            [sys.executable, str(self.driver), mode, "", str(self.dirs["src"])],
            cwd=self.dirs["cwd"],
            env=env,
            capture_output=True,
            text=True,
            timeout=_RUN_TIMEOUT_S,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr[-4000:]
        self.log.parent.joinpath("stdout").write_text(completed.stdout)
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

    def reads(self) -> list[str]:
        return [str(entry["read"]) for entry in read_log(self.log) if "read" in entry]

    def untouched(self, *names: str) -> None:
        for name in names:
            assert tree(self.dirs[name]) == (["tiny.py"] if name == "src" else []), name

    def prepare(self, mode: str) -> None:
        first = self.run(mode, allow=[self.dirs["caller"]])
        second = self.run(mode, allow=[self.dirs["caller"]])
        assert (first["hits"], second["hits"]) == (0, 1)
        assert first["notices"] == second["notices"] == []


_MODES = pytest.mark.parametrize("mode", ["inline", "worker"])
_FRESH = [
    _POSIX,
    pytest.mark.skipif(sys.platform != "linux", reason="the probe's O_TMPFILE refusal is Linux"),
]


@pytest.mark.parametrize("mode", ["inline", "worker"])
@_FRESH[0]
@_FRESH[1]
def test_compiled_code_goes_only_to_the_new_namespace_whatever_the_locator_setting(
    tmp_path: Path, mode: str
) -> None:
    case = _Compile(tmp_path)

    with _umask(0o002):
        first = case.run(mode, allow=[case.namespace])
        second = case.run(mode, allow=[case.namespace])

    assert (first["value"], first["cache"], first["hits"]) == (2, "_TrustedCache", 0)
    assert (second["cache"], second["hits"], second["notices"]) == ("_TrustedCache", 1, [])
    assert case.refused() == []
    assert [path for path in case.accepted() if not under(path, case.namespace)] == []
    written = [case.namespace / name for name in tree(case.namespace)]
    assert any(path.suffix == ".nbi" for path in written)
    for path in written:
        assert _mode(path) == (0o700 if path.is_dir() else 0o600), path
    case.untouched("src", "home", "cwd", "tmpdir", "xdg")


@_MODES
@_FRESH[0]
@_FRESH[1]
def test_a_cache_others_could_write_is_not_read_and_the_code_compiles_in_memory(
    tmp_path: Path, mode: str
) -> None:
    # The first check's case: a 0777 cache directory holding 0666 entries, here both in
    # the namespace and where numba itself would look, so reading either is a cache hit.
    case = _Compile(tmp_path)
    del case.env["NUMBA_CACHE_LOCATOR_CLASSES"]
    case.prepare(mode)
    caller = case.dirs["caller"]
    shutil.copytree(case.namespace, caller, dirs_exist_ok=True)
    for path in [caller, *(caller / name for name in tree(caller))]:
        path.chmod(0o777 if path.is_dir() else 0o666)
    case.dirs["xdg"].chmod(0o500)
    before = _snapshot(caller)

    # Writes there are allowed, so only the trust decision keeps it from being used.
    result = case.run(mode, allow=[caller], watch=[caller])

    assert (result["value"], result["cache"], result["hits"]) == (2, "NullCache", 0)
    assert case.reads() == []
    assert len(result["notices"]) == 1
    assert str(case.namespace) in result["notices"][0]
    assert [path for path in case.accepted() + case.refused() if under(path, caller)] == []
    assert case.accepted() == []
    assert _snapshot(caller) == before


@_MODES
@_FRESH[0]
@_FRESH[1]
@pytest.mark.parametrize("spoil", ["shared-files", "linked-file", "hard-linked-file"])
def test_rejected_entries_are_set_aside_unchanged_and_the_code_compiled_again(
    tmp_path: Path, mode: str, spoil: str
) -> None:
    # A rejected file keeps its inode, bytes, mode and time under a name numba never
    # reads; its own name gets a new private entry, so making the old file private
    # later cannot make another user's bytes trusted.
    case = _Compile(tmp_path)
    case.prepare(mode)
    entries = [case.namespace / name for name in tree(case.namespace)]
    files = [path for path in entries if path.is_file()]
    keep = _private(tmp_path / "keep")
    if spoil == "shared-files":
        for path in files:
            path.chmod(0o666)
    else:
        for path in files:
            copy = keep / path.name
            copy.write_bytes(path.read_bytes())
            copy.chmod(0o600)
            path.unlink()
            if spoil == "linked-file":
                path.symlink_to(copy)
            else:
                os.link(copy, path)
    rejected, kept = _entries(case.namespace), _snapshot(keep)

    spoiled = case.run(mode, allow=[case.namespace])
    after_spoiled = _entries(case.namespace)
    again = case.run(mode, allow=[case.namespace])

    assert (spoiled["value"], spoiled["hits"]) == (2, 0)
    assert len(spoiled["notices"]) == 1
    assert str(case.namespace) in spoiled["notices"][0]
    assert (again["hits"], again["notices"]) == (1, [])
    for entries_now in (after_spoiled, _entries(case.namespace)):
        assert {inode: entries_now.get(inode) for inode in rejected} == rejected
    assert _snapshot(keep) == kept
    for name in tree(case.namespace):
        path = case.namespace / name
        if path.lstat().st_ino in rejected:
            assert ".rejected." in name, name
        elif not path.is_dir():
            info = path.lstat()
            assert stat.S_ISREG(info.st_mode) and info.st_nlink == 1, name
            assert stat.S_IMODE(info.st_mode) == 0o600, name


@_MODES
@_FRESH[0]
@_FRESH[1]
def test_a_rejected_subdirectory_is_not_read_written_or_changed(tmp_path: Path, mode: str) -> None:
    case = _Compile(tmp_path)
    case.prepare(mode)
    subdirectory = case.namespace / tree(case.namespace)[0]
    subdirectory.chmod(0o770)
    before = _snapshot(case.namespace)

    for _ in range(2):
        result = case.run(mode, allow=[case.namespace], watch=[subdirectory])

        assert (result["value"], result["hits"], result["cache"]) == (2, 0, "NullCache")
        assert len(result["notices"]) == 1
        assert str(case.namespace) in result["notices"][0]
        assert case.reads() == []
        assert case.accepted() == []
        assert _snapshot(case.namespace) == before


@_MODES
@_FRESH[0]
@_FRESH[1]
def test_an_earlier_versions_cache_is_named_once_then_not_looked_at(
    tmp_path: Path, mode: str
) -> None:
    case = _Compile(tmp_path)
    case.prepare(mode)
    legacy = case.dirs["caller"] / cache_policy.LEGACY_CALLER_SUBDIRECTORY
    case.namespace.rename(legacy)
    before = _snapshot(legacy)

    first = case.run(mode, allow=[case.namespace], watch=[legacy])
    second = case.run(mode, allow=[case.namespace], watch=[legacy])

    assert (first["value"], first["hits"]) == (2, 0)
    assert len(first["notices"]) == 1
    assert str(legacy) in first["notices"][0]
    assert (second["hits"], second["notices"]) == (1, [])
    assert case.reads() == []
    assert _snapshot(legacy) == before


@_MODES
@_FRESH[0]
@_FRESH[1]
def test_a_fresh_process_compiles_again_after_the_source_changed(tmp_path: Path, mode: str) -> None:
    case = _Compile(tmp_path)
    case.prepare(mode)
    source = case.dirs["src"] / "tiny.py"
    before = source.stat()
    source.write_text(_TINY.replace("x + 1", "x + 2"))
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns + 10**9))
    assert source.stat().st_size == before.st_size

    result = case.run(mode, allow=[case.namespace])

    assert (result["value"], result["hits"]) == (3, 0)


@_FRESH[0]
@_FRESH[1]
def test_after_an_inline_load_the_callers_own_functions_keep_their_settings(
    tmp_path: Path,
) -> None:
    case = _Compile(tmp_path)
    del case.env["NUMBA_CACHE_LOCATOR_CLASSES"]
    case.env["SER_TEST_DECORATE_AFTER"] = "1"
    (case.dirs["src"] / "later.py").write_text(_TINY)
    caller = case.dirs["caller"]

    case.run("inline", allow=[caller])

    later = json.loads(case.log.parent.joinpath("stdout").read_text().splitlines()[0])
    assert later == {"later": 2, "cache": "FunctionCache"}
    outside = [name for name in tree(caller) if not under(str(caller / name), case.namespace)]
    assert any("later.plus_one" in name and name.endswith(".nbi") for name in outside)


@_FRESH[0]
@_FRESH[1]
@pytest.mark.parametrize("blocker", ["file", "shared-directory", "unwritable-directory"])
def test_an_unusable_subdirectory_turns_caching_off_and_nothing_is_written_elsewhere(
    tmp_path: Path, blocker: str
) -> None:
    case = _Compile(tmp_path)
    case.run(allow=[case.namespace])
    subdirectory = case.namespace / next(iter(tree(case.namespace))).split(os.sep)[0]
    for name in reversed(tree(subdirectory)):
        (subdirectory / name).unlink()
    subdirectory.rmdir()
    if blocker == "file":
        subdirectory.write_text("")
    else:
        _private(subdirectory, 0o775 if blocker == "shared-directory" else 0o500)
    before = tree(case.namespace)

    result = case.run(allow=[])

    assert (result["value"], result["cache"]) == (2, "NullCache")
    assert case.accepted() == []
    assert tree(case.namespace) == before
    case.untouched("src", "home", "cwd", "tmpdir", "xdg")


@_FRESH[0]
@_FRESH[1]
def test_no_location_turns_caching_off_whatever_the_environment_says(tmp_path: Path) -> None:
    case = _Compile(tmp_path)
    case.dirs["caller"].chmod(0o500)
    case.dirs["xdg"].chmod(0o500)

    result = case.run(allow=[])

    assert (result["value"], result["cache"]) == (2, "NullCache")
    assert case.accepted() == []
    case.untouched("src", "home", "cwd", "tmpdir", "xdg", "caller")


@_FRESH[0]
@_FRESH[1]
def test_functions_decorated_before_the_policy_is_installed_follow_it(tmp_path: Path) -> None:
    # A spawned worker re-imports the caller's main module first, which may import numba.
    case = _Compile(tmp_path)
    case.env.pop("NUMBA_CACHE_LOCATOR_CLASSES")
    case.env["SER_TEST_DECORATE_FIRST"] = "1"
    caller = case.dirs["caller"]

    first = case.run(allow=[caller])
    second = case.run(allow=[caller])

    assert (first["cache"], first["hits"]) == ("_TrustedCache", 0)
    assert second["hits"] == 1
    assert any(name.endswith(".nbi") for name in tree(case.namespace))
    outside = [name for name in tree(caller) if not under(str(caller / name), case.namespace)]
    assert [name for name in outside if name.endswith((".nbi", ".nbc"))] == []
    case.untouched("src", "home", "cwd", "tmpdir", "xdg")


@_FRESH[0]
@_FRESH[1]
def test_no_location_switches_off_caching_of_functions_already_decorated(tmp_path: Path) -> None:
    case = _Compile(tmp_path)
    case.env.pop("NUMBA_CACHE_LOCATOR_CLASSES")
    case.env["SER_TEST_DECORATE_FIRST"] = "1"
    case.dirs["caller"].chmod(0o770)
    case.dirs["xdg"].chmod(0o500)

    result = case.run(allow=[case.dirs["caller"]])

    assert (result["value"], result["cache"]) == (2, "NullCache")
    assert [name for name in tree(case.dirs["caller"]) if name.endswith((".nbi", ".nbc"))] == []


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

    def place() -> SimpleNamespace:
        calls.append("compile-cache")
        return SimpleNamespace(notices=lambda: ("a notice",))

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


def test_inline_load_is_not_upset_by_dead_weak_references_in_the_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numba.core.dispatcher  # noqa: F401

    class Gone:
        pass

    target = Gone()
    proxy = weakref.proxy(target)
    del target
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(_private(tmp_path / "caller")))
    calls: list[str] = []

    session = analyzer_module._InlineSession(
        _request(), lambda request: _FakeBackend(_Clock(), calls, 0.0), 10.0  # type: ignore[arg-type,return-value]
    )

    assert isinstance(session, analyzer_module._InlineSession)
    assert calls == ["warm-up"]
    assert type(proxy) is weakref.ProxyType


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
