"""Where start-up may keep compiled code, and the audio data cache kept off (ADR 0001, D3).

numba's cache is unpickled and executed when loaded, so the worker keeps it only in a
directory no other user can read or replace. librosa's data cache would write audio
derived arrays to disk, so analysis never runs with it on. Nothing here imports numba
or librosa at module level: the worker calls these before either is imported.
"""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "WORKER_SUBDIRECTORY",
    "Placement",
    "audio_cache_enabled",
    "choose_compile_cache",
    "disable_audio_cache",
    "install_compile_cache",
]

# In-process numba writes the caller's NUMBA_CACHE_DIR with its own layout and modes;
# the worker keeps its private tree apart from that.
WORKER_SUBDIRECTORY = "ser-analysis-worker"

_LINK = "it is reached through a symbolic link"
_PARENT = "a parent directory can be changed by another user"
_NOT_DIRECTORY = "it is not a directory"
_NOT_OWNED = "it is not owned by the current user"
_SHARED = "it is accessible to the group or to other users"


@dataclass(frozen=True)
class Placement:
    """The chosen compile-cache root, or ``None`` for no cache, and why others were not."""

    root: str | None
    warnings: tuple[str, ...]


class _NotPrivate(Exception):
    pass


def _check_ancestor(info: os.stat_result, uid: int) -> None:
    if stat.S_ISLNK(info.st_mode):
        raise _NotPrivate(_LINK)
    if not stat.S_ISDIR(info.st_mode):
        raise _NotPrivate(_NOT_DIRECTORY)
    sticky = bool(info.st_mode & stat.S_ISVTX)
    if info.st_uid not in (0, uid) or (info.st_mode & 0o022 and not sticky):
        raise _NotPrivate(_PARENT)


def _check_leaf(info: os.stat_result, uid: int) -> None:
    if stat.S_ISLNK(info.st_mode):
        raise _NotPrivate(_LINK)
    if not stat.S_ISDIR(info.st_mode):
        raise _NotPrivate(_NOT_DIRECTORY)
    if info.st_uid != uid:
        raise _NotPrivate(_NOT_OWNED)
    if info.st_mode & 0o077:
        raise _NotPrivate(_SHARED)


def _make_private(path: str, uid: int) -> None:
    """Check every component of ``path`` without following links, creating missing ones 0700.

    Raises ``_NotPrivate`` when another user could read or replace what is kept there,
    ``OSError`` when a missing component cannot be created.
    """
    absolute = Path(os.path.abspath(path))
    components = [*reversed(absolute.parents), absolute]
    for index, component in enumerate(components):
        leaf = index == len(components) - 1
        try:
            info = os.lstat(component)
        except FileNotFoundError:
            try:
                os.mkdir(component, 0o700)
                os.chmod(component, 0o700)
            except FileExistsError:
                pass
            info = os.lstat(component)
        (_check_leaf if leaf else _check_ancestor)(info, uid)


def _usable(path: str, uid: int) -> bool:
    _make_private(path, uid)
    return os.access(path, os.W_OK | os.X_OK)


def choose_compile_cache(
    environ: MutableMapping[str, str], default_root: str, *, uid: int | None
) -> Placement:
    """Pick a private, writable compile-cache root: the caller's, then the analyser's own.

    ``uid`` is ``None`` where ownership cannot be checked; there is then no cache. No
    warning includes a path: they name the setting and the reason only.
    """
    if uid is None:
        return Placement(None, ())
    warnings: list[str] = []
    caller = environ.get("NUMBA_CACHE_DIR")
    if caller:
        try:
            _make_private(caller, uid)
            root = os.path.join(os.path.abspath(caller), WORKER_SUBDIRECTORY)
            if _usable(root, uid):
                return Placement(root, tuple(warnings))
        except _NotPrivate as reason:
            warnings.append(f"NUMBA_CACHE_DIR is not used for compiled code: {reason}.")
        except OSError:
            pass
    try:
        if _usable(default_root, uid):
            return Placement(os.path.abspath(default_root), tuple(warnings))
    except _NotPrivate as reason:
        warnings.append(f"The analyser's own compile cache location is not used: {reason}.")
    except OSError:
        pass
    return Placement(None, tuple(warnings))


def install_compile_cache(root: str | None) -> None:
    """Make every numba cache in this process use ``root`` only, or no cache at all.

    The environment's locator choice and numba's own fallback order are replaced; files
    are created 0600 and directories 0700. Functions decorated earlier, for instance by
    the caller's main module that a spawned worker re-imports, are rebound as well.
    """
    os.umask(0o077)
    os.environ.pop("NUMBA_CACHE_LOCATOR_CLASSES", None)
    if root is None:
        os.environ.pop("NUMBA_CACHE_DIR", None)
    else:
        os.environ["NUMBA_CACHE_DIR"] = root

    import inspect

    from numba.core import caching, config

    uid = os.getuid() if hasattr(os, "getuid") else None

    class _PrivateLocator(caching.UserProvidedCacheLocator):
        def __init__(self, py_func: Any, py_file: str) -> None:
            assert root is not None
            self._py_file = py_file
            self._lineno = py_func.__code__.co_firstlineno
            self._cache_path = os.path.join(root, self.get_suitable_cache_subpath(py_file))

        @classmethod
        def from_function(cls, py_func: Any, py_file: str) -> Any:
            return super(caching.UserProvidedCacheLocator, cls).from_function(py_func, py_file)

        def ensure_cache_path(self) -> None:
            if uid is None:
                raise OSError("ownership cannot be checked")
            try:
                if not _usable(self._cache_path, uid):
                    raise OSError("not writable")
            except _NotPrivate as reason:
                raise OSError(str(reason)) from None

    def _cache_new(cls: type, py_func: Any, *args: Any, **kwargs: Any) -> Any:
        if root is None:
            return caching.NullCache()
        try:
            locator = _PrivateLocator.from_function(py_func, inspect.getfile(py_func))
        except Exception:
            locator = None
        if locator is None:
            return caching.NullCache()
        # numba re-reads its environment and .numba_config.yaml on every compile.
        config.CACHE_LOCATOR_CLASSES = ""  # pyright: ignore[reportAttributeAccessIssue]
        return object.__new__(cls)

    caching.CacheImpl._locator_classes = [_PrivateLocator]
    caching.Cache.__new__ = _cache_new  # pyright: ignore[reportAttributeAccessIssue]

    import gc

    from numba.core.dispatcher import Dispatcher

    for candidate in gc.get_objects():
        if isinstance(candidate, Dispatcher) and not isinstance(
            candidate._cache, caching.NullCache
        ):
            try:
                candidate.enable_caching()
            except Exception:
                candidate._cache = caching.NullCache()


def disable_audio_cache(environ: MutableMapping[str, str]) -> None:
    """Keep librosa's data cache off in this process; call before librosa is imported."""
    environ.pop("LIBROSA_CACHE_DIR", None)
    if audio_cache_enabled(environ):
        raise RuntimeError("librosa's data cache was turned on before the worker could stop it")


def audio_cache_enabled(environ: MutableMapping[str, str]) -> bool:
    """Whether librosa caches results on disk here, as loaded or as it would load."""
    loaded = sys.modules.get("librosa._cache")
    if loaded is not None:
        return getattr(loaded.cache.memory, "location", None) is not None
    return bool(environ.get("LIBROSA_CACHE_DIR"))
