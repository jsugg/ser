"""The one way SER imports a library that compiles code with numba (ADR 0001, D3).

Importing such a library can compile, and so read numba's cache, at once: librosa does
when ``EAGER_IMPORT`` is set. Unless the analyser's trust policy is installed, every
cache numba makes during the import compiles in memory, reading and writing nothing;
the analyser's next load rebinds those caches to its policy. Only the standard library
is imported here, so any module can use it.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
import threading
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

__all__ = ["LOCK", "deferred_class", "import_numerical", "plain_new", "register_policy"]

# Held while caches are being switched; reentrant, as a load may import inside it.
LOCK = threading.RLock()
_installed: list[object] = []
_deferred: list[type] = []


def plain_new(cls: Any, *args: Any, **kwargs: Any) -> Any:
    """The constructor numba's cache class has when nothing replaces it.

    Deleting an assigned ``__new__`` leaves a slot that passes the arguments on to
    ``object.__new__``, which refuses them.
    """
    return object.__new__(cls)


def register_policy(policy: object) -> Callable[[], None]:
    """Records that the analyser's trust policy is in force; returns the undo."""
    _installed.append(policy)
    return lambda: _installed.remove(policy)


def deferred_class(cache: object) -> type | None:
    """The cache class numba asked for, if ``cache`` was deferred during an import."""
    if _deferred and isinstance(cache, _deferred[0]):
        return getattr(cache, "numba_class", None)
    return None


def _defer(caching: ModuleType) -> Callable[[], None]:
    if not _deferred:
        _deferred.append(type("_Deferred", (caching.NullCache,), {"numba_class": None}))
    deferred = _deferred[0]
    previous = caching.Cache.__dict__.get("__new__", plain_new)

    def new(cls: Any, py_func: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(cls, "_set_up", None) is not None:
            return object.__new__(cls)
        cache = deferred()
        cache.numba_class = cls
        return cache

    caching.Cache.__new__ = new

    def restore() -> None:
        caching.Cache.__new__ = previous

    return restore


class _Loader(importlib.abc.Loader):
    def __init__(self, loader: importlib.abc.Loader, done: list[Callable[[], None]]) -> None:
        self._loader, self._done = loader, done

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        return self._loader.create_module(spec)

    def exec_module(self, module: ModuleType) -> None:
        self._loader.exec_module(module)
        self._done.append(_defer(module))


class _AfterCaching(importlib.abc.MetaPathFinder):
    """Defers numba's caches the moment its caching module has run, before any use."""

    def __init__(self) -> None:
        self.done: list[Callable[[], None]] = []

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != "numba.core.caching":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, self.done)
        return spec


def import_numerical(name: str) -> ModuleType:
    """Imports ``name`` so that nothing compiled during the import reads numba's cache."""
    module = sys.modules.get(name)
    if module is not None:
        return module
    with LOCK:
        if _installed:
            return importlib.import_module(name)
        caching = sys.modules.get("numba.core.caching")
        finder = None
        if caching is not None:
            undo = [_defer(caching)]
        else:
            finder = _AfterCaching()
            undo = finder.done
            sys.meta_path.insert(0, finder)
        try:
            return importlib.import_module(name)
        finally:
            if finder is not None:
                sys.meta_path.remove(finder)
            for restore in undo:
                restore()
