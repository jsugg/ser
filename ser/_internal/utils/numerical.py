"""The one way SER imports a library that compiles code with numba (ADR 0001, D3).

numba's cache constructor is replaced once, by one that acts only for functions defined
in ``PACKAGES``. For those it applies the analyser's trust policy while one is in force,
and otherwise defers: the cache compiles in memory and reads and writes nothing until the
next load rebinds it. For every other function it does exactly what numba would. Before
anything is replaced, every numba name SER relies on is checked; if one is missing,
nothing is changed and the analyser refuses to load. Only the standard library is
imported here, so any module can use it.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import os
import sys
import threading
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from types import ModuleType
from typing import Any

__all__ = [
    "INTERFACE",
    "INTERFACE_MODULES",
    "LOCK",
    "PACKAGES",
    "TESTED_NUMBA",
    "deferred_class",
    "ensure_constructor",
    "fnv_hashing_warning_ignored",
    "import_numerical",
    "interface_problem",
    "owned",
    "register_policy",
    "silence_fnv_hashing_warning",
]

# The packages whose compiled functions the analyser's policy governs; SER imports each
# only through import_numerical.
PACKAGES: tuple[str, ...] = ("librosa",)
# Every numba name the policy relies on: module, attribute, and that attribute's members.
INTERFACE: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("numba.core.caching", "Cache", ("load_overload", "save_overload")),
    ("numba.core.caching", "NullCache", ()),
    ("numba.core.caching", "FunctionCache", ("_impl_class",)),
    ("numba.core.caching", "CacheImpl", ("get_filename_base",)),
    (
        "numba.core.caching",
        "IndexDataCacheFile",
        (
            "_load_index",
            "_load_data",
            "_save_index",
            "_save_data",
            "_data_name",
            "_data_path",
            "_open_for_write",
        ),
    ),
    (
        "numba.core.caching",
        "UserProvidedCacheLocator",
        ("from_function", "get_cache_path", "get_source_stamp", "get_suitable_cache_subpath"),
    ),
    ("numba.core.caching", "_cache_log", ()),
    ("numba.core.dispatcher", "Dispatcher", ("enable_caching",)),
    ("numba.np.ufunc.ufuncbuilder", "UFuncDispatcher", ("enable_caching",)),
)
# The modules of INTERFACE that importing numba's caching module does not promise to load.
INTERFACE_MODULES: tuple[str, ...] = ("numba.core.dispatcher", "numba.np.ufunc.ufuncbuilder")
TESTED_NUMBA = ("0.63.1",)
_FNV_HASHING_WARNING_PATTERN = r"^FNV hashing is not implemented in Numba"

LOCK = threading.RLock()
_policies: list[object] = []
_constructor: dict[str, Any] = {}


def silence_fnv_hashing_warning() -> None:
    """Install the FNV hashing warning filter in a process SER owns."""
    warnings.filterwarnings("ignore", message=_FNV_HASHING_WARNING_PATTERN, category=UserWarning)


@contextmanager
def fnv_hashing_warning_ignored() -> Iterator[None]:
    """Ignore the FNV hashing warning for the duration of a SER operation."""
    with warnings.catch_warnings():
        silence_fnv_hashing_warning()
        yield


def _numba_version() -> str:
    try:
        return version("numba")
    except PackageNotFoundError:
        return "unknown"


def interface_problem(*, modules: Sequence[str] | None = None) -> str | None:
    """Why this numba cannot be used under the policy, or ``None``.

    Only modules already imported are looked at, unless ``modules`` names them.
    """
    for module_name, attribute, members in INTERFACE:
        module = sys.modules.get(module_name)
        if module is None and modules is not None and module_name in modules:
            module = importlib.import_module(module_name)
        if module is None:
            continue
        value = getattr(module, attribute, None)
        missing = (
            attribute
            if value is None
            else next((member for member in members if not hasattr(value, member)), None)
        )
        if missing is not None:
            name = attribute if missing == attribute else f"{attribute}.{missing}"
            return (
                f"numba {_numba_version()} has no {module_name}.{name}: this SER version"
                " cannot guarantee its compiled-code rule with it (tested with numba"
                f" {', '.join(TESTED_NUMBA)})."
            )
    return None


def owned(py_func: Any) -> bool:
    """Whether ``py_func`` belongs to one of ``PACKAGES``."""
    module = getattr(py_func, "__module__", None) or ""
    return any(module == name or module.startswith(name + ".") for name in PACKAGES)


def register_policy(policy: object) -> Callable[[], None]:
    """Records that the analyser's trust policy is in force; returns the undo."""
    with LOCK:
        _policies.append(policy)

    def unregister() -> None:
        with LOCK:
            _policies.remove(policy)

    return unregister


def deferred_class(cache: object) -> type | None:
    """The cache class numba asked for, if ``cache`` was deferred."""
    deferred = _constructor.get("deferred")
    if deferred is not None and isinstance(cache, deferred):
        return getattr(cache, "numba_class", None)
    return None


def ensure_constructor(caching: ModuleType) -> Callable[[], None] | None:
    """Replaces numba's cache constructor unless done; returns the undo if done now.

    The caller has checked the interface.
    """
    with LOCK:
        if _constructor:
            return None
        previous = caching.Cache.__dict__.get("__new__")
        deferred = type("_Deferred", (caching.NullCache,), {"numba_class": None})

        def new(cls: Any, py_func: Any, *args: Any, **kwargs: Any) -> Any:
            if getattr(cls, "_set_up", None) is None and owned(py_func):
                policies = tuple(_policies)
                if policies:
                    return policies[-1].new_cache(cls, py_func)  # type: ignore[attr-defined]
                cache = deferred()
                cache.numba_class = cls
                return cache
            if previous is not None:
                return previous(cls, py_func, *args, **kwargs)
            return object.__new__(cls)

        caching.Cache.__new__ = new
        _constructor.update(new=new, deferred=deferred)

        def undo() -> None:
            with LOCK:
                if previous is None:
                    # Deleting an assigned __new__ would leave a slot that passes the
                    # arguments on to object.__new__.
                    caching.Cache.__new__ = _plain_new
                else:
                    caching.Cache.__new__ = previous
                _constructor.clear()

        return undo


def _plain_new(cls: Any, *args: Any, **kwargs: Any) -> Any:
    return object.__new__(cls)


def _prepare(caching: ModuleType) -> str | None:
    """Replaces the constructor if every name relied on is there; returns why not."""
    problem = interface_problem()
    if problem is None:
        ensure_constructor(caching)
    return problem


class _Loader(importlib.abc.Loader):
    def __init__(self, loader: importlib.abc.Loader) -> None:
        self._loader = loader

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        return self._loader.create_module(spec)

    def exec_module(self, module: ModuleType) -> None:
        self._loader.exec_module(module)
        _prepare(module)


class _AfterCaching(importlib.abc.MetaPathFinder):
    """Prepares numba's caching module the moment it has run, before it is used."""

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != "numba.core.caching":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


def _initialised(name: str, module: ModuleType) -> ModuleType:
    """Refuses a module whose import this very thread has not finished.

    Another thread's import is waited for by the import lock. That lock is re-entrant, so
    a call made from inside the module's own import gets the module before it has run.
    """
    if getattr(getattr(module, "__spec__", None), "_initializing", False):
        raise ImportError(
            f"{name} is still being imported by this thread; SER cannot use it before its"
            " import has finished.",
            name=name,
        )
    return module


def import_numerical(name: str) -> ModuleType:
    """Imports ``name`` so that nothing it compiles reads numba's cache outside the policy.

    The standard import machinery does the waiting when another thread is importing it;
    a module this thread is still importing is refused.
    """
    caching = sys.modules.get("numba.core.caching")
    if caching is None and os.environ.get("EAGER_IMPORT"):
        # An eager import compiles at once: numba is imported and checked first, so an
        # unknown interface refuses the import before anything compiles.
        with fnv_hashing_warning_ignored():
            caching = importlib.import_module("numba.core.caching")
            for module_name in INTERFACE_MODULES:
                importlib.import_module(module_name)
    if caching is not None:
        problem = _prepare(caching)
        if problem is not None and os.environ.get("EAGER_IMPORT"):
            raise ImportError(problem)
        with fnv_hashing_warning_ignored():
            return _initialised(name, importlib.import_module(name))
    # Otherwise nothing should compile while the package is imported; should numba be
    # imported meanwhile after all, its caching module is prepared as soon as it has run.
    finder = _AfterCaching()
    with LOCK:
        sys.meta_path.insert(0, finder)
    try:
        with fnv_hashing_warning_ignored():
            return _initialised(name, importlib.import_module(name))
    finally:
        with LOCK:
            sys.meta_path.remove(finder)
