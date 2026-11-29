"""Where start-up keeps compiled code, and the audio data cache kept off (ADR 0001, D3).

numba executes the compiled code it reads from its cache. The analyser therefore reads
it only from a namespace this version creates private, and checks each file on the open
file before reading it; where that cannot be established it compiles in memory. librosa's
data cache would write audio-derived arrays to disk, so analysis never runs with it on.
Nothing here imports numba or librosa at module level: the worker places the cache before
either is imported.
"""

from __future__ import annotations

import contextlib
import errno
import gc
import inspect
import io
import os
import pickle
import stat
import sys
import threading
from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ser._internal.utils import numerical

__all__ = [
    "ANALYSER_MODULES",
    "LEGACY_CALLER_SUBDIRECTORY",
    "NAMESPACE",
    "CompileCache",
    "Placement",
    "audio_cache_enabled",
    "choose_compile_cache",
    "compile_cache",
    "disable_audio_cache",
    "install",
    "installed",
    "untrusted_file",
]

NAMESPACE = "ser-compiled"
# Directories earlier versions kept compiled code in, relative to the same base.
LEGACY_CALLER_SUBDIRECTORY = "ser-analysis-worker"
_LEGACY_DEFAULT = os.path.join("ser", "numba")
# Inline, functions decorated before the load are rebound only if they are the analyser's.
ANALYSER_MODULES = ("librosa", "ser")

_LINK = "it is reached through a symbolic link"
_PARENT = "a parent directory can be changed by another user"
_NOT_DIRECTORY = "it is not a directory"
_NOT_OWNED = "it is not owned by the current user"
_SHARED = "it is accessible to the group or to other users"
_NOT_REGULAR = "it is not a regular file"
_WRITABLE = "it can be changed by the group or other users"
_LINKED = "it has more than one name (a hard link)"
_OUTSIDE = "it is outside the compile cache"

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | _NOFOLLOW
_INSTALL_LOCK = numerical.LOCK
# Every placement check reads directory metadata through this, so tests can describe the
# directories above their own temporary one instead of depending on the machine's.
_lstat = os.lstat


@dataclass(frozen=True)
class Placement:
    """The chosen namespace, or ``None`` for no cache, and why others were not used."""

    root: str | None
    warnings: tuple[str, ...]


class _NotPrivate(Exception):
    def __init__(self, reason: str, directory: str) -> None:
        super().__init__(reason)
        self.reason, self.directory = reason, directory


class _Untrusted(OSError):
    pass


def _check_ancestor(path: str, info: os.stat_result, uid: int) -> None:
    if stat.S_ISLNK(info.st_mode):
        raise _NotPrivate(_LINK, path)
    if not stat.S_ISDIR(info.st_mode):
        raise _NotPrivate(_NOT_DIRECTORY, path)
    sticky = bool(info.st_mode & stat.S_ISVTX)
    if info.st_uid not in (0, uid) or (info.st_mode & 0o022 and not sticky):
        raise _NotPrivate(_PARENT, path)


def _private_directory(info: os.stat_result, uid: int) -> str | None:
    if stat.S_ISLNK(info.st_mode):
        return _LINK
    if not stat.S_ISDIR(info.st_mode):
        return _NOT_DIRECTORY
    if info.st_uid != uid:
        return _NOT_OWNED
    if info.st_mode & 0o077:
        return _SHARED
    return None


def untrusted_file(info: os.stat_result, uid: int) -> str | None:
    """Why a cached file may not be read, or ``None``: the check made on the open file."""
    if not stat.S_ISREG(info.st_mode):
        return _NOT_REGULAR
    if info.st_uid != uid:
        return _NOT_OWNED
    if info.st_mode & 0o022:
        return _WRITABLE
    if info.st_nlink != 1:
        return _LINKED
    return None


def _check_chain(path: str, uid: int) -> None:
    """Checks every component above ``path`` without following links, creating missing ones 0700."""
    for component in reversed(Path(path).parents):
        try:
            info = _lstat(component)
        except FileNotFoundError:
            with contextlib.suppress(FileExistsError):
                os.mkdir(component, 0o700)
                os.chmod(component, 0o700)
            info = _lstat(component)
        _check_ancestor(str(component), info, uid)


def _make_private(path: str, uid: int) -> None:
    """Checks the chain to ``path``; a missing ``path`` is created 0700, an existing one must be."""
    _check_chain(path, uid)
    try:
        info = _lstat(path)
    except FileNotFoundError:
        with contextlib.suppress(FileExistsError):
            os.mkdir(path, 0o700)
            os.chmod(path, 0o700)
        info = _lstat(path)
    reason = _private_directory(info, uid)
    if reason is not None:
        raise _NotPrivate(reason, path)


def _namespace(base: str, legacy: str, uid: int, warnings: list[str]) -> str | None:
    namespace = os.path.join(os.path.abspath(base), NAMESPACE)
    try:
        _check_chain(namespace, uid)
        try:
            info: os.stat_result | None = _lstat(namespace)
        except FileNotFoundError:
            info = None
        if info is None:
            os.mkdir(namespace, 0o700)
            os.chmod(namespace, 0o700)
            info = _lstat(namespace)
            old = os.path.join(os.path.abspath(base), legacy)
            if os.path.lexists(old):
                warnings.append(
                    f"{old} holds compiled code from an earlier version and is no longer"
                    f" used; delete it. Compiled code is now kept in {namespace}."
                )
        reason = _private_directory(info, uid)
        if reason is not None:
            warnings.append(
                f"Compiled code is not read from {namespace}: {reason}. Delete it; a new"
                " private one is created on the next run."
            )
            return None
        if not os.access(namespace, os.W_OK | os.X_OK):
            return None
        return namespace
    except _NotPrivate as refused:
        warnings.append(
            f"Compiled code is not kept in {namespace}: {refused.reason} ({refused.directory})."
            " Make that directory writable by its owner only, or set NUMBA_CACHE_DIR to a"
            " private directory."
        )
    except OSError:
        pass
    return None


def choose_compile_cache(
    environ: MutableMapping[str, str], default_base: str, *, uid: int | None
) -> Placement:
    """Picks the namespace below the caller's ``NUMBA_CACHE_DIR``, then below the user cache.

    ``uid`` is ``None`` where ownership cannot be checked; there is then no cache.
    """
    if uid is None:
        return Placement(None, ())
    warnings: list[str] = []
    caller = environ.get("NUMBA_CACHE_DIR")
    if caller:
        root = _namespace(caller, LEGACY_CALLER_SUBDIRECTORY, uid, warnings)
        if root is not None:
            return Placement(root, tuple(warnings))
    root = _namespace(default_base, _LEGACY_DEFAULT, uid, warnings)
    return Placement(root, tuple(warnings))


class CompileCache:
    """The trust decision: one namespace for the process, and a check of each file read."""

    def __init__(self, root: str | None, uid: int | None, warnings: tuple[str, ...]) -> None:
        self.root = root
        self._uid = uid
        self._notices = list(warnings)
        self._ignored = False
        self._lock = threading.Lock()
        self._classes: dict[Any, Any] = {}

    def notices(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._notices)

    def _ignore(self, path: str, reason: str, aside: str | None = None) -> None:
        with self._lock:
            if not self._ignored:
                self._ignored = True
                kept = f"; it was renamed {aside} and is not read" if aside else ""
                self._notices.append(
                    f"Compiled code in {self.root} was not used and is compiled in memory:"
                    f" {path}: {reason}{kept}. If this repeats, delete {self.root}; a new"
                    " private one is created on the next run."
                )

    def _set_aside(self, path: str, reason: str) -> _Untrusted:
        """Renames a rejected entry, unchanged, to a name numba never reads.

        Its own name then gets a new private entry, so making the rejected file private
        later cannot make its bytes trusted. Returns the error to raise.
        """
        aside = f"{path}.rejected.{os.urandom(4).hex()}"
        try:
            os.rename(path, aside)
        except OSError:
            self._ignore(path, reason)
            return _Untrusted(errno.EEXIST, f"{reason}; left in place")
        self._ignore(path, reason, aside)
        return _Untrusted(errno.EACCES, reason)

    def set_aside_if_untrusted(self, path: str) -> None:
        """Before an entry is written: an existing file there that fails the check is kept,
        and if it cannot be moved aside nothing is written over it."""
        try:
            info = _lstat(path)
        except FileNotFoundError:
            return
        reason = untrusted_file(info, self._uid) if self._uid is not None else _NOT_OWNED
        if reason is not None:
            error = self._set_aside(path, reason)
            if error.errno == errno.EEXIST:
                raise error

    def read(self, path: str) -> bytes:
        """Reads one cached file if it passes the check, made on the file it then reads."""
        if self.root is None or self._uid is None:
            raise _Untrusted(errno.EACCES, "no compile cache")
        relative = os.path.relpath(path, self.root)
        parts = relative.split(os.sep)
        if os.path.isabs(relative) or os.pardir in parts:
            self._ignore(path, _OUTSIDE)
            raise _Untrusted(errno.EACCES, _OUTSIDE)
        try:
            directory = os.open(self.root, _DIRECTORY_FLAGS)
        except OSError as error:
            if error.errno in (errno.ELOOP, errno.ENOTDIR):
                self._ignore(path, _LINK)
                raise _Untrusted(errno.EACCES, _LINK) from None
            raise
        try:
            for part in [None, *parts[:-1]]:
                if part is not None:
                    try:
                        opened = os.open(part, _DIRECTORY_FLAGS, dir_fd=directory)
                    except OSError as error:
                        if error.errno in (errno.ELOOP, errno.ENOTDIR):
                            self._ignore(path, _LINK)
                            raise _Untrusted(errno.EACCES, _LINK) from None
                        raise
                    os.close(directory)
                    directory = opened
                reason = _private_directory(os.fstat(directory), self._uid)
                if reason is not None:
                    self._ignore(path, reason)
                    raise _Untrusted(errno.EACCES, reason)
            try:
                handle = os.open(parts[-1], _FILE_FLAGS, dir_fd=directory)
            except OSError as error:
                if error.errno == errno.ELOOP:
                    raise self._set_aside(path, _LINK) from None
                raise
        finally:
            os.close(directory)
        with os.fdopen(handle, "rb") as file:
            reason = untrusted_file(os.fstat(file.fileno()), self._uid)
            if reason is None:
                return file.read()
        raise self._set_aside(path, reason)

    def ensure_directory(self, path: str) -> None:
        if self.root is None or self._uid is None:
            raise OSError(errno.EACCES, "no compile cache")
        try:
            _make_private(path, self._uid)
        except _NotPrivate as refused:
            self._ignore(refused.directory, refused.reason)
            raise OSError(errno.EACCES, refused.reason) from None
        if not os.access(path, os.W_OK | os.X_OK):
            raise OSError(errno.EACCES, "not writable")

    def trusted_class(self, cls: Any) -> Any:
        cls = getattr(cls, "_numba_class", cls)
        with self._lock:
            trusted = self._classes.get(cls)
            if trusted is None:
                trusted = self._classes[cls] = _trusted_class(cls, self)
            return trusted

    def new_cache(self, cls: Any, py_func: Any) -> Any:
        from numba.core import caching

        if self.root is None:
            return caching.NullCache()
        trusted = self.trusted_class(cls)
        cache = object.__new__(trusted)
        try:
            trusted._set_up(cache, py_func)
        except Exception:
            return caching.NullCache()
        return cache


def _trusted_class(cls: Any, policy: CompileCache) -> Any:
    from numba.core import caching

    assert policy.root is not None
    root: str = policy.root

    class _Locator(caching.UserProvidedCacheLocator):
        def __init__(self, py_func: Any, py_file: str) -> None:
            self._py_file = py_file
            self._lineno = py_func.__code__.co_firstlineno
            self._cache_path = os.path.join(root, self.get_suitable_cache_subpath(py_file))

        @classmethod
        def from_function(cls, py_func: Any, py_file: str) -> Any:
            return super(caching.UserProvidedCacheLocator, cls).from_function(py_func, py_file)

        def ensure_cache_path(self) -> None:
            policy.ensure_directory(self._cache_path)

    class _Impl(cls._impl_class):
        # numba's own constructor consults NUMBA_CACHE_LOCATOR_CLASSES and its fallbacks.
        def __init__(self, py_func: Any) -> None:
            self._lineno = py_func.__code__.co_firstlineno
            qualname = getattr(py_func, "__qualname__", py_func.__name__)
            source = inspect.getfile(py_func)
            locator = _Locator.from_function(py_func, source)
            if locator is None:
                raise RuntimeError("no private cache location")
            self._locator = locator
            module = os.path.splitext(os.path.basename(source))[0]
            self._filename_base = self.get_filename_base(
                f"{module}.{qualname}", getattr(sys, "abiflags", "")
            )

    class _File(caching.IndexDataCacheFile):
        def _load_index(self) -> dict[Any, Any]:
            try:
                stream = io.BytesIO(policy.read(self._index_path))
            except FileNotFoundError:
                return {}
            except OSError:
                return {}
            version = pickle.load(stream)
            if version != self._version:
                return {}
            source_stamp, overloads = pickle.loads(stream.read())
            caching._cache_log("[cache] index loaded from %r", self._index_path)
            if source_stamp != self._source_stamp:
                return {}
            return overloads  # type: ignore[no-any-return]

        def _load_data(self, name: str) -> Any:
            path = self._data_path(name)
            data = pickle.loads(policy.read(path))
            caching._cache_log("[cache] data loaded from %r", path)
            return data

        @contextlib.contextmanager
        def _open_for_write(self, filepath: str) -> Iterator[Any]:
            temporary = f"{filepath}.tmp.{os.urandom(8).hex()}"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW
            try:
                with os.fdopen(os.open(temporary, flags, 0o600), "wb") as file:
                    yield file
                policy.set_aside_if_untrusted(filepath)
                os.replace(temporary, filepath)
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(temporary)
                raise

    def save_overload(self: Any, sig: Any, data: Any) -> None:
        # A directory that fails the check is not written: the code stays in memory.
        try:
            cls.save_overload(self, sig, data)
        except OSError:
            pass

    def _set_up(self: Any, py_func: Any) -> None:
        cls.__init__(self, py_func)
        self._cache_file = _File(
            cache_path=self._cache_path,
            filename_base=self._impl.filename_base,
            source_stamp=self._impl.locator.get_source_stamp(),
        )

    return type(
        "_TrustedCache",
        (cls,),
        {
            "_impl_class": _Impl,
            "_numba_class": cls,
            "_set_up": _set_up,
            "save_overload": save_overload,
            "__init__": lambda self, *args, **kwargs: None,
        },
    )


def compile_cache(environ: MutableMapping[str, str]) -> CompileCache:
    """The one trust decision every path that can read compiled code goes through."""
    from ser._internal.config.schema import _platform_cache_base_dir

    uid = os.getuid() if hasattr(os, "getuid") else None
    placement = choose_compile_cache(environ, str(_platform_cache_base_dir()), uid=uid)
    return CompileCache(placement.root, uid, placement.warnings)


def _rebind(policy: CompileCache, modules: tuple[str, ...] | None) -> None:
    from numba.core import caching

    candidates: list[Any] = []
    dispatcher = sys.modules.get("numba.core.dispatcher")
    if dispatcher is not None:
        candidates.append(dispatcher.Dispatcher)
    builder = sys.modules.get("numba.np.ufunc.ufuncbuilder")
    if builder is not None:
        candidates.append(builder.UFuncDispatcher)
    if not candidates:
        return
    kinds = tuple(candidates)
    candidate: Any
    for candidate in gc.get_objects():
        # type(), unlike isinstance(), does not dereference a dead weak proxy.
        if not issubclass(type(candidate), kinds):
            continue
        attribute = "_cache" if hasattr(candidate, "_cache") else "cache"
        current = getattr(candidate, attribute, None)
        wanted = numerical.deferred_class(current) or type(current)
        if current is None or wanted is type(current) and isinstance(current, caching.NullCache):
            continue
        if modules is not None:
            module = getattr(candidate.py_func, "__module__", None) or ""
            if not any(module == name or module.startswith(name + ".") for name in modules):
                continue
        try:
            setattr(candidate, attribute, policy.new_cache(wanted, candidate.py_func))
        except Exception:
            setattr(candidate, attribute, caching.NullCache())


def install(policy: CompileCache, *, modules: tuple[str, ...] | None = None) -> Callable[[], None]:
    """Makes every numba cache created from now on follow ``policy``; returns the undo.

    Caches that already exist are rebound, all of them or those of ``modules`` only.
    """
    from numba.core import caching

    previous = caching.Cache.__dict__.get("__new__", numerical.plain_new)

    def _cache_new(cls: Any, py_func: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(cls, "_set_up", None) is not None:
            return object.__new__(cls)
        return policy.new_cache(cls, py_func)

    caching.Cache.__new__ = _cache_new  # pyright: ignore[reportAttributeAccessIssue]
    unregister = numerical.register_policy(policy)
    _rebind(policy, modules)

    def restore() -> None:
        caching.Cache.__new__ = previous
        unregister()

    return restore


@contextlib.contextmanager
def installed(policy: CompileCache, *, modules: tuple[str, ...]) -> Iterator[None]:
    """``install`` for one in-process load: caches created meanwhile keep the policy."""
    with _INSTALL_LOCK:
        restore = install(policy, modules=modules)
        try:
            yield
        finally:
            restore()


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
