"""Output directories that appear whole or not at all, and bounded input reads."""

from __future__ import annotations

import errno
import os
import re
import shutil
import stat
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from ser._internal.bench.errors import BenchError, BundleError, OutputExistsError


@contextmanager
def staged_output(out: Path) -> Iterator[Path]:
    """Yields ``<out>.incomplete``, created empty, and renames it to ``out`` on success.

    Missing parents of ``out`` are created once both names are seen to be free. On any
    exception, an interrupt included, the staging directory and every parent this call
    made are removed, a directory that was already there is left alone, and ``out`` is
    never created.

    Raises:
        OutputExistsError: ``out`` or ``<out>.incomplete`` exists (nothing is touched).
        BenchError: ``output_unwritable`` if ``out`` has no name of its own (``.``,
            ``..``, a root) or the filesystem refuses to look up, create, write or
            rename it (a parent that is a file, permission, a name too long, a
            read-only or full filesystem).
    """
    if out.name in ("", ".", ".."):
        raise BenchError("output_unwritable")
    staging = out.with_name(out.name + ".incomplete")
    if os.path.lexists(out) or os.path.lexists(staging):
        raise OutputExistsError
    parents: list[Path] = []
    staged: list[Path] = []
    try:
        for parent in reversed((out.parent, *out.parent.parents)):
            try:
                _make_directory(parent, parents)
            except OSError:
                if not os.path.isdir(parent):
                    raise BenchError("output_unwritable") from None
        try:
            _make_directory(staging, staged)
        except FileExistsError:
            raise OutputExistsError from None
        except OSError:
            raise BenchError("output_unwritable") from None
        yield staging
        if os.path.lexists(out):
            raise OutputExistsError
        try:
            staging.rename(out)
        except OSError:
            raise BenchError("output_unwritable") from None
    except BaseException:
        for directory in staged:
            shutil.rmtree(directory, ignore_errors=True)
        for directory in reversed(parents):
            try:
                directory.rmdir()
            except OSError:
                break
        raise


def _make_directory(path: Path, made: list[Path]) -> None:
    """Creates ``path`` and lists it in ``made``; raises ``OSError`` if it cannot.

    The path is listed before it is created and unlisted only when the creation fails,
    so an interrupt that lands between the two still finds it in ``made``.
    """
    made.append(path)
    try:
        os.mkdir(path)
    except OSError:
        made.pop()
        raise


def write_files(directory: Path, files: Mapping[str, bytes]) -> None:
    """Writes each relative POSIX name's bytes, creating parent directories, mode 0o644.

    Raises:
        BenchError: ``output_unwritable`` if the filesystem refuses a write.
    """
    for name, data in files.items():
        path = directory.joinpath(*PurePosixPath(name).parts)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o644)
        except OSError:
            raise BenchError("output_unwritable") from None


MAX_FILE_BYTES = 1 << 29
"""Default read budget of one file, in bytes (ADR 0003, decision 1)."""

_CHUNK = 1 << 20
_DRIVE = re.compile(r"[A-Za-z]:")
_DIR_FD_CALLS = frozenset({os.open, os.stat})


def path_ok(path: str) -> bool:
    """Whether ``path`` meets the lexical path rule every bundle path is checked against.

    The rule is the rows schema's ``audio_path`` pattern plus NFC: relative,
    ``/``-separated, no empty, ``.`` or ``..`` component, no drive prefix
    (``<letter>:``), no ``\\`` and no control character (U+0000 to U+001F, U+007F).
    It is platform-independent and decided before the filesystem is touched.
    """
    if not unicodedata.is_normalized("NFC", path) or _DRIVE.match(path):
        return False
    if any(c == "\\" or c < "\x20" or c == "\x7f" for c in path):
        return False
    return all(part not in ("", ".", "..") for part in path.split("/"))


def read_regular_file(root: Path, relative: str, limit: int | None = None) -> bytes:
    """Bytes of ``root/relative`` if it is a regular file inside ``root``, read once.

    Each directory is opened relative to its parent's descriptor without following a
    symbolic link, and the final entry is opened non-blocking without following one and
    checked to be a regular file on its descriptor, so the location checked is the file
    read. At most ``limit`` bytes (default ``MAX_FILE_BYTES``) are read.

    Raises:
        BundleError: ``bundle_invalid`` if ``relative`` breaks ``path_ok``, any component
            under ``root`` is a symbolic link, or the file exceeds ``limit``;
            ``bundle_unreadable`` if it is missing, not a regular file or fails to stat
            or read, or the platform lacks descriptor-relative opens (``dir_fd`` with
            ``O_DIRECTORY``, ``O_NOFOLLOW`` and ``O_NONBLOCK``). A caller reading audio
            re-raises ``bundle_unreadable`` as ``bundle_audio_missing``.
    """
    budget = MAX_FILE_BYTES if limit is None else limit
    if not path_ok(relative):
        raise BundleError("bundle_invalid", "files", "path breaks the path rule")
    directory_flag, nofollow, nonblock = _platform_flags()
    *directories, name = relative.split("/")
    opened: list[int] = []
    try:
        opened.append(_open(root, os.O_RDONLY | directory_flag, None))
        for directory in directories:
            flags = os.O_RDONLY | directory_flag | nofollow
            opened.append(_open(directory, flags, opened[-1]))
        fd = _open(name, os.O_RDONLY | nofollow | nonblock, opened[-1])
        opened.append(fd)
        return _read_open(fd, budget)
    finally:
        for descriptor in reversed(opened):
            os.close(descriptor)


def _platform_flags() -> tuple[int, int, int]:
    """``O_DIRECTORY``, ``O_NOFOLLOW`` and ``O_NONBLOCK``, refused without ``dir_fd``."""
    flags = [getattr(os, n, None) for n in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")]
    if not _DIR_FD_CALLS <= os.supports_dir_fd:
        flags.append(None)
    match flags:
        case [int() as directory, int() as nofollow, int() as nonblock]:
            return directory, nofollow, nonblock
        case _:
            raise BundleError(
                "bundle_unreadable", "files", "platform lacks descriptor-relative opens"
            )


def _read_open(fd: int, budget: int) -> bytes:
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise BundleError("bundle_unreadable", "files", "not a regular file")
        if info.st_size > budget:
            raise BundleError("bundle_invalid", "files", "file exceeds its read budget")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, min(_CHUNK, budget - total + 1)):
            total += len(chunk)
            if total > budget:
                raise BundleError("bundle_invalid", "files", "file exceeds its read budget")
            chunks.append(chunk)
    except OSError:
        raise BundleError("bundle_unreadable", "files", "file cannot be read") from None
    return b"".join(chunks)


def _open(path: Path | str, flags: int, directory: int | None) -> int:
    try:
        return os.open(path, flags, dir_fd=directory)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR) and _is_link(path, directory):
            raise BundleError("bundle_invalid", "files", "path has a symbolic link") from None
        raise BundleError("bundle_unreadable", "files", "file cannot be read") from None


def _is_link(path: Path | str, directory: int | None) -> bool:
    try:
        return stat.S_ISLNK(os.stat(path, dir_fd=directory, follow_symlinks=False).st_mode)
    except OSError:
        return False


__all__ = ["MAX_FILE_BYTES", "path_ok", "read_regular_file", "staged_output", "write_files"]
