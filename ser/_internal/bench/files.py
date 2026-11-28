"""Output directories that appear whole or not at all, and bounded input reads."""

from __future__ import annotations

import os
import shutil
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from ser._internal.bench.errors import BundleError, OutputExistsError


@contextmanager
def staged_output(out: Path) -> Iterator[Path]:
    """Yields ``<out>.incomplete``, created empty, and renames it to ``out`` on success.

    On any exception the staging directory is removed and ``out`` is never created.

    Raises:
        OutputExistsError: ``out`` or ``<out>.incomplete`` exists (nothing is touched).
    """
    staging = out.with_name(out.name + ".incomplete")
    if out.exists() or out.is_symlink():
        raise OutputExistsError
    try:
        staging.mkdir()
    except FileExistsError:
        raise OutputExistsError from None
    try:
        yield staging
        if out.exists() or out.is_symlink():
            raise OutputExistsError
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def write_files(directory: Path, files: Mapping[str, bytes]) -> None:
    """Writes each relative POSIX name's bytes, creating parent directories, mode 0o644."""
    for name, data in files.items():
        path = directory.joinpath(*PurePosixPath(name).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(0o644)


def read_regular_file(root: Path, relative: str) -> bytes:
    """Bytes of ``root/relative`` if it is a regular file inside ``root``.

    Raises:
        BundleError: ``bundle_invalid`` if ``relative`` is absolute, has a ``.`` or
            ``..`` segment, or any component under ``root`` is a symbolic link;
            ``bundle_unreadable`` if it is missing or not a regular file. A caller
            reading audio re-raises the latter as ``bundle_audio_missing``.
    """
    segments = relative.split("/")
    if relative.startswith("/") or any(s in {"", ".", ".."} for s in segments):
        raise BundleError("bundle_invalid", "files", "path leaves the bundle")
    path, mode = root, 0
    for segment in segments:
        path = path / segment
        try:
            mode = path.lstat().st_mode
        except OSError:
            raise BundleError("bundle_unreadable", "files", "file is missing") from None
        if stat.S_ISLNK(mode):
            raise BundleError("bundle_invalid", "files", "path has a symbolic link")
    if not stat.S_ISREG(mode):
        raise BundleError("bundle_unreadable", "files", "not a regular file")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise BundleError("bundle_unreadable", "files", "file cannot be read") from None
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise BundleError("bundle_unreadable", "files", "not a regular file")
        return handle.read()


__all__ = ["read_regular_file", "staged_output", "write_files"]
