"""Output directories that appear whole or not at all, and bounded input reads."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from ser._internal.bench.errors import NOT_IMPLEMENTED


@contextmanager
def staged_output(out: Path) -> Iterator[Path]:
    """Yields ``<out>.incomplete``, created empty, and renames it to ``out`` on success.

    On any exception the staging directory is removed and ``out`` is never created.

    Raises:
        OutputExistsError: ``out`` or ``<out>.incomplete`` exists (nothing is touched).
    """
    raise NotImplementedError(NOT_IMPLEMENTED)
    yield out  # pragma: no cover


def write_files(directory: Path, files: Mapping[str, bytes]) -> None:
    """Writes each relative POSIX name's bytes, creating parent directories, mode 0o644."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def read_regular_file(root: Path, relative: str) -> bytes:
    """Bytes of ``root/relative`` if it is a regular file inside ``root``.

    Raises:
        BundleError: ``bundle_invalid`` if ``relative`` is absolute, has a ``.`` or
            ``..`` segment, or any component under ``root`` is a symbolic link;
            ``bundle_unreadable`` if it is missing or not a regular file. A caller
            reading audio re-raises the latter as ``bundle_audio_missing``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = ["read_regular_file", "staged_output", "write_files"]
