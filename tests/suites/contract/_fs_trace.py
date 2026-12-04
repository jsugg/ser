"""What a process tree does to the file system, seen by ``strace``.

``trace`` runs a command under ``strace -ff`` and returns, for every process of the
tree, the calls that create, write, rename, link, truncate or delete files or
directories, whoever makes them (Python or native code), with the time of each call
and the time at which an analysis worker sent its ready message. ``not_compile_cache``
says which of those calls are not the compile cache of the numerical dependencies.
"""

from __future__ import annotations

import codecs
import importlib.util
import os
import pickletools
import re
import shutil
import subprocess
import sysconfig
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

_SYSCALLS = (
    "open,openat,openat2,creat,write,pwrite64,writev,pwritev,pwritev2,ftruncate,fallocate,"
    "truncate,rename,renameat,renameat2,link,linkat,symlink,symlinkat,unlink,unlinkat,"
    "mkdir,mkdirat,rmdir,mknod,mknodat,chdir,fchdir,socket,connect,bind,sendto,%process"
)
_WRITE_OPEN = re.compile(r"O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND|O_TMPFILE")
_LINE = re.compile(
    r"^(?P<ts>\d+\.\d+) (?P<call>\w+)\((?P<args>.*)\) += (?P<ret>-?\d+)(?P<rest>.*)$"
)
_STRING = r'"((?:[^"\\]|\\.)*)"'
_DIRFD = r"(?:AT_FDCWD|-?\d+)(?:<(?P<dir>[^>]*)>)?"
_FD = re.compile(r"^-?\d+<(?P<path>[^>]*)>")
_RESULT_PATH = re.compile(r"^<(?P<path>[^>]*)>")


@dataclass(frozen=True)
class Change:
    """One call that changed the file system: ``paths`` are absolute, in call order."""

    ts: float
    pid: int
    call: str
    paths: tuple[str, ...]


@dataclass
class Trace:
    changes: list[Change] = field(default_factory=list)
    workers: set[int] = field(default_factory=set)
    ready: dict[int, float] = field(default_factory=dict)
    processes: set[int] = field(default_factory=set)
    network_calls: list[str] = field(default_factory=list)
    load_returned: float | None = None

    def before_ready(self) -> list[Change]:
        first = min(self.ready.values(), default=float("inf"))
        return [c for c in self.changes if c.ts < self.ready.get(c.pid, first)]

    def after_ready(self) -> list[Change]:
        """Every change in the tree after the first ready message, and every change
        of a worker after its own."""
        first = min(self.ready.values(), default=float("inf"))
        return [c for c in self.changes if c.ts >= min(first, self.ready.get(c.pid, first))]


def available() -> str:
    """Why ``strace`` cannot trace a child here, or ``""`` when it can."""
    if shutil.which("strace") is None:
        return "strace is not installed"
    probe = subprocess.run(
        ["strace", "--seccomp-bpf", "-f", "-qq", "-e", "trace=write", "-o", os.devnull, "true"],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        return f"strace cannot trace here: {probe.stderr.decode(errors='replace').strip()}"
    return ""


def trace(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    log_dir: Path,
    timeout_s: float,
    load_marker: Path | None = None,
) -> tuple[subprocess.CompletedProcess[str], Trace]:
    log_dir.mkdir()
    result = subprocess.run(
        [
            "strace",
            "--seccomp-bpf",
            "-ff",
            "-qq",
            "-ttt",
            "-yy",
            "-s",
            "0" if load_marker is not None else "4096",
            "-e",
            f"trace={_SYSCALLS}",
            "-e",
            "signal=none",
            "-o",
            str(log_dir / "t"),
            *command,
        ],
        env=dict(env),
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return result, _parse(log_dir, str(cwd), load_marker)


def _decode(text: str) -> str:
    return os.fsdecode(codecs.escape_decode(text.encode("latin-1"))[0])


def _absolute(path: str, base: str) -> str:
    return os.path.normpath(os.path.join(base, path))


def _parse(log_dir: Path, cwd: str, load_marker: Path | None) -> Trace:
    lines: list[tuple[float, int, re.Match[str]]] = []
    for log in log_dir.iterdir():
        tid = int(log.name.rsplit(".", 1)[1])
        for raw in log.read_text(encoding="latin-1").splitlines():
            if match := _LINE.match(raw):
                lines.append((float(match["ts"]), tid, match))
    lines.sort(key=lambda item: item[0])
    group: dict[int, int] = {}
    cwds: dict[int, str] = {}
    found = Trace()
    for ts, tid, match in lines:
        pid = group.setdefault(tid, tid)
        cwds.setdefault(pid, cwd)
        call, args, ret, rest = match["call"], match["args"], int(match["ret"]), match["rest"]
        found.processes.add(pid)
        if call in ("clone", "clone3", "fork", "vfork") and ret > 0:
            group[ret] = pid if "CLONE_THREAD" in args else ret
            cwds.setdefault(group[ret], cwds[pid])
            continue
        if call == "execve" and "spawn_main" in args:
            found.workers.add(pid)
        if call in ("connect", "bind", "sendto") or (
            call == "socket" and args.startswith(("AF_INET,", "AF_INET6,"))
        ):
            found.network_calls.append(f"{call}({args})")
        if ret < 0:
            continue
        if (
            load_marker is not None
            and call in {"open", "openat", "openat2"}
            and (target := re.search(_STRING, args))
            and _decode(target[1]) == str(load_marker)
        ):
            assert found.load_returned is None
            found.load_returned = ts
            continue
        if call == "chdir":
            if target := re.match(_STRING, args):
                cwds[pid] = _absolute(_decode(target[1]), cwds[pid])
            continue
        if call == "fchdir":
            if fd := _FD.match(args):
                cwds[pid] = fd["path"]
            continue
        paths = _changed_paths(call, args, rest, cwds[pid])
        if paths is None:
            fd = _FD.match(args)
            if (
                call == "write"
                and pid in found.workers
                and pid not in found.ready
                and fd is not None
                and fd["path"].startswith(("UNIX-STREAM:", "socket:", "pipe:"))
                and _is_ready_message(args)
            ):
                found.ready[pid] = ts
            continue
        if call.startswith("open") and "O_TMPFILE" in args:
            call, paths = "tmpfile", tuple(os.path.dirname(path) for path in paths)
        found.changes.append(Change(ts, pid, call, paths))
    return found


def _is_ready_message(args: str) -> bool:
    """Whether a write's data is the pickled ``WorkerEvent`` of kind ``ready``."""
    if (data := re.search(_STRING, args)) is None:
        return False
    sent = codecs.escape_decode(data[1].encode("latin-1"))[0]
    return b"\x8c\x0bWorkerEvent" in sent and b"\x8c\x04kind\x94\x8c\x05ready\x94" in sent


def _changed_paths(call: str, args: str, rest: str, cwd: str) -> tuple[str, ...] | None:
    if call in ("open", "openat", "openat2", "creat"):
        if call != "creat" and not _WRITE_OPEN.search(args):
            return None
        opened = _RESULT_PATH.match(rest)
        if opened is None or "<char " in opened["path"]:
            return None
        return (opened["path"].removesuffix("(deleted)"),)
    if call in ("write", "pwrite64", "writev", "pwritev", "pwritev2", "ftruncate", "fallocate"):
        fd = _FD.match(args)
        if fd is None or not fd["path"].startswith("/") or "<char " in fd["path"]:
            return None
        return (fd["path"].removesuffix("(deleted)"),)
    if call in ("renameat", "renameat2", "linkat", "unlinkat", "mkdirat", "mknodat", "symlinkat"):
        pattern = re.compile(rf"{_DIRFD}, {_STRING}")
        paths = []
        for found in pattern.finditer(args):
            paths.append(_absolute(_decode(found[2]), found["dir"] or cwd))
        if call == "symlinkat":
            paths = paths[-1:]
        return tuple(paths)
    if call in ("rename", "link", "unlink", "mkdir", "rmdir", "truncate", "mknod", "symlink"):
        paths = [_absolute(_decode(s), cwd) for s in re.findall(_STRING, args)]
        if call == "symlink":
            paths = paths[-1:]
        return tuple(paths[:2])
    return None


def _is_pickle(data: bytes) -> bool:
    if data[:1] != b"\x80":
        return False
    try:
        for opcode, _, _ in pickletools.genops(data):
            if opcode.name == "STOP":
                return True
    except Exception:
        return False
    return False


def _valid_numba_file(path: Path) -> bool:
    return path.is_file() and _is_pickle(path.read_bytes())


def _site_dirs() -> list[Path]:
    return [Path(sysconfig.get_paths()[name]) for name in ("purelib", "platlib")]


_SEMAPHORE = re.compile(r"/dev/shm/sem\.[^/]+")
_NUMBA_FINAL = re.compile(r".+\.(nbi|nbc)")
_NUMBA_TEMP = re.compile(r".+\.(nbi|nbc)\.tmp\.[0-9a-f]+")
_PYC_FINAL = re.compile(r".+\.pyc")
_PYC_TEMP = re.compile(r".+\.pyc\.\d+")


def _kind(path: str, numba_dir: Path) -> str:
    """``numba``, ``pyc``, ``numba-dir``, ``pyc-dir``, ``*-temp`` or ``""`` (anything else)."""
    target = Path(path)
    if target.is_relative_to(numba_dir):
        if _NUMBA_TEMP.fullmatch(target.name):
            return "numba-temp"
        if _NUMBA_FINAL.fullmatch(target.name):
            return "numba"
        return "numba-dir"
    for site in _site_dirs():
        if target.is_relative_to(site):
            parts = target.relative_to(site).parts
            if len(parts) < 2 or parts[0] == "ser":
                return ""
            if parts[-1] == "__pycache__":
                return "pyc-dir"
            if parts[-2] == "__pycache__" and _PYC_TEMP.fullmatch(parts[-1]):
                return "pyc-temp"
            if parts[-2] == "__pycache__" and _PYC_FINAL.fullmatch(parts[-1]):
                return "pyc"
    return ""


def _valid_final(path: str, kind: str) -> bool:
    target = Path(path)
    if kind == "numba":
        return _valid_numba_file(target)
    if kind == "pyc":
        return target.is_file() and target.read_bytes()[:4] == importlib.util.MAGIC_NUMBER
    return False


def not_compile_cache(changes: Sequence[Change], numba_dir: Path) -> list[Change]:
    """The changes that are not the compile cache: bytecode in the ``__pycache__`` of an
    installed package other than SER, and the numerical compiler's index and data files
    in ``numba_dir``, each judged by what the file holds at the end, not by its name; a
    temporary file of either may only be renamed onto such a file or deleted, and a
    directory may only be one of theirs. The compiler may open an unnamed file in its
    directory (``O_TMPFILE``) to test that it can write there; and a POSIX semaphore in
    ``/dev/shm``, an IPC object that leaves no file behind, is not counted."""
    renamed_to: dict[str, str] = {}
    semaphores = [c for c in changes if c.paths and all(map(_SEMAPHORE.fullmatch, c.paths))]
    for change in changes:
        if change.call.startswith("rename") and len(change.paths) == 2:
            renamed_to[change.paths[0]] = change.paths[1]
    wrong = []
    for change in changes:
        if change in semaphores and not any(Path(path).exists() for path in change.paths):
            continue
        if not change.paths:
            wrong.append(change)
            continue
        kinds = [_kind(path, numba_dir) for path in change.paths]
        if change.call == "tmpfile":
            ok = kinds == ["numba-dir"]
        elif change.call in ("mkdir", "mkdirat", "rmdir"):
            ok = all(kind in ("numba-dir", "pyc-dir") for kind in kinds)
        elif change.call in ("unlink", "unlinkat"):
            ok = all(kind.endswith("-temp") or kind in ("numba", "pyc") for kind in kinds)
            ok = ok and all(not Path(path).is_dir() for path in change.paths)
        elif change.call.startswith("rename"):
            ok = kinds[0].endswith("-temp") and kinds[1] == kinds[0].removesuffix("-temp")
            ok = ok and _valid_final(change.paths[1], kinds[1])
        elif change.call.startswith(("link", "symlink", "mknod")):
            ok = False
        else:
            path, kind = change.paths[0], kinds[0]
            if kind.endswith("-temp"):
                final = renamed_to.get(path)
                ok = final is not None and _valid_final(final, kind.removesuffix("-temp"))
                ok = ok or not Path(path).exists()
            else:
                ok = kind in ("numba", "pyc") and _valid_final(path, kind)
        if not ok:
            wrong.append(change)
    return wrong
