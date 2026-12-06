"""Import audit for the clean-install checks, loaded by a ``.pth`` file in the checked venv.

``check_core_install.sh`` and ``check_medium_onnx_install.sh`` copy this file into the
venv's ``site-packages`` as ``_install_import_audit.py`` with a ``.pth`` line that imports
it, so every Python process of that venv, analysis workers included, logs each import of
a forbidden heavy module to ``INSTALL_AUDIT_LOG``. ``INSTALL_AUDIT_ALLOW`` names,
comma-separated, heavy modules the check expects (``onnxruntime`` for ``ser[medium-onnx]``).
``check_import_audit.py`` reads the log.

Each log line is ``pid ppid role event detail``. The first process started with
``INSTALL_AUDIT_ROLE`` takes that role; its children are ``subprocess``, except a
``multiprocessing`` spawn child that imports ``ser._internal.analysis.worker``
(``analysis-worker``) and the resource tracker.
"""

import importlib
import importlib.util
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType
from typing import Any, Protocol

HEAVY = frozenset(
    {
        "torch",
        "torchaudio",
        "transformers",
        "whisper",
        "stable_whisper",
        "faster_whisper",
        "ctranslate2",
        "onnxruntime",
        "funasr",
        "demucs",
        "huggingface_hub",
    }
)
ALLOWED = frozenset(filter(None, os.environ.get("INSTALL_AUDIT_ALLOW", "").split(",")))
FORBIDDEN = HEAVY - ALLOWED
_log = os.environ.get("INSTALL_AUDIT_LOG", "")
_role = "subprocess"


def _record(event: str, detail: str = "") -> None:
    try:
        with open(_log, "a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()} {os.getppid()} {_role} {event} {detail}\n")
    except OSError:
        pass


def _check(name: object, how: str) -> None:
    if isinstance(name, str) and name.partition(".")[0] in FORBIDDEN:
        _record("import", f"{name} {how}")


def _audit(event: str, args: tuple[Any, ...]) -> None:
    global _role
    if event != "import":
        return
    if _role == "spawn-child" and args[0] == "ser._internal.analysis.worker":
        _role = "analysis-worker"
        _record("identified")
    _check(args[0], "import-statement")


class _ImportModule(Protocol):
    def __call__(self, name: str, package: str | None = None) -> ModuleType: ...


def _wrap_import_module(original: _ImportModule) -> _ImportModule:
    def import_module(name: str, package: str | None = None) -> ModuleType:
        resolved = name
        if isinstance(name, str) and name.startswith("."):
            try:
                resolved = importlib.util.resolve_name(name, package)
            except (ImportError, ValueError):
                pass
        _check(resolved, "importlib.import_module")
        return original(name, package)

    return import_module


def _wrap_dunder_import(original: Callable[..., ModuleType]) -> Callable[..., ModuleType]:
    def __import__(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> ModuleType:
        if level == 0:
            _check(name, "importlib.__import__")
        return original(name, globals, locals, fromlist, level)

    return __import__


if _log:
    if os.environ.get("INSTALL_AUDIT_ROLE") and not os.environ.get("INSTALL_AUDIT_STARTED"):
        _role = os.environ["INSTALL_AUDIT_ROLE"]
        os.environ["INSTALL_AUDIT_STARTED"] = "1"
    else:
        command = " ".join(getattr(sys, "orig_argv", ()))
        if "multiprocessing.resource_tracker" in command:
            _role = "resource-tracker"
        elif "multiprocessing.spawn" in command:
            _role = "spawn-child"
    _record("start")
    sys.addaudithook(_audit)
    importlib.import_module = _wrap_import_module(importlib.import_module)
    importlib.__import__ = _wrap_dunder_import(importlib.__import__)
