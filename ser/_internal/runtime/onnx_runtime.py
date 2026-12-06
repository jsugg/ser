"""First-import policy for the optional ONNX Runtime dependency."""

from __future__ import annotations

import importlib
import os
import sys
import warnings
from threading import Lock
from types import ModuleType

_TELEMETRY_ENV = "ORT_DISABLE_TELEMETRY"
_policy_lock = Lock()
_default_applied = False
_warned_about_host_import = False


def import_onnxruntime(name: str = "onnxruntime") -> ModuleType:
    """Set the process default before the runtime can initialize telemetry."""
    global _default_applied, _warned_about_host_import
    warn = False
    with _policy_lock:
        if _TELEMETRY_ENV not in os.environ:
            if sys.modules.get("onnxruntime") is None:
                _default_applied = os.environ.setdefault(_TELEMETRY_ENV, "1") == "1"
            elif not _default_applied and not _warned_about_host_import:
                _warned_about_host_import = True
                warn = True
    if warn:
        warnings.warn(
            "ONNX Runtime was imported before SER could disable its built-in usage telemetry. "
            "Set ORT_DISABLE_TELEMETRY=1 before importing ONNX Runtime.",
            RuntimeWarning,
            stacklevel=2,
        )
    return importlib.import_module(name)
