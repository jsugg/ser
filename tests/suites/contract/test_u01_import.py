"""U1: SER installs without a GPU into a clean Python 3.12 environment; `import ser` < 2 s.

A fresh interpreter with every GPU hidden imports ``ser`` and ``ser.api`` within
the limit and loads no GPU stack. The clean install with the core dependencies only,
ending in a usable analyser, is a release check (``release_pending``): in the release
target it runs ``scripts/workflows/check_core_install.sh`` for Python 3.12, plain and
with ``--reference``, and needs the network to resolve the wheel's dependencies.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from tests.suites.contract._release_checks import check_core_install
from tests.suites.contract._support import clean_environment

IMPORT_LIMIT_S = 2.0
_OPTIONAL_RUNTIMES = ("torch", "tensorflow", "jax", "transformers", "onnxruntime")
_PROBE = f"""
import json, sys, time
started = time.perf_counter()
import ser
after_ser = time.perf_counter()
import ser.api
after_api = time.perf_counter()
print(json.dumps({{
    "import_ser_s": after_ser - started,
    "import_api_s": after_api - started,
    "optional_runtimes": sorted(name for name in {_OPTIONAL_RUNTIMES!r} if name in sys.modules),
}}))
"""


def test_import_ser_is_quick_and_loads_no_gpu_stack() -> None:
    env = clean_environment()
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    measured = json.loads(result.stdout)
    print(
        f"U1 import ser {measured['import_ser_s']:.3f} s, ser.api {measured['import_api_s']:.3f} s"
    )
    assert measured["import_ser_s"] < IMPORT_LIMIT_S
    assert measured["import_api_s"] < IMPORT_LIMIT_S
    assert measured["optional_runtimes"] == []


@pytest.mark.release_pending
def test_a_clean_install_with_the_core_dependencies_gives_a_usable_analyser(
    request: pytest.FixtureRequest,
) -> None:
    check_core_install(request.config)
