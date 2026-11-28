"""U1: SER installs without a GPU into a clean Python 3.12 environment; `import ser` < 2 s.

The clean install is the CI job of brief T8-2 and needs a network install, so this
module proves the import half: a fresh interpreter with every GPU hidden imports
``ser`` and ``ser.api`` within the limit and loads no GPU stack.
"""

from __future__ import annotations

import json
import subprocess
import sys

from tests.suites.contract._support import clean_environment

IMPORT_LIMIT_S = 2.0
_GPU_STACKS = ("torch", "tensorflow", "jax", "transformers")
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
    "gpu_stacks": sorted(name for name in {_GPU_STACKS!r} if name in sys.modules),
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
    assert measured["gpu_stacks"] == []
