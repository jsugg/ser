"""Write the contract suite's medium ONNX stand-in: graph and head, for an install check.

Usage: ``python -I -B write_medium_onnx_stand_in.py REPO_ROOT OUT_DIR``

``check_medium_onnx_install.sh`` runs this in a build venv of its own (the built wheel
and ``onnx``), never in the checked ``ser[medium-onnx]`` venv. It writes
``OUT_DIR/encoder.onnx`` (``tests/suites/contract/_onnx_graph.py``) and
``OUT_DIR/head.ser``, a safe medium head that pins that graph
(``tests/suites/contract/_model_files.py``), the same pair the contract suite's
``generated_medium`` fixture writes, and prints the head's SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    root, out = (Path(arg).resolve() for arg in argv)
    # Appended, so ``ser`` stays the installed wheel and only ``tests`` comes from the checkout.
    sys.path.append(str(root))
    import tests

    assert Path(tests.__file__).resolve().parent == root / "tests", tests.__file__
    from tests.suites.contract._model_files import write_medium_model
    from tests.suites.contract._onnx_graph import write_medium_graph

    from ser._internal.config.schema import default_profile_model_id

    out.mkdir(parents=True, exist_ok=True)
    graph = write_medium_graph(out / "encoder.onnx")
    head = write_medium_model(out / "head.ser", graph)
    repo, _, revision = default_profile_model_id("medium").partition("@")
    (out / "pin.json").write_text(
        json.dumps([repo, revision, graph.sha256, graph.size_bytes]), encoding="utf-8"
    )
    print(f"stand-in graph {graph.sha256} ({graph.size_bytes} bytes)")
    print(f"stand-in head {head.sha256}")
    assert hashlib.sha256(head.path.read_bytes()).hexdigest() == head.sha256
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
