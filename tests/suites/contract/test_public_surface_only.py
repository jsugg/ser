"""The suite reaches SER only through ``ser.api``, ``ser`` itself and the ``ser`` command.

``_model_files.py`` writes legacy pickles and safe medium heads using private code.
Only model fixtures import it. The reused unit-suite assertion helpers follow the
public import rule.
The release record verifier reads the project's graph registry and verifies the
head before starting the release checks. Its schema test supplies fixture pins.
The subprocess observation probe routes its optional ONNX Runtime import through
``ser._internal.runtime.onnx_runtime.import_onnxruntime`` so runtime telemetry
stays disabled in observed child processes.

Every import is resolved before it is checked: ``from ser import _internal`` names
``ser._internal``, and a relative import is resolved against its package.
"""

from __future__ import annotations

import ast
from pathlib import Path

import ser

_CONTRACT_DIR = Path(__file__).parent
_TESTS_ROOT = _CONTRACT_DIR.parents[2]
_UNIT_DIR = _CONTRACT_DIR.parent / "unit" / "analysis"
_SER_DIR = Path(ser.__file__).parent
_MODEL_FILES = "tests.suites.contract._model_files"
_PUBLIC = {"ser", "ser.api"}
_REUSED = {"tests.suites.unit.analysis._json_schema_subset", "tests.suites.unit.analysis._contract"}


def _package(path: Path) -> list[str]:
    return list(path.relative_to(_TESTS_ROOT).parent.parts)


def _imports(path: Path, tree: ast.Module) -> list[tuple[str, str | None]]:
    """``(resolved name, enclosing function or None)`` for every import, plus dynamic
    import calls. ``from M import n`` yields ``M`` and ``M.n``."""
    found: list[tuple[str, str | None]] = []

    def visit(node: ast.AST, function: str | None) -> None:
        if isinstance(node, ast.Import):
            found.extend((alias.name, function) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = [] if node.level == 0 else _package(path)[: len(_package(path)) - node.level + 1]
            module = ".".join([*base, *([node.module] if node.module else [])])
            found.append((module, function))
            found.extend((f"{module}.{alias.name}", function) for alias in node.names)
        elif isinstance(node, ast.Name) and node.id == "__import__":
            found.append(("__import__", function))
        elif isinstance(node, ast.Attribute) and node.attr == "import_module":
            found.append(("importlib.import_module", function))
        inner = node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
        for child in ast.iter_child_nodes(node):
            visit(child, inner)

    visit(tree, None)
    return found


def _ser_module(name: str) -> tuple[str, list[str]]:
    """The longest module prefix of a ``ser`` name, and the attribute names after it."""
    parts = name.split(".")
    end = 1
    while end < len(parts):
        candidate = _SER_DIR.joinpath(*parts[1 : end + 1])
        if not (candidate.is_dir() or candidate.with_suffix(".py").is_file()):
            break
        end += 1
    return ".".join(parts[:end]), parts[end:]


def _allowed(path: Path, name: str, function: str | None) -> bool:
    if name in {"__import__", "importlib", "importlib.import_module"}:
        return False
    if name == "ser" or name.startswith("ser."):
        module, attributes = _ser_module(name)
        if path.name == "_release_checks.py" and function == "_check_release_graph":
            return name in {
                "ser._internal.models.artifact_safe",
                "ser._internal.models.artifact_safe.verify_artifact",
                "ser._internal.repr.onnx_fastconformer",
                "ser._internal.repr.onnx_fastconformer.pinned_fastconformer_onnx_graph",
                "ser._internal.repr.onnx_xlsr",
                "ser._internal.repr.onnx_xlsr.pinned_onnx_graph",
            }
        if path.name == "test_release_gate.py" and function in {
            "test_the_release_record_checks_the_graph_against_both_pins",
            "test_the_release_record_checks_layer_policy_pins",
            "test_the_release_record_checks_fastconformer_pins",
            "test_generated_medium_does_not_clobber_source_pinned_release_model",
        }:
            return name in {
                "ser._internal.repr.onnx_fastconformer",
                "ser._internal.repr.onnx_fastconformer.PINNED_FASTCONFORMER_ONNX_GRAPHS",
                "ser._internal.repr.onnx_xlsr",
                "ser._internal.repr.onnx_xlsr.PINNED_ONNX_GRAPHS",
                "ser._internal.repr.onnx_xlsr.PINNED_ONNX_LAYER_GRAPHS",
            }
        if (
            path.name == "sitecustomize.py"
            and path.parent.name == "_probe"
            and function == "_install_onnx_observation"
        ):
            return name in {
                "ser._internal.runtime.onnx_runtime",
                "ser._internal.runtime.onnx_runtime.import_onnxruntime",
            }
        dunder = [a for a in attributes if a.startswith("__") and a.endswith("__")]
        private = [a for a in attributes if a.startswith("_") and a not in dunder]
        return module in _PUBLIC and not private
    if name == _MODEL_FILES or name.startswith(_MODEL_FILES + "."):
        return path.name == "conftest.py" and function in {
            "models",
            "generated_medium",
            "medium_layer_policy_writer",
            "fastconformer_medium_writer",
            "variant_model_writer",
        }
    if name.startswith("tests."):
        return (
            name.startswith("tests.suites.contract.")
            or name in {"tests.suites.contract"}
            or any(name == m or name.startswith(m + ".") for m in _REUSED)
            or name in {"tests", "tests.suites", "tests.suites.unit", "tests.suites.unit.analysis"}
        )
    return True


def test_no_module_on_the_assertion_path_imports_private_code() -> None:
    reused = [_UNIT_DIR / f"{name.rsplit('.', 1)[1]}.py" for name in sorted(_REUSED)]
    offenders: dict[str, list[str]] = {}
    for path in [*sorted(_CONTRACT_DIR.rglob("*.py")), *reused]:
        if path.name == "_model_files.py" and path.parent == _CONTRACT_DIR:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        bad = sorted({name for name, fn in _imports(path, tree) if not _allowed(path, name, fn)})
        if bad:
            offenders[str(path.relative_to(_CONTRACT_DIR.parent))] = bad
    assert offenders == {}
