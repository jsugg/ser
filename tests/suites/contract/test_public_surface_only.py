"""The suite reaches SER only through ``ser.api``, ``ser`` itself and the ``ser`` command.

``_model_files.py`` is the one exception: it writes the legacy pickles and imports
private code inside its function (see the README). Only the ``models`` fixture of
``conftest.py`` imports it, inside the fixture, so importing any other module of the
suite imports no private code. The two unit-suite helpers the suite reuses are held
to the same rule.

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
        dunder = [a for a in attributes if a.startswith("__") and a.endswith("__")]
        private = [a for a in attributes if a.startswith("_") and a not in dunder]
        return module in _PUBLIC and not private
    if name == _MODEL_FILES or name.startswith(_MODEL_FILES + "."):
        return path.name == "conftest.py" and function == "models"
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
