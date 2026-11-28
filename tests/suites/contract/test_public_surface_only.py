"""The suite reaches SER only through ``ser.api``, ``ser`` itself and the ``ser`` command.

``_model_files.py`` is the one exception: it writes the stand-in model files and may
use private code (see the README). Only the ``models`` fixture imports it, inside the
fixture, so importing any other module of the suite imports no private code. The two
unit-suite helpers the suite reuses are held to the same rule.
"""

from __future__ import annotations

import ast
from pathlib import Path

_CONTRACT_DIR = Path(__file__).parent
_UNIT_DIR = _CONTRACT_DIR.parent / "unit" / "analysis"
_MODEL_FILES = "tests.suites.contract._model_files"
_PUBLIC = {"ser", "ser.api"}
_REUSED = {"tests.suites.unit.analysis._json_schema_subset", "tests.suites.unit.analysis._contract"}


def _imports(tree: ast.Module) -> list[tuple[str, bool]]:
    """``(module, at module level)`` for every import, plus dynamic import calls."""
    top_level = {id(node) for node in tree.body}
    found: list[tuple[str, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(alias.name, id(node) in top_level) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module is not None and not node.level:
            found.append((node.module, id(node) in top_level))
        elif isinstance(node, ast.Name) and node.id == "__import__":
            found.append(("__import__", False))
        elif isinstance(node, ast.Attribute) and node.attr == "import_module":
            found.append(("importlib.import_module", False))
    return found


def _allowed(path: Path, module: str, top_level: bool) -> bool:
    if module in {"__import__", "importlib", "importlib.import_module"}:
        return False
    if module == "ser" or module.startswith("ser."):
        return module in _PUBLIC
    if module == _MODEL_FILES:
        return path.name == "conftest.py" and not top_level
    if module.startswith("tests."):
        return module.startswith("tests.suites.contract.") or module in _REUSED
    return True


def test_no_module_on_the_assertion_path_imports_private_code() -> None:
    reused = [_UNIT_DIR / f"{name.rsplit('.', 1)[1]}.py" for name in sorted(_REUSED)]
    offenders: dict[str, list[str]] = {}
    for path in [*sorted(_CONTRACT_DIR.rglob("*.py")), *reused]:
        if path.name == "_model_files.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        bad = sorted({m for m, top in _imports(tree) if not _allowed(path, m, top)})
        if bad:
            offenders[str(path.relative_to(_CONTRACT_DIR.parent))] = bad
    assert offenders == {}
