"""Keep direct ONNX Runtime imports behind the process telemetry policy."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_RUNTIME = "onnxruntime"
_ALLOW = {
    "ser/_internal/runtime/onnx_runtime.py": "Owns the runtime import and its telemetry default.",
    "tests/suites/unit/scripts/test_install_import_audit.py": "Imports a fake package in a test venv.",
    "tests/suites/unit/transcription/backends/test_faster_whisper_adapter.py": (
        "Models a VAD import using a fake runtime supplied by the test."
    ),
}
_HEREDOC = re.compile(
    r"(?ms)<<-?\s*(?P<quote>['\"]?)(?P<end>PY\w*)(?P=quote)[^\n]*\n"
    r"(?P<code>.*?)^\t*(?P=end)[ \t]*$"
)
_INLINE = re.compile(r"(?s)(?:^|\s)-c\s+(?P<quote>['\"])(?P<code>.*?)(?P=quote)")


def _imports_runtime(node: ast.AST, import_names: set[str]) -> bool:
    def is_runtime(name: str) -> bool:
        return name.split(".")[0] == _RUNTIME

    if isinstance(node, ast.Import):
        return any(is_runtime(alias.name) for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        return node.level == 0 and is_runtime(node.module or "")
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    target = next(iter(node.args), None)
    if target is None:
        target = next((arg.value for arg in node.keywords if arg.arg == "name"), None)
    return (
        name in import_names
        and isinstance(target, ast.Constant)
        and isinstance(target.value, str)
        and is_runtime(target.value)
    )


def _direct_imports(source: str) -> list[int]:
    nodes = list(ast.walk(ast.parse(source)))
    import_names = {"import_module", "__import__"}
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            import_names.update(
                alias.asname
                for alias in node.names
                if alias.name == "import_module" and alias.asname
            )
    lines = [
        node.lineno
        for node in nodes
        if isinstance(node, (ast.Call, ast.Import, ast.ImportFrom))
        and _imports_runtime(node, import_names)
    ]
    for node in nodes:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "onnxruntime" in node.value and (
                "import" in node.value or "__import__" in node.value
            ):
                try:
                    if _direct_imports(node.value):
                        lines.append(node.lineno)
                except SyntaxError:
                    pass
    return lines


@pytest.mark.parametrize(
    "source",
    (
        f"import numpy, {_RUNTIME} as ort",
        f"from {_RUNTIME}.quantization import quantize_dynamic",
        f'importlib.import_module("{_RUNTIME}")',
        f'from importlib import import_module as load\nload(name="{_RUNTIME}.capi")',
        f"""subprocess.run([python, "-c", "import {_RUNTIME}"])""",
    ),
)
def test_onnx_import_guard_detects_direct_import_forms(source: str) -> None:
    assert _direct_imports(source)


def test_repository_routes_onnx_runtime_imports_through_the_policy() -> None:
    violations: list[str] = []
    for directory in ("ser", "scripts", "perf", "tests"):
        for path in (_ROOT / directory).rglob("*"):
            relative = path.relative_to(_ROOT).as_posix()
            if relative in _ALLOW or path.suffix not in {".py", ".sh"} or not path.is_file():
                continue
            source = path.read_text(encoding="utf-8")
            if "onnxruntime" not in source:
                continue
            if path.suffix == ".py":
                violations.extend(f"{relative}:{line}" for line in _direct_imports(source))
                continue
            for match in _HEREDOC.finditer(source):
                offset = source.count("\n", 0, match.start("code"))
                violations.extend(
                    f"{relative}:{offset + line}" for line in _direct_imports(match["code"])
                )
            for match in _INLINE.finditer(source):
                if "onnxruntime" in match["code"]:
                    offset = source.count("\n", 0, match.start("code"))
                    violations.extend(
                        f"{relative}:{offset + line}" for line in _direct_imports(match["code"])
                    )
    assert not violations, "Use import_onnxruntime() in:\n" + "\n".join(sorted(violations))
