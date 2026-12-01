from __future__ import annotations

import re
from pathlib import Path

_MAKEFILE = Path(__file__).resolve().parents[4] / "Makefile"


def _recipe() -> str:
    return (
        _MAKEFILE.read_text(encoding="utf-8").split("\ntest-release-gate:\n", 1)[1].split("\n\n")[0]
    )


def test_release_gate_syncs_bytecode_before_pytest() -> None:
    recipe = _recipe()
    sync = "env $$clean uv sync --frozen --extra dev --compile-bytecode || exit 1"
    assert sync in recipe
    assert recipe.index(sync) < recipe.index("python -m pytest")


def test_release_gate_clears_no_sync_for_all_uv_commands() -> None:
    recipe = _recipe()
    assert r"-e 's/^\(UV_NO_SYNC\)=.*/-u \1/p'" in recipe
    commands = re.findall(r"^\t.*uv (?:sync|run) .*", recipe, re.MULTILINE)
    assert len(commands) == 3
    assert all("--compile-bytecode" in command for command in commands)
    assert all("env $$clean uv " in command or "\t\tuv run " in command for command in commands)
    assert re.search(r"env \$\$clean SER_RELEASE_GATE_RESULT=.*?\n\t\tuv run ", recipe, re.DOTALL)
