from pathlib import Path

from ser._internal.repr.onnx_xlsr import PINNED_ONNX_GRAPHS


def test_the_medium_onnx_recipe_matches_the_graph_pin(repo_root: Path) -> None:
    guide = (repo_root / "docs" / "integration.md").read_text(encoding="utf-8")
    _, heading, after_heading = guide.partition("\n## Getting the medium ONNX graph\n")
    assert heading, "The integration guide is missing the medium ONNX export recipe"
    recipe, _, _ = after_heading.partition("\n## ")
    (pin,) = PINNED_ONNX_GRAPHS.values()
    assert f"`{pin.sha256}`" in recipe, "The documented SHA-256 differs from the graph pin"
    assert f"`{pin.size_bytes:,}` bytes" in recipe, "The documented size differs from the graph pin"
