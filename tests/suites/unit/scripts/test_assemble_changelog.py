"""Contracts for changelog fragment validation, assembly, release, and the pull request guard."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import pytest

CHANGELOG = """\
# Changelog

Intro line.

## [Unreleased]

### Added

- Existing added entry
  wrapped onto a second line.

### Fixed

- Existing fixed entry.

## [1.5.0] - 2026-12-06

### Added

- Old entry.

[Unreleased]: https://example.invalid/compare/v1.5.0...HEAD
[1.5.0]: https://example.invalid/compare/v1.4.0...v1.5.0
"""


class _Fragment(Protocol):
    path: Path
    category: str


class _Assembler(Protocol):
    def validate_fragment_name(self, name: str) -> str | None: ...

    def check_fragments(self, directory: Path) -> list[str]: ...

    def load_fragments(self, directory: Path) -> list[_Fragment]: ...

    def render_unreleased(self, changelog: str, fragments: Sequence[_Fragment]) -> str: ...

    def release_changelog(
        self, changelog: str, fragments: Sequence[_Fragment], version: str, date: str
    ) -> str: ...

    def changelog_decision(
        self, changes: Sequence[tuple[str, str]], commit_messages: Sequence[str]
    ) -> str: ...

    def main(self, argv: Sequence[str] | None = None) -> int: ...


@pytest.fixture(scope="module")
def assembler(repo_root: Path) -> Iterator[_Assembler]:
    """Loads the script as a module; dataclasses need it registered in `sys.modules`."""
    path = repo_root / "scripts" / "assemble_changelog.py"
    spec = importlib.util.spec_from_file_location("assemble_changelog_under_test", path)
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield cast(_Assembler, module)
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture()
def fragments_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "changelog.d"
    directory.mkdir()
    (directory / "README.md").write_text("# Not a fragment\n\nFree text.\n", encoding="utf-8")
    return directory


@pytest.fixture()
def write(fragments_dir: Path) -> Callable[[str, str], Path]:
    def _write(name: str, text: str) -> Path:
        path = fragments_dir / name
        path.write_text(text, encoding="utf-8")
        return path

    return _write


@pytest.mark.parametrize(
    "name",
    [
        "bench-exact-bootstrap-speed.fixed.md",
        "changelog-fragments.changed.md",
        "a.added.md",
        "issue-42.removed.md",
    ],
)
def test_valid_fragment_names_are_accepted(assembler: _Assembler, name: str) -> None:
    assert assembler.validate_fragment_name(name) is None


@pytest.mark.parametrize(
    "name",
    [
        "Upper-Case.added.md",
        "spaces here.added.md",
        "double--dash.added.md",
        "-leading.added.md",
        "slug.security.md",
        "slug.Added.md",
        "slug.added.txt",
        "slug.added",
        "added.md",
        "slug.fixed.extra.md",
        ".gitkeep.added.md",
        "under_score.added.md",
        "slug.added.md\n",
        "slug.added.md\nx",
        "slug\u0663.added.md",
    ],
)
def test_invalid_fragment_names_are_rejected(assembler: _Assembler, name: str) -> None:
    problem = assembler.validate_fragment_name(name)
    assert problem is not None
    assert f"'{name}'" in problem
    assert "slug of lowercase letters, digits and single hyphens" in problem
    assert "added, changed, fixed or removed" in problem


def test_check_passes_for_valid_fragments_and_is_idempotent(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    write("one.added.md", "- First.\n- Second,\n  wrapped.\n")
    write("two.fixed.md", "\n- Fixed thing.\n\n")
    before = sorted((path.name, path.read_bytes()) for path in fragments_dir.iterdir())

    assert assembler.check_fragments(fragments_dir) == []
    assert assembler.check_fragments(fragments_dir) == []
    assert sorted((path.name, path.read_bytes()) for path in fragments_dir.iterdir()) == before


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "is empty"),
        ("  \n\n", "is empty"),
        ("Plain text.\n", "line 1 is not a bullet"),
        ("- Ok.\n### Heading\n", "line 2 is not a bullet"),
        ("* Star bullet.\n", "line 1 is not a bullet"),
        ("  - Indented first.\n", "line 1 is not a bullet"),
        ("-\n", "line 1 is an empty bullet"),
        ("- \n", "line 1 is an empty bullet"),
        ("-No space.\n", "line 1 is not a bullet"),
        ("- Example:\n  ```python\n  x = 1\n", "line 2 starts a fenced code block"),
        ("- Example:\n~~~\n", "line 2 starts a fenced code block"),
        ("- Ok.\n- ```python\n", "line 2 starts a fenced code block"),
        ("- ~~~\n", "line 1 starts a fenced code block"),
        ("- Steps:\n  1. ```\n", "line 2 starts a fenced code block"),
    ],
)
def test_check_rejects_malformed_content(
    assembler: _Assembler,
    fragments_dir: Path,
    write: Callable[[str, str], Path],
    text: str,
    expected: str,
) -> None:
    write("bad.changed.md", text)

    problems = assembler.check_fragments(fragments_dir)

    assert len(problems) == 1
    assert "bad.changed.md" in problems[0]
    assert expected in problems[0]


def test_check_rejects_unknown_files_and_directories(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    write("notes.txt", "- x\n")
    (fragments_dir / "nested").mkdir()

    problems = assembler.check_fragments(fragments_dir)

    assert any("notes.txt" in problem for problem in problems)
    assert any("nested" in problem for problem in problems)


def test_check_ignores_hidden_files(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    write(".editor-swap", "junk")

    assert assembler.check_fragments(fragments_dir) == []


def test_check_rejects_non_utf8_content(assembler: _Assembler, fragments_dir: Path) -> None:
    (fragments_dir / "binary.added.md").write_bytes(b"- \xff\xfe\n")

    problems = assembler.check_fragments(fragments_dir)

    assert len(problems) == 1
    assert "UTF-8" in problems[0]


@pytest.mark.parametrize(
    "text",
    [
        "- Thing.\n\nCo-Authored-By: Someone <noreply@anthropic.com>\n",
        "- Generated with Codex\n",
        "- See https://claude.ai/code/session_1 for details.\n",
    ],
)
def test_check_rejects_attribution(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path], text: str
) -> None:
    write("attributed.added.md", text)

    problems = assembler.check_fragments(fragments_dir)

    assert any(
        "attributed.added.md" in problem and "attribution" in problem for problem in problems
    )


def test_check_allows_naming_a_dependency(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    write("whisper.changed.md", "- Bumped `openai-whisper` to the latest release.\n")

    assert assembler.check_fragments(fragments_dir) == []


def test_render_groups_by_category_in_file_name_order_after_existing_entries(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    write("zeta.added.md", "- Zeta added.\n")
    write("alpha.added.md", "- Alpha added,\n  wrapped.\n- Alpha second.\n")
    write("gone.removed.md", "- Removed thing.\n")
    write("tweak.changed.md", "- Changed thing.\n")
    write("bug.fixed.md", "- Fixed bug.\n")

    section = assembler.render_unreleased(CHANGELOG, assembler.load_fragments(fragments_dir))

    assert section == (
        "## [Unreleased]\n"
        "\n"
        "### Added\n"
        "\n"
        "- Existing added entry\n"
        "  wrapped onto a second line.\n"
        "- Alpha added,\n"
        "  wrapped.\n"
        "- Alpha second.\n"
        "- Zeta added.\n"
        "\n"
        "### Changed\n"
        "\n"
        "- Changed thing.\n"
        "\n"
        "### Fixed\n"
        "\n"
        "- Existing fixed entry.\n"
        "- Fixed bug.\n"
        "\n"
        "### Removed\n"
        "\n"
        "- Removed thing.\n"
    )


def test_preview_and_release_refuse_an_unknown_subsection(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    changelog = CHANGELOG.replace(
        "### Fixed\n", "### Security\n\n- Hardened parser.\n\n### Fixed\n", 1
    )
    write("new.added.md", "- New.\n")
    fragments = assembler.load_fragments(fragments_dir)

    with pytest.raises(Exception, match="'### Security'"):
        assembler.render_unreleased(changelog, fragments)
    with pytest.raises(Exception, match="'### Security'"):
        assembler.release_changelog(changelog, fragments, "1.6.0", "2026-12-07")


@pytest.mark.parametrize(
    "heading",
    [
        "###\tSecurity",
        " ### Security",
        "#### Security",
        "# Notes",
        "###",
        "### Added extra",
        "## Added",
    ],
)
def test_preview_and_release_refuse_any_other_heading_form(
    assembler: _Assembler, heading: str
) -> None:
    changelog = CHANGELOG.replace("### Fixed\n", f"{heading}\n\n- Entry.\n\n### Fixed\n", 1)
    if heading == "## Added":
        changelog = CHANGELOG.replace("### Fixed\n", " ## Added\n\n- Entry.\n\n### Fixed\n", 1)
        heading = " ## Added"

    with pytest.raises(Exception, match=re.escape(repr(heading))):
        assembler.render_unreleased(changelog, [])
    with pytest.raises(Exception, match=re.escape(repr(heading))):
        assembler.release_changelog(changelog, [], "1.6.0", "2026-12-07")


def test_duplicate_headings_in_any_case_merge_in_source_order(assembler: _Assembler) -> None:
    changelog = CHANGELOG.replace("### Added\n", "### added\n\n- First spelling.\n\n### Added\n", 1)

    section = assembler.render_unreleased(changelog, [])

    assert section.count("### Added") == 1
    assert "### added" not in section
    assert section.index("- First spelling.") < section.index("- Existing added entry")


def _content_lines(text: str) -> Counter[str]:
    return Counter(line for line in text.splitlines() if line.strip() and not line.startswith("#"))


def test_release_keeps_every_line_exactly_once(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    changelog = CHANGELOG.replace(
        "### Fixed\n",
        "### added\n\n- Lower-case heading entry.\n\n### FIXED\n\n- Shouted fix.\n\n### Fixed\n",
        1,
    )
    write("one.added.md", "- Fragment added,\n  wrapped.\n")
    write("two.removed.md", "- Fragment removed.\n- Second removal.\n")
    write("three.fixed.md", "- Fragment fixed.\n")
    fragments = assembler.load_fragments(fragments_dir)
    unreleased = changelog[changelog.index("## [Unreleased]") : changelog.index("## [1.5.0]")]
    expected = _content_lines(unreleased)
    for fragment in fragments:
        expected += _content_lines(fragment.path.read_text(encoding="utf-8"))

    released = assembler.release_changelog(changelog, fragments, "1.6.0", "2026-12-07")
    section = released[released.index("## [1.6.0]") : released.index("## [1.5.0]")]

    assert _content_lines(section) == expected


def test_render_drops_empty_existing_subsections(assembler: _Assembler) -> None:
    changelog = "## [Unreleased]\n\n### Added\n\n### Fixed\n\n## [1.0.0] - 2026-01-01\n"

    assert assembler.render_unreleased(changelog, []) == "## [Unreleased]\n"


def test_render_is_deterministic_regardless_of_directory_order(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    for name in ("c.fixed.md", "a.fixed.md", "b.fixed.md"):
        write(name, f"- {name}\n")
    fragments = assembler.load_fragments(fragments_dir)

    first = assembler.render_unreleased(CHANGELOG, fragments)
    second = assembler.render_unreleased(CHANGELOG, list(reversed(fragments)))

    assert first == second
    assert first.index("a.fixed.md") < first.index("b.fixed.md") < first.index("c.fixed.md")


def test_render_of_empty_unreleased_without_fragments(assembler: _Assembler) -> None:
    changelog = "# Changelog\n\n## [Unreleased]\n\n## [1.0.0] - 2026-01-01\n\n- x\n"

    assert assembler.render_unreleased(changelog, []) == "## [Unreleased]\n"


def _release_repo(root: Path, changelog: str = CHANGELOG) -> Path:
    """Commits CHANGELOG.md and changelog.d/ under root; --release starts only from a clean tree."""
    changelog_path = root / "CHANGELOG.md"
    changelog_path.write_text(changelog, encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "ci-contracts@example.invalid")
    _git(root, "config", "user.name", "CI Contracts")
    _commit(root, "initial")
    return changelog_path


def _release(assembler: _Assembler, version: str, root: Path, date: str = "2026-12-07") -> int:
    return assembler.main(
        [
            "--release",
            version,
            "--date",
            date,
            "--changelog",
            str(root / "CHANGELOG.md"),
            "--fragments",
            str(root / "changelog.d"),
        ]
    )


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".git" not in path.relative_to(root).parts
    }


def test_release_round_trip_on_a_copy(
    assembler: _Assembler, tmp_path: Path, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    write("tweak.changed.md", "- Changed thing.\n")
    write("bug.fixed.md", "- Fixed bug.\n")
    changelog_path = _release_repo(tmp_path)
    expected_section = assembler.render_unreleased(
        CHANGELOG, assembler.load_fragments(fragments_dir)
    )

    status = _release(assembler, "1.6.0", tmp_path)

    assert status == 0
    released = changelog_path.read_text(encoding="utf-8")
    version_section = expected_section.replace("## [Unreleased]", "## [1.6.0] - 2026-12-07", 1)
    assert "## [Unreleased]\n\n" + version_section + "\n## [1.5.0] - 2026-12-06\n" in released
    assert released.startswith("# Changelog\n\nIntro line.\n\n## [Unreleased]\n\n## [1.6.0]")
    assert "[Unreleased]: https://example.invalid/compare/v1.6.0...HEAD\n" in released
    assert "[1.6.0]: https://example.invalid/compare/v1.5.0...v1.6.0\n" in released
    assert "[1.5.0]: https://example.invalid/compare/v1.4.0...v1.5.0\n" in released
    assert sorted(path.name for path in fragments_dir.iterdir()) == ["README.md"]
    assert assembler.check_fragments(fragments_dir) == []
    assert assembler.render_unreleased(released, []) == "## [Unreleased]\n"


@pytest.mark.parametrize(
    ("version", "date"),
    [
        ("1.6", "2026-12-07"),
        ("1.6.0\n", "2026-12-07"),
        ("1.6.0 ", "2026-12-07"),
        ("v1.6.0", "2026-12-07"),
        ("1.6.0", "2026-13-40"),
        ("1.6.0", "2026-12-07\n"),
        ("1.6.0", "20261207"),
        ("\uff19.\u0669.\u096f", "2026-12-07"),
        ("1.6.0", "\u0662026-12-07"),
        ("1.5.0", "2026-12-07"),
    ],
)
def test_release_refuses_bad_arguments_without_writing(
    assembler: _Assembler,
    tmp_path: Path,
    write: Callable[[str, str], Path],
    version: str,
    date: str,
) -> None:
    write("tweak.changed.md", "- Changed thing.\n")
    _release_repo(tmp_path)
    before = _tree(tmp_path)

    assert _release(assembler, version, tmp_path, date) == 1
    assert _tree(tmp_path) == before


def test_release_refuses_invalid_fragments_without_writing(
    assembler: _Assembler, tmp_path: Path, write: Callable[[str, str], Path]
) -> None:
    write("ok.added.md", "- Fine.\n")
    write("broken.added.md", "not a bullet\n")
    _release_repo(tmp_path)
    before = _tree(tmp_path)

    assert _release(assembler, "1.6.0", tmp_path) == 1
    assert _tree(tmp_path) == before


@pytest.mark.parametrize(
    ("dirt", "named"),
    [
        ("changelog", "CHANGELOG.md"),
        ("untracked-fragment", "late.added.md"),
        ("ignored-fragment", "late.added.md"),
        ("modified-fragment", "tweak.changed.md"),
        ("deleted-fragment", "git restore changelog.d"),
    ],
)
def test_release_refuses_uncommitted_or_untracked_files_by_name(
    assembler: _Assembler,
    tmp_path: Path,
    write: Callable[[str, str], Path],
    capsys: pytest.CaptureFixture[str],
    dirt: str,
    named: str,
) -> None:
    write("tweak.changed.md", "- Changed thing.\n")
    changelog_path = _release_repo(tmp_path)
    if dirt == "changelog":
        changelog_path.write_text(CHANGELOG + "\n", encoding="utf-8")
    elif dirt == "untracked-fragment":
        write("late.added.md", "- Late.\n")
    elif dirt == "ignored-fragment":
        (tmp_path / ".gitignore").write_text("changelog.d/late.added.md\n", encoding="utf-8")
        write("late.added.md", "- Late.\n")
    elif dirt == "modified-fragment":
        write("tweak.changed.md", "- Changed thing, edited.\n")
    else:
        (tmp_path / "changelog.d" / "tweak.changed.md").unlink()
    before = _tree(tmp_path)

    assert _release(assembler, "1.6.0", tmp_path) == 1
    assert named in capsys.readouterr().err
    assert _tree(tmp_path) == before


def test_release_refuses_outside_a_git_work_tree(
    assembler: _Assembler, tmp_path: Path, write: Callable[[str, str], Path]
) -> None:
    write("tweak.changed.md", "- Changed thing.\n")
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    before = _tree(tmp_path)

    assert _release(assembler, "1.6.0", tmp_path) == 1
    assert _tree(tmp_path) == before


def test_release_refuses_a_symlinked_changelog(
    assembler: _Assembler,
    tmp_path: Path,
    write: Callable[[str, str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    write("tweak.changed.md", "- Changed thing.\n")
    (tmp_path / "HISTORY.md").write_text(CHANGELOG, encoding="utf-8")
    (tmp_path / "CHANGELOG.md").symlink_to("HISTORY.md")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "ci-contracts@example.invalid")
    _git(tmp_path, "config", "user.name", "CI Contracts")
    _commit(tmp_path, "initial")
    before = _tree(tmp_path)

    assert _release(assembler, "1.6.0", tmp_path) == 1
    assert "symbolic link" in capsys.readouterr().err
    assert (tmp_path / "CHANGELOG.md").is_symlink()
    assert _tree(tmp_path) == before


def _init_repo(root: Path) -> None:
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "ci-contracts@example.invalid")
    _git(root, "config", "user.name", "CI Contracts")
    _commit(root, "initial")


def test_release_refuses_a_symlinked_fragments_directory(
    assembler: _Assembler, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "entries").mkdir()
    (tmp_path / "entries" / "part.added.md").write_text("- Part.\n", encoding="utf-8")
    (tmp_path / "changelog.d").symlink_to("entries")
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    _init_repo(tmp_path)
    before = _tree(tmp_path)

    assert _release(assembler, "1.6.0", tmp_path) == 1
    assert "symbolic link" in capsys.readouterr().err
    assert _tree(tmp_path) == before


def test_release_refuses_an_untracked_changelog_path(
    assembler: _Assembler,
    tmp_path: Path,
    write: Callable[[str, str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    write("tweak.changed.md", "- Changed thing.\n")
    _release_repo(tmp_path)
    (tmp_path / ".gitignore").write_text("build/\n", encoding="utf-8")
    _commit(tmp_path, "ignore build")
    (tmp_path / "build").mkdir()
    ignored = tmp_path / "build" / "CHANGELOG.md"
    ignored.write_text(CHANGELOG, encoding="utf-8")
    before = _tree(tmp_path)

    status = assembler.main(
        [
            "--release",
            "1.6.0",
            "--date",
            "2026-12-07",
            "--changelog",
            str(ignored),
            "--fragments",
            str(tmp_path / "changelog.d"),
        ]
    )

    assert status == 1
    assert "not tracked: CHANGELOG.md" in capsys.readouterr().err
    assert _tree(tmp_path) == before


def test_release_removes_a_stale_temporary_file_and_says_so(
    assembler: _Assembler,
    tmp_path: Path,
    write: Callable[[str, str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    write("tweak.changed.md", "- Changed thing.\n")
    changelog_path = _release_repo(tmp_path)
    stale = tmp_path / ".CHANGELOG.md.release-tmp"
    stale.write_text("partial output of a killed release", encoding="utf-8")

    assert _release(assembler, "1.6.0", tmp_path) == 0
    assert "removed stale .CHANGELOG.md.release-tmp" in capsys.readouterr().out
    assert not stale.exists()
    assert "- Changed thing." in changelog_path.read_text(encoding="utf-8")
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        ".git",
        "CHANGELOG.md",
        "changelog.d",
    ]


def test_failed_temporary_write_leaves_everything_untouched(
    assembler: _Assembler,
    tmp_path: Path,
    write: Callable[[str, str], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write("tweak.changed.md", "- Changed thing.\n")
    _release_repo(tmp_path)
    before = _tree(tmp_path)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise OSError(27, "File too large")

    monkeypatch.setattr(os, "fsync", boom)
    status = _release(assembler, "1.6.0", tmp_path)
    monkeypatch.undo()

    assert status == 1
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("point", ["after-temp-write", "after-first-unlink", "after-last-unlink"])
def test_interrupted_release_keeps_old_changelog_and_recovers_with_git_restore(
    assembler: _Assembler,
    tmp_path: Path,
    write: Callable[[str, str], Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    point: str,
) -> None:
    write("a-first.added.md", "- First.\n- Also first,\n  wrapped.\n")
    write("b-second.fixed.md", "- Second.\n")
    write("c-third.removed.md", "- Third.\n")
    changelog_path = _release_repo(tmp_path)
    committed = _tree(tmp_path)
    expected = _content_lines(
        CHANGELOG[CHANGELOG.index("## [Unreleased]") : CHANGELOG.index("## [1.5.0]")]
    )
    for name, content in committed.items():
        if name.startswith("changelog.d/") and not name.endswith("README.md"):
            expected += _content_lines(content.decode("utf-8"))
    real_unlink = Path.unlink
    calls: list[Path] = []

    def interrupting_unlink(path: Path, missing_ok: bool = False) -> None:
        calls.append(path)
        if (point == "after-temp-write" and len(calls) == 1) or (
            point == "after-first-unlink" and len(calls) == 2
        ):
            raise KeyboardInterrupt
        real_unlink(path, missing_ok=missing_ok)

    def interrupting_replace(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "unlink", interrupting_unlink)
    if point == "after-last-unlink":
        monkeypatch.setattr(os, "replace", interrupting_replace)
    with pytest.raises(KeyboardInterrupt):
        _release(assembler, "1.6.0", tmp_path)
    monkeypatch.undo()

    after = _tree(tmp_path)
    assert after["CHANGELOG.md"] == committed["CHANGELOG.md"]
    assert set(after) <= set(committed)
    deleted = set(committed) - set(after)
    if deleted:
        capsys.readouterr()
        assert _release(assembler, "1.6.0", tmp_path) == 1
        assert "git restore changelog.d" in capsys.readouterr().err
        assert _tree(tmp_path) == after

    _git(tmp_path, "restore", "changelog.d")
    assert _tree(tmp_path) == committed
    assert _release(assembler, "1.6.0", tmp_path) == 0
    released = changelog_path.read_text(encoding="utf-8")
    section = released[released.index("## [1.6.0]") : released.index("## [1.5.0]")]
    assert _content_lines(section) == expected
    assert sorted(path.name for path in (tmp_path / "changelog.d").iterdir()) == ["README.md"]


def test_release_refuses_an_existing_version_even_with_matching_bullets(
    assembler: _Assembler,
    tmp_path: Path,
    write: Callable[[str, str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    write("first.added.md", "- same wording\n")
    changelog_path = _release_repo(tmp_path)
    assert _release(assembler, "1.6.0", tmp_path) == 0
    _commit(tmp_path, "release 1.6.0")
    write("duplicate.added.md", "- same wording\n- same wording\n")
    write("new.fixed.md", "- same wording\n")
    capsys.readouterr()

    before = _tree(tmp_path)
    assert _release(assembler, "1.6.0", tmp_path) == 1
    assert _tree(tmp_path) == before

    _commit(tmp_path, "fragments")
    assert _release(assembler, "1.6.0", tmp_path) == 1
    assert _tree(tmp_path) == before
    assert "already has a section for 1.6.0" in capsys.readouterr().err
    assert changelog_path.read_text(encoding="utf-8").count("- same wording") == 1


def test_preview_prints_the_section(
    assembler: _Assembler,
    tmp_path: Path,
    fragments_dir: Path,
    write: Callable[[str, str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    changelog_path = tmp_path / "CHANGELOG.md"
    changelog_path.write_text(CHANGELOG, encoding="utf-8")
    write("tweak.changed.md", "- Changed thing.\n")

    status = assembler.main(
        ["--preview", "--changelog", str(changelog_path), "--fragments", str(fragments_dir)]
    )

    assert status == 0
    assert capsys.readouterr().out == assembler.render_unreleased(
        CHANGELOG, assembler.load_fragments(fragments_dir)
    )
    assert changelog_path.read_text(encoding="utf-8") == CHANGELOG


def test_check_cli_reports_problems(
    assembler: _Assembler,
    fragments_dir: Path,
    write: Callable[[str, str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    write("bad.changed.md", "Not a bullet.\n")

    assert assembler.main(["--check", "--fragments", str(fragments_dir)]) == 1
    assert "bad.changed.md" in capsys.readouterr().err


def test_repository_fragments_are_valid(assembler: _Assembler, repo_root: Path) -> None:
    assert assembler.check_fragments(repo_root / "changelog.d") == []


@pytest.mark.parametrize(
    ("changes", "messages", "expected"),
    [
        ([("M", "docs/guide.md")], [], "not_required"),
        ([("M", "tests/test_x.py"), ("M", "scripts/x.py")], [], "not_required"),
        ([("M", "ser/api.py")], ["feat: x"], "missing"),
        ([("D", "ser/old.py")], [], "missing"),
        ([("M", "ser/api.py"), ("A", "changelog.d/new-thing.added.md")], [], "fragment"),
        ([("M", "ser/api.py"), ("M", "changelog.d/new-thing.fixed.md")], [], "fragment"),
        ([("M", "ser/api.py"), ("D", "changelog.d/old.fixed.md")], [], "missing"),
        ([("M", "ser/api.py"), ("A", "changelog.d/README.md")], [], "missing"),
        ([("M", "ser/api.py"), ("A", "changelog.d/bad name.txt")], [], "missing"),
        ([("M", "ser/api.py"), ("M", "CHANGELOG.md")], [], "changelog"),
        ([("M", "ser/api.py"), ("A", "CHANGELOG.md")], [], "changelog"),
        ([("M", "ser/api.py"), ("D", "CHANGELOG.md")], [], "missing"),
        ([("M", "ser/api.py")], ["refactor: x\n\nskip-changelog\n"], "skipped"),
        ([("M", "ser/api.py")], ["fix: y", "chore: z\n\nskip-changelog"], "skipped"),
        ([("M", "ser/api.py")], ["x\n\n```\ncode\n```\nskip-changelog\n"], "skipped"),
        ([("M", "ser/api.py")], ["refactor: x\n\nskip-changelog\n\n  \n"], "skipped"),
        ([("M", "ser/api.py")], ["refactor: x\n\nskip-changelog\nmore text\n"], "missing"),
        ([("M", "ser/api.py")], ["refactor: x\n\nprefix\x0cskip-changelog\n"], "missing"),
        (
            [("M", "ser/api.py")],
            ["x\n\n~~~~text\n```\n~~~\nskip-changelog\n```\n~~~~\n"],
            "missing",
        ),
        ([("M", "ser/api.py")], ["refactor: x\n\nskip-changelog\r\n"], "missing"),
        ([("M", "ser/api.py")], ["refactor: x\n\nno skip-changelog here\n"], "missing"),
        ([("M", "ser/api.py")], ["chore: z\n\n  Skip-Changelog  \n"], "missing"),
        ([("M", "ser/api.py")], ["chore: z\n\nSKIP-CHANGELOG\n"], "missing"),
        ([("M", "ser/api.py")], ["chore: z\n\n    skip-changelog\n"], "missing"),
        ([("M", "ser/api.py")], ["chore: z\n\nskip-changelog \n"], "missing"),
        ([("M", "ser/api.py")], ["chore: z\n\n> skip-changelog\n"], "missing"),
        ([("M", "ser/api.py")], ["x\n\n```\nskip-changelog\n```\n"], "missing"),
        ([("M", "ser/api.py")], ["x\n\n~~~text\nskip-changelog\n~~~\n"], "missing"),
        ([("M", "ser/api.py")], ["x\n\n  ```\nskip-changelog\n  ```\n"], "missing"),
        ([("M", "service/x.py")], [], "not_required"),
    ],
)
def test_changelog_decision(
    assembler: _Assembler,
    changes: list[tuple[str, str]],
    messages: list[str],
    expected: str,
) -> None:
    assert assembler.changelog_decision(changes, messages) == expected


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, text=True, capture_output=True, check=True
    ).stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def guard_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "ser").mkdir(parents=True)
    (repo / "changelog.d").mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "ci-contracts@example.invalid")
    _git(repo, "config", "user.name", "CI Contracts")
    (repo / "ser" / "api.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "changelog.d" / "README.md").write_text("format\n", encoding="utf-8")
    _commit(repo, "initial")
    return repo


def _guard(script: Path, repo: Path, base: str, head: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), "--guard", "--base", base, "--head", head],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1"},
    )


def test_guard_cli_reads_the_pull_request_range(repo_root: Path, guard_repo: Path) -> None:
    script = repo_root / "scripts" / "assemble_changelog.py"
    base = _git(guard_repo, "rev-parse", "HEAD")

    (guard_repo / "ser" / "api.py").write_text("x = 2\n", encoding="utf-8")
    missing_head = _commit(guard_repo, "feat: change")
    missing = _guard(script, guard_repo, base, missing_head)
    assert missing.returncode == 1
    assert "changelog.d" in missing.stderr

    (guard_repo / "changelog.d" / "change.changed.md").write_text("- Changed.\n", encoding="utf-8")
    fragment_head = _commit(guard_repo, "docs: fragment")
    present = _guard(script, guard_repo, base, fragment_head)
    assert present.returncode == 0, present.stderr
    assert "fragment" in present.stdout


@pytest.mark.parametrize("target", ["CHANGELOG.md", "changelog.d/old.fixed.md"])
def test_guard_cli_ignores_mode_only_entry_changes(
    repo_root: Path, guard_repo: Path, target: str
) -> None:
    script = repo_root / "scripts" / "assemble_changelog.py"
    (guard_repo / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8")
    (guard_repo / "changelog.d" / "old.fixed.md").write_text("- Old.\n", encoding="utf-8")
    base = _commit(guard_repo, "entries")
    (guard_repo / "ser" / "api.py").write_text("x = 5\n", encoding="utf-8")
    (guard_repo / target).chmod(0o755)
    head = _commit(guard_repo, "feat: change with a mode-only entry change")
    assert "100755" in _git(guard_repo, "diff", "--raw", base, head, "--", target)

    completed = _guard(script, guard_repo, base, head)

    assert completed.returncode == 1, completed.stdout


def test_guard_cli_honours_skip_line_in_a_commit(repo_root: Path, guard_repo: Path) -> None:
    script = repo_root / "scripts" / "assemble_changelog.py"
    base = _git(guard_repo, "rev-parse", "HEAD")
    (guard_repo / "ser" / "api.py").write_text("x = 3\n", encoding="utf-8")
    head = _commit(guard_repo, "refactor: internal rename\n\nskip-changelog")

    completed = _guard(script, guard_repo, base, head)

    assert completed.returncode == 0, completed.stderr
    assert "skip" in completed.stdout


@pytest.mark.parametrize(
    "message", ["refactor: x\n\nprefix\rskip-changelog\n", "refactor: x\n\nskip-changelog\r\n"]
)
def test_guard_cli_does_not_treat_carriage_return_as_a_line_break(
    repo_root: Path, guard_repo: Path, message: str
) -> None:
    script = repo_root / "scripts" / "assemble_changelog.py"
    base = _git(guard_repo, "rev-parse", "HEAD")
    (guard_repo / "ser" / "api.py").write_text("x = 6\n", encoding="utf-8")
    _git(guard_repo, "add", "-A")
    _git(guard_repo, "commit", "-q", "--cleanup=verbatim", "-m", message)
    head = _git(guard_repo, "rev-parse", "HEAD")
    raw = subprocess.run(
        ["git", "log", "-1", "--format=%B", head], cwd=guard_repo, capture_output=True, check=True
    ).stdout
    assert b"\r" in raw

    completed = _guard(script, guard_repo, base, head)

    assert completed.returncode == 1, completed.stdout


def test_guard_cli_ignores_main_moving_ahead(repo_root: Path, guard_repo: Path) -> None:
    script = repo_root / "scripts" / "assemble_changelog.py"
    root = _git(guard_repo, "rev-parse", "HEAD")
    _git(guard_repo, "switch", "-q", "-c", "topic")
    (guard_repo / "docs.md").write_text("doc\n", encoding="utf-8")
    head = _commit(guard_repo, "docs: only docs")
    _git(guard_repo, "switch", "-q", "--detach", root)
    (guard_repo / "ser" / "api.py").write_text("x = 4\n", encoding="utf-8")
    base = _commit(guard_repo, "feat: on main")

    completed = _guard(script, guard_repo, base, head)

    assert completed.returncode == 0, completed.stderr
    assert "not_required" in completed.stdout
