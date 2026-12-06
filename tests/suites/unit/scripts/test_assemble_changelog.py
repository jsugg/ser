"""Contracts for changelog fragment validation, assembly, release, and the pull request guard."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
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


def test_render_keeps_unknown_existing_subsections_after_known_ones(
    assembler: _Assembler, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    changelog = CHANGELOG.replace(
        "### Fixed\n", "### Security\n\n- Hardened parser.\n\n### Fixed\n", 1
    )
    write("new.added.md", "- New.\n")

    section = assembler.render_unreleased(changelog, assembler.load_fragments(fragments_dir))

    assert section.index("### Fixed") < section.index("### Security")
    assert section.endswith("### Security\n\n- Hardened parser.\n")


def test_render_drops_empty_existing_subsections(assembler: _Assembler) -> None:
    changelog = "## [Unreleased]\n\n### Added\n\n### Security\n\n## [1.0.0] - 2026-01-01\n"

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


def test_release_round_trip_on_a_copy(
    assembler: _Assembler, tmp_path: Path, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    changelog_path = tmp_path / "CHANGELOG.md"
    changelog_path.write_text(CHANGELOG, encoding="utf-8")
    write("tweak.changed.md", "- Changed thing.\n")
    write("bug.fixed.md", "- Fixed bug.\n")
    expected_section = assembler.render_unreleased(
        CHANGELOG, assembler.load_fragments(fragments_dir)
    )

    status = assembler.main(
        [
            "--release",
            "1.6.0",
            "--date",
            "2026-12-07",
            "--changelog",
            str(changelog_path),
            "--fragments",
            str(fragments_dir),
        ]
    )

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


def test_release_refuses_existing_version_and_bad_arguments(
    assembler: _Assembler, tmp_path: Path, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    changelog_path = tmp_path / "CHANGELOG.md"
    changelog_path.write_text(CHANGELOG, encoding="utf-8")
    write("tweak.changed.md", "- Changed thing.\n")
    common = ["--changelog", str(changelog_path), "--fragments", str(fragments_dir)]

    assert assembler.main(["--release", "1.5.0", "--date", "2026-12-07", *common]) == 1
    assert assembler.main(["--release", "1.6", "--date", "2026-12-07", *common]) == 1
    assert assembler.main(["--release", "1.6.0", "--date", "2026-13-40", *common]) == 1
    assert changelog_path.read_text(encoding="utf-8") == CHANGELOG
    assert (fragments_dir / "tweak.changed.md").exists()


def test_release_refuses_invalid_fragments_without_writing(
    assembler: _Assembler, tmp_path: Path, fragments_dir: Path, write: Callable[[str, str], Path]
) -> None:
    changelog_path = tmp_path / "CHANGELOG.md"
    changelog_path.write_text(CHANGELOG, encoding="utf-8")
    write("ok.added.md", "- Fine.\n")
    write("broken.added.md", "not a bullet\n")

    status = assembler.main(
        [
            "--release",
            "1.6.0",
            "--date",
            "2026-12-07",
            "--changelog",
            str(changelog_path),
            "--fragments",
            str(fragments_dir),
        ]
    )

    assert status == 1
    assert changelog_path.read_text(encoding="utf-8") == CHANGELOG
    assert (fragments_dir / "ok.added.md").exists()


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
        ([("M", "ser/api.py")], ["refactor: x\n\nskip-changelog\n"], "skipped"),
        ([("M", "ser/api.py")], ["fix: y", "chore: z\n\n  Skip-Changelog  \n"], "skipped"),
        ([("M", "ser/api.py")], ["refactor: x\n\nno skip-changelog here\n"], "missing"),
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


def test_guard_cli_honours_skip_line_in_a_commit(repo_root: Path, guard_repo: Path) -> None:
    script = repo_root / "scripts" / "assemble_changelog.py"
    base = _git(guard_repo, "rev-parse", "HEAD")
    (guard_repo / "ser" / "api.py").write_text("x = 3\n", encoding="utf-8")
    head = _commit(guard_repo, "refactor: internal rename\n\nskip-changelog")

    completed = _guard(script, guard_repo, base, head)

    assert completed.returncode == 0, completed.stderr
    assert "skip" in completed.stdout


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
