#!/usr/bin/env python3
"""Validate, preview, and release changelog fragments from `changelog.d/`.

Modes:
  --check                               Validate every fragment.
  --preview                             Print the `## [Unreleased]` section that results from
                                        `CHANGELOG.md` plus the fragments.
  --release X.Y.Z --date YYYY-MM-DD     Move that section under a new version heading, leave an
                                        empty `## [Unreleased]`, and delete the fragment files.
  --guard --base SHA --head SHA         Fail a pull request that changes `ser/` without a fragment,
                                        a `CHANGELOG.md` edit, or a `skip-changelog` commit line.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import importlib.util
import os
import re
import stat
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAGMENTS_DIRNAME = "changelog.d"
README_NAME = "README.md"
CATEGORIES = {"added": "Added", "changed": "Changed", "fixed": "Fixed", "removed": "Removed"}
NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\.(?P<category>[a-z]+)\.md", re.ASCII)
UNRELEASED_HEADING = "## [Unreleased]"
VERSION_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+", re.ASCII)
DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)
FENCE_RE = re.compile(r"[ \t]*(?:(?:[-*+]|[0-9]+[.)])[ \t]+)?(?:```|~~~)", re.ASCII)
HEADING_RE = re.compile(r" {0,3}#{1,6}(?:[ \t]|$)", re.ASCII)
CATEGORY_HEADING_RE = re.compile(r"### (added|changed|fixed|removed)", re.ASCII | re.IGNORECASE)
UNRELEASED_LINK_RE = re.compile(
    r"^\[Unreleased\]: (?P<base>\S+)/compare/v(?P<previous>\S+)\.\.\.HEAD$"
)
SKIP_LINE = "skip-changelog"
LIBRARY_PREFIX = "ser/"
EXIT_CLEAN = 0
EXIT_FAILURE = 1


class ChangelogError(RuntimeError):
    """Raised when the changelog or the fragments cannot be assembled."""


class Decision(StrEnum):
    """Outcome of the pull request changelog guard."""

    NOT_REQUIRED = "not_required"
    FRAGMENT = "fragment"
    CHANGELOG = "changelog"
    SKIPPED = "skipped"
    MISSING = "missing"


@dataclass(frozen=True)
class Fragment:
    """One validated fragment file."""

    path: Path
    category: str
    bullets: tuple[str, ...]


def _attribution_checker() -> Callable[[str, str], list[object]]:
    path = Path(__file__).with_name("attribution_guard.py")
    spec = importlib.util.spec_from_file_location("_changelog_attribution_guard", path)
    if spec is None or spec.loader is None:
        raise ChangelogError(f"Cannot load {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return cast(Callable[[str, str], list[object]], module.check_message)


def validate_fragment_name(name: str) -> str | None:
    """Returns a problem description for a bad fragment file name, else None."""
    match = NAME_RE.fullmatch(name)
    if match is None or match.group("category") not in CATEGORIES:
        return (
            f"'{name}': fragment names are <slug>.<category>.md, slug of lowercase letters, "
            "digits and single hyphens, category added, changed, fixed or removed "
            "(fix-wav-decoding.fixed.md, not Fix_WAV.fixed.md)"
        )
    return None


def _parse_bullets(name: str, text: str) -> tuple[tuple[str, ...], list[str]]:
    bullets: list[list[str]] = []
    problems: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        if not line:
            continue
        if FENCE_RE.match(line):
            problems.append(
                f"{name}: line {number} starts a fenced code block; fragments are bullets only"
            )
        elif line.startswith("-") and line[1:].strip() == "":
            problems.append(f"{name}: line {number} is an empty bullet")
        elif line.startswith("- "):
            bullets.append([line])
        elif line[0].isspace() and bullets:
            bullets[-1].append(line)
        else:
            problems.append(f"{name}: line {number} is not a bullet ('- ' or an indented wrap)")
    if not bullets and not problems:
        problems.append(f"{name}: is empty")
    return tuple("\n".join(lines) for lines in bullets), problems


def _read_fragment(
    path: Path, check_message: Callable[[str, str], list[object]]
) -> tuple[Fragment | None, list[str]]:
    name = path.name
    name_problem = validate_fragment_name(name)
    if name_problem is not None:
        return None, [name_problem]
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None, [f"{name}: is not valid UTF-8"]
    bullets, problems = _parse_bullets(name, text)
    if check_message(text, name):
        problems.append(f"{name}: contains tool attribution (see scripts/attribution_guard.py)")
    if problems:
        return None, problems
    match = NAME_RE.fullmatch(name)
    assert match is not None
    return Fragment(path=path, category=match.group("category"), bullets=bullets), []


def _scan(directory: Path) -> tuple[list[Fragment], list[str]]:
    if not directory.is_dir():
        return [], []
    check_message = _attribution_checker()
    fragments: list[Fragment] = []
    problems: list[str] = []
    for path in sorted(directory.iterdir(), key=lambda item: item.name):
        if path.name.startswith(".") or path.name == README_NAME:
            continue
        if not path.is_file():
            problems.append(f"{path.name}: only fragment files belong in {FRAGMENTS_DIRNAME}/")
            continue
        fragment, fragment_problems = _read_fragment(path, check_message)
        problems.extend(fragment_problems)
        if fragment is not None:
            fragments.append(fragment)
    return fragments, problems


def check_fragments(directory: Path) -> list[str]:
    """Returns every problem found in the fragment directory; empty when all are valid."""
    return _scan(directory)[1]


def load_fragments(directory: Path) -> list[Fragment]:
    """Loads the fragments sorted by file name; raises if any is invalid."""
    fragments, problems = _scan(directory)
    if problems:
        raise ChangelogError("invalid fragments:\n" + "\n".join(problems))
    return fragments


@dataclass(frozen=True)
class _Document:
    head: str
    unreleased_body: list[str]
    tail: str


def _split(changelog: str) -> _Document:
    lines = changelog.splitlines(keepends=True)
    starts = [index for index, line in enumerate(lines) if line.rstrip() == UNRELEASED_HEADING]
    if len(starts) != 1:
        raise ChangelogError(f"CHANGELOG.md must contain exactly one '{UNRELEASED_HEADING}' line.")
    start = starts[0]
    end = next(
        (index for index in range(start + 1, len(lines)) if lines[index].startswith("## ")),
        len(lines),
    )
    if end == len(lines):
        end = next(
            (index for index in range(start + 1, len(lines)) if lines[index].startswith("[")),
            len(lines),
        )
    body = [line.rstrip("\n") for line in lines[start + 1 : end]]
    return _Document("".join(lines[:start]), body, "".join(lines[end:]))


def _trim(lines: list[str]) -> list[str]:
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


def _merged_body(body: list[str], fragments: Sequence[Fragment]) -> list[str]:
    known = {heading.lower(): heading for heading in CATEGORIES.values()}
    preamble: list[str] = []
    blocks: list[tuple[str, list[str]]] = []
    current = preamble
    for line in body:
        if HEADING_RE.match(line):
            match = CATEGORY_HEADING_RE.fullmatch(line)
            if match is None:
                raise ChangelogError(
                    f"unsupported heading {line!r} under {UNRELEASED_HEADING}; "
                    "use ### Added, ### Changed, ### Fixed or ### Removed"
                )
            current = []
            blocks.append((known[match.group(1).lower()], current))
        else:
            current.append(line)
    by_heading: dict[str, list[str]] = {heading: [] for heading in CATEGORIES.values()}
    for heading, lines in blocks:
        by_heading[heading].extend(_trim(lines))
    for fragment in sorted(fragments, key=lambda item: item.path.name):
        by_heading[CATEGORIES[fragment.category]].extend(fragment.bullets)

    output: list[str] = []
    if _trim(preamble):
        output += ["", *_trim(preamble)]
    for heading, lines in by_heading.items():
        if lines:
            output += ["", f"### {heading}", "", *lines]
    return output


def _render(heading: str, body: list[str]) -> str:
    return "\n".join([heading, *body]) + "\n"


def render_unreleased(changelog: str, fragments: Sequence[Fragment]) -> str:
    """Returns the `## [Unreleased]` section with the fragments merged in."""
    return _render(UNRELEASED_HEADING, _merged_body(_split(changelog).unreleased_body, fragments))


def _update_links(tail: str, version: str) -> str:
    lines = tail.splitlines(keepends=True)
    for index, line in enumerate(lines):
        match = UNRELEASED_LINK_RE.match(line.rstrip("\n"))
        if match is None:
            continue
        base, previous = match.group("base"), match.group("previous")
        lines[index : index + 1] = [
            f"[Unreleased]: {base}/compare/v{version}...HEAD\n",
            f"[{version}]: {base}/compare/v{previous}...v{version}\n",
        ]
        break
    return "".join(lines)


def _validate_release(version: str, date: str) -> None:
    if VERSION_RE.fullmatch(version) is None:
        raise ChangelogError(f"version {version!r} is not X.Y.Z")
    if DATE_RE.fullmatch(date) is None:
        raise ChangelogError(f"date {date!r} is not YYYY-MM-DD")
    try:
        datetime.date.fromisoformat(date)
    except ValueError as error:
        raise ChangelogError(f"date {date!r} is not a calendar date") from error


def release_changelog(
    changelog: str, fragments: Sequence[Fragment], version: str, date: str
) -> str:
    """Returns the changelog with the unreleased entries moved under `## [version] - date`."""
    _validate_release(version, date)
    if re.search(rf"^## \[{re.escape(version)}\]", changelog, flags=re.MULTILINE):
        raise ChangelogError(f"CHANGELOG.md already has a section for {version}")
    document = _split(changelog)
    body = _merged_body(document.unreleased_body, fragments)
    if not body:
        raise ChangelogError("nothing to release: no unreleased entries and no fragments")
    released = _render(f"## [{version}] - {date}", body)
    return (
        document.head
        + UNRELEASED_HEADING
        + "\n\n"
        + released
        + ("\n" if document.tail else "")
        + _update_links(document.tail, version)
    )


def changelog_decision(
    changes: Sequence[tuple[str, str]], commit_messages: Sequence[str]
) -> Decision:
    """Decides whether a pull request's `(status, path)` changes carry a changelog entry."""
    if not any(path.startswith(LIBRARY_PREFIX) for _, path in changes):
        return Decision.NOT_REQUIRED
    for status, path in changes:
        directory, _, name = path.rpartition("/")
        if (
            directory == FRAGMENTS_DIRNAME
            and status in {"A", "M"}
            and validate_fragment_name(name) is None
        ):
            return Decision.FRAGMENT
    if any(path == "CHANGELOG.md" and status in {"A", "M"} for status, path in changes):
        return Decision.CHANGELOG
    if any(_has_skip_marker(message) for message in commit_messages):
        return Decision.SKIPPED
    return Decision.MISSING


def _has_skip_marker(message: str) -> bool:
    lines = [line for line in message.split("\n") if line.strip()]
    return bool(lines) and lines[-1] == SKIP_LINE


def _git(args: Sequence[str], cwd: Path | None = None) -> str:
    completed = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False)
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", "replace").strip()
        raise ChangelogError(f"git {' '.join(args)} failed: {stderr}")
    return completed.stdout.decode("utf-8", "replace")


def _pull_request_changes(base: str, head: str) -> tuple[list[tuple[str, str]], list[str]]:
    diff = _git(["diff", "--raw", "--no-abbrev", "--no-renames", "-z", f"{base}...{head}", "--"])
    fields = [field for field in diff.split("\0") if field]
    changes: list[tuple[str, str]] = []
    for meta, path in zip(fields[0::2], fields[1::2], strict=True):
        _, _, old_blob, new_blob, status = meta.split(" ")
        if old_blob != new_blob:
            changes.append((status, path))
    log = _git(["log", "-z", "--format=%B", f"{base}..{head}", "--"])
    return changes, [message for message in log.split("\0") if message.strip()]


def _error(message: str) -> None:
    annotate = os.environ.get("GITHUB_ACTIONS") == "true"
    print(f"::error title=Changelog::{message}" if annotate else message, file=sys.stderr)


def _run_guard(base: str, head: str) -> int:
    changes, messages = _pull_request_changes(base, head)
    decision = changelog_decision(changes, messages)
    if decision is Decision.MISSING:
        _error(
            "changelog: this pull request changes ser/ but adds no "
            f"{FRAGMENTS_DIRNAME}/<short-slug>.<category>.md fragment and does not edit "
            f"CHANGELOG.md. Add a fragment, or, when users cannot see the change, end a commit "
            f"message with a line that is exactly '{SKIP_LINE}'."
        )
        return EXIT_FAILURE
    print(f"changelog: {decision.value}")
    return EXIT_CLEAN


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Validate every fragment.")
    modes.add_argument("--preview", action="store_true", help="Print the unreleased section.")
    modes.add_argument("--release", metavar="X.Y.Z", help="Release the unreleased entries.")
    modes.add_argument("--guard", action="store_true", help="Check a pull request range.")
    parser.add_argument("--date", metavar="YYYY-MM-DD", help="Release date (with --release).")
    parser.add_argument("--base", help="Pull request base commit (with --guard).")
    parser.add_argument("--head", help="Pull request head commit (with --guard).")
    parser.add_argument("--changelog", type=Path, default=REPO_ROOT / "CHANGELOG.md")
    parser.add_argument("--fragments", type=Path, default=REPO_ROOT / FRAGMENTS_DIRNAME)
    return parser


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    fragments_dir = cast(Path, args.fragments)
    changelog_path = cast(Path, args.changelog)
    if args.guard:
        if not args.base or not args.head:
            parser.error("--guard needs --base and --head")
        return _run_guard(cast(str, args.base), cast(str, args.head))
    if args.check:
        valid, problems = _scan(fragments_dir)
        for problem in problems:
            _error(f"changelog fragment: {problem}")
        if problems:
            return EXIT_FAILURE
        print(f"changelog fragments: {len(valid)} valid.")
        return EXIT_CLEAN
    if args.preview:
        changelog = changelog_path.read_text(encoding="utf-8")
        sys.stdout.write(render_unreleased(changelog, load_fragments(fragments_dir)))
        return EXIT_CLEAN
    if not args.date:
        parser.error("--release needs --date")
    return _run_release(
        changelog_path, fragments_dir, cast(str, args.release), cast(str, args.date)
    )


RESTORE_HINT = (
    f"restore fragments an interrupted release deleted with: git restore {FRAGMENTS_DIRNAME}"
)


def _require_committed(
    changelog_path: Path, fragments_dir: Path, fragments: list[Fragment]
) -> None:
    root = changelog_path.resolve().parent
    paths = [str(changelog_path.resolve()), str(fragments_dir.resolve())]
    try:
        status = _git(["status", "--porcelain", "--untracked-files=all", "--", *paths], cwd=root)
        tracked = _git(["ls-files", "--full-name", "-z", "--", *paths], cwd=root)
        toplevel = Path(_git(["rev-parse", "--show-toplevel"], cwd=root).strip())
    except ChangelogError as error:
        raise ChangelogError(
            "--release runs only on CHANGELOG.md and changelog.d/ tracked in a git work tree, "
            f"so git can restore an interrupted run ({error})"
        ) from error
    tracked_paths = {toplevel / name for name in tracked.split("\0") if name}
    problems = status.rstrip().splitlines()
    if changelog_path.resolve() not in tracked_paths:
        problems.append(f"not tracked: {changelog_path.name}")
    problems += [
        f"not tracked: {fragment.path.name}"
        for fragment in fragments
        if fragment.path.resolve() not in tracked_paths
        and not any(line.endswith(f"/{fragment.path.name}") for line in problems)
    ]
    if problems:
        raise ChangelogError(
            "--release starts only when CHANGELOG.md and every file in changelog.d/ are "
            "committed; commit them first (" + RESTORE_HINT + "):\n" + "\n".join(problems)
        )


def _temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.release-tmp")


def _write_temporary(path: Path, text: str) -> Path:
    temp_name = _temporary_path(path)
    descriptor = os.open(temp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_name, stat.S_IMODE(path.stat().st_mode))
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise
    return temp_name


def _run_release(changelog_path: Path, fragments_dir: Path, version: str, date: str) -> int:
    for path in (changelog_path, fragments_dir):
        if path.is_symlink():
            raise ChangelogError(f"{path} is a symbolic link; --release needs the real path")
    stale = _temporary_path(changelog_path)
    if stale.exists() or stale.is_symlink():
        stale.unlink()
        print(f"changelog: removed stale {stale.name} left by an interrupted release.")
    _validate_release(version, date)
    fragments = load_fragments(fragments_dir)
    _require_committed(changelog_path, fragments_dir, fragments)
    released = release_changelog(
        changelog_path.read_text(encoding="utf-8"), fragments, version, date
    )
    try:
        temp_name = _write_temporary(changelog_path, released)
    except OSError as error:
        raise ChangelogError(
            f"could not write the new changelog ({error}); nothing changed"
        ) from error
    try:
        for fragment in fragments:
            fragment.path.unlink()
        os.replace(temp_name, changelog_path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)
        _error(f"changelog: release interrupted; CHANGELOG.md is unchanged; {RESTORE_HINT}")
        raise
    print(f"changelog: released {version} with {len(fragments)} fragment(s).")
    return EXIT_CLEAN


def main(argv: Sequence[str] | None = None) -> int:
    """Runs one mode and returns its process exit status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args, parser)
    except ChangelogError as error:
        _error(f"changelog: {error}")
        return EXIT_FAILURE
    except OSError as error:
        _error(f"changelog: {error}")
        return EXIT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
