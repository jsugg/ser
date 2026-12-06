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
import datetime
import importlib.util
import os
import re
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
NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*\.(?P<category>[a-z]+)\.md$")
UNRELEASED_HEADING = "## [Unreleased]"
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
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
    match = NAME_RE.match(name)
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
        if line.startswith("-") and line[1:].strip() == "":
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
    match = NAME_RE.match(name)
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
    preamble: list[str] = []
    sections: dict[str, list[str]] = {}
    current: list[str] = preamble
    for line in body:
        if line.startswith("### "):
            current = sections.setdefault(line[4:].strip(), [])
        else:
            current.append(line)
    known = {heading.lower(): heading for heading in CATEGORIES.values()}
    by_heading = {
        known.get(title.lower(), title): _trim(lines) for title, lines in sections.items()
    }
    for fragment in sorted(fragments, key=lambda item: item.path.name):
        by_heading.setdefault(CATEGORIES[fragment.category], []).extend(fragment.bullets)

    ordered = [heading for heading in CATEGORIES.values() if by_heading.get(heading)]
    ordered += [
        heading
        for heading, lines in by_heading.items()
        if lines and heading not in CATEGORIES.values()
    ]
    output: list[str] = []
    if _trim(preamble):
        output += ["", *_trim(preamble)]
    for heading in ordered:
        output += ["", f"### {heading}", "", *by_heading[heading]]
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


def release_changelog(
    changelog: str, fragments: Sequence[Fragment], version: str, date: str
) -> str:
    """Returns the changelog with the unreleased entries moved under `## [version] - date`."""
    if VERSION_RE.match(version) is None:
        raise ChangelogError(f"version {version!r} is not X.Y.Z")
    try:
        parsed = datetime.date.fromisoformat(date)
    except ValueError as error:
        raise ChangelogError(f"date {date!r} is not YYYY-MM-DD") from error
    if parsed.isoformat() != date:
        raise ChangelogError(f"date {date!r} is not YYYY-MM-DD")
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
    if any(path == "CHANGELOG.md" for _, path in changes):
        return Decision.CHANGELOG
    for message in commit_messages:
        if any(line.strip().lower() == SKIP_LINE for line in message.splitlines()):
            return Decision.SKIPPED
    return Decision.MISSING


def _git(args: Sequence[str]) -> str:
    completed = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise ChangelogError(f"git {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout


def _pull_request_changes(base: str, head: str) -> tuple[list[tuple[str, str]], list[str]]:
    diff = _git(["diff", "--name-status", "--no-renames", "-z", f"{base}...{head}", "--"])
    fields = [field for field in diff.split("\0") if field]
    changes = list(zip(fields[0::2], fields[1::2], strict=True))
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
            f"CHANGELOG.md. Add a fragment, or put a line '{SKIP_LINE}' in a commit message "
            "when the change is invisible to users."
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
    fragments = load_fragments(fragments_dir)
    changelog = changelog_path.read_text(encoding="utf-8")
    if args.preview:
        sys.stdout.write(render_unreleased(changelog, fragments))
        return EXIT_CLEAN
    if not args.date:
        parser.error("--release needs --date")
    released = release_changelog(changelog, fragments, cast(str, args.release), args.date)
    changelog_path.write_text(released, encoding="utf-8")
    for fragment in fragments:
        fragment.path.unlink()
    print(f"changelog: released {args.release} with {len(fragments)} fragment(s).")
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


if __name__ == "__main__":
    raise SystemExit(main())
