# Changelog fragments

Each pull request that changes what users see adds one file here instead of editing `CHANGELOG.md`.

- Name: `<short-slug>.<category>.md`, slug in lowercase letters, digits and hyphens, category one of `added`, `changed`, `fixed`, `removed`.
- Content: one or more `- ` bullets in plain words saying what changed for a user; wrap long bullets with an indented line.
- Check: `python scripts/assemble_changelog.py --check` (runs in the pre-push gate and CI).
- Preview the result: `python scripts/assemble_changelog.py --preview`.
- Release: `python scripts/assemble_changelog.py --release X.Y.Z --date YYYY-MM-DD` writes the fragments into `CHANGELOG.md` and deletes them.
- A pull request that changes `ser/` needs a fragment, a `CHANGELOG.md` edit, or a line `skip-changelog` in one of its commit messages.
