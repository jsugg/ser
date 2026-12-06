# Changelog fragments

Each pull request that changes what users see adds one file here instead of editing `CHANGELOG.md`.

- Name: `<slug>.<category>.md`; slug of lowercase letters, digits and single hyphens; category `added`, `changed`, `fixed` or `removed`. Valid: `fix-wav-decoding.fixed.md`. Invalid: `Fix_WAV.fixed.md`.
- Content: one or more `- ` bullets in plain words saying what changed for a user; wrap long bullets with an indented line. Nothing else: no headings, no fenced code blocks.
- Check: `python scripts/assemble_changelog.py --check` (runs in the pre-push gate and CI).
- Preview the result: `python scripts/assemble_changelog.py --preview`.
- Release: `python scripts/assemble_changelog.py --release X.Y.Z --date YYYY-MM-DD` writes the fragments into `CHANGELOG.md` and deletes them. It needs `CHANGELOG.md` and every fragment committed; if interrupted, the old changelog is intact and `git restore changelog.d` brings the fragments back.
- A pull request that changes `ser/` needs an added or modified fragment, an added or modified `CHANGELOG.md`, or a commit message whose last non-blank line is exactly `skip-changelog`.
