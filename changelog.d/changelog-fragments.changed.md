- Changelog entries go in `changelog.d/` as one file per change, so parallel pull requests no
  longer conflict on `CHANGELOG.md`; `scripts/assemble_changelog.py` checks them, previews the
  unreleased section and writes them into `CHANGELOG.md` at release.
