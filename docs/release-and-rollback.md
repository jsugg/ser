# Release and Rollback Runbook

This runbook covers cutting tagged versions from this repository today, the
[Release page](#publishing-a-release-page) of each tag, and the future-only prerequisites and
procedures if package publication to PyPI or TestPyPI is later authorized.

## Current distribution status

SER is distributed via annotated Git tags (not published to PyPI or TestPyPI). No package will be
published until a non-conflicting distribution name is chosen and the owner explicitly authorizes
ending tag-only distribution: live state captured on 2026-07-05 showed PyPI project `ser` version
`0.1.0` pointing at another repository and TestPyPI project `ser` returning 404.

Both publish workflows start on every `on: release: types: [published]` event regardless of
prerelease status; only their jobs filter by prerelease:

- `.github/workflows/python-publish.yml` (trigger at lines 3–5): `verify-ci` (line 16),
  `release-required` (line 125), and `publish-to-pypi` (line 218) filter on
  `github.event.release.prerelease == false`; `publish-to-pypi` additionally requires repository
  variable `vars.SER_ALLOW_PYPI_PUBLISH == 'true'` (line 218).
- `.github/workflows/python-publish-testpypi.yml` (trigger at lines 3–5): `verify-ci` (line 16),
  `release-required` (line 103), and `publish-to-testpypi` (line 190) filter on
  `github.event.release.prerelease == true`; `publish-to-testpypi` additionally requires repository
  variable `vars.SER_ALLOW_TESTPYPI_PUBLISH == 'true'` (line 190).

Leaving `SER_ALLOW_PYPI_PUBLISH` and `SER_ALLOW_TESTPYPI_PUBLISH` unset blocks the upload jobs, not
the workflows themselves from starting. For an existing tag GitHub runs the workflow files stored
in that tag, so no change to the files on `main` can stop them. What stops them is that both
workflows are disabled in the repository settings (state `disabled_manually`): a disabled workflow
starts for no event and no tag, and cannot be started by hand. The workflow files stay in the
repository unchanged.

A GitHub Release page (never a prerelease) may be published for a tag only while both workflows
are `disabled_manually` and both variables are unset; see
[Publishing a Release page](#publishing-a-release-page). Nothing is uploaded to a package index.

## Tagging a version (current release process)

1. Fetch `origin/main` and confirm `<commit-sha>` is on `origin/main`:
   ```bash
   git fetch origin main
   git merge-base --is-ancestor <commit-sha> origin/main
   ```
2. Verify default CI (`.github/workflows/ci.yml`) passed on `main` for that exact commit:
   ```bash
   gh run list --workflow ci.yml --commit <commit-sha> --branch main \
     --json databaseId,status,conclusion,headSha
   ```
   Confirm a run with `status: "completed"`, `conclusion: "success"`, and matching `headSha`.
3. Verify `project.version` in `pyproject.toml`, the installed `ser.__version__`, and the target
   tag `vX.Y.Z` (without the leading `v`) agree. When bumping the version, update
   `pyproject.toml` and `tests/suites/integration/architecture/test_api_import_boundary.py`
   (`test_root_package_exposes_metadata_version` pins `ser.__version__`) in the commit merged to
   `main` before tagging:
   ```bash
   uv run --no-sync python -c "import pathlib, tomllib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text())['project']['version'])"
   uv run --no-sync python -c "import ser; print(ser.__version__)"
   ```
4. Create an annotated Git tag on `<commit-sha>` and push only its explicit tag ref (using
   `refs/tags/` avoids ambiguity with any same-named branch and pushes nothing else):
   ```bash
   git tag -a vX.Y.Z <commit-sha> -m "Release vX.Y.Z"
   git push origin refs/tags/vX.Y.Z
   ```
5. Consumers install the tagged core by pinning the tag:
   ```bash
   python -m pip install "git+https://github.com/jsugg/ser.git@vX.Y.Z"
   ```
   To keep transcription, install `ser[transcript] @ git+https://github.com/jsugg/ser.git@vX.Y.Z`
   and put `ffmpeg` on `PATH`.
6. Publish the tag's Release page as described in the next section.

## Publishing a Release page

Run every step from a shell in a checkout of `jsugg/ser`, with `vX.Y.Z` already pushed.

1. Precondition. Check that both package-index workflows are disabled and that neither variable
   that allows publishing is set. Each `gh api` call must print exactly `disabled_manually`, and
   the `gh variable list` call must print nothing. Stop on any other output; do not publish:
   ```bash
   gh api repos/jsugg/ser/actions/workflows/python-publish.yml --jq .state
   gh api repos/jsugg/ser/actions/workflows/python-publish-testpypi.yml --jq .state
   gh variable list --repo jsugg/ser --json name \
     --jq '.[].name | select(. == "SER_ALLOW_PYPI_PUBLISH" or . == "SER_ALLOW_TESTPYPI_PUBLISH")'
   ```
2. Build the wheel and source archive from the tagged commit in a fresh clone, into a fresh output
   directory, and check that the clone is at the tag:
   ```bash
   work="$(mktemp -d)"
   git -c advice.detachedHead=false clone --quiet --branch vX.Y.Z --depth 1 \
     https://github.com/jsugg/ser.git "$work/src"
   test "$(git -C "$work/src" rev-parse HEAD)" = "$(git rev-parse 'vX.Y.Z^{commit}')"
   test -z "$(git -C "$work/src" status --porcelain)"
   uv build --out-dir "$work/dist" "$work/src"
   ls "$work/dist"
   ```
   `ls` must list exactly `ser-X.Y.Z-py3-none-any.whl` and `ser-X.Y.Z.tar.gz`.
3. Write the notes: the `## [X.Y.Z]` section of the tag's `CHANGELOG.md` verbatim (without its
   heading line), followed by the SHA-256 of both files:
   ```bash
   awk -v v=X.Y.Z 'index($0, "## [") == 1 {f = index($0, "## [" v "]") == 1; next} f' \
     "$work/src/CHANGELOG.md" > "$work/notes.md"
   {
     printf '\n## SHA-256\n\n```text\n'
     (cd "$work/dist" && sha256sum ser-X.Y.Z-py3-none-any.whl ser-X.Y.Z.tar.gz)
     printf '```\n'
   } >> "$work/notes.md"
   ```
   Read `"$work/notes.md"` before going on.
4. Create the Release page for the existing tag, not as a prerelease. Pass `--latest` only when
   `vX.Y.Z` is the newest version tag; for an older tag pass `--latest=false`:
   ```bash
   gh release create vX.Y.Z --repo jsugg/ser --verify-tag --prerelease=false --latest \
     --title vX.Y.Z --notes-file "$work/notes.md" \
     "$work/dist/ser-X.Y.Z-py3-none-any.whl" "$work/dist/ser-X.Y.Z.tar.gz"
   ```
5. Check that the release event started no workflow run. This must print `[]`; if it lists a run,
   cancel it with `gh run cancel <id> --repo jsugg/ser` and treat it as an incident:
   ```bash
   gh run list --repo jsugg/ser --event release --json databaseId,workflowName,headBranch,status
   ```
6. Remove the build directory: `rm -rf "$work"`.

Re-enabling either workflow (`gh workflow enable python-publish.yml` or
`gh workflow enable python-publish-testpypi.yml`) is authorized by the owner alone, and only for
the package-index procedure in
[Future PyPI / TestPyPI publication](#future-pypi--testpypi-publication-not-active). While either
workflow is enabled, publish no Release page by the steps above; disable it again with
`gh workflow disable <file>` when that window closes.

## Removing a Release page

Deleting a Release page leaves its tag in place (do not pass `--cleanup-tag`):

```bash
gh release delete vX.Y.Z --repo jsugg/ser --yes
git ls-remote --tags origin refs/tags/vX.Y.Z
```

`git ls-remote` must still print the tag. To fix the page instead, delete it and publish it again
from step 1 of [Publishing a Release page](#publishing-a-release-page).

## Rolling back a bad tag

There is no automatic service rollback for `ser`, and no package is published to yank. If a pushed
Git tag points to a broken commit:

1. Do not silently move or overwrite an already-published tag that users may have pinned.
2. Prepare a fix on a clean branch, merge it to `main`, and cut a new patch tag (for example,
   `vX.Y.(Z+1)`) following the exact tagging procedure above (on `origin/main`, default CI passing,
   matching `pyproject.toml` / `ser.__version__` / version test, pushed via
   `git push origin refs/tags/vX.Y.(Z+1)`).
3. Document the issue and the replacement tag in the repository docs or issue tracker so consumers
   installing from Git tags know to update their pin. Cutting a superseding tag leaves existing
   consumers pinned to the old tag unchanged; deleting a tag breaks fresh resolution of that tag
   without altering already-installed environments.
4. Only if a tag was pushed in error before external use should it be deleted, after removing its
   Release page (see [Removing a Release page](#removing-a-release-page)), using the explicit
   remote tag ref:
   ```bash
   git push origin :refs/tags/vX.Y.Z
   git tag -d vX.Y.Z
   ```

## Future PyPI / TestPyPI publication (not active)

None of the steps below are active today. Execute them only after a non-conflicting distribution
name has been chosen and the owner has explicitly authorized ending tag-only distribution and
re-enabling the workflow concerned (`gh workflow enable python-publish-testpypi.yml` for Stage 2,
`gh workflow enable python-publish.yml` for Stage 3). Disable each again with
`gh workflow disable <file>` when its window closes.

### Stage 1: Prerequisites before any TestPyPI rehearsal

1. Choose a distribution name not controlled by another project and update `pyproject.toml` and the
   publish workflows.
2. Verify PyPI and TestPyPI projects are controlled by this repository's maintainer.
3. Verify GitHub environments `pypi` and `testpypi` exist with expected reviewers and branch/tag
   policy, and trusted publisher entries point to `jsugg/ser` and the exact publish
   workflow/environment.
4. Ensure default CI passed for the exact release commit on `main`.

### Stage 2: TestPyPI prerelease rehearsal (required before production PyPI)

1. Set `SER_ALLOW_TESTPYPI_PUBLISH=true` for the rehearsal window and publish a GitHub prerelease
   to run `.github/workflows/python-publish-testpypi.yml`.
2. Review the `testpypi-release-evidence` artifact:
   - release tag and release id;
   - release commit SHA;
   - required gate result;
   - build result;
   - distribution SHA256 hashes.
3. Install from TestPyPI in a clean environment and smoke-test the CLI.
4. Remove or reset `SER_ALLOW_TESTPYPI_PUBLISH` after the rehearsal.

### Stage 3: Production PyPI release (only after Stage 2 passes)

1. Set `SER_ALLOW_PYPI_PUBLISH=true` for the production release window and publish the
   non-prerelease GitHub Release to run `.github/workflows/python-publish.yml`.
2. Review the `pypi-release-evidence` artifact and verify the uploaded PyPI project files.
3. Remove or reset `SER_ALLOW_PYPI_PUBLISH` after the release window unless continuous production
   publishing has been explicitly approved.

### Future PyPI rollback (yanking a bad release)

Once PyPI publication is adopted, rollback for a published distribution means yanking the affected
version and publishing a corrected version:

1. Confirm the affected version and artifact hashes from the release evidence bundle.
2. Yank the affected release in PyPI, recording the reason in the PyPI project history.
3. Update the GitHub release notes with impact, mitigation, and replacement-version guidance.
4. If credentials or trusted-publisher settings were involved, rotate or disable the affected
   setting **before** the patched release.
5. Prepare a patched release from a clean branch merged to `main` and run Stages 1–3, including
   the TestPyPI rehearsal.
6. Publish the patched version and link it from the yanked release notes.

## Advisory release lanes

Self-hosted GPU validation and the full-dataset quality gate are advisory until runner inventory,
dataset availability, and release ownership are verified. If a maintainer promotes either lane to
required, update the publish workflow and the workflow contract tests in the same change.

## Emergency bypass

Use environment or ruleset bypass only for urgent security fixes when the normal path is unavailable.
Publish no Release page unless both publish workflows are `disabled_manually`, as checked in
step 1 of [Publishing a Release page](#publishing-a-release-page). Record:

- reason for bypass;
- actor approving and performing the bypass;
- gates skipped;
- follow-up validation commands;
- rollback action taken if the bypassed tag or release fails.

After any bypass, run the skipped gates as soon as possible and record the evidence in the tracking
issue or pull request.
