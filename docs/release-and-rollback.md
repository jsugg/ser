# Release and Rollback Runbook

This runbook covers cutting tagged versions from this repository today, the
[Release page](#publishing-a-release-page) of each tag, and the future-only prerequisites and
procedures if package publication to PyPI or TestPyPI is later authorized.

## Current distribution status

SER is distributed via annotated Git tags (not published to PyPI or TestPyPI). No package will be
published until a non-conflicting distribution name is chosen and the owner explicitly authorizes
ending tag-only distribution: live state captured on 2026-07-05 showed PyPI project `ser` version
`0.1.0` pointing at another repository and TestPyPI project `ser` returning 404.

When enabled, both publish workflows start on every `on: release: types: [published]` event
regardless of prerelease status; only their jobs filter by prerelease:

- `.github/workflows/python-publish.yml` (trigger at lines 3–5): `verify-ci` (line 16),
  `release-required` (line 122), and `publish-to-pypi` (line 230) filter on
  `github.event.release.prerelease == false`; `publish-to-pypi` additionally requires repository
  variable `vars.SER_ALLOW_PYPI_PUBLISH == 'true'` (line 230).
- `.github/workflows/python-publish-testpypi.yml` (trigger at lines 3–5): `verify-ci` (line 16),
  `release-required` (line 99), and `publish-to-testpypi` (line 198) filter on
  `github.event.release.prerelease == true`; `publish-to-testpypi` additionally requires repository
  variable `vars.SER_ALLOW_TESTPYPI_PUBLISH == 'true'` (line 198).

Leaving `SER_ALLOW_PYPI_PUBLISH` and `SER_ALLOW_TESTPYPI_PUBLISH` unset blocks the upload jobs, not
the workflows themselves from starting. For an existing tag GitHub runs the workflow files stored
in that tag, so no change to the files on `main` can stop them. What stops them is that both
workflows are disabled in the repository settings (state `disabled_manually`): a disabled workflow
starts for no event and no tag, and cannot be started by hand. The workflow files stay in the
repository unchanged.

A GitHub Release page (never a prerelease) may be published for a tag only while both workflows
are `disabled_manually` and both variables are unset; see
[Publishing a Release page](#publishing-a-release-page). Nothing is uploaded to a package index.

## Running the release gate

Before cutting a release tag, run the release gate on the designated reference host using the
versioned scripts under `scripts/release/` rather than ad-hoc shell commands. Both scripts run
under `set -euo pipefail`, validate all inputs (flags or `SER_RELEASE_*` environment variables),
support `--dry-run` to print the resolved plan without executing anything, and exit non-zero with
`FAILED <step>` on any error without printing a success marker.

1. Prepare the reference host checkout and verify the private release model bundle (see
   `tests/suites/contract/README.md` for the release record schema and `make test-release-gate`
   checks):
   ```bash
   scripts/release/setup_reference_host.sh \
     --ref <commit-sha-or-tag> \
     --repo-dir /path/to/ser-checkout \
     --model-dir /path/to/release-model-bundle \
     --rewrite-record
   ```
   This verifies the model (and optional ONNX graph) SHA-256 digests, writes and checks
   `SHA256SUMS`, checks out `<commit-sha-or-tag>` cleanly, warms both online and offline
   `uv sync` and `scripts/workflows/check_core_install.sh` checks, validates the release record,
   and ends with a single `SETUP_OK ...` line.

2. Run the release gate inside a bounded UTC window that avoids scheduled host maintenance or
   periodic jobs:
   ```bash
   scripts/release/run_release_gate.sh \
     --ref <commit-sha-or-tag> \
     --repo-dir /path/to/ser-checkout \
     --model-dir /path/to/release-model-bundle \
     --evidence-dir /path/to/release-evidence \
     --expected-version X.Y.Z \
     --window-end <YYYY-MM-DDTHH:MM:SSZ> \
     --max-duration-minutes 60 \
     --avoid 02:55-03:10 \
     --avoid 05:58-06:05
   ```
   `--evidence-dir` must be absent or empty at start and must not equal or lie beneath
   `--model-dir`, `--repo-dir` (including `reports/release-gate`), or the release record's
   directory; the script never deletes pre-existing files from it or from `reports/release-gate`.
   Pass `--quiet-marker <path>` if the host uses a quiet-window marker file (written before start
   and cleared to `0 0` on exit, failure, or `SIGINT`/`SIGTERM`/`SIGHUP` only after the gate
   process group has exited, failure has been logged, and any lock is released), `--max-load` /
   `--max-other-cpu` to tune pre-start clean-host thresholds, `--kill-after-seconds` for the
   `SIGTERM`-to-`SIGKILL` grace period, and `--lock-cmd` / `--wrapper` (each a single executable
   path without inline arguments; callers using a quiet-aware lock must arrange any lock-specific
   exemption in their wrapper or environment) or `--post-check-cmd` (run inside the lock before
   release) when needed. `--now-utc` / `SER_RELEASE_NOW_UTC` is accepted only together with
   `--dry-run`.

   The script refuses to start if the run window crosses any `--avoid` window, exceeds
   `--max-duration-minutes`, or if the host does not settle within the clean-host thresholds. It
   delegates the gate itself to `UV_OFFLINE=1 make test-release-gate RELEASE_RECORD=...` under
   `scripts/release/supervise.py` (dedicated session, hard cap, process-group cleanup), verifies
   the gate's own recorded exit status, copies the resulting verdicts, logs, and release record
   into `--evidence-dir`, clears the quiet marker, writes and verifies `SHA256SUMS` atomically,
   and prints one final `RELEASE_GATE_OK ...` line on success. Process supervision covers the
   gate's process group only: wrappers and gated commands must remain in that group, because any
   descendant calling `setsid()` leaves the group and escapes supervision.

## Tagging a version (current release process)

1. Fetch `origin/main` and confirm `<commit-sha>` is on `origin/main`:
   ```bash
   git fetch origin main
   git merge-base --is-ancestor <commit-sha> origin/main
   ```
2. Verify default CI (`.github/workflows/ci.yml`) passed on `main` for that exact commit:
   ```bash
   gh run list --repo github.com/jsugg/ser --workflow ci.yml --commit <commit-sha> \
     --branch main --json databaseId,status,conclusion,headSha
   ```
   If the command fails, stop. After it exits 0, confirm a run with `status: "completed"`,
   `conclusion: "success"`, and matching `headSha`.
3. Verify `project.version` in `pyproject.toml`, the installed `ser.__version__`, and the target
   tag `vX.Y.Z` (without the leading `v`) agree, and that `CHANGELOG.md` has a `## [X.Y.Z]`
   section (`python scripts/assemble_changelog.py --release X.Y.Z --date YYYY-MM-DD` creates it
   from the unreleased entries and the `changelog.d/` fragments, and deletes the fragments; it
   needs both committed first; an interrupted run leaves `CHANGELOG.md` unchanged, and
   `git restore changelog.d` brings back any fragment it deleted before you rerun it; the rerun
   removes a leftover `.CHANGELOG.md.release-tmp`). When
   bumping the version, update `pyproject.toml` and
   `tests/suites/integration/architecture/test_api_import_boundary.py`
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
6. Publish the tag's Release page as described in
   [Publishing a Release page](#publishing-a-release-page).

## Publishing a Release page

Run every step in one shell, from a checkout of `jsugg/ser` with `vX.Y.Z` already pushed. Each
block in steps 1–5 prints a line ending in `OK` on success. If that line is missing, stop there.

1. Precondition. Both package-index workflows must be disabled and neither variable that allows
   publishing may be set. Listing Actions variables needs a `gh` login with collaborator access to
   `jsugg/ser` and either a classic token with `repo` scope or a fine-grained token with the
   repository permission Variables: read. The block checks command exit status before interpreting
   any output.
   ```bash
   pypi_state="$(gh api --hostname github.com repos/jsugg/ser/actions/workflows/python-publish.yml --jq .state)" &&
   testpypi_state="$(gh api --hostname github.com repos/jsugg/ser/actions/workflows/python-publish-testpypi.yml --jq .state)" &&
   test "$pypi_state" = disabled_manually &&
   test "$testpypi_state" = disabled_manually &&
   allow_vars="$(gh variable list --repo github.com/jsugg/ser --json name \
     --jq '.[].name | select(. == "SER_ALLOW_PYPI_PUBLISH" or . == "SER_ALLOW_TESTPYPI_PUBLISH")')" &&
   test -z "$allow_vars" &&
   echo "PRECONDITION OK"
   ```
2. Build the wheel and source archive from the tagged commit in a fresh clone, into a fresh output
   directory:
   ```bash
   tag=vX.Y.Z &&
   work="$(mktemp -d)" &&
   git -c advice.detachedHead=false clone --quiet --branch "$tag" --depth 1 \
     https://github.com/jsugg/ser.git "$work/src" &&
   commit="$(git rev-parse "refs/tags/$tag^{commit}")" &&
   checked_out="$(git -C "$work/src" rev-parse HEAD)" &&
   test "$checked_out" = "$commit" &&
   checkout_status="$(git -C "$work/src" status --porcelain)" &&
   test -z "$checkout_status" &&
   uv build --out-dir "$work/dist" "$work/src" &&
   assets="$(cd "$work/dist" && LC_ALL=C ls)" &&
   test "$assets" = "$(printf '%s\n' ser-X.Y.Z-py3-none-any.whl ser-X.Y.Z.tar.gz)" &&
   echo "BUILD OK"
   ```
3. Write the notes: the `## [X.Y.Z]` section of the tag's `CHANGELOG.md` verbatim (without its
   heading line), followed by the SHA-256 of both files. The block stops if that section is missing
   or empty. `v1.1.0` was tagged before its `## [1.1.0]` section was written. For that tag only,
   make sure `v1.2.0` is available locally and replace `notes_ref="$commit"` with
   `notes_ref=refs/tags/v1.2.0`. Every later tag must have its section committed before tagging.
   ```bash
   notes_ref="$commit" &&
   git show "$notes_ref:CHANGELOG.md" > "$work/changelog.md" &&
   awk -v v="${tag#v}" '/^\[[^]]*\]: /{f = 0} index($0, "## [") == 1 {f = index($0, "## [" v "]") == 1; next} f' \
     "$work/changelog.md" > "$work/notes.md" &&
   grep -q '[^[:space:]]' "$work/notes.md" &&
   checksums="$(cd "$work/dist" && sha256sum ser-X.Y.Z-py3-none-any.whl ser-X.Y.Z.tar.gz)" &&
   printf '\n## SHA-256\n\n```text\n%s\n```\n' "$checksums" >> "$work/notes.md" &&
   echo "NOTES OK"
   ```
   Read `"$work/notes.md"` before going on.
4. Record the start time and use the tag and commit verified in step 2. Create a stable Release
   page for the existing tag. Pass `--latest` for the newest version tag and `--latest=false` for
   an older tag.
   ```bash
   started="$(date -u +%Y-%m-%dT%H:%M:%SZ)" &&
   gh release create "$tag" --repo github.com/jsugg/ser --verify-tag --prerelease=false --latest \
     --title "$tag" --notes-file "$work/notes.md" \
     "$work/dist/ser-X.Y.Z-py3-none-any.whl" "$work/dist/ser-X.Y.Z.tar.gz" &&
   echo "RELEASE OK"
   ```
   `gh` uploads the assets to a draft and publishes it afterwards. If the block fails, look for a
   leftover draft with `gh release view vX.Y.Z --repo github.com/jsugg/ser --json isDraft`. If
   the command succeeds and `isDraft` is `true`, delete the draft as in
   [Removing a Release page](#removing-a-release-page) and start again from step 1.
5. Check that the release event started no workflow run for this tag. The loop looks six times,
   ten seconds apart, for release-event runs matching the tag and commit and created at or after
   `started`.
   ```bash
   runs_ok=yes
   for attempt in 1 2 3 4 5 6; do
     sleep 10
     if ! runs="$(gh run list --repo github.com/jsugg/ser --event release --branch "$tag" --commit "$commit" \
       --created ">=$started" --json databaseId,workflowName,status,createdAt)"; then
       runs_ok=no
       echo "STOP: run list failed" >&2
       break
     fi
     if [ "$runs" != "[]" ]; then
       runs_ok=no
       printf 'STOP: %s\n' "$runs"
       break
     fi
   done
   test "$runs_ok" = yes && echo "RUNS OK"
   ```
   If it prints runs, cancel the listed runs that are still queued or in progress with
   `gh run cancel --repo github.com/jsugg/ser <databaseId>` and treat any matching run as an
   incident. If the query failed, fix the error and rerun step 5 with the same values.
6. Remove the build directory: `rm -rf "$work"`.

Re-enabling either workflow (`gh workflow enable --repo github.com/jsugg/ser python-publish.yml`
or `gh workflow enable --repo github.com/jsugg/ser python-publish-testpypi.yml`) is authorized by
the owner alone, and only for the package-index procedure in
[Future PyPI / TestPyPI publication](#future-pypi--testpypi-publication-not-active). While either
workflow is enabled, step 1 stops, so no Release page goes out by the steps above; disable it again
with `gh workflow disable --repo github.com/jsugg/ser <file>` when that window closes.

## Removing a Release page

Deleting a Release page leaves its tag in place (do not pass `--cleanup-tag`):

```bash
gh release delete vX.Y.Z --repo github.com/jsugg/ser --yes &&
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
re-enabling the workflow concerned
(`gh workflow enable --repo github.com/jsugg/ser python-publish-testpypi.yml` for Stage 2,
`gh workflow enable --repo github.com/jsugg/ser python-publish.yml` for Stage 3). Disable each
again with `gh workflow disable --repo github.com/jsugg/ser <file>` when its window closes.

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
Publish no Release page unless both publish workflows are `disabled_manually` and both publishing
variables are unset, as checked in step 1 of [Publishing a Release page](#publishing-a-release-page).
Record:

- reason for bypass;
- actor approving and performing the bypass;
- gates skipped;
- follow-up validation commands;
- rollback action taken if the bypassed tag or release fails.

After any bypass, run the skipped gates as soon as possible and record the evidence in the tracking
issue or pull request.
