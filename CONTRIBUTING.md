# Contributing

Thanks for contributing to `ser`.

## Development Setup
```bash
git clone https://github.com/jsugg/ser/
cd ser
./scripts/setup_compatible_env.sh
```

Setup installs runtime + dev tooling and installs the git pre-push hook when `.git/` is present.

## Local Quality Workflow
Recommended flow before opening a PR:

1. Run the local pre-push gate (auto-fix + verify).
```bash
make prepush
```
2. Run tests.
```bash
make test
```

`make prepush` may modify files (formatter auto-fixes). Re-stage and commit any changes before pushing.

Equivalent explicit gates:
```bash
make fmt       # pyupgrade --py312-plus + ruff --fix + isort + black
make lint      # ruff + black --check + isort --check-only
make type      # mypy + pyright (pythonversion 3.12)
make test      # pytest -q
make test-cov  # coverage.py branch gate, including multiprocessing workers
make prepush-check      # canonical pre-push hook command
make prepush-hook       # hook workflow: autofix + verify + abort if files changed
make import-lint        # API boundary import lint lane (TID251 banned-api policy)
make lock-check         # verify uv.lock is fresh without mutating it
make workflow-lint      # run actionlint over GitHub Actions workflows
make ci-contracts       # run workflow and change-classifier contract tests
```

CI code-quality lane command:
```bash
uv run --frozen --extra dev pre-commit run --all-files --hook-stage pre-push
```

## Pre-push Hooks
Install or refresh git hooks manually:
```bash
./scripts/install_git_hooks.sh
```

The generated `.git/hooks/pre-push` first runs the attribution guard on the pushed refs (see below), then runs `bash ./scripts/run_prepush_gate.sh`, which:
- runs `make prepush` to attempt formatter/linter auto-fixes first
- reruns the canonical pre-push verification lane
- aborts the push if non-fixable issues remain
- aborts the push if the hook changed the working tree, so you can review, stage, and commit the fixes first

The installer also runs `pre-commit install --hook-type commit-msg` (the only type in `default_install_hook_types`; the pre-push hook stays owned by the installer).

## Attribution Guard
`scripts/attribution_guard.py` rejects AI-tool attribution in branch and tag names, commit messages,
author/committer emails, pull request titles and bodies, and labels. Naming a provider or dependency
as the subject of a change stays allowed; only attribution (co-author trailers, "generated with"
footers, session links, tool-namespaced refs) is rejected. Its pattern block is vendored
byte-for-byte from the shared source and pinned by a digest test; re-vendor it, never edit it.

- `commit-msg` stage: checks the message being committed.
- `pre-push`: checks every pushed ref name and each commit it introduces. Under
  `pre-commit run --hook-stage pre-push` it checks the current branch and its unpushed commits.
- CI: `.github/workflows/attribution-guard.yml` publishes the `Attribution Guard` check. It
  refetches pull request metadata from the API on every PR event (including edits and label
  changes) and audits each push to `main`. It is a separate required status check on the `main`
  ruleset, alongside `required-ci`, so metadata-only events re-evaluate it without new commits.

## Changelog
Do not edit `CHANGELOG.md` for a change; add a fragment file to `changelog.d/` instead, so parallel
pull requests do not conflict. Format and commands: [changelog.d/README.md](changelog.d/README.md).

- `changelog.d/<slug>.<category>.md`, slug of lowercase letters, digits and single hyphens,
  category `added`, `changed`, `fixed` or `removed`, holding only `- ` bullets (and indented wrap
  lines) that say what changed for a user; fenced code blocks are rejected.
- The pre-push stage (and so CI `code-quality`) runs `python scripts/assemble_changelog.py --check`.
- CI `code-quality` fails a pull request that changes `ser/` unless it adds or modifies a fragment
  or adds or modifies `CHANGELOG.md` (deleting either does not count); the test jobs do not wait
  on it and still report. To opt out, end one of the pull request's commit messages with a line
  that is exactly `skip-changelog` (lowercase, no surrounding spaces, the last non-blank line). A
  commit line rather than a label or the PR body because a push re-runs CI while label and body
  edits do not.
- These checks catch a forgotten entry and accidental loss or corruption of changelog text; they
  are not a defence against someone who deliberately crafts input to get past them. Review is the
  control for that.
- `skip-changelog` is legitimate only for changes with no user-visible effect (tests only, CI
  only, an internal refactor with identical behaviour); a reviewer may refuse it and ask for a
  fragment.
- Releases run `python scripts/assemble_changelog.py --release X.Y.Z --date YYYY-MM-DD`, which
  moves the unreleased entries and the fragments under the new version and deletes the fragments.
  It starts only when `CHANGELOG.md` and every file in `changelog.d/` are committed, and refuses
  a version that already has a section. It writes the new changelog to a temporary file, deletes
  the fragments, then replaces `CHANGELOG.md`, so an interrupted run leaves the old changelog;
  `git restore changelog.d` brings back any deleted fragment, and the release can be rerun. The
  temporary file is `.CHANGELOG.md.release-tmp` beside the changelog; a run killed before cleanup
  can leave it, and the next `--release` removes it and says so.
- A change under `ser/` that only changes a file's mode needs no entry: the guard counts content
  changes only. This is intended.
- Git settings that hide working-tree changes from `git status` (such as `core.ignoreStat`,
  assume-unchanged or skip-worktree) are outside what the release precondition can see.

## Boundary Commands (When Required)
Run the boundary lane whenever your change touches `ser/api.py`, `ser/_internal/api/*`, `ser/__main__.py`, or boundary contract tests:

```bash
make import-lint
uv run pytest -q \
  tests/suites/integration/architecture/test_import_lint_policy.py \
  tests/suites/integration/architecture/test_api_import_boundary.py \
  tests/suites/integration/api/test_api.py \
  tests/suites/integration/cli/test_cli.py
```

## CI Topology
Default CI is defined in `.github/workflows/ci.yml`.
It runs on pull requests, pushes to `main`, and a weekly scheduled sweep every Monday at `06:00 UTC`.

Quality and validation lanes:
- `changes`: classifies pull requests so docs-only PRs can skip heavy jobs while `push` to `main` still runs the full pipeline.
- `code-quality`: runs pre-push stage hooks (ruff/black/isort/mypy/pyright), with formatter hooks in check-only mode, and requires a changelog entry for pull requests that change `ser/` (see [Changelog](#changelog)).
- `resolve`: validates lock/extras resolution for Python 3.12 and 3.13.
- `tests`: runs pytest matrix on Python 3.12 and 3.13.
- `coverage`: enforces the branch coverage threshold and uploads XML/HTML reports.
- `contract-gates`: deterministic contract lane on Python 3.12 (API boundary import-lint gate + transcription benchmark contract test).
- `build`: package build + metadata/wheel smoke checks.
- `required-ci`: always-reporting aggregate intended for branch rulesets. It fails when any critical
  code-change gate fails and succeeds only for explicitly classified docs-only pull requests.

Docs-only pull requests may skip heavy lanes only when `scripts/ci_classify_changes.sh` reports
`reason=docs_only_pull_request`. Push and scheduled runs always execute full CI.

Workflow and classifier policy are covered by:

```bash
make ci-contracts
make workflow-lint
```

Dependency review starts as advisory for dependency, lockfile, workflow, and dependency-bot changes.
Do not make it required until advisory noise and severity thresholds are tuned.

## Advisory Security Checks

Dependency Review, CodeQL, and Scorecard start as advisory checks and must not become required
until their alert noise is tuned. Current Dependabot alert triage is documented in
[docs/ci/dependabot-alert-triage.md](docs/ci/dependabot-alert-triage.md).

## Test Suite Layout
- `tests/suites/unit`: narrow owner or helper behavior.
- `tests/suites/integration`: multi-module orchestration, boundary, or workflow coverage.
- `tests/suites/smoke`: cheap user-path workflow checks.
- Structural markers (`unit`, `integration`, `smoke`, `topology_contract`) come from suite placement in `tests/conftest.py`.
- Non-structural markers must stay explicitly declared by the modules that need them.

## Hardware Validation
Hardware-specific workflows are manual by default (`workflow_dispatch`) and are also reusable by release orchestration through `workflow_call`:
- [docs/ci/hardware-validation.md](docs/ci/hardware-validation.md)

Policy note:
- Full support target: `darwin-x86_64-macos13-python3.12`.
- Partial support target (fast profile only): `darwin-x86_64-macos13-python3.13`.
- GitHub Actions uses `macos-15` (Apple Silicon) and `macos-15-intel` (x86_64) hosted runners because `macos-13` hosted runners are unavailable.
- macOS13 support evidence is collected through local validation.

## Pull Request Expectations
- Keep diffs focused; avoid mixing unrelated refactors with behavior changes.
- Add or update tests for every behavior change.
- Update docs when changing developer workflow, CI expectations, runtime policy, or profile contracts.
- If changing hardware/runtime policy, include evidence from the relevant workflow or local validation lane.

## Architecture Guardrails
- Keep CLI adapters thin (`ser/__main__.py`, `ser/data/cli.py`): parse flags, delegate to orchestration.
- Keep runtime command policy out of `ser/__main__.py`; route through `ser.api` command wrappers (`run_restricted_backend_cli_gate`, `run_startup_preflight_cli_gate`, `run_transcription_runtime_calibration_command`, `run_training_command`, `run_inference_command`).
- Keep public integration boundary in `ser/api.py`; avoid exposing internals directly.
- Keep dataset-specific acquisition/transforms in `ser/data/*` and orchestrate through `ser/data/dataset_prepare.py`.
- Keep tests layered by touched surface: helper unit tests, orchestration tests, and CLI/API boundary tests.
